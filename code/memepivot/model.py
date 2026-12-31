import pytorch_lightning as pl
import torch
import torchmetrics
from torch.utils.checkpoint import checkpoint

from .losses import dirichlet_stats_from_evidence, edl_digamma_loss, evidence_to_dirichlet
from .modules import (
    EvidenceFusion,
    GlobalBranch,
    LocalTransformer,
    MLPHead,
    OTProjector,
    TokenMLP,
    select_topk_patches,
)
from .uot import UnbalancedSinkhornOT, dustbin_anti_collapse_loss, uot_alignment_loss


def _advance_legacy_head_rng(input_dim, hidden_dim):
    hidden_weights_and_bias = (input_dim + 1) * hidden_dim
    output_weights_and_bias = hidden_dim + 1
    torch.rand(hidden_weights_and_bias + output_weights_and_bias)


class CPUOnlyBinaryAUROC(torchmetrics.classification.BinaryAUROC):
    """Exact binary AUROC whose accumulated state never migrates to CUDA."""

    def _apply(self, fn, recurse=True):
        del fn, recurse
        return self


class Code2TIPSUOTModel(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        z_dim = 3 * cfg.d_ot + 1
        self.text_ot_projector = OTProjector(cfg.embed_dim, cfg.d_ot)
        self.image_ot_projector = OTProjector(cfg.embed_dim, cfg.d_ot)
        self.uot = UnbalancedSinkhornOT(
            epsilon=cfg.uot_epsilon,
            tau_word=cfg.uot_tau_word,
            tau_patch=cfg.uot_tau_patch,
            iterations=cfg.uot_iterations,
            word_dustbin_cost=cfg.word_to_patch_dustbin_cost,
            patch_dustbin_cost=cfg.text_dustbin_to_patch_cost,
        )
        self.word_mlp = TokenMLP(z_dim, hidden_dim=512, output_dim=cfg.d_local, dropout=cfg.dropout)
        self.patch_mlp = TokenMLP(z_dim, hidden_dim=512, output_dim=cfg.d_local, dropout=cfg.dropout)
        self.local_transformer = LocalTransformer(
            dim=cfg.d_local,
            layers=cfg.local_transformer_layers,
            heads=cfg.local_transformer_heads,
            ffn_dim=cfg.local_transformer_ffn_dim,
            dropout=cfg.dropout,
        )
        self.local_evidence_head = MLPHead(
            cfg.d_local, cfg.num_classes, hidden_dim=cfg.d_local, dropout=cfg.dropout
        )
        _advance_legacy_head_rng(cfg.d_local, cfg.d_local)

        self.global_branch = GlobalBranch(
            text_dim=cfg.embed_dim,
            image_dim=cfg.embed_dim * cfg.num_image_global_tokens,
            output_dim=cfg.d_global,
            bottleneck=cfg.adapter_bottleneck,
        )
        self.global_evidence_head = MLPHead(
            cfg.d_global * 2, cfg.num_classes, hidden_dim=cfg.d_global, dropout=cfg.dropout
        )
        _advance_legacy_head_rng(cfg.d_global * 2, cfg.d_global)

        self.final_evidence_fusion = EvidenceFusion(
            input_dim=11,
            hidden_dim=cfg.final_evidence_hidden_dim,
            dropout=cfg.dropout,
            num_classes=cfg.num_classes,
        )

        self.train_acc = torchmetrics.Accuracy(task='binary')
        self.val_acc = torchmetrics.Accuracy(task='binary')
        self.test_acc = torchmetrics.Accuracy(task='binary')
        self.train_auroc = CPUOnlyBinaryAUROC()
        self.val_auroc = CPUOnlyBinaryAUROC()
        self.test_auroc = CPUOnlyBinaryAUROC()
        self.train_f1 = torchmetrics.F1Score(task='binary')
        self.val_f1 = torchmetrics.F1Score(task='binary')
        self.test_f1 = torchmetrics.F1Score(task='binary')

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state = state_dict.copy()
        for head in ('local_binary_head', 'global_binary_head'):
            for layer in (0, 1, 4):
                for parameter in ('weight', 'bias'):
                    state.pop(f'{head}.net.{layer}.{parameter}', None)
        return super().load_state_dict(state, strict=strict, assign=assign)

    def _local_branch(self, batch):
        word_mask = batch['word_mask'].bool()
        patch_mask = batch['patch_mask'].bool()
        word_proj = self.text_ot_projector(batch['word_tokens'])
        patch_proj = self.image_ot_projector(batch['patch_tokens'])
        num_words = word_proj.size(1)
        num_patches = patch_proj.size(1)
        eps = 1e-8

        if (
            self.training
            and torch.is_grad_enabled()
            and bool(getattr(self.cfg, 'gradient_checkpoint_uot', True))
        ):
            ot_output = checkpoint(
                self.uot,
                word_proj,
                patch_proj,
                word_mask,
                patch_mask,
                use_reentrant=False,
                preserve_rng_state=True,
            )
        else:
            ot_output = self.uot(word_proj, patch_proj, word_mask, patch_mask)
        transport = ot_output['transport']
        transport_aug = ot_output['transport_aug']

        row_mass = transport.sum(dim=-1, keepdim=True)
        aligned_word_visual = torch.bmm(transport / row_mass.clamp_min(eps), patch_proj)
        word_dust = transport_aug[:, :num_words, num_patches:num_patches + 1] / transport_aug[:, :num_words, :].sum(dim=-1, keepdim=True).clamp_min(eps)

        col_mass = transport.sum(dim=-2, keepdim=True)
        aligned_patch_text = torch.bmm((transport / col_mass.clamp_min(eps)).transpose(1, 2), word_proj)
        patch_dust = transport_aug[:, num_words:num_words + 1, :num_patches].transpose(1, 2)
        patch_denom = transport_aug[:, :, :num_patches].sum(dim=1, keepdim=True).transpose(1, 2).clamp_min(eps)
        patch_dust = patch_dust / patch_denom
        patch_importance = ot_output['patch_importance']

        word_features = torch.cat([word_proj, aligned_word_visual, word_proj - aligned_word_visual, word_dust], dim=-1)

        patch_features = torch.cat([patch_proj, aligned_patch_text, patch_proj - aligned_patch_text, patch_dust], dim=-1)

        encoded_words = self.word_mlp(word_features)
        encoded_patches = self.patch_mlp(patch_features)
        top_patches, top_patch_mask = select_topk_patches(
            encoded_patches, patch_mask, patch_importance, self.cfg.top_k_patches
        )
        f_local = self.local_transformer(encoded_words, word_mask, top_patches, top_patch_mask)
        return f_local, ot_output

    @staticmethod
    def _fusion_features(eps_local, eps_global):
        _, prob_local, belief_local, uncertainty_local = dirichlet_stats_from_evidence(eps_local)
        _, prob_global, belief_global, uncertainty_global = dirichlet_stats_from_evidence(eps_global)
        conflict = (prob_local[:, 1] - prob_global[:, 1]).pow(2).unsqueeze(-1)
        features = torch.cat([
            eps_local,
            eps_global,
            belief_local,
            belief_global,
            uncertainty_local.unsqueeze(-1),
            uncertainty_global.unsqueeze(-1),
            conflict,
        ], dim=-1)
        return features, conflict

    def forward(self, batch):
        f_local, ot_output = self._local_branch(batch)
        f_global = self.global_branch(batch['g_txt'], batch['image_global_tokens'])
        raw_local = self.local_evidence_head(f_local)
        eps_local, alpha_local, prob_local, uncertainty_local = evidence_to_dirichlet(raw_local)
        raw_global = self.global_evidence_head(f_global)
        eps_global, alpha_global, prob_global, uncertainty_global = evidence_to_dirichlet(raw_global)

        fusion_features, evidence_conflicts = self._fusion_features(eps_local, eps_global)
        eps_fused, alpha_fused, raw_fused = self.final_evidence_fusion(fusion_features)
        _, prob_fused, belief_fused, uncertainty_fused = dirichlet_stats_from_evidence(eps_fused)
        return {
            'mode': 'evidential',
            'raw_local': raw_local,
            'eps_local': eps_local,
            'alpha_local': alpha_local,
            'prob_local': prob_local,
            'uncertainty_local': uncertainty_local,
            'raw_global': raw_global,
            'eps_global': eps_global,
            'alpha_global': alpha_global,
            'prob_global': prob_global,
            'uncertainty_global': uncertainty_global,
            'raw_fused': raw_fused,
            'eps_fused': eps_fused,
            'alpha_fused': alpha_fused,
            'prob_fused': prob_fused,
            'belief_fused': belief_fused,
            'uncertainty_fused': uncertainty_fused,
            'prob': prob_fused[:, 1],
            'preds': prob_fused.argmax(dim=-1),
            'evidence_conflicts': evidence_conflicts,
            'ot': ot_output,
        }

    def _loss(self, output, labels):
        ot = output['ot']
        ot_loss = uot_alignment_loss(ot['transport'], ot['cost'])
        dust_loss = dustbin_anti_collapse_loss(ot['transport_aug'])
        final_loss = edl_digamma_loss(output['alpha_fused'], labels, self.cfg.num_classes)
        local_loss = edl_digamma_loss(output['alpha_local'], labels, self.cfg.num_classes)
        global_loss = edl_digamma_loss(output['alpha_global'], labels, self.cfg.num_classes)
        total = (
            final_loss
            + self.cfg.lambda_local * local_loss
            + self.cfg.lambda_global * global_loss
            + self.cfg.lambda_uot * ot_loss
            + self.cfg.lambda_dust * dust_loss
        )
        return {
            'loss': total,
            'final_loss': final_loss,
            'local_loss': local_loss,
            'global_loss': global_loss,
            'uot_loss': ot_loss,
            'dust_loss': dust_loss,
        }

    def _step(self, batch, stage):
        labels = batch['labels']
        output = self(batch)
        losses = self._loss(output, labels)
        preds = output['preds']
        prob = output['prob']

        def log_metric(name, value, *, prog_bar=False):
            self.log(name, value, prog_bar=prog_bar, on_step=False, on_epoch=True, add_dataloader_idx=False)

        metric_prefix = f'{stage}/'
        log_metric(metric_prefix + 'loss', losses['loss'], prog_bar=(stage != 'train'))
        log_metric(metric_prefix + 'final_loss', losses['final_loss'])
        log_metric(metric_prefix + 'local_loss', losses['local_loss'])
        log_metric(metric_prefix + 'global_loss', losses['global_loss'])
        log_metric(metric_prefix + 'uot_loss', losses['uot_loss'])
        log_metric(metric_prefix + 'dust_loss', losses['dust_loss'])

        acc = getattr(self, f'{stage}_acc')
        auroc = getattr(self, f'{stage}_auroc')
        f1 = getattr(self, f'{stage}_f1')
        acc.update(preds, labels)
        auroc.update(prob.detach().cpu(), labels.detach().cpu())
        f1.update(preds, labels)
        log_metric(metric_prefix + 'accuracy', acc, prog_bar=True)
        log_metric(metric_prefix + 'auroc', auroc, prog_bar=True)
        log_metric(metric_prefix + 'f1', f1, prog_bar=True)

        log_metric(metric_prefix + 'uncertainty', output['uncertainty_fused'].mean())
        log_metric(metric_prefix + 'conflict', output['evidence_conflicts'].mean())
        return losses['loss']

    def training_step(self, batch, batch_idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        self._step(batch, 'val')

    def test_step(self, batch, batch_idx):
        self._step(batch, 'test')

    def configure_optimizers(self):
        parameters = [parameter for parameter in self.parameters() if parameter.requires_grad]
        return torch.optim.AdamW(parameters, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)


def create_model(cfg):
    return Code2TIPSUOTModel(cfg)
