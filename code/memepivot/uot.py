import torch
import torch.nn as nn


class UnbalancedSinkhornOT(nn.Module):
    def __init__(
        self,
        epsilon=0.05,
        tau_word=0.5,
        tau_patch=0.5,
        iterations=50,
        word_dustbin_cost=0.55,
        patch_dustbin_cost=0.35,
    ):
        super().__init__()
        self.epsilon = epsilon
        self.tau_word = tau_word
        self.tau_patch = tau_patch
        self.iterations = iterations
        self.word_dustbin_cost = word_dustbin_cost
        self.patch_dustbin_cost = patch_dustbin_cost

    def forward(self, word_tokens, patch_tokens, word_mask, patch_mask):
        cost = 1.0 - torch.bmm(word_tokens, patch_tokens.transpose(1, 2))
        transport_aug = self._sinkhorn(cost, word_mask, patch_mask)
        real_transport = transport_aug[:, :-1, :-1]
        return {
            'cost': cost,
            'transport': real_transport,
            'transport_aug': transport_aug,
            'patch_importance': real_transport.sum(dim=1),
        }

    def _sinkhorn(self, cost, word_mask, patch_mask):
        batch_size, num_words, num_patches = cost.shape
        device = cost.device
        dtype = cost.dtype
        high_cost = torch.tensor(1e4, device=device, dtype=dtype)

        cost_aug = torch.full((batch_size, num_words + 1, num_patches + 1), 0.0, device=device, dtype=dtype)
        cost_aug[:, :num_words, :num_patches] = cost
        cost_aug[:, :num_words, num_patches] = self.word_dustbin_cost
        cost_aug[:, num_words, :num_patches] = self.patch_dustbin_cost
        cost_aug[:, num_words, num_patches] = 0.0

        row_mask = torch.cat([
            word_mask,
            torch.ones(batch_size, 1, dtype=torch.bool, device=device),
        ], dim=1)
        col_mask = torch.cat([
            patch_mask,
            torch.ones(batch_size, 1, dtype=torch.bool, device=device),
        ], dim=1)
        pair_mask = row_mask.unsqueeze(-1) & col_mask.unsqueeze(1)
        cost_aug = torch.where(pair_mask, cost_aug, high_cost)

        row_marginal = row_mask.float()
        col_marginal = col_mask.float()
        row_marginal[:, -1] = 1.0
        col_marginal[:, -1] = 1.0
        row_marginal = row_marginal / row_marginal.sum(dim=1, keepdim=True).clamp_min(1e-6)
        col_marginal = col_marginal / col_marginal.sum(dim=1, keepdim=True).clamp_min(1e-6)

        kernel = torch.exp(torch.clamp(-cost_aug / self.epsilon, min=-60.0, max=60.0)) * pair_mask.float()
        u = torch.ones_like(row_marginal)
        v = torch.ones_like(col_marginal)

        for _ in range(self.iterations):
            kv = torch.bmm(kernel, v.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
            u = torch.pow(row_marginal / kv, self.tau_word)
            ktu = torch.bmm(kernel.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
            v = torch.pow(col_marginal / ktu, self.tau_patch)

        transport = u.unsqueeze(-1) * kernel * v.unsqueeze(1)
        transport = torch.nan_to_num(transport, nan=0.0, posinf=0.0, neginf=0.0)
        transport = transport * pair_mask.float()
        return transport


def uot_alignment_loss(transport, cost, eps=1e-8):
    return (transport * cost).sum() / transport.sum().clamp_min(eps)


def dustbin_anti_collapse_loss(transport_aug, eps=1e-8):
    num_words = transport_aug.size(1) - 1
    num_patches = transport_aug.size(2) - 1
    word_dust_usage = transport_aug[:, :num_words, num_patches].sum() / transport_aug[:, :num_words, :].sum().clamp_min(eps)
    patch_dust_usage = transport_aug[:, num_words, :num_patches].sum() / transport_aug[:, :, :num_patches].sum().clamp_min(eps)
    return torch.relu(word_dust_usage - 0.75).pow(2) + torch.relu(patch_dust_usage - 0.90).pow(2)
