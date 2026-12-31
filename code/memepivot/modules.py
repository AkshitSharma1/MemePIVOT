import torch
import torch.nn as nn
import torch.nn.functional as F


class OTProjector(nn.Module):
    def __init__(self, input_dim=768, output_dim=384):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=-1)


class TokenMLP(nn.Module):
    def __init__(self, input_dim=1153, hidden_dim=512, output_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class ResidualAdapter(nn.Module):
    def __init__(self, dim=512, bottleneck=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, dim),
        )

    def forward(self, x):
        return x + self.net(x)


class GlobalBranch(nn.Module):
    def __init__(self, text_dim=768, image_dim=1536, output_dim=512, bottleneck=128):
        super().__init__()
        self.text_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, output_dim))
        self.image_proj = nn.Sequential(nn.LayerNorm(image_dim), nn.Linear(image_dim, output_dim))
        self.text_adapter = ResidualAdapter(output_dim, bottleneck)
        self.image_adapter = ResidualAdapter(output_dim, bottleneck)

    def forward(self, g_txt, image_global_tokens):
        g_img = image_global_tokens.flatten(start_dim=1)
        text_feature = self.text_adapter(self.text_proj(g_txt))
        image_feature = self.image_adapter(self.image_proj(g_img))
        return torch.cat([text_feature, image_feature], dim=-1)


class LocalTransformer(nn.Module):
    def __init__(self, dim=256, layers=2, heads=4, ffn_dim=1024, dropout=0.1):
        super().__init__()
        self.local_cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.local_cls, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)

    def forward(self, word_tokens, word_mask, patch_tokens, patch_mask):
        batch_size = word_tokens.size(0)
        cls = self.local_cls.expand(batch_size, -1, -1)
        tokens = torch.cat([cls, word_tokens, patch_tokens], dim=1)
        cls_mask = torch.ones(batch_size, 1, dtype=torch.bool, device=tokens.device)
        token_mask = torch.cat([cls_mask, word_mask, patch_mask], dim=1)
        encoded = self.encoder(tokens, src_key_padding_mask=~token_mask)
        return encoded[:, 0]


def select_topk_patches(patch_tokens, patch_mask, importance, k):
    batch_size, num_patches, dim = patch_tokens.shape
    k_eff = min(int(k), num_patches)
    scores = importance.masked_fill(~patch_mask, -1e9)
    empty_rows = ~patch_mask.any(dim=1)
    if bool(empty_rows.any()):
        rows = torch.nonzero(empty_rows, as_tuple=False).flatten().tolist()
        raise ValueError(f'Cannot select top-k patches because rows have no valid visual patches: {rows}')
    top_indices = torch.topk(scores, k=k_eff, dim=1).indices
    gather_indices = top_indices.unsqueeze(-1).expand(batch_size, k_eff, dim)
    top_tokens = torch.gather(patch_tokens, dim=1, index=gather_indices)
    top_mask = torch.gather(patch_mask, dim=1, index=top_indices)
    return top_tokens, top_mask


class MLPHead(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class EvidenceFusion(nn.Module):
    def __init__(self, input_dim=11, hidden_dim=128, dropout=0.1, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, fusion_features):
        raw = self.net(fusion_features)
        evidence = F.softplus(raw)
        return evidence, evidence + 1.0, raw
