from torch import nn

from nebulo.gated_deltanet import GatedDeltaNet
from nebulo.mla import MultiHeadLatentAttention
from nebulo.moe import ExpertMLP, MixtureOfExperts
from nebulo.norms import RMSNorm


class NebuloBlock(nn.Module):
    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        pattern = cfg.attention_pattern
        self.attn_kind = pattern[layer_idx % len(pattern)]
        self.attn_norm = RMSNorm(cfg.hidden_size)
        if self.attn_kind == "gdn":
            self.attn = GatedDeltaNet(cfg)
        else:
            self.attn = MultiHeadLatentAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.hidden_size)
        self.use_moe = (layer_idx + 1) % cfg.moe_every == 0
        if self.use_moe:
            self.ffn = MixtureOfExperts(cfg)
        else:
            self.ffn = ExpertMLP(cfg.hidden_size, cfg.dense_hidden)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x
