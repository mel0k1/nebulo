import torch
import torch.nn.functional as F
from torch import nn

from nebulo.gdn import gdn_chunked, l2norm
from nebulo.norms import RMSNorm


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.head_dim_gdn
        self.value_dim = cfg.value_dim_gdn
        self.qkv_dim = self.num_heads * (self.head_dim * 2 + self.value_dim)
        self.in_proj = nn.Linear(
            cfg.hidden_size,
            self.qkv_dim + self.num_heads * 2 + self.num_heads * self.value_dim,
            bias=False,
        )
        self.conv = nn.Conv1d(
            self.qkv_dim, self.qkv_dim, cfg.conv_kernel, bias=False
        )
        self.g_norm = RMSNorm(self.value_dim)
        self.out_proj = nn.Linear(
            self.num_heads * self.value_dim, cfg.hidden_size, bias=False
        )
        self.out_proj.nebulo_residual = True
        self.chunk_size = cfg.chunk_size

    def forward(self, x, cos=None, sin=None):
        b, t, _ = x.shape
        proj = self.in_proj(x)
        qkv, beta_raw, decay_raw, gate_raw = proj.split(
            [
                self.qkv_dim,
                self.num_heads,
                self.num_heads,
                self.num_heads * self.value_dim,
            ],
            dim=-1,
        )
        qkv = self.conv(F.pad(qkv.transpose(1, 2), (self.conv.kernel_size[0] - 1, 0)))
        qkv = F.silu(qkv.transpose(1, 2))
        qkv = qkv.view(b, t, self.num_heads, self.head_dim * 2 + self.value_dim)
        q, k, v = qkv.split([self.head_dim, self.head_dim, self.value_dim], dim=-1)
        beta = torch.sigmoid(beta_raw)
        g = -F.softplus(decay_raw)
        q = l2norm(q)
        k = l2norm(k)
        o, _ = gdn_chunked(q, k, v, g, beta, chunk=self.chunk_size)
        o = self.g_norm(o * F.silu(gate_raw.view(b, t, self.num_heads, self.value_dim)))
        return self.out_proj(o.reshape(b, t, -1))
