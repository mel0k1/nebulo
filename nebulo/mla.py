import torch
from torch import nn

from nebulo.norms import RMSNorm
from nebulo.rope import apply_rope


class MultiHeadLatentAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.hidden_size
        self.num_heads = cfg.num_heads
        self.d_nope = cfg.qk_nope_dim
        self.d_rope = cfg.qk_rope_dim
        self.d_v = cfg.v_head_dim
        self.kv_lora_rank = cfg.kv_lora_rank
        self.q_a = nn.Linear(h, cfg.q_lora_rank, bias=False)
        self.q_a_norm = RMSNorm(cfg.q_lora_rank)
        self.q_b = nn.Linear(
            cfg.q_lora_rank, self.num_heads * (self.d_nope + self.d_rope), bias=False
        )
        self.kv_a = nn.Linear(h, cfg.kv_lora_rank + self.d_rope, bias=False)
        self.kv_a_norm = RMSNorm(cfg.kv_lora_rank)
        self.k_b = nn.Linear(cfg.kv_lora_rank, self.num_heads * self.d_nope, bias=False)
        self.v_b = nn.Linear(cfg.kv_lora_rank, self.num_heads * self.d_v, bias=False)
        self.o_a = nn.Linear(self.num_heads * self.d_v, cfg.o_lora_rank, bias=False)
        self.o_a_norm = RMSNorm(cfg.o_lora_rank)
        self.o_b = nn.Linear(cfg.o_lora_rank, h, bias=False)
        self.o_b.nebulo_residual = True
        self.scale = (self.d_nope + self.d_rope) ** -0.5
        self.use_dsa = cfg.use_dsa
        self.topk = cfg.dsa_topk
        if self.use_dsa:
            self.idx_q = nn.Linear(h, cfg.index_dim, bias=False)
            self.idx_k = nn.Linear(h, cfg.index_dim, bias=False)
            self.idx_w = nn.Parameter(torch.ones(()))

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q = self.q_b(self.q_a_norm(self.q_a(x)))
        q = q.view(b, t, self.num_heads, self.d_nope + self.d_rope)
        q_nope, q_rope = q.split([self.d_nope, self.d_rope], dim=-1)
        q_rope = apply_rope(q_rope, cos, sin)
        q = torch.cat([q_nope, q_rope], dim=-1)
        kv = self.kv_a(x)
        latent, k_pe = kv.split([self.kv_lora_rank, self.d_rope], dim=-1)
        k_pe = apply_rope(k_pe.unsqueeze(2), cos, sin)
        ln = self.kv_a_norm(latent)
        k_nope = self.k_b(ln).view(b, t, self.num_heads, self.d_nope)
        v = self.v_b(ln).view(b, t, self.num_heads, self.d_v)
        k = torch.cat([k_nope, k_pe.expand(b, t, self.num_heads, self.d_rope)], dim=-1)
        scores = torch.einsum("bthd,bshd->bhts", q, k) * self.scale
        causal = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        if self.use_dsa:
            idx_scores = torch.relu(
                torch.matmul(self.idx_q(x), self.idx_k(x).transpose(-2, -1))
            ) * self.idx_w
            idx_scores = idx_scores.masked_fill(~causal, float("-inf"))
            k_sel = min(self.topk, t)
            sel_idx = idx_scores.topk(k_sel, dim=-1).indices
            sel = torch.zeros(b, 1, t, t, device=x.device, dtype=torch.bool)
            sel.scatter_(-1, sel_idx.unsqueeze(1), True)
            sel &= causal
            scores = scores.masked_fill(~sel, float("-inf"))
        w = torch.softmax(scores, dim=-1)
        o = torch.einsum("bhts,bshd->bthd", w, v).reshape(b, t, -1)
        return self.o_b(self.o_a_norm(self.o_a(o)))
