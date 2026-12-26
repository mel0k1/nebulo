import torch
from torch import nn
import torch.nn.functional as F


class ExpertMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.down_proj.nebulo_residual = True

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MixtureOfExperts(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.k = cfg.num_experts_per_tok
        self.balance_mode = cfg.balance_mode
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [ExpertMLP(cfg.hidden_size, cfg.expert_hidden) for _ in range(cfg.num_experts)]
        )
        self.shared_experts = nn.ModuleList(
            [
                ExpertMLP(cfg.hidden_size, cfg.expert_hidden)
                for _ in range(cfg.num_shared_experts)
            ]
        )
        if self.balance_mode == "aux_free":
            self.register_buffer("expert_bias", torch.zeros(cfg.num_experts))
        self.last_aux = None
        self.last_counts = None

    def forward(self, x):
        b, t, h = x.shape
        logits = self.gate(x)
        probs = torch.softmax(logits.float(), dim=-1)
        if self.balance_mode == "aux_free":
            routing = logits.float() + self.expert_bias
            _, top_idx = torch.topk(routing, self.k, dim=-1)
            top_val = probs.gather(-1, top_idx)
            top_val = top_val / top_val.sum(-1, keepdim=True).clamp_min(1e-9)
        else:
            top_val, top_idx = torch.topk(probs, self.k, dim=-1)
            top_val = top_val / top_val.sum(-1, keepdim=True).clamp_min(1e-9)
        flat_x = x.reshape(-1, h)
        flat_idx = top_idx.reshape(-1, self.k)
        flat_val = top_val.to(flat_x.dtype).reshape(-1, self.k)
        y = torch.zeros_like(flat_x)
        counts = torch.zeros(self.num_experts, device=x.device)
        for e, expert in enumerate(self.experts):
            pos, slot = (flat_idx == e).nonzero(as_tuple=True)
            counts[e] = pos.numel()
            if pos.numel():
                w = flat_val[pos, slot].unsqueeze(-1)
                y.index_add_(0, pos, expert(flat_x[pos]) * w)
        for shared in self.shared_experts:
            y = y + shared(flat_x)
        self.last_counts = counts.detach()
        if self.balance_mode == "aux_loss" and self.training:
            f = counts / max(1, flat_idx.shape[0] * self.k)
            p = probs.mean(dim=(0, 1))
            self.last_aux = self.num_experts * (f * p).sum()
        return y.view(b, t, h)
