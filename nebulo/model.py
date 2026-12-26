import torch
import torch.nn.functional as F
import math
from torch import nn

from nebulo.block import NebuloBlock
from nebulo.norms import RMSNorm
from nebulo.rope import rope_cache


def sample_logits(logits, temperature=0.8, top_k=0, top_p=0.9):
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k and top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[..., -1:], float("-inf"))
    if top_p and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        remove = probs.cumsum(dim=-1) - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter_(-1, sorted_idx, sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class NebuloModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.blocks = nn.ModuleList(
            [NebuloBlock(cfg, i) for i in range(cfg.num_layers)]
        )
        self.norm = RMSNorm(cfg.hidden_size)
        self.head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.embed.weight
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding, nn.Conv1d)):
            std = 0.02
            if getattr(m, "nebulo_residual", False):
                std = 0.02 / math.sqrt(2 * self.cfg.num_layers)
            nn.init.normal_(m.weight, std=std)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        x = self.embed(idx)
        t = idx.size(1)
        cos, sin = rope_cache(
            t, self.cfg.qk_rope_dim, self.cfg.rope_theta, idx.device, torch.float32
        )
        aux = None
        for block in self.blocks:
            x = block(x, cos, sin)
            if (
                block.use_moe
                and self.cfg.balance_mode == "aux_loss"
                and block.ffn.last_aux is not None
            ):
                aux = block.ffn.last_aux if aux is None else aux + block.ffn.last_aux
        x = self.norm(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.cfg.vocab_size).float(), targets.view(-1)
            )
            if aux is not None:
                loss = loss + self.cfg.balance_weight * aux
        return logits, loss

    @torch.inference_mode()
    def generate(self, idx, max_new_tokens=128, temperature=0.8, top_k=0, top_p=0.9):
        out = idx
        for _ in range(max_new_tokens):
            logits, _ = self.forward(out[:, -self.cfg.max_seq_len:])
            nxt = sample_logits(logits[:, -1], temperature, top_k, top_p)
            out = torch.cat([out, nxt], dim=1)
        return out

    @torch.no_grad()
    def update_balance(self, gamma: float):
        if self.cfg.balance_mode != "aux_free":
            return
        for block in self.blocks:
            if block.use_moe and block.ffn.last_counts is not None:
                counts = block.ffn.last_counts
                mean = counts.mean()
                block.ffn.expert_bias += gamma * torch.sign(mean - counts)
