from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class NebuloConfig:
    vocab_size: int = 256
    hidden_size: int = 256
    num_layers: int = 8
    attention_pattern: tuple = ("gdn", "gdn", "gdn", "mla")
    num_heads: int = 4
    head_dim_gdn: int = 64
    value_dim_gdn: int = 64
    conv_kernel: int = 4
    qk_nope_dim: int = 32
    qk_rope_dim: int = 16
    v_head_dim: int = 32
    q_lora_rank: int = 64
    kv_lora_rank: int = 64
    o_lora_rank: int = 64
    index_dim: int = 32
    dsa_topk: int = 64
    use_dsa: bool = True
    rope_theta: float = 10000.0
    moe_every: int = 2
    num_experts: int = 8
    num_experts_per_tok: int = 2
    num_shared_experts: int = 1
    expert_hidden: int = 128
    dense_hidden: int = 512
    balance_mode: str = "aux_loss"
    balance_weight: float = 1e-3
    balance_gamma: float = 1e-3
    chunk_size: int = 64
    max_seq_len: int = 512
    tie_embeddings: bool = True

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path) -> "NebuloConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["attention_pattern"] = tuple(data["attention_pattern"])
        return cls(**data)
