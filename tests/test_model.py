import torch

from nebulo.config import NebuloConfig
from nebulo.model import NebuloModel


def tiny_cfg(**kw):
    base = dict(
        num_layers=4,
        hidden_size=64,
        num_heads=2,
        head_dim_gdn=16,
        value_dim_gdn=16,
        qk_nope_dim=8,
        qk_rope_dim=8,
        v_head_dim=8,
        q_lora_rank=16,
        kv_lora_rank=16,
        o_lora_rank=16,
        index_dim=8,
        dsa_topk=8,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        expert_hidden=32,
        dense_hidden=64,
        max_seq_len=64,
        chunk_size=16,
    )
    base.update(kw)
    return NebuloConfig(**base)


def test_forward_backward():
    cfg = tiny_cfg()
    model = NebuloModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))
    logits, loss = model(x, y)
    assert logits.shape == (2, 32, cfg.vocab_size)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_aux_free_balance():
    cfg = tiny_cfg(balance_mode="aux_free")
    model = NebuloModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))
    _, loss = model(x, y)
    loss.backward()
    model.update_balance(1e-2)
    for block in model.blocks:
        if block.use_moe:
            assert (block.ffn.expert_bias != 0).any()


def test_generation():
    cfg = tiny_cfg()
    model = NebuloModel(cfg)
    model.eval()
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    out = model.generate(x, max_new_tokens=16, temperature=0.9, top_k=10, top_p=0.9)
    assert out.shape == (1, 24)


def test_save_load_roundtrip():
    cfg = tiny_cfg()
    model = NebuloModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        ref, _ = model(x)
    torch.save({"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()}, "model": model.state_dict()}, "/tmp/nebulo_test.pt")
    loaded_cfg = NebuloConfig(**{k: (tuple(v) if k == "attention_pattern" else v) for k, v in {**cfg.__dict__}.items()})
    loaded = NebuloModel(loaded_cfg)
    loaded.load_state_dict(torch.load("/tmp/nebulo_test.pt", weights_only=False)["model"])
    with torch.no_grad():
        got, _ = loaded(x)
    assert torch.allclose(ref, got)


def test_greedy_determinism():
    cfg = tiny_cfg()
    torch.manual_seed(3)
    model = NebuloModel(cfg)
    model.eval()
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    a = model.generate(x, max_new_tokens=8, temperature=0.0)
    b = model.generate(x, max_new_tokens=8, temperature=0.0)
    assert torch.equal(a, b)


if __name__ == "__main__":
    test_forward_backward()
    test_aux_free_balance()
    test_generation()
    test_save_load_roundtrip()
    test_greedy_determinism()
    print("model tests ok")
