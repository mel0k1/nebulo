import argparse
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from nebulo.config import NebuloConfig
from nebulo.model import NebuloModel


def demo_text(size: int) -> str:
    rng = random.Random(7)
    words = [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta",
        "eta", "theta", "iota", "kappa", "lambda", "mu",
    ]
    lines = []
    total = 0
    i = 0
    while total < size:
        n = rng.randint(4, 12)
        line = f"seq {i:06d}: " + " ".join(rng.choice(words) for _ in range(n)) + "\n"
        lines.append(line)
        total += len(line)
        i += 1
    return "".join(lines)


def load_data(path: str | None, demo_size: int) -> torch.Tensor:
    if path is None:
        text = demo_text(demo_size)
    else:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def get_batch(data, batch, seq, device):
    ix = torch.randint(0, len(data) - seq - 1, (batch,))
    x = torch.stack([data[i : i + seq] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + seq + 1] for i in ix]).to(device)
    return x, y


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.45 * (1.0 + math.cos(math.pi * p)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--data", type=str, default=None)
    p.add_argument("--demo-size", type=int, default=200000)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--dtype", type=str, default="bf16", choices=["fp32", "bf16"])
    p.add_argument("--out", type=str, default="checkpoints")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = NebuloConfig.from_json(args.config) if args.config else NebuloConfig()
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq)

    data = load_data(args.data, args.demo_size)
    n_val = max(1, len(data) // 20)
    train_data, val_data = data[:-n_val], data[-n_val:]
    print(f"tokens: {len(data)} | device: {device} | pattern: {cfg.attention_pattern}")

    model = NebuloModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f}M")

    decay = [p_ for p_ in model.parameters() if p_.requires_grad and p_.ndim >= 2]
    nodecay = [p_ for p_ in model.parameters() if p_.requires_grad and p_.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": nodecay, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(device == "cuda"),
    )

    use_bf16 = args.dtype == "bf16" and device == "cuda"
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else nullcontext()
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tokens_seen = 0
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, args.batch_size, args.seq, device)
        with autocast:
            logits, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        model.update_balance(cfg.balance_gamma)
        tokens_seen += x.numel()
        if step % args.log_every == 0 or step == args.steps - 1:
            vx, vy = get_batch(val_data, args.batch_size, args.seq, device)
            with torch.no_grad(), autocast:
                _, vloss = model(vx, vy)
            dt = time.time() - t0
            print(
                f"step {step:5d} | loss {loss.item():.4f} | val {vloss.item():.4f}"
                f" | lr {lr:.2e} | {tokens_seen / dt:.0f} tok/s"
            )

    ckpt = {
        "config": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in model.cfg.__dict__.items()
        },
        "model": model.state_dict(),
        "step": args.steps,
    }
    torch.save(ckpt, out_dir / "nebulo.pt")
    print(f"saved: {out_dir / 'nebulo.pt'}")


if __name__ == "__main__":
    main()
