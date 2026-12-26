import argparse

import torch

from nebulo.config import NebuloConfig
from nebulo.model import NebuloModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--prompt", type=str, default="")
    p.add_argument("--max-new", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = NebuloConfig(**ckpt["config"])
    cfg.attention_pattern = tuple(cfg.attention_pattern)
    model = NebuloModel(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    idx = torch.tensor(list(args.prompt.encode("utf-8")), dtype=torch.long).unsqueeze(0).to(device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    text = out[0].cpu().tolist()
    tail = text[len(text) - args.max_new :] if args.max_new else text
    print(bytes(tail).decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
