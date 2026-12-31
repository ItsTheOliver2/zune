"""Train Zune on a UTF-8 plain-text corpus."""
import argparse
import math
from pathlib import Path
import torch
from .model import ModelConfig, ZuneModel
from .tokenizer import ByteTokenizer

def get_batch(data, batch_size, block_size, device):
    if data.numel() <= block_size + 1:
        raise ValueError(f"Dataset split must contain more than {block_size + 1} bytes")
    starts = torch.randint(0, data.numel() - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)

def main():
    parser = argparse.ArgumentParser(description="Train the experimental Zune language model")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/zune-0.1.pt"))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--embedding-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_interval) < 1:
        parser.error("steps, batch-size, and eval-interval must be positive")
    torch.manual_seed(args.seed)
    tokens = torch.tensor(ByteTokenizer().encode(args.data.read_text(encoding="utf-8")), dtype=torch.long)
    split = int(tokens.numel() * 0.9)
    train_data, val_data = tokens[:split], tokens[split:]
    config = ModelConfig(block_size=args.block_size, n_layer=args.layers,
        n_head=args.heads, n_embd=args.embedding_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ZuneModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}")
    for step in range(1, args.steps + 1):
        model.train()
        xb, yb = get_batch(train_data, args.batch_size, config.block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_data, args.batch_size, config.block_size, device)
                _, val_loss = model(vx, vy)
            print(f"step {step}/{args.steps} train={loss.item():.4f} "
                  f"validation={val_loss.item():.4f} "
                  f"perplexity={math.exp(min(val_loss.item(), 20)):.2f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": config.to_dict(), "model_state": model.state_dict(),
        "step": args.steps, "tokenizer": "utf8-byte-v1", "seed": args.seed}, args.output)
    print(f"Saved checkpoint: {args.output}")

if __name__ == "__main__":
    main()
