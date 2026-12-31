"""Generate text from a trained Zune checkpoint."""
import argparse
from pathlib import Path
import torch
from .model import ModelConfig, ZuneModel
from .tokenizer import ByteTokenizer

def main():
    parser = argparse.ArgumentParser(description="Generate text with Zune")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default=" ", help="Text to continue; defaults to a single space")
    parser.add_argument("--tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()
    if args.tokens < 0 or args.top_k < 1:
        parser.error("tokens must be non-negative and top-k must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = ZuneModel(ModelConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    tokenizer = ByteTokenizer()
    prompt = tokenizer.encode(args.prompt)
    output = model.generate(torch.tensor([prompt], dtype=torch.long, device=device),
        args.tokens, args.temperature, args.top_k)
    print(tokenizer.decode(output[0].tolist()))

if __name__ == "__main__":
    main()
