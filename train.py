import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.optim import AdamW

from dataset import get_batch
from model import GPTConfig, MiniGPT


@torch.no_grad()
def estimate_loss(
    model: MiniGPT,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
    eval_iters: int = 20,
) -> dict[str, float]:
    datasets = {
        "train": train_tokens,
        "val": val_tokens,
    }
    model.eval()
    losses: dict[str, list[float]] = {"train": [], "val": []}
    for split, tokens in datasets.items():
        for _ in range(eval_iters):
            x, y = get_batch(tokens, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[split].append(loss.item())
    out = {split: sum(values) / len(values) for split, values in losses.items()}
    model.train()
    return out


def save_checkpoint(
    path: str,
    model: MiniGPT,
    optimizer: AdamW,
    config: GPTConfig,
    step: int,
    val_loss: float,
) -> None:
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": asdict(config),
        "step": step,
        "val_loss": val_loss,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def run_overfit_check(
    model: MiniGPT,
    tokens: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
    steps: int = 200,
) -> float:
    x, y = get_batch(tokens, block_size, batch_size, device)
    optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.eval()
    with torch.no_grad():
        _, final_loss = model(x, y)
        final_loss_val = final_loss.item()
    model.train()

    if final_loss_val < 0.3:
        print(f"Overfit check PASSED! (final_loss={final_loss_val:.4f})")
    else:
        print(f"Overfit check FAILED! (final_loss={final_loss_val:.4f})")

    return final_loss_val


def train(overfit_test: bool = False) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open("data/tokenizer.json", "r", encoding="utf-8") as f:
        tokenizer = json.load(f)

    train_tokens = torch.load(
        "data/train_tokens.pt",
        map_location="cpu",
        weights_only=True,
    )
    val_tokens = torch.load(
        "data/val_tokens.pt",
        map_location="cpu",
        weights_only=True,
    )

    vocab_size = tokenizer["base_vocab_size"] + len(tokenizer["merges"])
    config = GPTConfig(vocab_size=vocab_size)
    model = MiniGPT(config).to(device)
    print(f"Using device: {device} | vocab_size: {vocab_size} | params: {model.count_parameters():,}", flush=True)

    batch_size = 16

    if overfit_test:
        run_overfit_check(model, train_tokens, config.block_size, batch_size, device)
        return

    optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    max_steps = 5000
    eval_interval = 250
    best_val_loss = float("inf")
    start_time = time.time()

    model.train()
    for step in range(max_steps):
        x, y = get_batch(train_tokens, config.block_size, batch_size, device)

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % eval_interval == 0 or step == max_steps - 1:
            metrics = estimate_loss(
                model,
                train_tokens,
                val_tokens,
                config.block_size,
                batch_size,
                device,
            )
            elapsed = time.time() - start_time
            print(
                f"Step {step + 1}/{max_steps} ({elapsed:.1f}s): "
                f"train_loss={metrics['train']:.4f}, "
                f"val_loss={metrics['val']:.4f}",
                flush=True,
            )

            if metrics["val"] < best_val_loss:
                best_val_loss = metrics["val"]
                save_checkpoint(
                    "checkpoints/best.pt",
                    model,
                    optimizer,
                    config,
                    step + 1,
                    best_val_loss,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--overfit-test", action="store_true", help="Run 1-batch overfit sanity check")
    args = parser.parse_args()
    train(overfit_test=args.overfit_test)
