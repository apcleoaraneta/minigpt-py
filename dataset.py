import re
from pathlib import Path
import torch

from tokenizer import (
    decode,
    encode,
    load_tokenizer,
    save_tokenizer,
    text_to_byte_ids,
    train_bpe,
)


def load_text(file_path: str) -> str:
    with open(file_path, mode="r", encoding="utf-8") as file:
        text = file.read()
    return text


def inspect_text(text: str) -> dict:
    character_count = len(text)
    word_count = len(text.split())
    line_count = len(text.splitlines())
    is_empty = not text
    result = {
        "character_count": character_count,
        "word_count": word_count,
        "line_count": line_count,
        "is_empty": is_empty,
    }
    return result


def clean_text(text: str) -> str:
    
    normalized = text.replace("\r\n", "\n")
    normalized = normalized.replace("\r", "\n")
    normalized = normalized.strip()
    normalized = re.sub(r"\n\s*\n+", "\n\n", normalized)
    return normalized


def build_or_load_tokenizer(
    train_text: str,
    tokenizer_path: str,
    vocab_size: int = 512,
    max_chars: int = 300_000,
) -> list[tuple[int, int]]:

    path = Path(tokenizer_path)
    if path.exists():
        merges = load_tokenizer(tokenizer_path)
        return merges
    sample_text = train_text[:max_chars]
    byte_ids = text_to_byte_ids(sample_text)
    merges = train_bpe(byte_ids, target_vocab_size=vocab_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_tokenizer(merges, tokenizer_path)
    return merges


def encode_corpus(
    text: str,
    merges: list[tuple[int, int]],
    chunk_chars: int = 2000,
) -> list[int]:

    if not text:
        return []
    all_tokens = []
    for i in range(0,len(text), chunk_chars):
        piece = text[i : i + chunk_chars]
        piece_tokens = encode(piece,merges)
        all_tokens.extend(piece_tokens)
    return all_tokens



def prepare_token_files(
    train_path: str,
    val_path: str,
    tokenizer_path: str,
    train_out: str,
    val_out: str,
    vocab_size: int = 512,
    max_train_chars: int = 1_000_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    train_text = load_text(train_path)
    train_text = clean_text(train_text)
    train_text = train_text[:max_train_chars]

    val_text = load_text(val_path)
    val_text = clean_text(val_text)
    merges = build_or_load_tokenizer(train_text,tokenizer_path, vocab_size=vocab_size)
    train_ids = encode_corpus(train_text,merges)
    val_ids = encode_corpus(val_text,merges)

    train_tokens = torch.tensor(train_ids, dtype = torch.long)
    val_tokens = torch.tensor(val_ids, dtype=torch.long)
    Path(train_out).parent.mkdir(parents=True, exist_ok=True)
    Path(val_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(train_tokens, train_out)
    torch.save(val_tokens, val_out)

    return train_tokens,val_tokens

   
def get_batch(
    tokens: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:

    if not len(tokens) > block_size:
        raise ValueError ("Not enough tokens for block_size")
    starts = torch.randint(0, len(tokens) - block_size, (batch_size,))
    sequences = []
    for i in starts:
        sequence = tokens[i:i+block_size]
        sequences.append(sequence)
    x = torch.stack(sequences)

    targets = []
    for i in starts:
        target = tokens[i + 1 : i + block_size + 1] 
        targets.append(target)
    y = torch.stack(targets)

    x = x.to(device)
    y = y.to(device)
    return x, y

if __name__ == "__main__":
    train_tokens, val_tokens = prepare_token_files(
        train_path="data/train.txt",
        val_path="data/validation.txt",
        tokenizer_path="data/tokenizer.json",
        train_out="data/train_tokens.pt",
        val_out="data/val_tokens.pt",
        vocab_size=512,
        max_train_chars=4_000_000,
    )
    print(f"Prepared train_tokens: {train_tokens.shape}, val_tokens: {val_tokens.shape}")
