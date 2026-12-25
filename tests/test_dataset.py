import sys
import tempfile
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset import (
    build_or_load_tokenizer,
    clean_text,
    encode_corpus,
    get_batch,
    inspect_text,
    prepare_token_files,
)
from tokenizer import decode


def test_stage_2_dataset() -> None:
    cleaned = clean_text("Hello\r\n\r\n\r\nWorld  ")
    assert cleaned == "Hello\n\nWorld"
    info = inspect_text(cleaned)
    assert info["word_count"] == 2 and info["is_empty"] is False

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tok_path = str(tmp_dir / "tokenizer.json")
        sample = ("the quick brown fox jumps over the lazy dog. " * 20).strip()

        merges_1 = build_or_load_tokenizer(sample, tok_path, vocab_size=265, max_chars=500)
        assert Path(tok_path).exists()
        assert len(merges_1) == 9
        merges_2 = build_or_load_tokenizer("ignored on reload", tok_path, vocab_size=265)
        assert merges_2 == merges_1

        ids = encode_corpus(sample, merges_1, chunk_chars=50)
        assert len(ids) > 0
        assert decode(ids, merges_1) == sample
        assert encode_corpus("", merges_1) == []

        tr_txt = tmp_dir / "train.txt"
        va_txt = tmp_dir / "val.txt"
        tr_txt.write_text(sample, encoding="utf-8")
        va_txt.write_text("the quick brown fox.", encoding="utf-8")
        tr_out = str(tmp_dir / "train_tokens.pt")
        va_out = str(tmp_dir / "val_tokens.pt")

        tr_t, va_t = prepare_token_files(
            str(tr_txt), str(va_txt), tok_path, tr_out, va_out, vocab_size=265
        )
        assert tr_t.dtype == torch.long and tr_t.ndim == 1
        assert va_t.dtype == torch.long and va_t.ndim == 1
        assert Path(tr_out).exists() and Path(va_out).exists()
        assert torch.equal(torch.load(tr_out, weights_only=True), tr_t)

        x, y = get_batch(tr_t, block_size=8, batch_size=4, device="cpu")
        assert x.shape == (4, 8) and y.shape == (4, 8)
        assert x.dtype == torch.long and y.dtype == torch.long
        assert torch.equal(x[0, 1:], y[0, :-1])


if __name__ == "__main__":
    test_stage_2_dataset()
    print("ALL STAGE 2 TESTS PASSED!")
