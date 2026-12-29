import math
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import (
    CausalSelfAttention,
    FeedForward,
    GPTConfig,
    MiniGPT,
    TokenPositionEmbedding,
    TransformerBlock,
)


def test_exercise_1_config_and_embeddings() -> None:
    cfg = GPTConfig(vocab_size=512, block_size=64, n_embd=128, n_head=4, n_layer=2)
    assert cfg.n_embd % cfg.n_head == 0

    try:
        GPTConfig(n_embd=100, n_head=3)
        raise AssertionError("Expected ValueError when n_embd is not divisible by n_head")
    except ValueError:
        pass

    emb = TokenPositionEmbedding(vocab_size=64, block_size=16, n_embd=32)
    idx = torch.randint(0, 64, (2, 10))
    out = emb(idx)
    assert out.shape == (2, 10, 32)

    # Identical token IDs at different positions must get different embeddings
    same_tokens = torch.tensor([[5, 5, 5, 5]])
    same_out = emb(same_tokens)
    assert not torch.allclose(same_out[0, 0], same_out[0, 1]), "Positional embeddings not applied!"

    # Sequence longer than block_size must raise ValueError
    try:
        emb(torch.randint(0, 64, (1, 17)))
        raise AssertionError("Expected ValueError for sequence_length > block_size")
    except ValueError:
        pass
    print("PASS: Exercise 1 (GPTConfig & TokenPositionEmbedding)")


def test_exercise_2_causal_self_attention() -> None:
    torch.manual_seed(42)
    cfg = GPTConfig(vocab_size=64, block_size=16, n_embd=32, n_head=4, n_layer=1, dropout=0.0)
    attn = CausalSelfAttention(cfg)
    attn.eval()

    x1 = torch.randn(2, 10, 32)
    y1 = attn(x1)
    assert y1.shape == (2, 10, 32)

    # Causality check: changing token at t=6 must NOT change outputs at t=0..5
    x2 = x1.clone()
    x2[:, 6, :] = x2[:, 6, :] + 100.0
    y2 = attn(x2)
    assert torch.allclose(y1[:, :6, :], y2[:, :6, :], atol=1e-5), "Causal mask leak: future token affected past output!"
    assert not torch.allclose(y1[:, 6:, :], y2[:, 6:, :], atol=1e-5), "Changing token 6 had no effect on t>=6!"
    print("PASS: Exercise 2 (CausalSelfAttention: shape + strict causality)")


def test_exercise_3_feedforward() -> None:
    cfg = GPTConfig(vocab_size=64, block_size=16, n_embd=32, n_head=4, n_layer=1, dropout=0.0)
    x = torch.randn(2, 10, 32)
    ff = FeedForward(cfg)
    assert ff(x).shape == (2, 10, 32)
    print("PASS: Exercise 3 (FeedForward)")


def test_exercise_4_transformer_block() -> None:
    cfg = GPTConfig(vocab_size=64, block_size=16, n_embd=32, n_head=4, n_layer=1, dropout=0.0)
    x = torch.randn(2, 10, 32)
    block = TransformerBlock(cfg)
    assert block(x).shape == (2, 10, 32)
    print("PASS: Exercise 4 (TransformerBlock)")


def test_exercise_5_minigpt() -> None:
    torch.manual_seed(42)
    cfg = GPTConfig(vocab_size=512, block_size=64, n_embd=128, n_head=4, n_layer=2, dropout=0.0)
    model = MiniGPT(cfg)

    param_count = model.count_parameters()
    assert param_count > 100_000

    x = torch.randint(0, cfg.vocab_size, (4, 32))
    y = torch.randint(0, cfg.vocab_size, (4, 32))

    logits_only, no_loss = model(x)
    assert logits_only.shape == (4, 32, cfg.vocab_size)
    assert no_loss is None

    logits, loss = model(x, y)
    assert logits.shape == (4, 32, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0
    expected_init = math.log(cfg.vocab_size)
    assert abs(loss.item() - expected_init) < 1.2, (
        f"Initial loss {loss.item():.2f} is far from ln({cfg.vocab_size})={expected_init:.2f}"
    )

    try:
        model(torch.randint(0, cfg.vocab_size, (1, cfg.block_size + 1)))
        raise AssertionError("Expected ValueError for T > block_size")
    except ValueError:
        pass

    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient on {name}"
            assert not torch.isnan(p.grad).any(), f"NaN gradient on {name}"

    print(f"PASS: Exercise 5 (MiniGPT: params={param_count:,}, init_loss={loss.item():.2f})")


if __name__ == "__main__":
    tests = [
        test_exercise_1_config_and_embeddings,
        test_exercise_2_causal_self_attention,
        test_exercise_3_feedforward,
        test_exercise_4_transformer_block,
        test_exercise_5_minigpt,
    ]
    for fn in tests:
        try:
            fn()
        except NotImplementedError:
            print(f"PENDING: {fn.__name__} (not implemented yet)")
            break
    else:
        print("\nALL STAGE 3 TESTS PASSED!")
