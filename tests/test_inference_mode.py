# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""A forward pass under ``torch.inference_mode()`` must not break later training.

Training loops such as PyTorch Lightning's run validation under inference mode,
often before the first training step. Any tensor the backbone caches during that
pass (RoPE tables, electrode coordinates) is then reused by training steps, where
autograd refuses to save inference tensors for backward.
"""

import torch
from torch import nn

from braincodes.backbone import RoPE, BrainCodes


class _StubTokenizer(nn.Module):
    """Stands in for BioCodec: the backbone only reads ``n_q`` and ``q_bins``
    when fed codes directly (``already_tokenized=True``)."""

    n_q = 6
    q_bins = 256

    def codebooks(self):
        raise RuntimeError("no codec")  # skips the codebook initialization


def _backbone() -> BrainCodes:
    torch.manual_seed(0)
    return BrainCodes(tokenizer=_StubTokenizer(), n_channels=4, dropout=0.0)


def _codes(batch: int = 2, n_channels: int = 4, n_tokens: int = 40) -> torch.Tensor:
    return torch.randint(0, 256, (batch, n_channels, n_tokens, 6))


def test_rope_table_cached_in_inference_mode_trains():
    rope = RoPE(head_dim=16)
    with torch.inference_mode():
        rope(32, torch.device("cpu"), torch.float32)
    cos, sin = rope(32, torch.device("cpu"), torch.float32)
    assert not cos.is_inference() and not sin.is_inference()
    q = torch.randn(32, 16, requires_grad=True)
    (q * cos + q * sin).sum().backward()
    assert q.grad is not None


def test_backbone_trains_after_inference_mode_pass():
    model = _backbone()
    coords = torch.randn(4, 3)
    codes = _codes()
    model.eval()
    with torch.inference_mode():
        model.set_coords(coords)
        ref = model(codes, already_tokenized=True)["bottleneck"]
    assert not model.coords.is_inference()

    out = model(codes, already_tokenized=True)["bottleneck"]
    torch.testing.assert_close(out, ref.clone())  # caches change no output

    model.train()
    model(codes, already_tokenized=True)["bottleneck"].mean().backward()
    # the bottleneck reads every block up to the deepest; the upsampling path
    # after it (``ups`` and the decoder side) does not feed it
    assert model.chan_rope.freqs.grad is not None
    assert all(p.grad is not None for p in model.backbone.blocks.parameters())
