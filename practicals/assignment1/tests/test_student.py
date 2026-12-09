"""Add three tests here. See ../assignment.md.

Test model or training behaviour. Tests can also cover the tokenizer.
Explain the expected answer and the mistake each test catches in your report.
"""

from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from model import Config, GPT


def test_causal_masking():
    torch.manual_seed(42)

    model = GPT(Config(
        vocab_size=32,
        context=8,
        layers=1,
        heads=2,
        width=16
    ))
    model.eval()

    original = torch.tensor([[1, 2, 3, 4]])
    modified = torch.tensor([[1, 2, 3, 9]])

    with torch.no_grad():
        original_logits, _ = model(original)
        modified_logits, _ = model(modified)

    assert torch.allclose(
        original_logits[:, :3, :],
        modified_logits[:, :3, :],
        atol=1e-6
    )
    
    
    
from train import make_targets


def test_next_token_alignment():
    windows = torch.tensor([
        [10, 20, 30, 40, 50],
        [5, 6, 7, 8, 9]
    ])

    x, y = make_targets(windows)

    expected_x = torch.tensor([
        [10, 20, 30, 40],
        [5, 6, 7, 8]
    ])

    expected_y = torch.tensor([
        [20, 30, 40, 50],
        [6, 7, 8, 9]
    ])

    assert torch.equal(x, expected_x)
    assert torch.equal(y, expected_y)
    assert x.device == windows.device
    assert y.device == windows.device
    
    
    
from contextlib import nullcontext
from train import train_step


def test_parameters_are_updated():
    torch.manual_seed(42)

    model = GPT(Config(
        vocab_size=32,
        context=8,
        layers=1,
        heads=2,
        width=16
    ))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.01
    )

    windows = torch.randint(0, 32, (2, 9))
    x, y = make_targets(windows)

    weights_before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    loss, grad_norm = train_step(
        model,
        optimizer,
        x,
        y,
        nullcontext()
    )

    weights_after = list(model.parameters())

    assert torch.isfinite(torch.tensor(loss))
    assert torch.isfinite(torch.tensor(grad_norm))

    assert any(
        not torch.equal(before, after)
        for before, after in zip(weights_before, weights_after)
    )


