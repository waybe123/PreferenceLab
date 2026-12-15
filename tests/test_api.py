import torch
import math
from preferencelab.api import dpo, generate, prepare, evaluate, train_dpo


def test_loss():
    x = torch.tensor([[2.0, 1.0]], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda z: dpo(z, z.detach() * 0, 1), x)
    assert abs(dpo(x, x * 0, 1).item() - math.log1p(math.exp(-1))) < 1e-8


def test_reload(tmp_path):
    p = generate(tmp_path / "x", 12)
    a, b, c = prepare(p)
    assert not set(a) & set(c)
    assert math.isfinite(
        evaluate(p, str(train_dpo(p, str(tmp_path / "adapter"), epochs=1)))["loss"]
    )
