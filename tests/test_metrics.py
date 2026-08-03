import torch

from dml_security.metrics import logistic_loss_and_grad


def test_logistic_gradient_matches_finite_difference() -> None:
    generator = torch.Generator().manual_seed(2)
    x = torch.randn((32, 4), generator=generator)
    y = torch.randint(0, 2, (32,), generator=generator).float()
    parameter = torch.randn(5, generator=generator)
    _, analytic = logistic_loss_and_grad(parameter, x, y)
    epsilon = 1e-4
    numeric = torch.zeros_like(parameter)
    for index in range(len(parameter)):
        direction = torch.zeros_like(parameter)
        direction[index] = epsilon
        plus = logistic_loss_and_grad(parameter + direction, x, y)[0]
        minus = logistic_loss_and_grad(parameter - direction, x, y)[0]
        numeric[index] = (plus - minus) / (2 * epsilon)
    assert torch.allclose(analytic, numeric, atol=2e-3, rtol=2e-3)

