"""Tests for ``curvlinops.examples``."""

from collections.abc import Callable, Iterable, MutableMapping

from torch import Tensor, arange, float64, manual_seed, rand
from torch.linalg import qr

from curvlinops.examples import gradient_and_loss, power_method
from curvlinops.examples.functorch import functorch_gradient_and_loss
from curvlinops.utils import allclose_report
from test.utils import change_dtype


def test_gradient_and_loss(
    case: tuple[
        Callable[[Tensor], Tensor],
        Callable[[Tensor, Tensor], Tensor],
        dict[str, Tensor],
        Iterable[tuple[Tensor | MutableMapping, Tensor]],
        Callable[[MutableMapping], int] | None,
    ],
):
    """Test the standalone ``gradient_and_loss`` against ``functorch``.

    Args:
        case: Tuple of model, loss function, parameters, data, and batch size getter.
    """
    model, loss_func, params, data, batch_size_fn = change_dtype(case, float64)

    gradient, loss = gradient_and_loss(
        model, loss_func, params, data, batch_size_fn=batch_size_fn
    )

    gradient_functorch, loss_functorch = functorch_gradient_and_loss(
        model, loss_func, params, data, input_key="x"
    )

    assert allclose_report(loss, loss_functorch)
    assert len(gradient) == len(gradient_functorch)
    for g, g_functorch in zip(gradient, gradient_functorch):
        assert allclose_report(g, g_functorch)


def test_power_method():
    """Compare the eigenpairs from power iteration with those of a known matrix."""
    manual_seed(0)
    # symmetric matrix with eigenvalues 1, ..., 4, -5, so the top-2 are 4 and -5
    Q, _ = qr(rand(5, 5, dtype=float64))
    true_evals = arange(1, 6, dtype=float64)
    true_evals[-1] *= -1
    A = (Q * true_evals) @ Q.T

    evals, evecs = power_method(
        A.__matmul__, 5, k=2, max_iterations=1000, tol=1e-12, dtype=float64
    )

    assert allclose_report(evals, true_evals[-2:], rtol=1e-4)
    assert allclose_report(A @ evecs, evecs * evals, rtol=1e-3, atol=1e-3)
