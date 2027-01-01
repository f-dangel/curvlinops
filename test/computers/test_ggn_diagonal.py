"""Contains tests for ``curvlinops/computers/ggn_diagonal``."""

from pytest import mark
from torch import allclose, cat, float64, zeros_like

from curvlinops.computers.ggn_diagonal import GGNDiagonalComputer
from curvlinops.examples.functorch import functorch_ggn
from curvlinops.utils import allclose_report
from test.utils import change_dtype

DIAGONAL_CASES = [{"mc_samples": 0}, {"mc_samples": 20_000}]
DIAGONAL_IDS = ["mc_samples_0", "mc_samples_20000"]


@mark.parametrize("kwargs", DIAGONAL_CASES, ids=DIAGONAL_IDS)
def test_GGNDiagonalComputer(case, kwargs: dict):
    """Test GGN diagonal computation against functorch reference.

    Args:
        case: Tuple of model, loss function, parameters, data, and batch size getter.
        kwargs: A dictionary containing additional keyword arguments for specifying how
            the GGN diagonal is approximated (either exactly or via Monte-Carlo).
    """
    model_func, loss_func, params, data, batch_size_fn = change_dtype(case, float64)

    diag = GGNDiagonalComputer(
        model_func,
        loss_func,
        params,
        data,
        batch_size_fn=batch_size_fn,
        check_deterministic=False,
        **kwargs,
    ).compute()
    assert len(diag) == len(params)
    for d, p in zip(diag.values(), params.values()):
        assert d.shape == p.shape
    diag_flat = cat([d.flatten() for d in diag.values()])

    diag_ref = (
        functorch_ggn(model_func, loss_func, params, data, input_key="x")
        .detach()
        .diag()
    )

    tols = {} if kwargs["mc_samples"] == 0 else {"atol": 1e-4, "rtol": 2e-2}
    assert allclose_report(diag_flat, diag_ref, **tols)


@mark.parametrize("kwargs", DIAGONAL_CASES, ids=DIAGONAL_IDS)
def test_GGNDiagonalComputer_sequential_consistency(case, kwargs: dict):
    """Calling compute() twice produces the same diagonal.

    Args:
        case: Tuple of model, loss function, parameters, data, and batch size getter.
        kwargs: Additional keyword arguments for the GGN diagonal computation mode.
    """
    model_func, loss_func, params, data, batch_size_fn = change_dtype(case, float64)

    computer = GGNDiagonalComputer(
        model_func,
        loss_func,
        params,
        data,
        batch_size_fn=batch_size_fn,
        check_deterministic=False,
        **kwargs,
    )
    diag1 = computer.compute()
    diag2 = computer.compute()
    for d1, d2 in zip(diag1.values(), diag2.values()):
        assert allclose(d1, d2)


def test_GGNDiagonalComputer_mc_different_seed(case):
    """Different seeds produce different MC diagonals.

    Args:
        case: Tuple of model, loss function, parameters, data, and batch size getter.
    """
    model_func, loss_func, params, data, batch_size_fn = change_dtype(case, float64)
    args = (model_func, loss_func, params, data)
    kwargs = {
        "batch_size_fn": batch_size_fn,
        "mc_samples": 1,
        "check_deterministic": False,
    }

    diag1 = GGNDiagonalComputer(*args, **kwargs, seed=0).compute()
    diag2 = GGNDiagonalComputer(*args, **kwargs, seed=1).compute()

    assert all(
        not allclose(d1, d2) or allclose(d1, zeros_like(d1))
        for d1, d2 in zip(diag1.values(), diag2.values())
    )
