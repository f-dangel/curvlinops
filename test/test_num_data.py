"""Tests that linear operators count the data points while they compute.

No linear operator, except for the Jacobians, needs the number of data points
up front. This saves a pass over the data.
"""

from collections.abc import Iterator

from pytest import mark
from torch import Tensor, cat, eye, manual_seed, rand
from torch.nn import Linear, MSELoss, ReLU, Sequential

from curvlinops import (
    EFLinearOperator,
    EKFACLinearOperator,
    GGNDiagonalLinearOperator,
    GGNLinearOperator,
    HessianLinearOperator,
    JacobianLinearOperator,
    KFACLinearOperator,
    TransposedJacobianLinearOperator,
)
from curvlinops.kfac_utils import FisherType
from curvlinops.utils import allclose_report
from test.utils import eye_like


class _CountingData:
    """Data set that counts how often it was traversed completely."""

    def __init__(self, data: list[tuple[Tensor, Tensor]]):
        """Store the batches.

        Args:
            data: The batches.
        """
        self.data = data
        self.num_passes = 0

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor]]:
        """Iterate over the batches and count a completed traversal.

        Yields:
            The batches.
        """
        yield from self.data
        self.num_passes += 1


# Linear operator, its keyword arguments, and the number of passes over the data
# that creating it requires (without the determinism check)
KFAC_KWARGS = {"fisher_type": FisherType.TYPE2}
CASES = [
    (HessianLinearOperator, {}, 0),
    (GGNLinearOperator, {}, 0),
    (EFLinearOperator, {}, 0),
    # computing the diagonal
    (GGNDiagonalLinearOperator, {}, 1),
    # computing the Kronecker factors
    (KFACLinearOperator, {**KFAC_KWARGS, "backend": "hooks"}, 1),
    # tracing, computing the Kronecker factors
    (KFACLinearOperator, {**KFAC_KWARGS, "backend": "make_fx"}, 2),
    # computing the Kronecker factors, computing the eigenvalue correction
    (EKFACLinearOperator, {**KFAC_KWARGS, "backend": "hooks"}, 2),
    # the same, each preceded by tracing
    (EKFACLinearOperator, {**KFAC_KWARGS, "backend": "make_fx"}, 4),
]
CASE_IDS = [
    "-".join([linop_cls.__name__, *(str(v) for v in kwargs.values())])
    for linop_cls, kwargs, _ in CASES
]


@mark.parametrize("reduction", ["mean", "sum"])
@mark.parametrize("linop_cls, kwargs, num_passes", CASES, ids=CASE_IDS)
def test_num_data_is_counted_on_the_fly(
    linop_cls, kwargs: dict, num_passes: int, reduction: str
):
    """Test that operators normalize correctly without a pass that counts the data.

    Splitting a data set into batches of different size must not change the matrix.

    Args:
        linop_cls: The linear operator class.
        kwargs: Keyword arguments of the linear operator.
        num_passes: Number of passes over the data that creating the linear
            operator requires.
        reduction: The loss function's reduction.
    """
    manual_seed(0)
    model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
    loss_func = MSELoss(reduction=reduction)
    params = dict(model.named_parameters())
    kwargs = {**kwargs, "check_deterministic": False}

    batches = [(rand(2, 4), rand(2, 2)), (rand(5, 4), rand(5, 2))]
    data = _CountingData(batches)
    linop = linop_cls(model, loss_func, params, data, **kwargs)
    assert data.num_passes == num_passes

    # the same data in a single batch
    X, y = (cat(tensors) for tensors in zip(*batches))
    single_batch = linop_cls(model, loss_func, params, [(X, y)], **kwargs)
    assert allclose_report(
        linop @ eye_like(linop), single_batch @ eye_like(single_batch)
    )


@mark.parametrize(
    "linop_cls", [JacobianLinearOperator, TransposedJacobianLinearOperator]
)
def test_jacobian_num_data(linop_cls):
    """Test that the Jacobians count the data up front, unless told the number.

    Args:
        linop_cls: The linear operator class.
    """
    manual_seed(0)
    model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
    params = dict(model.named_parameters())
    batches = [(rand(2, 4), rand(2, 2)), (rand(5, 4), rand(5, 2))]
    num_params = sum(p.numel() for p in params.values())
    shape = {
        JacobianLinearOperator: (7 * 2, num_params),
        TransposedJacobianLinearOperator: (num_params, 7 * 2),
    }[linop_cls]

    # counted with a pass over the data
    data = _CountingData(batches)
    counted = linop_cls(model, params, data, check_deterministic=False)
    assert data.num_passes == 1
    assert counted.shape == shape

    # specified by the user
    data = _CountingData(batches)
    specified = linop_cls(model, params, data, check_deterministic=False, num_data=7)
    assert data.num_passes == 0
    assert specified.shape == shape

    identity = eye(shape[1])
    assert allclose_report(counted @ identity, specified @ identity)
