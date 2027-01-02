"""Test that ``torch.compile`` compiles a product once, also for new linear operators."""

from unittest.mock import Mock

from pytest import mark
from torch import compile as torch_compile
from torch import manual_seed, rand, randint
from torch.compiler import reset as reset_compiler
from torch.nn import CrossEntropyLoss, Linear, ReLU, Sequential

from curvlinops import (
    CGInverseLinearOperator,
    EFLinearOperator,
    EKFACLinearOperator,
    GGNDiagonalLinearOperator,
    GGNLinearOperator,
    HessianLinearOperator,
    JacobianLinearOperator,
    KFACLinearOperator,
    KFOCLinearOperator,
    NeumannInverseLinearOperator,
    SubmatrixLinearOperator,
    TransposedJacobianLinearOperator,
)
from curvlinops.examples import IdentityLinearOperator
from curvlinops.utils import allclose_report

MODEL = Sequential(Linear(6, 4), ReLU(), Linear(4, 3))


def _new(linop_cls, with_loss: bool = True, num_batches: int = 2, **kwargs):
    """Create a linear operator for ``MODEL`` with new parameter values and new data.

    Args:
        linop_cls: The linear operator class.
        with_loss: Whether the linear operator takes a loss function.
        num_batches: Number of batches in the data.
        **kwargs: Other keyword arguments of the linear operator.

    Returns:
        The linear operator.
    """
    params = {name: rand(*p.shape) for name, p in MODEL.named_parameters()}
    data = [(rand(5, 6), randint(0, 3, (5,))) for _ in range(num_batches)]
    model_and_loss = (MODEL, CrossEntropyLoss()) if with_loss else (MODEL,)
    return linop_cls(*model_and_loss, params, data, check_deterministic=False, **kwargs)


def _new_damped_ggn():
    """Create a GGN plus the identity, with new parameter values and new data.

    Returns:
        The damped GGN, which is positive definite.
    """
    ggn = _new(GGNLinearOperator)
    shapes = [p.shape for p in MODEL.parameters()]
    return ggn + IdentityLinearOperator(shapes, ggn.device, ggn.dtype)


# Every public linear operator, except ``LSMRInverseLinearOperator``, which cannot
# be compiled
CASES = {
    "Hessian": lambda: _new(HessianLinearOperator),
    "GGN": lambda: _new(GGNLinearOperator),
    "GGN-MC": lambda: _new(GGNLinearOperator, mc_samples=2),
    "EF": lambda: _new(EFLinearOperator),
    "Jacobian": lambda: _new(JacobianLinearOperator, with_loss=False),
    "transposed-Jacobian": lambda: _new(
        TransposedJacobianLinearOperator, with_loss=False
    ),
    "GGN-diagonal": lambda: _new(GGNDiagonalLinearOperator),
    "KFAC": lambda: _new(KFACLinearOperator),
    "EKFAC": lambda: _new(EKFACLinearOperator),
    "KFOC": lambda: _new(KFOCLinearOperator, num_batches=1),
    "KFAC-inverse": lambda: _new(KFACLinearOperator).inverse(damping=1e-2),
    "CG-inverse": lambda: CGInverseLinearOperator(
        _new_damped_ggn(), max_iter=5, max_tridiag_iter=0
    ),
    "Neumann-inverse": lambda: NeumannInverseLinearOperator(
        _new(GGNLinearOperator), num_terms=5, scale=1e-2
    ),
    "submatrix": lambda: SubmatrixLinearOperator(
        _new(HessianLinearOperator), [0, 3, 5], [1, 2, 7]
    ),
}


@mark.parametrize("new_linop", CASES.values(), ids=CASES.keys())
def test_new_linop_compiles_nothing(new_linop):
    """A compiled product is not compiled again for a new linear operator.

    The new linear operator has other parameter values and other data, of the
    same shapes.

    Args:
        new_linop: Function that creates a linear operator with new parameter
            values and new data.
    """
    manual_seed(0)
    reset_compiler()
    # ``torch.compile`` calls its backend once per graph that it compiles. This
    # backend runs the graph as it is
    backend = Mock(side_effect=lambda graph, example_inputs: graph.forward)
    matvec = torch_compile(lambda linop, v: linop @ v, backend=backend)

    first, second = new_linop(), new_linop()
    v = rand(first.shape[1])

    matvec(first, v)
    num_graphs = backend.call_count
    assert num_graphs > 0

    # ``second @ v`` first, so that random draws are the same in both products
    expected = second @ v
    assert allclose_report(matvec(second, v), expected)
    assert backend.call_count == num_graphs
