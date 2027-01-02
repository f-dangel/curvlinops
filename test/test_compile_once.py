"""Test that ``torch.compile`` compiles a product once, also for new linear operators."""

from unittest.mock import Mock

from pytest import mark
from torch import compile as torch_compile
from torch import manual_seed, rand, randint
from torch.compiler import reset as reset_compiler
from torch.nn import CrossEntropyLoss, Linear, ReLU, Sequential
from torch.utils.data import DataLoader, Dataset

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
    LSMRInverseLinearOperator,
    NeumannInverseLinearOperator,
    SubmatrixLinearOperator,
    TransposedJacobianLinearOperator,
)
from curvlinops.examples import IdentityLinearOperator
from curvlinops.utils import allclose_report
from test.utils import eye_like

MODEL = Sequential(Linear(6, 4), ReLU(), Linear(4, 3))


# Create new parameter values and new data for ``MODEL``
def _new_params_and_data(num_batches: int):
    params = {name: rand(*p.shape) for name, p in MODEL.named_parameters()}
    data = [(rand(5, 6), randint(0, 3, (5,))) for _ in range(num_batches)]
    return params, data


# Create a linear operator for ``MODEL`` with new parameter values and new data
def _new(linop_cls, num_batches: int, with_loss: bool = True, **kwargs):
    params, data = _new_params_and_data(num_batches)
    model_and_loss = (MODEL, CrossEntropyLoss()) if with_loss else (MODEL,)
    return linop_cls(*model_and_loss, params, data, check_deterministic=False, **kwargs)


# Create a GGN plus the identity, which is positive definite, with new values
def _new_damped_ggn(num_batches: int):
    ggn = _new(GGNLinearOperator, num_batches)
    shapes = [p.shape for p in MODEL.parameters()]
    return ggn + IdentityLinearOperator(shapes, ggn.device, ggn.dtype)


# Every public linear operator. Each function takes the number of batches. It is
# fixed for the Jacobians, whose shape depends on it, and for KFOC, which supports
# one batch
CASES = {
    "Hessian": lambda n: _new(HessianLinearOperator, n),
    "GGN": lambda n: _new(GGNLinearOperator, n),
    "GGN-MC": lambda n: _new(GGNLinearOperator, n, mc_samples=2),
    "EF": lambda n: _new(EFLinearOperator, n),
    "Jacobian": lambda n: _new(JacobianLinearOperator, 2, with_loss=False),
    "transposed-Jacobian": lambda n: _new(
        TransposedJacobianLinearOperator, 2, with_loss=False
    ),
    "GGN-diagonal": lambda n: _new(GGNDiagonalLinearOperator, n),
    "KFAC": lambda n: _new(KFACLinearOperator, n),
    "EKFAC": lambda n: _new(EKFACLinearOperator, n),
    "KFOC": lambda n: _new(KFOCLinearOperator, 1),
    "KFAC-inverse": lambda n: _new(KFACLinearOperator, n).inverse(damping=1e-2),
    "CG-inverse": lambda n: CGInverseLinearOperator(
        _new_damped_ggn(n), max_iter=5, max_tridiag_iter=0
    ),
    "LSMR-inverse": lambda n: LSMRInverseLinearOperator(_new_damped_ggn(n), maxiter=5),
    "Neumann-inverse": lambda n: NeumannInverseLinearOperator(
        _new(GGNLinearOperator, n), num_terms=5, scale=1e-2
    ),
    "submatrix": lambda n: SubmatrixLinearOperator(
        _new(HessianLinearOperator, n), [0, 3, 5], [1, 2, 7]
    ),
}


@mark.parametrize("new_linop", CASES.values(), ids=CASES.keys())
def test_new_linop_compiles_nothing(new_linop):
    """A compiled product is not compiled again for a new linear operator.

    The new linear operator has other parameter values, other data, and another
    number of batches.

    Args:
        new_linop: Function that creates a linear operator with new parameter
            values and new data from the number of batches.
    """
    manual_seed(0)
    reset_compiler()
    # ``torch.compile`` calls its backend once per graph that it compiles. This
    # backend runs the graph as it is
    backend = Mock(side_effect=lambda graph, example_inputs: graph.forward)
    matvec = torch_compile(lambda linop, v: linop @ v, backend=backend)

    first, second = new_linop(2), new_linop(7)
    v = rand(first.shape[1])

    matvec(first, v)
    num_graphs = backend.call_count
    assert num_graphs > 0

    # ``second @ v`` first, so that random draws are the same in both products
    expected = second @ v
    assert allclose_report(matvec(second, v), expected)
    assert backend.call_count == num_graphs

    # Control: the mock notices a compilation. A matrix has another shape than a
    # vector, so the product is compiled again
    matvec(second, rand(second.shape[1], 3))
    assert backend.call_count > num_graphs


@mark.parametrize("linop_cls", [KFACLinearOperator, EKFACLinearOperator])
def test_from_computer_compiles_once(linop_cls):
    """A compiled ``from_computer`` is not compiled again for new parameters and data.

    The new data also has another number of batches.

    Args:
        linop_cls: The linear operator's class.
    """
    manual_seed(0)
    reset_compiler()
    backend = Mock(side_effect=lambda graph, example_inputs: graph.forward)
    from_computer = torch_compile(linop_cls.from_computer, backend=backend)
    computer = linop_cls.computer(
        MODEL, CrossEntropyLoss(), backend="make_fx", check_deterministic=False
    )

    from_computer(computer, *_new_params_and_data(2))
    num_graphs = backend.call_count
    assert num_graphs > 0

    params, data = _new_params_and_data(7)
    linop = from_computer(computer, params, data)
    expected = linop_cls.from_computer(computer, params, data)
    assert allclose_report(linop @ eye_like(linop), expected @ eye_like(expected))
    assert backend.call_count == num_graphs


# A transform in the user's data pipeline. ``torch.compile`` would compile it,
# because it receives a tensor
def _transform(x):
    return (x - x.mean()) / x.std()


# A user's data set
class _Dataset(Dataset):
    def __init__(self):
        self.X, self.y = rand(10, 6), randint(0, 3, (10,))

    def __len__(self):
        return 10

    def __getitem__(self, index):
        return _transform(self.X[index]), self.y[index]


@mark.parametrize("linop_cls", [GGNLinearOperator, JacobianLinearOperator])
def test_data_pipeline_is_not_compiled(linop_cls):
    """A product compiles as many graphs for a ``DataLoader`` as for its batches in a list.

    Hence, it does not compile the data set's code.

    Args:
        linop_cls: The linear operator's class.
    """
    manual_seed(0)
    params, _ = _new_params_and_data(1)
    with_loss = linop_cls is GGNLinearOperator
    model_and_loss = (MODEL, CrossEntropyLoss()) if with_loss else (MODEL,)
    loader = DataLoader(_Dataset(), batch_size=5)

    num_graphs = []
    for data in [list(loader), loader]:
        reset_compiler()
        backend = Mock(side_effect=lambda graph, example_inputs: graph.forward)
        matvec = torch_compile(lambda linop, v: linop @ v, backend=backend)
        linop = linop_cls(*model_and_loss, params, data, check_deterministic=False)
        matvec(linop, rand(linop.shape[1]))
        num_graphs.append(backend.call_count)

    assert num_graphs[0] == num_graphs[1]
