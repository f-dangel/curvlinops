"""Contains tests for ``curvlinops.factory``."""

from gc import collect
from weakref import ref

from pytest import MonkeyPatch, mark, raises
from torch import Tensor, manual_seed, no_grad, rand, rand_like
from torch.func import functional_call
from torch.nn import Linear, Module, MSELoss, ReLU, Sequential

from curvlinops import (
    EKFACLinearOperator,
    KFACLinearOperator,
    KFOCLinearOperator,
    LinearOperatorFactory,
)
from curvlinops.computers.io_collector import LayerIO
from curvlinops.kfac_utils import FisherType
from curvlinops.utils import allclose_report
from test.utils import eye_like

# All combinations of linear operator and backend that a factory can create
LINOPS_AND_BACKENDS = [
    (linop_cls, backend)
    for linop_cls in [KFACLinearOperator, EKFACLinearOperator, KFOCLinearOperator]
    for backend in linop_cls._BACKENDS
]
LINOPS_AND_BACKENDS_IDS = [
    f"{linop_cls.__name__}-{backend}" for linop_cls, backend in LINOPS_AND_BACKENDS
]
# The combinations that trace the model
TRACING_LINOPS = [
    linop_cls for linop_cls, backend in LINOPS_AND_BACKENDS if backend == "make_fx"
]
TRACING_LINOPS_IDS = [linop_cls.__name__ for linop_cls in TRACING_LINOPS]

# Deterministic, so that linear operators can be compared
KWARGS = {"fisher_type": FisherType.TYPE2}


def _kwargs(linop_cls, backend: str) -> dict:
    """Return the keyword arguments shared by a factory and a constructor.

    Args:
        linop_cls: The linear operator class.
        backend: The backend to use.

    Returns:
        The keyword arguments. ``KFOCLinearOperator`` does not accept a backend.
    """
    return KWARGS if linop_cls is KFOCLinearOperator else {**KWARGS, "backend": backend}


def _count_traces(monkeypatch: MonkeyPatch) -> list[int]:
    """Count how often a function is traced. Every trace sets up a ``LayerIO``.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.

    Returns:
        A list with one entry, the number of traces so far, updated in place.
    """
    count = [0]
    original = LayerIO.__init__

    def spy(self, *args, **kwargs):
        count[0] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LayerIO, "__init__", spy)
    return count


class _ScaleInTraining(Module):
    """Layer that doubles its input in training mode, and is the identity otherwise."""

    def forward(self, x: Tensor) -> Tensor:
        """Apply the layer.

        Args:
            x: The input.

        Returns:
            The input, doubled in training mode.
        """
        return 2 * x if self.training else x


def _batch(batch_size: int) -> list[tuple[Tensor, Tensor]]:
    """Create a data set that consists of a single batch.

    Args:
        batch_size: The batch size.

    Returns:
        The data set.
    """
    return [(rand(batch_size, 4), rand(batch_size, 2))]


@mark.parametrize(
    "linop_cls, backend", LINOPS_AND_BACKENDS, ids=LINOPS_AND_BACKENDS_IDS
)
def test_factory_matches_constructor(linop_cls, backend: str):
    """Test that a factory creates the same linear operator as the constructor.

    Args:
        linop_cls: The linear operator class.
        backend: The backend to use.
    """
    manual_seed(0)
    model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
    loss_func = MSELoss()
    params = dict(model.named_parameters())
    data = _batch(5)
    kwargs = _kwargs(linop_cls, backend)

    factory = linop_cls.factory(model, loss_func, **kwargs)
    assert isinstance(factory, LinearOperatorFactory)
    linop = factory.new_linear_operator(params, data, check_deterministic=False)
    assert type(linop) is linop_cls

    reference = linop_cls(
        model, loss_func, params, data, check_deterministic=False, **kwargs
    )
    assert allclose_report(linop @ eye_like(linop), reference @ eye_like(reference))


@mark.parametrize("linop_cls", TRACING_LINOPS, ids=TRACING_LINOPS_IDS)
def test_factory_reuses_traces(linop_cls, monkeypatch: MonkeyPatch):
    """Test that a factory traces only when it has to, and stays correct.

    Args:
        linop_cls: The linear operator class.
        monkeypatch: Pytest's monkeypatch fixture.
    """
    manual_seed(0)
    # the second layer behaves differently in training and evaluation mode
    model = Sequential(Linear(4, 3), _ScaleInTraining(), ReLU(), Linear(3, 2))
    loss_func = MSELoss()
    params = dict(model.named_parameters())
    kwargs = _kwargs(linop_cls, "make_fx")
    num_traces = _count_traces(monkeypatch)

    factory = linop_cls.factory(model, loss_func, **kwargs)

    def check_new_linear_operator(batch_size: int, expect_tracing: bool):
        """Create a linear operator on new data and compare with the constructor.

        Args:
            batch_size: The batch size of the new data.
            expect_tracing: Whether the factory is expected to trace.
        """
        data = _batch(batch_size)
        before = num_traces[0]
        linop = factory.new_linear_operator(params, data, check_deterministic=False)
        assert (num_traces[0] > before) == expect_tracing

        reference = linop_cls(
            model, loss_func, params, data, check_deterministic=False, **kwargs
        )
        assert allclose_report(linop @ eye_like(linop), reference @ eye_like(reference))

    # first call traces
    check_new_linear_operator(5, expect_tracing=True)

    # new data of the same format and new parameter values: no tracing
    with no_grad():
        for p in model.parameters():
            p.add_(0.1 * rand_like(p))
    check_new_linear_operator(5, expect_tracing=False)

    # new parameter tensors: no tracing
    params = {n: p.detach().clone().requires_grad_() for n, p in params.items()}
    check_new_linear_operator(5, expect_tracing=False)
    params = dict(model.named_parameters())

    # new batch size: traces once, then reuses
    check_new_linear_operator(3, expect_tracing=True)
    check_new_linear_operator(3, expect_tracing=False)
    check_new_linear_operator(5, expect_tracing=False)

    # switching between training and evaluation mode: traces once per mode
    model.eval()
    check_new_linear_operator(5, expect_tracing=True)
    check_new_linear_operator(5, expect_tracing=False)
    model.train()
    check_new_linear_operator(5, expect_tracing=False)

    # same parameters in another order: traces
    params = dict(reversed(list(model.named_parameters())))
    check_new_linear_operator(5, expect_tracing=True)


def test_factory_other_params_raise():
    """Test that a factory rejects parameters that differ from the first call's."""
    manual_seed(0)
    model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
    data = _batch(5)
    factory = KFACLinearOperator.factory(model, MSELoss(), **KWARGS)
    factory.new_linear_operator(
        dict(model.named_parameters()), data, check_deterministic=False
    )

    # a parameter is missing
    params = {n: p for n, p in model.named_parameters() if n != "0.bias"}
    with raises(ValueError, match=r"Missing: \['0.bias'\]"):
        factory.new_linear_operator(params, data, check_deterministic=False)

    # a parameter has another shape
    other_model = Sequential(Linear(4, 6), ReLU(), Linear(6, 2))
    with raises(ValueError, match=r"'0.bias': '\(6,\) instead of \(3,\)'"):
        factory.new_linear_operator(dict(other_model.named_parameters()), data)

    # the factory still works for the parameters of the first call
    factory.new_linear_operator(
        dict(model.named_parameters()), data, check_deterministic=False
    )


@mark.parametrize(
    "linop_cls, backend", LINOPS_AND_BACKENDS, ids=LINOPS_AND_BACKENDS_IDS
)
def test_factory_linear_operator_does_not_hold_model(linop_cls, backend: str):
    """Test that a linear operator from a factory works without model and factory.

    Args:
        linop_cls: The linear operator class.
        backend: The backend to use.
    """
    manual_seed(0)
    model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
    params = dict(model.named_parameters())
    data = _batch(5)

    factory = linop_cls.factory(model, MSELoss(), **_kwargs(linop_cls, backend))
    linop = factory.new_linear_operator(params, data, check_deterministic=False)
    mat = linop @ eye_like(linop)

    model_ref, data_ref = ref(model), ref(data[0][0])
    del model, params, data, factory
    collect()
    assert model_ref() is None
    assert data_ref() is None
    assert allclose_report(linop @ eye_like(linop), mat)


def test_factory_callable_model_func():
    """Test a factory for a model that is a function instead of a module."""
    manual_seed(0)
    model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
    loss_func = MSELoss()
    params = dict(model.named_parameters())
    data = _batch(5)
    kwargs = {**KWARGS, "backend": "make_fx"}

    def model_func(params: dict[str, Tensor], X: Tensor) -> Tensor:
        return functional_call(model, params, (X,))

    factory = KFACLinearOperator.factory(model_func, loss_func, **kwargs)
    linop = factory.new_linear_operator(params, data, check_deterministic=False)
    reference = KFACLinearOperator(
        model_func, loss_func, params, data, check_deterministic=False, **kwargs
    )
    assert allclose_report(linop @ eye_like(linop), reference @ eye_like(reference))


def test_factory_invalid_backend():
    """Test that a factory raises an error for an unsupported backend."""
    model = Linear(4, 2)
    with raises(ValueError, match="Invalid backend"):
        KFACLinearOperator.factory(model, MSELoss(), backend="not_a_backend")
    # same error as the constructor
    with raises(ValueError, match="Invalid backend"):
        KFACLinearOperator(
            model,
            MSELoss(),
            dict(model.named_parameters()),
            _batch(5),
            backend="not_a_backend",
        )
