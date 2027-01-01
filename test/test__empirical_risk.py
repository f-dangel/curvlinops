"""Tests for ``curvlinops._empirical_risk._EmpiricalRiskMixin``."""

from warnings import catch_warnings, simplefilter

from pytest import mark, raises
from torch import Tensor, rand
from torch.nn import Linear, MSELoss

from curvlinops import GGNLinearOperator, KFACLinearOperator
from curvlinops._empirical_risk import _EmpiricalRiskMixin


class _DummyMixin(_EmpiricalRiskMixin):
    """Minimal subclass for testing _EmpiricalRiskMixin validation."""

    def __init__(self, model_func, loss_func, params, data, check_deterministic=None):
        """Set parameters and data at creation, like the linear operators do.

        Args:
            model_func: The neural network's forward pass.
            loss_func: The loss function.
            params: The parameter values.
            data: The mini-batches.
            check_deterministic: Whether to run the determinism check.
        """
        super().__init__(model_func, loss_func)
        self._set_params_and_data(params, data, check_deterministic)


@mark.parametrize(
    "cls",
    [_DummyMixin, GGNLinearOperator, KFACLinearOperator],
    ids=lambda cls: cls.__name__,
)
@mark.parametrize("check_deterministic", [None, True, False], ids=str)
def test_check_deterministic_warns_only_if_unset(cls, check_deterministic: bool | None):
    """The warning about the determinism check's cost appears once, if unset.

    Args:
        cls: The class to instantiate.
        check_deterministic: The value to pass. ``None`` means not passing it.
    """
    model = Linear(2, 1)
    data = [(rand(3, 2), rand(3, 1))]
    kwargs = (
        {}
        if check_deterministic is None
        else {"check_deterministic": check_deterministic}
    )

    with catch_warnings(record=True) as record:
        simplefilter("always")
        cls(model, MSELoss(), dict(model.named_parameters()), data, **kwargs)

    num_warnings = sum(
        "Running the determinism check" in str(w.message) for w in record
    )
    assert num_warnings == (1 if check_deterministic is None else 0)


@mark.parametrize(
    "cls",
    [_DummyMixin, GGNLinearOperator, KFACLinearOperator],
    ids=lambda cls: cls.__name__,
)
def test_batches_must_be_stackable(cls):
    """All batches need the same number of target entries per data point.

    Args:
        cls: The class to instantiate.
    """
    model = Linear(4, 2)
    args = (model, MSELoss(), dict(model.named_parameters()))
    # The determinism check loops over the data when the object is created
    check = {"check_deterministic": True}

    # Sequences of length 6 in both batches
    data = [(rand(4, 6, 4), rand(4, 6, 2)), (rand(2, 6, 4), rand(2, 6, 2))]
    cls(*args, data, **check)

    # Sequences of length 6 and 3
    data = [(rand(4, 6, 4), rand(4, 6, 2)), (rand(2, 3, 4), rand(2, 3, 2))]
    with raises(ValueError, match="must be the same in all batches"):
        cls(*args, data, **check)


def test_model_func_and_params_validation():
    """Test that invalid model_func/params combinations raise ValueErrors."""
    model = Linear(2, 1)
    loss = MSELoss()
    data = [(rand(3, 2), rand(3, 1))]
    params_dict = dict(model.named_parameters())
    no_check = {"check_deterministic": False}

    def f(params: dict[str, Tensor], x: Tensor) -> Tensor:
        return x @ params["w"]

    # Non-callable, non-Module
    with raises(ValueError, match="model_func must be an nn.Module or a callable"):
        _DummyMixin("not_a_model", loss, {"w": rand(2, 1)}, data, **no_check)

    # Module + dict params works
    _DummyMixin(model, loss, params_dict, data, **no_check)

    # Callable + dict params works
    _DummyMixin(f, loss, {"w": rand(2, 1)}, data, **no_check)

    # Old-style list params raises TypeError with migration hint
    with raises(TypeError, match="params must be a dict"):
        _DummyMixin(model, loss, list(model.parameters()), data, **no_check)
