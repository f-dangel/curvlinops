"""Tests for ``curvlinops._empirical_risk._EmpiricalRiskMixin``."""

from warnings import catch_warnings, simplefilter

from pytest import mark, raises
from torch import Tensor, rand
from torch.nn import Linear, MSELoss

from curvlinops import GGNLinearOperator, KFACLinearOperator
from curvlinops._empirical_risk import _EmpiricalRiskMixin


class _DummyMixin(_EmpiricalRiskMixin):
    """Minimal subclass for testing _EmpiricalRiskMixin validation."""


# The mixin itself, a curvature linear operator, and an operator that delegates
# to a computer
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
