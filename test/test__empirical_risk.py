"""Tests for ``curvlinops._empirical_risk._EmpiricalRiskMixin``."""

from warnings import catch_warnings, simplefilter

from pytest import MonkeyPatch, mark, raises, warns
from torch import Tensor, rand
from torch.nn import Linear, MSELoss

from curvlinops import GGNLinearOperator, KFACLinearOperator
from curvlinops._empirical_risk import _EmpiricalRiskMixin
from curvlinops._torch_base import CurvatureLinearOperator


class _DummyMixin(_EmpiricalRiskMixin):
    """Minimal subclass for testing _EmpiricalRiskMixin validation."""


# One class per way the determinism check is reached: the mixin itself, a curvature
# linear operator (which also checks its matrix-vector product), and an operator
# that delegates to a computer.
_CHECK_DETERMINISTIC_CLASSES = [_DummyMixin, GGNLinearOperator, KFACLinearOperator]
_CHECK_DETERMINISTIC_WARNING = "Running the determinism check"


def _count_deterministic_checks(monkeypatch: MonkeyPatch) -> dict[str, int]:
    """Count how often the determinism checks run.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.

    Returns:
        A dictionary with the number of data checks (``"data"``) and
        matrix-vector product checks (``"matvec"``), updated in place.
    """
    counts = {"data": 0, "matvec": 0}

    for cls, name, key in [
        (_EmpiricalRiskMixin, "_check_deterministic", "data"),
        (CurvatureLinearOperator, "_check_deterministic_matvec", "matvec"),
    ]:
        original = getattr(cls, name)

        def spy(self, *args, _original=original, _key=key, **kwargs):
            counts[_key] += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(cls, name, spy)

    return counts


@mark.parametrize("cls", _CHECK_DETERMINISTIC_CLASSES, ids=lambda cls: cls.__name__)
def test_check_deterministic_unset_runs_and_warns(cls, monkeypatch: MonkeyPatch):
    """Not passing ``check_deterministic`` runs the check and warns about its cost.

    Args:
        cls: The class to instantiate.
        monkeypatch: Pytest's monkeypatch fixture.
    """
    counts = _count_deterministic_checks(monkeypatch)
    model = Linear(2, 1)
    data = [(rand(3, 2), rand(3, 1))]

    with warns(UserWarning, match=_CHECK_DETERMINISTIC_WARNING) as record:
        cls(model, MSELoss(), dict(model.named_parameters()), data)

    # warns once, and points at the code that created the object
    (warning,) = [w for w in record if _CHECK_DETERMINISTIC_WARNING in str(w.message)]
    assert warning.filename == __file__

    assert counts["data"] == 1
    assert counts["matvec"] == (1 if issubclass(cls, CurvatureLinearOperator) else 0)


@mark.parametrize("check_deterministic", [True, False], ids=["True", "False"])
@mark.parametrize("cls", _CHECK_DETERMINISTIC_CLASSES, ids=lambda cls: cls.__name__)
def test_check_deterministic_set_does_not_warn(
    cls, check_deterministic: bool, monkeypatch: MonkeyPatch
):
    """Passing ``check_deterministic`` explicitly never warns.

    Args:
        cls: The class to instantiate.
        check_deterministic: Whether to run the determinism check.
        monkeypatch: Pytest's monkeypatch fixture.
    """
    counts = _count_deterministic_checks(monkeypatch)
    model = Linear(2, 1)
    data = [(rand(3, 2), rand(3, 1))]

    with catch_warnings(record=True) as record:
        simplefilter("always")
        cls(
            model,
            MSELoss(),
            dict(model.named_parameters()),
            data,
            check_deterministic=check_deterministic,
        )

    assert not [w for w in record if _CHECK_DETERMINISTIC_WARNING in str(w.message)]

    runs = 1 if check_deterministic else 0
    assert counts["data"] == runs
    assert counts["matvec"] == (runs if issubclass(cls, CurvatureLinearOperator) else 0)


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
