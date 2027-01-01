"""Test ``computer`` and ``from_computer`` of the KFAC-type linear operators."""

from pytest import mark
from torch import manual_seed, rand
from torch.nn import Linear, MSELoss, ReLU, Sequential

from curvlinops import EKFACLinearOperator, KFACLinearOperator, KFOCLinearOperator
from curvlinops.kfac_utils import FisherType
from curvlinops.utils import allclose_report
from test.utils import eye_like

# Each linear operator with each backend it supports. KFOC has one backend.
CASES = {
    "KFAC-hooks": (KFACLinearOperator, {"backend": "hooks"}),
    "KFAC-make_fx": (KFACLinearOperator, {"backend": "make_fx"}),
    "EKFAC-hooks": (EKFACLinearOperator, {"backend": "hooks"}),
    "EKFAC-make_fx": (EKFACLinearOperator, {"backend": "make_fx"}),
    "KFOC": (KFOCLinearOperator, {}),
}


@mark.parametrize("linop_cls, backend", CASES.values(), ids=CASES.keys())
def test_from_computer(linop_cls, backend: dict):
    """Linear operators from one computer equal those from the constructor.

    Each call uses new parameter values, new data and another seed for the
    Monte-Carlo Fisher. The batch size first repeats, then changes.

    Args:
        linop_cls: The linear operator class.
        backend: The keyword argument that selects the backend, if any.
    """
    manual_seed(0)
    model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
    kwargs = {"fisher_type": FisherType.MC, "check_deterministic": False, **backend}
    computer = linop_cls.computer(model, MSELoss(), **kwargs)

    for seed, batch_size in enumerate([5, 5, 3]):
        params = {name: rand(*p.shape) for name, p in model.named_parameters()}
        data = [(rand(batch_size, 4), rand(batch_size, 2))]

        linop = linop_cls.from_computer(computer, params, data, seed=seed)
        expected = linop_cls(model, MSELoss(), params, data, seed=seed, **kwargs)
        assert allclose_report(linop @ eye_like(linop), expected @ eye_like(expected))
