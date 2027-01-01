"""Test ``recompute`` of the KFAC-type linear operators."""

from pytest import MonkeyPatch, mark
from torch import manual_seed, rand
from torch.nn import Linear, MSELoss, ReLU, Sequential

from curvlinops import EKFACLinearOperator, KFACLinearOperator, KFOCLinearOperator
from curvlinops.computers.io_collector import LayerIO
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
def test_recompute(linop_cls, backend: dict, monkeypatch: MonkeyPatch):
    """``recompute`` equals the constructor, and traces only new batch sizes.

    Args:
        linop_cls: The linear operator class.
        backend: The keyword argument that selects the backend, if any.
        monkeypatch: Pytest's monkeypatch fixture.
    """
    manual_seed(0)
    model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
    # deterministic, so that two linear operators can be compared
    kwargs = {"fisher_type": FisherType.TYPE2, "check_deterministic": False, **backend}

    # every trace sets up a ``LayerIO``
    num_traces = [0]
    set_up_layer_io = LayerIO.__init__

    def count_and_set_up(self, *args, **kwargs):
        num_traces[0] += 1
        set_up_layer_io(self, *args, **kwargs)

    monkeypatch.setattr(LayerIO, "__init__", count_and_set_up)

    def new_params_and_data(batch_size: int) -> tuple:
        params = {name: rand(*p.shape) for name, p in model.named_parameters()}
        return params, [(rand(batch_size, 4), rand(batch_size, 2))]

    linop = linop_cls(model, MSELoss(), *new_params_and_data(5), **kwargs)
    matrix = linop @ eye_like(linop)

    for batch_size, expect_tracing in [(5, False), (3, True), (5, False)]:
        args = new_params_and_data(batch_size)
        before = num_traces[0]
        new_linop = linop.recompute(*args, check_deterministic=False)
        if backend != {"backend": "hooks"}:
            assert (num_traces[0] > before) == expect_tracing

        assert isinstance(new_linop, linop_cls)
        expected = linop_cls(model, MSELoss(), *args, **kwargs)
        assert allclose_report(
            new_linop @ eye_like(new_linop), expected @ eye_like(expected)
        )

    # the linear operator that was recomputed from is unchanged
    assert allclose_report(linop @ eye_like(linop), matrix)
