"""Test ``computer`` and ``from_computer`` of the KFAC-type linear operators."""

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
def test_from_computer(linop_cls, backend: dict, monkeypatch: MonkeyPatch):
    """``from_computer`` equals the constructor, and traces only new batch sizes.

    The Monte-Carlo Fisher is used with another seed in each call, so that the
    seed passed to ``from_computer`` matters.

    Args:
        linop_cls: The linear operator class.
        backend: The keyword argument that selects the backend, if any.
        monkeypatch: Pytest's monkeypatch fixture.
    """
    manual_seed(0)
    model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
    kwargs = {"fisher_type": FisherType.MC, "check_deterministic": False, **backend}

    # every trace sets up a ``LayerIO``
    num_traces = [0]
    set_up_layer_io = LayerIO.__init__

    def count_and_set_up(self, *args, **kwargs):
        num_traces[0] += 1
        set_up_layer_io(self, *args, **kwargs)

    monkeypatch.setattr(LayerIO, "__init__", count_and_set_up)

    computer = linop_cls.computer(model, MSELoss(), **kwargs)

    batch_sizes_and_tracing = [(5, True), (5, False), (3, True), (5, False)]
    for seed, (batch_size, expect_tracing) in enumerate(batch_sizes_and_tracing):
        params = {name: rand(*p.shape) for name, p in model.named_parameters()}
        data = [(rand(batch_size, 4), rand(batch_size, 2))]

        before = num_traces[0]
        linop = linop_cls.from_computer(computer, params, data, seed=seed)
        if backend != {"backend": "hooks"}:
            assert (num_traces[0] > before) == expect_tracing

        expected = linop_cls(model, MSELoss(), params, data, seed=seed, **kwargs)
        assert allclose_report(linop @ eye_like(linop), expected @ eye_like(expected))
