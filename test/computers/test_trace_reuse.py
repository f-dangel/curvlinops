"""Test that the ``make_fx`` computers keep their traces between calls."""

from pytest import MonkeyPatch, mark
from torch import manual_seed, rand
from torch.nn import Linear, MSELoss, ReLU, Sequential

from curvlinops.computers.ekfac_make_fx import MakeFxEKFACComputer
from curvlinops.computers.io_collector import LayerIO
from curvlinops.computers.kfac_make_fx import MakeFxKFACComputer
from curvlinops.computers.kfoc_make_fx import MakeFxKFOCComputer
from curvlinops.kfac_utils import FisherType
from curvlinops.utils import allclose_report


@mark.parametrize(
    "computer_cls", [MakeFxKFACComputer, MakeFxEKFACComputer, MakeFxKFOCComputer]
)
def test_compute_reuses_traces(computer_cls, monkeypatch: MonkeyPatch):
    """A computer traces once per batch format, and its results stay correct.

    Each result is compared with that of a new computer, which has no traces.

    Args:
        computer_cls: The computer class.
        monkeypatch: Pytest's monkeypatch fixture.
    """
    manual_seed(0)
    model = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
    loss_func = MSELoss()

    # every trace sets up a ``LayerIO``
    num_traces = [0]
    set_up_layer_io = LayerIO.__init__

    def count_and_set_up(self, *args, **kwargs):
        num_traces[0] += 1
        set_up_layer_io(self, *args, **kwargs)

    monkeypatch.setattr(LayerIO, "__init__", count_and_set_up)

    computer = computer_cls(model, loss_func, fisher_type=FisherType.TYPE2)

    def check_compute(batch_size: int, expect_tracing: bool):
        """Compute on new data at new parameter values, and compare.

        Args:
            batch_size: The batch size of the new data.
            expect_tracing: Whether the computer is expected to trace.
        """
        params = {name: rand(*p.shape) for name, p in model.named_parameters()}
        data = [(rand(batch_size, 4), rand(batch_size, 2))]

        before = num_traces[0]
        *factors, _ = computer.compute(params, data, check_deterministic=False)
        assert (num_traces[0] > before) == expect_tracing

        new_computer = computer_cls(model, loss_func, fisher_type=FisherType.TYPE2)
        *expected, _ = new_computer.compute(params, data, check_deterministic=False)
        for factor, expected_factor in zip(factors, expected):
            for key, value in expected_factor.items():
                assert allclose_report(factor[key], value)

    check_compute(5, expect_tracing=True)
    check_compute(5, expect_tracing=False)
    # a new batch size needs a new trace, the old one is kept
    check_compute(3, expect_tracing=True)
    check_compute(5, expect_tracing=False)
