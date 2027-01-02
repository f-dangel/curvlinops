r"""Tests for :class:`KFOCLinearOperator` and its FX computer.

Two semantic checks plus a few guards:

1. **Factor reference** (``test_kfoc_factors_match_dense_svd``): KFOC's
   per-layer ``(S_1, S_2)`` match the top-1 dense SVD of the Van Loan
   rearrangement of the GGN block (the closed-form Frobenius minimizer).
2. **First-order optimality** (``test_kfoc_first_order_optimality``):
   KFOC's ``(S_1, S_2)`` are stationary points of
   ``||G_l - S_1 ⊗ S_2||_F²``, verified via autograd.
3. Rank-one recovery, zero handling, several batches against one batch,
   scalar-layer fallback.
"""

from collections.abc import Iterable

from pytest import MonkeyPatch, mark
from torch import Tensor, float64, kron, manual_seed, rand, zeros
from torch.autograd import grad
from torch.linalg import eigvalsh
from torch.linalg import svd as torch_svd
from torch.nn import Linear, Module, MSELoss, Sequential, Tanh

from curvlinops import GGNLinearOperator, KFOCLinearOperator
from curvlinops.computers.io_collector import LayerIO
from curvlinops.kfac_utils import FisherType
from curvlinops.utils import allclose_report
from test.utils import block_diagonal, change_dtype, eye_like

_MC_SAMPLES = 4
_MC_SEED = 12345


def _kfoc_mc_kwargs(fisher_type: FisherType) -> dict:
    """KFOC kwargs pinning ``mc_samples`` and ``seed`` for a given ``fisher_type``.

    Args:
        fisher_type: KFOC's curvature flavor.

    Returns:
        ``{fisher_type, mc_samples, seed}`` — ``mc_samples=1`` for non-MC.
    """
    return {
        "fisher_type": fisher_type,
        "mc_samples": _MC_SAMPLES if fisher_type == FisherType.MC else 1,
        "seed": _MC_SEED,
    }


def _ggn_mc_kwargs(fisher_type: FisherType) -> dict:
    """``GGNLinearOperator`` kwargs that match a given KFOC ``fisher_type``.

    For ``MC``, force the same ``mc_samples`` and ``seed`` so the per-sample
    draws inside ``GGNLinearOperator``'s pseudo-loss line up with the draws
    inside KFOC's traced ``LayerIO.populate``.

    Args:
        fisher_type: KFOC's curvature flavor.

    Returns:
        Empty dict for ``TYPE2``; ``{"mc_samples": ..., "seed": ...}`` for ``MC``.
    """
    if fisher_type == FisherType.MC:
        return {"mc_samples": _MC_SAMPLES, "seed": _MC_SEED}
    return {}


def _assert_kfoc_factors_match_dense_svd(case, fisher_type: FisherType):
    """Assert KFOC's per-layer Kron product matches the top-1 SVD of ``R(G_l)``.

    Works in canonical layout: ``K_canonical`` (the middle of ``kfoc``'s
    chain) is block-diagonal with one block per parameter group, and
    ``PT @ ggn @ P`` brings the GGN into the same basis. Block iteration
    on ``K_op`` then lines up directly with diagonal slices of
    ``ggn_canonical`` regardless of ``separate_weight_and_bias``.

    Args:
        case: Model, loss, parameters, data, and optional batch-size function.
        fisher_type: Curvature flavor (``TYPE2`` or ``MC``). For ``MC`` the
            reference ``GGNLinearOperator`` is built with matching
            ``mc_samples`` and ``seed`` so the per-sample draws match.
    """
    model, loss_func, params, data, batch_size_fn = change_dtype(case, float64)

    kfoc = KFOCLinearOperator(
        model,
        loss_func,
        params,
        data,
        batch_size_fn=batch_size_fn,
        check_deterministic=False,
        **_kfoc_mc_kwargs(fisher_type),
    )
    _, K_op, PT = kfoc
    K_canonical = K_op @ eye_like(K_op)
    PT_mat = PT @ eye_like(PT)
    ggn = block_diagonal(
        GGNLinearOperator,
        model,
        loss_func,
        params,
        data,
        batch_size_fn=batch_size_fn,
        optional_linop_args=_ggn_mc_kwargs(fisher_type),
    )
    ggn_canonical = PT_mat @ ggn @ PT_mat.T

    offset = 0
    for block in K_op:
        if len(block) == 2:  # weight (or joint W+b) block: factors (S_1, S_2)
            d_out, d_in = block[0].shape[0], block[1].shape[0]
            n = d_out * d_in
            G_l = ggn_canonical[offset : offset + n, offset : offset + n]
            R = (
                G_l
                .reshape(d_out, d_in, d_out, d_in)
                .movedim(1, 2)
                .reshape(d_out**2, d_in**2)
            )
            U, S, Vh = torch_svd(R, full_matrices=False)
            scale = S[0].sqrt()
            S_1_ref = scale * U[:, 0].reshape(d_out, d_out)
            S_2_ref = scale * Vh[0].reshape(d_in, d_in)
            K_l = K_canonical[offset : offset + n, offset : offset + n]
            # The reference's joint sign is arbitrary, but its Kron product is not
            assert allclose_report(K_l, kron(S_1_ref, S_2_ref))
            # KFOC symmetrizes both factors and chooses their joint sign
            # such that they are PSD
            for factor in block:
                assert factor.equal(factor.T)
                eigenvalues = eigvalsh(factor)  # in ascending order
                assert eigenvalues[0] >= -1e-8 * eigenvalues[-1]
            offset += n
        else:  # bias-only block: single factor — exact GGN block
            n = block[0].shape[0]
            G_l = ggn_canonical[offset : offset + n, offset : offset + n]
            K_l = K_canonical[offset : offset + n, offset : offset + n]
            assert allclose_report(K_l, G_l)
            offset += n


def _assert_kfoc_first_order_optimality(case, fisher_type: FisherType):
    """Assert KFOC's factors are stationary points of the Frobenius residual.

    Enable grad on every factor in every block (Kronecker pairs for weight
    blocks, single factors for bias-only blocks), materialize KFOC and the
    block-diagonal GGN in the standard (params) basis, and check that the
    gradient of ``||GGN - K||_F²`` w.r.t. each factor is near zero. Both
    sides are block-diagonal at the parameter-group level so the residual
    decouples per block, regardless of ``separate_weight_and_bias``.

    Args:
        case: Model, loss, parameters, data, and optional batch-size function.
        fisher_type: Curvature flavor (``TYPE2`` or ``MC``). For ``MC`` the
            reference ``GGNLinearOperator`` is built with matching
            ``mc_samples`` and ``seed`` so the per-sample draws match.
    """
    model, loss_func, params, data, batch_size_fn = change_dtype(case, float64)
    X, y = next(iter(data))

    kfoc = KFOCLinearOperator(
        model,
        loss_func,
        params,
        [(X, y)],
        batch_size_fn=batch_size_fn,
        check_deterministic=False,
        **_kfoc_mc_kwargs(fisher_type),
    )
    _, K_op, _ = kfoc
    factors = [f.requires_grad_(True) for block in K_op for f in block]
    ggn = block_diagonal(
        GGNLinearOperator,
        model,
        loss_func,
        params,
        [(X, y)],
        batch_size_fn=batch_size_fn,
        optional_linop_args=_ggn_mc_kwargs(fisher_type),
    )
    K = kfoc @ eye_like(kfoc)
    loss = (ggn - K).pow(2).sum()
    for g in grad(loss, factors):
        assert g.abs().max().item() < 1e-8


@mark.parametrize("fisher_type", [FisherType.TYPE2, FisherType.MC])
def test_kfoc_factors_match_dense_svd(
    case: tuple[
        Module, Module, dict[str, Tensor], Iterable[tuple[Tensor, Tensor]], object
    ],
    fisher_type: FisherType,
):
    """KFOC's per-layer Kron product matches the top-1 SVD of ``R(G_l)`` (Linear).

    The Eckart-Young theorem on the Van Loan rearrangement is the
    closed-form Frobenius minimizer; reshape the GGN block to
    ``R(G_l) ∈ R^(d_out² × d_in²)``, take the top-1 SVD, and check that
    KFOC's Kron output matches. For ``MC`` the reference is the MC-GGN
    constructed via ``GGNLinearOperator`` with matching seed.

    Args:
        case: Model, loss, parameters, data, and optional batch-size function.
        fisher_type: Curvature flavor (``TYPE2`` or ``MC``).
    """
    _assert_kfoc_factors_match_dense_svd(case, fisher_type)


@mark.parametrize("fisher_type", [FisherType.TYPE2, FisherType.MC])
def test_kfoc_factors_match_dense_svd_cnn(
    cnn_case: tuple[
        Module, Module, dict[str, Tensor], Iterable[tuple[Tensor, Tensor]], object
    ],
    fisher_type: FisherType,
):
    """Same as :func:`test_kfoc_factors_match_dense_svd`, on CNN models with Conv2d.

    Generalizes the dense-SVD oracle to ``ndim >= 2`` weights — a Conv2d
    weight ``(C_out, C_in, kH, kW)`` matricizes to ``(C_out, C_in*kH*kW)``
    for the Van Loan rearrangement.

    Args:
        cnn_case: Model, loss, parameters, data, and optional batch-size function.
        fisher_type: Curvature flavor (``TYPE2`` or ``MC``).
    """
    _assert_kfoc_factors_match_dense_svd(cnn_case, fisher_type)


@mark.parametrize("fisher_type", [FisherType.TYPE2, FisherType.MC])
def test_kfoc_first_order_optimality(
    case: tuple[
        Module, Module, dict[str, Tensor], Iterable[tuple[Tensor, Tensor]], object
    ],
    fisher_type: FisherType,
):
    """KFOC's factors are stationary points of the Frobenius residual (Linear).

    Enable grad on every factor in every block, materialize KFOC to a dense
    matrix, and check that the gradient of ``||GGN - K||_F²`` w.r.t. each
    factor is near zero. ``K`` is block-diagonal so the residual decouples
    per block; bias-only blocks store the exact bias GGN, so their stationary
    condition is the trivially-zero residual.

    Args:
        case: Model, loss, parameters, data, and optional batch-size function.
        fisher_type: Curvature flavor (``TYPE2`` or ``MC``).
    """
    _assert_kfoc_first_order_optimality(case, fisher_type)


@mark.parametrize("fisher_type", [FisherType.TYPE2, FisherType.MC])
def test_kfoc_first_order_optimality_cnn(
    cnn_case: tuple[
        Module, Module, dict[str, Tensor], Iterable[tuple[Tensor, Tensor]], object
    ],
    fisher_type: FisherType,
):
    """Same as :func:`test_kfoc_first_order_optimality`, on CNN models with Conv2d.

    Args:
        cnn_case: Model, loss, parameters, data, and optional batch-size function.
        fisher_type: Curvature flavor (``TYPE2`` or ``MC``).
    """
    _assert_kfoc_first_order_optimality(cnn_case, fisher_type)


def test_kfoc_handles_zero_ggn():
    """Zero ``G`` (e.g. all-zero inputs) short-circuits to zero factors.

    ``svds`` otherwise fails with ARPACK error -9 ("starting vector is
    zero") on a zero operator.
    """
    manual_seed(0)
    model = Sequential(Linear(4, 2, bias=False)).double()
    loss_func = MSELoss(reduction="sum")
    params = dict(model.named_parameters())
    X = zeros(3, 4, dtype=float64)
    y = rand(3, 2, dtype=float64)

    kfoc = KFOCLinearOperator(
        model,
        loss_func,
        params,
        [(X, y)],
        fisher_type=FisherType.TYPE2,
        check_deterministic=False,
    )
    K = kfoc @ eye_like(kfoc)
    ggn = block_diagonal(GGNLinearOperator, model, loss_func, params, [(X, y)])
    assert allclose_report(K, ggn)
    assert K.abs().max().item() == 0.0


@mark.parametrize("reduction", ["mean", "sum"])
def test_kfoc_several_batches_match_one_batch(reduction: str, monkeypatch: MonkeyPatch):
    """Splitting the data into batches does not change KFOC, only its cost.

    One batch is passed through the network once. Several batches are passed
    through it once per matrix product of each layer's SVD.

    Args:
        reduction: The loss function's reduction.
        monkeypatch: Pytest fixture, used to count the passes through the network.
    """
    manual_seed(0)
    model = Sequential(Linear(4, 3), Tanh(), Linear(3, 2)).double()
    loss_func = MSELoss(reduction=reduction)
    params = dict(model.named_parameters())
    X, y = rand(7, 4, dtype=float64), rand(7, 2, dtype=float64)
    one_batch = [(X, y)]
    three_batches = [(X[:4], y[:4]), (X[4:6], y[4:6]), (X[6:], y[6:])]

    passes, snapshot = [], LayerIO.snapshot
    monkeypatch.setattr(
        LayerIO, "snapshot", lambda *args: passes.append(1) or snapshot(*args)
    )

    matrices = []
    for data in [one_batch, three_batches]:
        passes.clear()
        kfoc = KFOCLinearOperator(
            model,
            loss_func,
            params,
            data,
            fisher_type=FisherType.TYPE2,
            check_deterministic=False,
        )
        matrices.append(kfoc @ eye_like(kfoc))
        assert (len(passes) == 1) == (data is one_batch)
    assert allclose_report(*matrices)


@mark.parametrize("d_in,d_out", [(4, 1), (1, 3)], ids=["scalar_out", "scalar_in"])
def test_kfoc_handles_degenerate_svds_shapes(d_in: int, d_out: int):
    """``svds`` requires ``k < min(shape)``; the dense fallback covers scalar ends.

    Single-linear-layer scenarios where the rearranged operator has a
    trivial dimension (``d_out**2 == 1`` or ``d_in**2 == 1``) and
    ``scipy.svds`` cannot handle ``k = 1``.

    Args:
        d_in: Input feature dimension.
        d_out: Output feature dimension.
    """
    manual_seed(0)
    model = Sequential(Linear(d_in, d_out, bias=False)).double()
    loss_func = MSELoss(reduction="sum")
    params = dict(model.named_parameters())
    X = rand(3, d_in, dtype=float64)
    y = rand(3, d_out, dtype=float64)
    kfoc = KFOCLinearOperator(
        model,
        loss_func,
        params,
        [(X, y)],
        fisher_type=FisherType.TYPE2,
        check_deterministic=False,
    )
    ggn = block_diagonal(GGNLinearOperator, model, loss_func, params, [(X, y)])
    assert allclose_report(kfoc @ eye_like(kfoc), ggn)
