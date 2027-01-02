r"""KFOC computer and rearranged-GGN primitive.

Provides:

- :class:`_RearrangedGGNLinearOperator`: Van Loan rearrangement of a per-layer
  Gauss-Newton block, exposed as a rectangular PyTorch linear operator whose
  matvec consumes per-sample ``vec(W)`` gradients.
- :class:`MakeFxKFOCComputer`: FX-based computer that obtains per-sample
  activations and output gradients via :class:`LayerIO` and extracts Kronecker
  factors per layer via truncated SVD on the rearranged operator.
"""

from __future__ import annotations

from collections.abc import Callable
from math import sqrt

from einops import einsum
from numpy import eye as np_eye
from numpy.linalg import svd as np_svd
from scipy.sparse.linalg import ArpackError, svds
from torch import Tensor, as_tensor, device, dtype, eye, no_grad, zeros

from curvlinops._torch_base import PyTorchLinearOperator
from curvlinops.computers._base import ParamGroup, ParamGroupKey, _BaseKFACComputer
from curvlinops.computers.io_collector import LayerIO
from curvlinops.kfac_utils import FisherType, KFACType
from curvlinops.utils import _assert_single_element, _make_fx, fork_rng_with_seed


class _RearrangedGGNLinearOperator(PyTorchLinearOperator):
    r"""Van Loan rearrangement of a per-layer Gauss-Newton block.

    Operates on a stack of per-sample ``vec(W)`` gradients
    :math:`P_{v, n} \in \mathbb{R}^{d_\text{out} \times d_\text{in}}`
    with two extra axes beyond the layer's weight shape:

    - :math:`n \in \{1, \dots, N\}` indexes the sample in the batch
      (per-sample, not summed, because each sample contributes a separate
      rank-one outer product to the GGN), and
    - :math:`v \in \{1, \dots, V\}` indexes the backpropagated direction.
      :math:`V` equals the model's per-datum output count for the type-2
      Fisher (one direction per column of a per-datum loss Hessian square
      root), the number of MC samples for the MC-Fisher, and
      :math:`1` for the empirical Fisher.

    The per-layer GGN block is

    .. math::
        \mathbf{G} = \sum_{v, n} \mathrm{vec}(P_{v, n})\,
        \mathrm{vec}(P_{v, n})^\top,

    and its Van Loan rearrangement
    :math:`\mathcal{R}(\mathbf{G}) \in \mathbb{R}^{d_\text{out}^2 \times d_\text{in}^2}`
    acts on a matrix :math:`M` (respectively :math:`U` for the adjoint) as

    .. math::
        \mathcal{R}(\mathbf{G})\,\mathrm{vec}(M)
        &= \mathrm{vec}\!\left(\sum_{v, n} P_{v, n}\,M\,P_{v, n}^\top\right),
        \\
        \mathcal{R}(\mathbf{G})^\top\,\mathrm{vec}(U)
        &= \mathrm{vec}\!\left(\sum_{v, n} P_{v, n}^\top\,U\,P_{v, n}\right).

    Factors from the top singular pair reconstruct the Frobenius-optimal
    rank-one Kronecker approximation of :math:`\mathbf{G}`.
    """

    def __init__(
        self,
        accumulate: Callable[[Callable[[Tensor], Tensor]], Tensor],
        d_out: int,
        d_in: int,
        dtype: dtype,
        device: device,
        adjoint: bool = False,
    ):
        r"""Store how to evaluate a function of the per-sample gradients.

        Args:
            accumulate: Takes a function of per-sample ``vec(W)`` gradients, shape
                ``(V, N, d_out, d_in)``, and returns its value accumulated over the
                data. Every matrix product calls it once.
            d_out: Number of rows of :math:`P_{v, n}`.
            d_in: Number of columns of :math:`P_{v, n}`.
            dtype: Data type of the per-sample gradients.
            device: Device of the per-sample gradients.
            adjoint: Whether this instance represents :math:`\mathcal{R}(\mathbf{G})^\top`
                (``True``) or :math:`\mathcal{R}(\mathbf{G})` (``False``, default).
        """
        in_shape = [(d_out, d_out)] if adjoint else [(d_in, d_in)]
        out_shape = [(d_in, d_in)] if adjoint else [(d_out, d_out)]
        super().__init__(in_shape=in_shape, out_shape=out_shape)
        self._accumulate = accumulate
        self._dims = (d_out, d_in)
        self._meta = {"dtype": dtype, "device": device}
        self._is_adjoint = adjoint

    def _matmat(self, X: list[Tensor]) -> list[Tensor]:
        """Apply the rearranged operator (or its adjoint) to a stack of matrices.

        Args:
            X: Single-element list with a tensor of shape ``(d_in, d_in, K)``
                (forward) or ``(d_out, d_out, K)`` (adjoint).

        Returns:
            Single-element list with the output matrix stack.
        """
        (M,) = X
        equation = (
            "vec batch out_row in_row, out_row out_col col, "
            "vec batch out_col in_col -> in_row in_col col"
            if self._is_adjoint
            else "vec batch out_row in_row, in_row in_col col, "
            "vec batch out_col in_col -> out_row out_col col"
        )
        return [self._accumulate(lambda P: einsum(P, M, P, equation))]

    def _adjoint(self) -> _RearrangedGGNLinearOperator:
        """Return the adjoint operator over the same per-sample gradients.

        Returns:
            Adjoint operator (``R(G)^T``).
        """
        return type(self)(
            self._accumulate, *self._dims, **self._meta, adjoint=not self._is_adjoint
        )

    @property
    def device(self) -> device:
        """Device of the per-sample gradients."""
        return self._meta["device"]

    @property
    def dtype(self) -> dtype:
        """Data type of the per-sample gradients."""
        return self._meta["dtype"]


def _top_rank_one_kron_factors(
    op: _RearrangedGGNLinearOperator,
) -> tuple[Tensor, Tensor]:
    r"""Compute Frobenius-optimal rank-1 Kronecker factors of a per-layer GGN block.

    Runs the top-1 SVD of the rearranged GGN operator and reshapes the
    singular vectors into Kronecker factors. For scalar-input or
    scalar-output layers (``d_in == 1`` or ``d_out == 1``) ``svds`` cannot
    handle ``k = 1`` and we fall back to a dense SVD.

    Args:
        op: The rearranged GGN block :math:`\mathcal{R}(\mathbf{G})`.

    Returns:
        Tuple ``(S_1, S_2)`` with shapes ``(d_out, d_out)`` and
        ``(d_in, d_in)`` such that ``S_1 (otimes) S_2`` is the best
        Frobenius rank-one Kronecker approximation of :math:`\mathbf{G}`.
        They are symmetrized, and their joint sign is chosen such that the
        trace of ``S_1`` is non-negative. They are not PSD-projected.

    Raises:
        ArpackError: If ``svds`` fails for a reason other than the
            zero-GGN case (i.e., real ARPACK convergence failure).
    """
    (d_out, d_in), meta = op._dims, op._meta
    scipy_op = op.to_scipy()
    if d_out == 1 or d_in == 1:
        # ``svds`` requires ``k < min(shape)``; fall back to a dense SVD
        # materialized from a single matvec against the trivial (1×1) side.
        # Dense SVD handles the ``G = 0`` case directly (zero singular values).
        identity = np_eye(1, dtype=scipy_op.dtype)
        dense = scipy_op @ identity if d_in == 1 else identity @ scipy_op
        u, s, vt = np_svd(dense, full_matrices=False)
        u, s, vt = u[:, :1], s[:1], vt[:1, :]
    else:
        try:
            u, s, vt = svds(scipy_op, k=1)
        except ArpackError:
            # ``svds`` raises ARPACK error -9 ("starting vector is zero")
            # when ``G = 0`` (zero inputs or frozen upstream layer). The
            # optimal rank-one Kronecker approximation of zero is the zero
            # pair; re-raise on a real ARPACK failure (non-zero GGN).
            # ``R(G) vec(I)`` is the sum of all ``P P^T``. It is zero only if ``G`` is
            if (op @ eye(d_in, **meta).flatten()).any():
                raise
            return zeros(d_out, d_out, **meta), zeros(d_in, d_in, **meta)
    scale = sqrt(float(s[0]))
    S_1 = as_tensor(u[:, 0], **meta).reshape(d_out, d_out).mul_(scale)
    S_2 = as_tensor(vt[0], **meta).reshape(d_in, d_in).mul_(scale)
    # Negating both factors keeps their Kronecker product. Choose the sign
    # for which they are positive semi-definite
    if S_1.trace() < 0:
        S_1, S_2 = S_1.neg_(), S_2.neg_()
    # The best factors are symmetric. Remove the asymmetry from rounding
    return (S_1 + S_1.T) / 2, (S_2 + S_2.T) / 2


class MakeFxKFOCComputer(_BaseKFACComputer):
    """KFOC computer: top-1 SVD on the rearranged per-layer GGN block.

    Collects per-sample activations and output gradients via :class:`LayerIO`,
    forms per-sample ``vec(W)`` gradients, and extracts the Frobenius-optimal
    rank-1 Kronecker factors from the top singular pair of the rearranged
    operator.

    Requires ``FisherType`` in ``{TYPE2, MC}``, ``KFACType.EXPAND``, and
    exactly one batch in ``data``. The first two preconditions fail at
    construction, the third in ``compute``.
    """

    _SUPPORTED_FISHER_TYPE: tuple[FisherType, ...] = (FisherType.TYPE2, FisherType.MC)
    _SUPPORTED_KFAC_APPROX: tuple[KFACType, ...] = (KFACType.EXPAND,)

    def _compute(
        self,
    ) -> tuple[
        dict[ParamGroupKey, Tensor], dict[ParamGroupKey, Tensor], list[ParamGroup]
    ]:
        """Compute KFOC's Frobenius-optimal Kronecker factors.

        Runs one forward+backward pass to collect per-layer activations and
        output gradients, forms per-sample ``vec(W)`` gradients, and extracts
        the top rank-one Kronecker factors via SVD per parameter group. For
        bias-only groups (no Kronecker structure), stores the exact bias GGN
        block, which is the Frobenius optimum for a single-factor approximation.

        Returns:
            Tuple of ``(input_covariances, gradient_covariances, mapping)``.
        """
        _assert_single_element(self._data)
        # Use ``_loop_over_data`` so ``X`` / ``y`` land on ``self.device``
        # — a plain ``next(iter(self._data))`` keeps them on the loader's
        # device, which fails when the model lives on CUDA but the loader
        # yields CPU tensors.
        X, y, _ = next(iter(self._loop_over_data()))

        # Trace only batch sizes that earlier calls of ``compute`` did not trace
        traces = self._traces.setdefault("kfoc_populate", {})
        batch_size = self._batch_size_fn(X)
        if batch_size not in traces:
            io = LayerIO(
                self._model_func,
                self._loss_func,
                self._params,
                X,
                fisher_type=self._fisher_type,
                mc_samples=self._mc_samples,
                kfac_approx=self._kfac_approx,
                separate_weight_and_bias=self._separate_weight_and_bias,
            )
            # Trace IO collection only (the SVD per group is non-traceable due to
            # ``svds`` + ARPACK error handling), then replay under ``no_grad`` to
            # keep the autograd-using portion contained inside the FX graph.
            # The wrapper hides ``io.populate``'s bound ``self`` from ``make_fx``,
            # which otherwise counts it as a tracing argument.

            def populate(params, X, y):
                return io.populate(params, X, y)

            with io.enable_param_grads(self._params):
                traces[batch_size] = (io, _make_fx(populate)(self._params, X, y))
        io, traced_populate = traces[batch_size]
        # Seed only for stochastic fisher types. fork_rng_with_seed isolates
        # the seed from the caller's global RNG state.
        seed = self._seed if self._fisher_type == FisherType.MC else None
        with fork_rng_with_seed(seed), no_grad():
            layer_inputs, layer_output_grads = traced_populate(self._params, X, y)
        snap = io.snapshot(layer_inputs, layer_output_grads)

        # ``S_1 (otimes) S_2`` per group; positional return matches the base
        # class slots (``input_covariances``, ``gradient_covariances``).
        first_factors: dict[ParamGroupKey, Tensor] = {}
        second_factors: dict[ParamGroupKey, Tensor] = {}
        for group in io.mapping:
            group_key = tuple(group.values())
            per_sample_grads = snap.per_sample_grads(group)
            if "W" in group:
                _, _, d_out, d_in = per_sample_grads.shape

                def accumulate(
                    func: Callable[[Tensor], Tensor], P: Tensor = per_sample_grads
                ) -> Tensor:
                    # The data is one batch, so there is nothing to add up
                    return func(P)

                op = _RearrangedGGNLinearOperator(
                    accumulate,
                    d_out,
                    d_in,
                    per_sample_grads.dtype,
                    per_sample_grads.device,
                )
                S_1, S_2 = _top_rank_one_kron_factors(op)
                first_factors[group_key] = S_1
                second_factors[group_key] = S_2
            else:
                # Bias-only block: the Frobenius optimum is the exact GGN
                # block. ``per_sample_grads`` already sums over the shared
                # axis, so the outer product runs straight on ``[V, B, d_out]``.
                first_factors[group_key] = einsum(
                    per_sample_grads,
                    per_sample_grads,
                    "vec batch row, vec batch col -> row col",
                )

        return second_factors, first_factors, io.mapping
