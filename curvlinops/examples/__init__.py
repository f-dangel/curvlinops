"""Contains functionality for examples in the documentation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, MutableMapping

from torch import Tensor, device, dtype, einsum, ones, randn, stack
from torch.nn import Module

from curvlinops._empirical_risk import _EmpiricalRiskMixin
from curvlinops._torch_base import PyTorchLinearOperator
from curvlinops.diag import DiagonalLinearOperator


def gradient_and_loss(
    model_func: Module,
    loss_func: Module,
    params: dict[str, Tensor],
    data: Iterable[tuple[Tensor | MutableMapping, Tensor]],
    batch_size_fn: Callable[[MutableMapping | Tensor], int] | None = None,
) -> tuple[list[Tensor], Tensor]:
    """Evaluate the gradient and loss on a data set.

    Note:
        This uses ``torch.autograd.grad`` internally, not ``torch.func.grad``.
        The functional API (``torch.func.grad_and_value``) uses ~2x the peak GPU
        memory of ``autograd.grad`` for the same computation
        (see `pytorch#134612 <https://github.com/pytorch/pytorch/issues/134612>`_).

    Args:
        model_func: The neural network's forward pass (an ``nn.Module``).
        loss_func: The loss function.
        params: The parameter values at which the gradient is evaluated. A
            dictionary mapping parameter names to tensors.
        data: Source from which mini-batches can be drawn, for instance a list of
            mini-batches ``[(X, y), ...]`` or a torch ``DataLoader``.
        batch_size_fn: Function that returns the batch size given an input ``X``.
            If ``None``, defaults to ``X.shape[0]``.

    Returns:
        Tuple of (gradient, loss) accumulated over the full data set.
    """
    mixin = _EmpiricalRiskMixin(
        model_func,
        loss_func,
        params=params,
        data=data,
        batch_size_fn=batch_size_fn,
        check_deterministic=False,
    )
    return mixin._gradient_and_loss()


def power_method(
    matvec: Callable[[Tensor], Tensor],
    dim: int,
    k: int = 1,
    max_iterations: int = 100,
    tol: float = 1e-3,
    device: device | None = None,
    dtype: dtype | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute the top-k eigenpairs of a symmetric matrix using power iteration.

    Code modified from PyHessian, see
    https://github.com/amirgholami/PyHessian/blob/72e5f0a0d06142387fccdab2226b4c6bae088202/pyhessian/hessian.py#L111-L156

    Args:
        matvec: Function that multiplies the matrix onto a vector.
        dim: Dimension of the matrix.
        k: Number of eigenpairs to compute. Defaults to ``1``.
        max_iterations: Maximum number of iterations per eigenpair. Defaults to
            ``100``.
        tol: Relative change of the eigenvalue between two consecutive iterations
            below which the iteration stops. Defaults to ``1e-3``.
        device: Device of the vectors. If ``None``, uses PyTorch's default.
        dtype: Data type of the vectors. If ``None``, uses PyTorch's default.

    Returns:
        The ``k`` eigenvalues that are largest in magnitude, as tensor of shape
        ``[k]`` and sorted by ascending magnitude, and their eigenvectors as tensor
        of shape ``[dim, k]``.
    """
    eigenvalues, eigenvectors = [], []

    for _ in range(k):
        eigenvalue = None
        v = randn(dim, device=device, dtype=dtype)

        for _ in range(max_iterations):
            # remove the directions that were already found
            for eigenvector in eigenvectors:
                v = v - (v @ eigenvector) * eigenvector
            v = v / v.norm()
            Av = matvec(v)

            last, eigenvalue = eigenvalue, v @ Av
            v = Av / Av.norm()
            if last is not None and abs(last - eigenvalue) < tol * (abs(last) + 1e-6):
                break

        eigenvalues.append(eigenvalue)
        eigenvectors.append(v)

    return stack(eigenvalues[::-1]), stack(eigenvectors[::-1], dim=1)


class TensorLinearOperator(PyTorchLinearOperator):
    """Linear operator wrapping a single tensor as a linear operator."""

    def __init__(self, A: Tensor):
        """Initialize linear operator from a 2D tensor.

        Args:
            A: A 2D tensor representing the matrix.

        Raises:
            ValueError: If ``A`` is not a 2D tensor.
        """
        if A.ndim != 2:
            raise ValueError(f"Input tensor must be 2D. Got {A.ndim}D.")
        super().__init__([(A.shape[1],)], [(A.shape[0],)])
        self._A = A
        self.SELF_ADJOINT = A.shape == A.T.shape and A.allclose(A.adjoint())

    @property
    def device(self) -> device:
        """Infer the linear operator's device.

        Returns:
            The linear operator's device.
        """
        return self._A.device

    @property
    def dtype(self) -> dtype:
        """Infer the linear operator's data type.

        Returns:
            The linear operator's data type.
        """
        return self._A.dtype

    def _adjoint(self) -> TensorLinearOperator:
        """Return a linear operator representing the adjoint.

        Returns:
            The adjoint linear operator.
        """
        return TensorLinearOperator(self._A.conj().T)

    def _matmat(self, M: list[Tensor]) -> list[Tensor]:
        """Multiply the linear operator onto a matrix in list format.

        Args:
            M: Matrix for multiplication in list format.

        Returns:
            Result of the matrix-matrix multiplication in list format.
        """
        (M0,) = M
        return [self._A @ M0]

    def trace(self) -> Tensor:
        """Trace of the matrix.

        Returns:
            Trace of the underlying tensor matrix.
        """
        return self._A.trace()

    def det(self) -> Tensor:
        """Compute the determinant of the matrix.

        Returns:
            Determinant of the underlying tensor matrix.
        """
        return self._A.det()

    def logdet(self) -> Tensor:
        """Log determinant of the matrix.

        Returns:
            Log determinant of the underlying tensor matrix.
        """
        return self._A.logdet()

    def frobenius_norm(self) -> Tensor:
        """Frobenius norm of the matrix.

        Returns:
            Frobenius norm of the underlying tensor matrix.
        """
        return self._A.norm(p="fro")


class OuterProductLinearOperator(PyTorchLinearOperator):
    """Linear operator for low-rank matrices of the form ``∑ᵢ cᵢ aᵢ aᵢᵀ``.

    ``cᵢ`` is the coefficient for the vector ``aᵢ``.
    """

    SELF_ADJOINT = True

    def __init__(self, c: Tensor, A: Tensor):
        """Store coefficients and vectors for low-rank representation.

        Args:
            c: Coefficients ``cᵢ``. Has shape ``[K]`` where ``K`` is the rank.
            A: Matrix of shape ``[D, K]``, where ``D`` is the linear operators
                dimension, that stores the low-rank vectors columnwise, i.e. ``aᵢ``
                is stored in ``A[:,i]``.
        """
        shape = [(A.shape[0],)]
        super().__init__(shape, shape)
        self._A = A
        self._c = c

    def _matmat(self, M: list[Tensor]) -> list[Tensor]:
        """Apply the linear operator to a matrix in list format.

        Args:
            M: The matrix to multiply onto in list format.

        Returns:
            The result of the multiplication in list format.
        """
        (M0,) = M
        # Compute ∑ᵢ cᵢ aᵢ aᵢᵀ @ X
        return [einsum("ik,k,jk,jl->il", self._A, self._c, self._A, M0)]

    def _adjoint(self) -> OuterProductLinearOperator:
        """Return the linear operator representing the adjoint.

        An outer product is self-adjoint.

        Returns:
            Self.
        """
        return self

    @property
    def dtype(self) -> dtype:
        """The data type of the linear operator.

        Returns:
            The data type of the linear operator.
        """
        return self._A.dtype

    @property
    def device(self) -> device:
        """The linear operator's device.

        Returns:
            The device on which the linear operator is defined.
        """
        return self._A.device


class IdentityLinearOperator(DiagonalLinearOperator):
    """Linear operator representing the identity matrix."""

    SELF_ADJOINT = True

    def __init__(self, shape: list[tuple[int, ...]], device: device, dtype: dtype):
        """Store the linear operator's input and output space dimensions.

        Args:
            shape: A list of shapes specifying the identity's input and output space.
            device: The device on which the identity operator is defined.
            dtype: The data type of the identity operator.
        """
        # Build a memory-efficient version of the diagonal containing ones
        alloc_shape, expand_shape = [len(s) * (1,) for s in shape], shape
        diagonal = [
            ones(*alloc_s, device=device, dtype=dtype).expand(*expand_s)
            for alloc_s, expand_s in zip(alloc_shape, expand_shape)
        ]
        super().__init__(diagonal)

    def _matmat(self, M: list[Tensor]) -> list[Tensor]:
        """Apply the linear operator to a matrix in list format.

        Args:
            M: The matrix to multiply onto in list format.

        Returns:
            The result of the matrix multiplication in list format.
        """
        return M
