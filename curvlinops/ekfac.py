"""Contains LinearOperator implementation of EKFAC approximation of the Fisher/GGN."""

from torch import Tensor

from curvlinops._torch_base import _ChainPyTorchLinearOperator
from curvlinops.blockdiagonal import BlockDiagonalLinearOperator
from curvlinops.computers._base import ParamGroup, ParamGroupKey
from curvlinops.computers.ekfac_hooks import HooksEKFACComputer
from curvlinops.computers.ekfac_make_fx import MakeFxEKFACComputer
from curvlinops.eigh import EighDecomposedLinearOperator
from curvlinops.kfac import KFACLinearOperator
from curvlinops.kronecker import KroneckerProductLinearOperator


class EKFACLinearOperator(KFACLinearOperator):
    """Linear operator to multiply with the Fisher/GGN's EKFAC approximation.

    Eigenvalue-corrected Kronecker-Factored Approximate Curvature (EKFAC) was originally
    introduced in

    - George, T., Laurent, C., Bouthillier, X., Ballas, N., Vincent, P. (2018).
      Fast Approximate Natural Gradient Descent in a Kronecker-factored Eigenbasis (NeurIPS)

    and concurrently in the context of continual learning in

    - Liu, X., Masana, M., Herranz, L., Van de Weijer, J., Lopez, A., Bagdanov, A. (2018).
      Rotate your networks: Better weight consolidation and less catastrophic forgetting
      (ICPR).
    """

    _BACKENDS: dict[str, type] = {
        "hooks": HooksEKFACComputer,
        "make_fx": MakeFxEKFACComputer,
    }

    @staticmethod
    def _assemble_canonical_op(
        input_eigvecs: dict[ParamGroupKey, Tensor],
        gradient_eigvecs: dict[ParamGroupKey, Tensor],
        corrected_eigenvalues: dict[ParamGroupKey, Tensor],
        mapping: list[ParamGroup],
    ) -> tuple[BlockDiagonalLinearOperator, list[ParamGroup]]:
        """Assemble the canonical block-diagonal operator from EKFAC's factors.

        Args:
            input_eigvecs: The input covariance's eigenvectors of each parameter group.
            gradient_eigvecs: The gradient covariance's eigenvectors of each group.
            corrected_eigenvalues: The corrected eigenvalues of each parameter group.
            mapping: List of parameter groups.

        Returns:
            Tuple of (block diagonal operator in canonical basis, mapping).
        """
        bases = []
        corrections = []
        for group in mapping:
            group_key = tuple(group.values())
            Q_a = input_eigvecs.get(group_key)
            Q_g = gradient_eigvecs[group_key]
            lambdas = corrected_eigenvalues[group_key]
            bases.append([Q_g, Q_a] if Q_a is not None else [Q_g])
            corrections.append(lambdas)

        # Create Kronecker product linear operators for each block
        blocks = [
            EighDecomposedLinearOperator(
                correction.flatten(), KroneckerProductLinearOperator(*basis)
            )
            for basis, correction in zip(bases, corrections)
        ]
        # EKFAC in the canonical basis
        return BlockDiagonalLinearOperator(blocks), mapping

    def inverse(self, damping: float = 0.0) -> _ChainPyTorchLinearOperator:
        """Return the inverse of the EKFAC approximation.

        Inverts each eigendecomposed block of the canonical operator
        and returns the result in parameter space.

        Args:
            damping: Damping term added to eigenvalues before inversion.
                Default: ``0.0``.

        Returns:
            Inverse of the EKFAC approximation as a linear operator.
        """
        P, K, PT = self
        K_inv = BlockDiagonalLinearOperator([
            block.inverse(damping=damping) for block in K
        ])
        return _ChainPyTorchLinearOperator(P, K_inv, PT)
