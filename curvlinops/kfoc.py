r"""Linear operator for the Frobenius-optimal Kronecker-factored GGN (KFOC)."""

from collections.abc import Callable, Iterable, MutableMapping

from torch import Tensor
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, Module, MSELoss

from curvlinops.computers.kfoc_make_fx import MakeFxKFOCComputer
from curvlinops.kfac import KFACLinearOperator
from curvlinops.kfac_utils import FisherType, KFACType


class KFOCLinearOperator(KFACLinearOperator):
    r"""Frobenius-optimal rank-one Kronecker approximation of the GGN.

    Unlike KFAC, which factorizes each per-layer GGN block
    :math:`\mathbf{G}` as a product of per-axis sums, KFOC returns the
    Frobenius-optimal rank-one Kronecker approximation by solving

    .. math::
        \mathbf{S}_1, \mathbf{S}_2 = \arg\min_{\mathbf{S}_1, \mathbf{S}_2}
        \lVert \mathbf{G} - \mathbf{S}_1 \otimes \mathbf{S}_2 \rVert_F,

    via the top singular pair of the block's Van Loan rearrangement
    :math:`\mathcal{R}(\mathbf{G})`. If the top singular value is not repeated,
    the singular pair determines the factors up to their joint sign, which is
    chosen such that both are positive semi-definite. The factors are
    symmetrized.

    Scope:
        - ``fisher_type`` in ``{FisherType.TYPE2, FisherType.MC}``.

    Cost:
        Only one batch is kept in memory. In exchange, data in several batches
        is passed through the network once per matrix product of each layer's
        SVD (dozens per layer). Data in one batch is passed through it once.

    References:
        - Schnaus, D., Lee, J., Triebel, R. (2021). "Kronecker-Factored Optimal
          Curvature." Bayesian Deep Learning Workshop, NeurIPS 2021.
          http://bayesiandeeplearning.org/2021/papers/33.pdf
        - Koroko, A., Anciaux-Sedrakian, A., Gharbia, I. B., Garès, V., Haddou, M.,
          Tchomba, Q. (2022). "Efficient Approximations of the Fisher Matrix in
          Neural Networks using Kronecker Product Singular Value Decomposition."
          arXiv:2201.10285.
    """

    _BACKENDS: dict[str, type] = {"make_fx": MakeFxKFOCComputer}

    def __init__(
        self,
        model_func: Module
        | Callable[[dict[str, Tensor], Tensor | MutableMapping], Tensor],
        loss_func: MSELoss | CrossEntropyLoss | BCEWithLogitsLoss,
        params: dict[str, Tensor],
        data: Iterable[tuple[Tensor | MutableMapping, Tensor]],
        progressbar: bool = False,
        check_deterministic: bool | None = None,
        seed: int = 2_147_483_647,
        fisher_type: str = FisherType.MC,
        mc_samples: int = 1,
        separate_weight_and_bias: bool = True,
        batch_size_fn: Callable[[MutableMapping | Tensor], int] | None = None,
    ):
        """Frobenius-optimal rank-one Kronecker approximation of the GGN.

        Args:
            model_func: Functional model ``(params, X) -> prediction`` or an
                ``nn.Module``.
            loss_func: The loss function.
            params: Parameter dict.
            data: Iterable of ``(X, y)`` batches. One batch is much cheaper than
                several (see the class's note on cost).
            progressbar: Whether to show a progress bar.
            check_deterministic: Whether to check that the data and model are
                deterministic, which makes additional passes over the data. If
                ``None`` (default), the check runs and a warning points out its
                cost. Pass ``True`` to run it without the warning, or ``False``
                to skip it once you have verified that your model and data are
                deterministic.
            seed: Seed for the random number generator used to draw labels
                from the model's predictive distribution. Only used when
                ``fisher_type == FisherType.MC``. Defaults to ``2147483647``.
            fisher_type: The type of Fisher/GGN to approximate. If
                ``FisherType.TYPE2``, the exact Hessian of the loss w.r.t. the
                model outputs is used. If ``FisherType.MC``, the expectation is
                approximated by sampling ``mc_samples`` labels from the model's
                predictive distribution. Defaults to ``FisherType.MC``.
            mc_samples: The number of Monte-Carlo samples to use per data
                point. Has to be set to ``1`` when
                ``fisher_type != FisherType.MC``. Defaults to ``1``.
            separate_weight_and_bias: Whether to treat weight and bias as
                separate parameter groups.
            batch_size_fn: Function extracting the batch size from ``X`` for
                dict-style inputs.
        """
        super().__init__(
            model_func,
            loss_func,
            params,
            data,
            progressbar=progressbar,
            check_deterministic=check_deterministic,
            seed=seed,
            fisher_type=fisher_type,
            mc_samples=mc_samples,
            kfac_approx=KFACType.EXPAND,
            separate_weight_and_bias=separate_weight_and_bias,
            batch_size_fn=batch_size_fn,
            backend="make_fx",
        )

    @classmethod
    def computer(
        cls,
        model_func: Module
        | Callable[[dict[str, Tensor], Tensor | MutableMapping], Tensor],
        loss_func: MSELoss | CrossEntropyLoss | BCEWithLogitsLoss,
        backend: str = "make_fx",
        **kwargs,
    ) -> MakeFxKFOCComputer:
        """Create the computer that a linear operator with these arguments uses.

        Takes the same arguments as this linear operator's constructor, except
        ``params`` and ``data``.

        Args:
            model_func: The neural network's forward pass, see the constructor.
            loss_func: The loss function.
            backend: The backend that computes the factors. KFOC has only
                ``"make_fx"``.
            **kwargs: The constructor's other keyword arguments, with the same
                meaning and defaults.

        Returns:
            The computer.
        """
        return super().computer(model_func, loss_func, backend=backend, **kwargs)
