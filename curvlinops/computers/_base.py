"""Base class for KFAC/EKFAC computers.

Provides ``_BaseKFACComputer`` with the validation and setup shared by all
backends. Subclasses implement ``_compute`` for their specific backend (hooks or
FX graph tracing).
"""

from collections.abc import Callable, Hashable, Iterable, MutableMapping
from typing import Any

from torch import Tensor
from torch.linalg import eigh
from torch.nn import (
    BCEWithLogitsLoss,
    Conv2d,
    CrossEntropyLoss,
    Linear,
    Module,
    MSELoss,
)

from curvlinops._empirical_risk import _EmpiricalRiskMixin
from curvlinops.kfac_utils import FisherType, KFACType

# Type alias for a parameter group: maps roles ("W", "b") to full param names
ParamGroup = dict[str, str]
# Type alias for a parameter group key: tuple of full param names
ParamGroupKey = tuple[str, ...]


def _signature(obj: Any) -> Hashable:
    """Describe the properties of an object that a trace is specialized to.

    Args:
        obj: A tensor, a (possibly nested) container of tensors, or any other value.

    Returns:
        A hashable description. Tensors are described by shape, data type, and
        device (not by their values), mappings and sequences by their entries'
        descriptions in order, other hashable values by themselves, and
        everything else by its type.
    """
    if isinstance(obj, Tensor):
        return (obj.shape, obj.dtype, obj.device)
    if isinstance(obj, MutableMapping):
        return tuple((key, _signature(value)) for key, value in obj.items())
    if isinstance(obj, (list, tuple)):
        return tuple(_signature(value) for value in obj)
    return obj if isinstance(obj, Hashable) else type(obj)


class _BaseKFACComputer(_EmpiricalRiskMixin):
    r"""Base class for KFAC computers with shared validation and setup logic.

    Subclasses must implement :meth:`_compute`.

    Attributes:
        _SUPPORTED_LOSSES: Tuple of supported loss functions.
        _SUPPORTED_MODULES: Tuple of supported layers.
        _SUPPORTED_FISHER_TYPE: Enum class of supported Fisher types.
        _SUPPORTED_KFAC_APPROX: Enum class of supported KFAC approximation types.
    """

    _SUPPORTED_LOSSES = (MSELoss, CrossEntropyLoss, BCEWithLogitsLoss)
    _SUPPORTED_MODULES = (Linear, Conv2d)
    _SUPPORTED_FISHER_TYPE: FisherType = FisherType
    _SUPPORTED_KFAC_APPROX: KFACType = KFACType

    def __init__(
        self,
        model_func: Module
        | Callable[[dict[str, Tensor], Tensor | MutableMapping], Tensor],
        loss_func: MSELoss | CrossEntropyLoss | BCEWithLogitsLoss,
        progressbar: bool = False,
        fisher_type: str = FisherType.MC,
        mc_samples: int = 1,
        kfac_approx: str = KFACType.EXPAND,
        separate_weight_and_bias: bool = True,
        batch_size_fn: Callable[[MutableMapping | Tensor], int] | None = None,
    ):
        """Set up the KFAC computer.

        Warning:
            This is an early proto-type with limitations:
                - Only Linear and Conv2d modules are supported.

        Args:
            model_func: The neural network's forward pass, defining the functional
                relationship ``(params, X) -> prediction``. Either an ``nn.Module``
                (architecture) or a callable ``(params_dict, X) -> prediction``.
            loss_func: The loss function.
            progressbar: Whether to show a progress bar when computing the Kronecker
                factors. Defaults to ``False``.
            fisher_type: The type of Fisher/GGN to approximate.
                If ``FisherType.TYPE2``, the exact Hessian of the loss w.r.t. the model
                outputs is used. This requires as many backward passes as the model
                has outputs per data point, e.g. the number of classes, or the
                sequence length times the number of classes. This is
                sometimes also called type-2 Fisher, and is the limit of
                ``FisherType.MC`` for infinitely many samples. If ``FisherType.MC``, the
                expectation is approximated by sampling ``mc_samples`` labels from the
                model's predictive distribution. If ``FisherType.EMPIRICAL``, the
                empirical gradients are used which corresponds to the uncentered
                gradient covariance, or the empirical Fisher. It uses one gradient per
                data point, also when a data point has several loss terms, like a
                sequence.
                If ``FisherType.FORWARD_ONLY``, the gradient covariances will be
                identity matrices, see the FOOF method in
                `Benzing, 2022 <https://arxiv.org/abs/2201.12250>`_ or ISAAC in
                `Petersen et al., 2023 <https://arxiv.org/abs/2305.00604>`_.
                Defaults to ``FisherType.MC``.
            mc_samples: The number of Monte-Carlo samples to use per data point.
                Has to be set to ``1`` when ``fisher_type != FisherType.MC``.
                Defaults to ``1``.
            kfac_approx: A string specifying the KFAC approximation that should
                be used for linear weight-sharing layers, e.g. ``Conv2d`` modules
                or ``Linear`` modules that process matrix- or higher-dimensional
                features.
                Possible values are ``KFACType.EXPAND`` and ``KFACType.REDUCE``.
                See `Eschenhagen et al., 2023 <https://arxiv.org/abs/2311.00636>`_
                for an explanation of the two approximations.
                Defaults to ``KFACType.EXPAND``.
            separate_weight_and_bias: Whether to treat weights and biases separately.
                Defaults to ``True``.
            batch_size_fn: If the ``X``'s in ``data`` are not ``torch.Tensor``, this
                needs to be specified. The intended behavior is to consume the first
                entry of the iterates from ``data`` and return their batch size.

        Raises:
            ValueError: If the loss function is not supported.
            ValueError: If ``fisher_type != FisherType.MC`` and ``mc_samples != 1``.
            ValueError: If ``kfac_approx`` is not supported.
        """
        if not isinstance(loss_func, self._SUPPORTED_LOSSES):
            raise ValueError(
                f"Invalid loss: {loss_func}. Supported: {self._SUPPORTED_LOSSES}."
            )
        if fisher_type not in self._SUPPORTED_FISHER_TYPE:
            raise ValueError(
                f"Invalid fisher_type: {fisher_type}. "
                f"Supported: {self._SUPPORTED_FISHER_TYPE}."
            )
        if fisher_type != FisherType.MC and mc_samples != 1:
            raise ValueError(
                f"Invalid mc_samples: {mc_samples}. "
                "Only mc_samples=1 is supported for `fisher_type != FisherType.MC`."
            )
        if kfac_approx not in self._SUPPORTED_KFAC_APPROX:
            raise ValueError(
                f"Invalid kfac_approx: {kfac_approx}. "
                f"Supported: {self._SUPPORTED_KFAC_APPROX}."
            )

        self._separate_weight_and_bias = separate_weight_and_bias
        self._fisher_type = fisher_type
        self._mc_samples = mc_samples
        self._kfac_approx = kfac_approx
        # Traced functions, kept between calls of ``compute``, see ``_trace_once``
        self._traces: dict[Hashable, Any] = {}

        super().__init__(
            model_func, loss_func, progressbar=progressbar, batch_size_fn=batch_size_fn
        )

    def compute(
        self,
        params: dict[str, Tensor],
        data: Iterable[tuple[Tensor | MutableMapping, Tensor]],
        check_deterministic: bool | None = None,
        seed: int = 2_147_483_647,
    ) -> tuple:
        """Compute the Kronecker factors at the given parameter values and data.

        Args:
            params: The parameter values at which the Fisher/GGN is approximated.
                A dictionary mapping parameter names to tensors.
            data: A data loader containing the data of the Fisher/GGN. All batches
                must have the same number of target entries per data point, for
                instance the same sequence length.
            check_deterministic: Whether to check that the data and model are
                deterministic, which makes additional passes over the data. If
                ``None`` (default), the check runs and a warning points out its
                cost. Pass ``True`` to run it without the warning, or ``False``
                to skip it once you have verified that your model and data are
                deterministic.
            seed: The seed for the random number generator used to draw labels
                from the model's predictive distribution. Defaults to ``2147483647``.

        Returns:
            The backend's result, see its ``_compute``.
        """
        self._set_params_and_data(params, data, check_deterministic)
        self._seed = seed
        return self._compute()

    def _trace_once(
        self, kind: str, X: Tensor | MutableMapping, y: Tensor, trace: Callable[[], Any]
    ) -> Any:
        """Trace a function for a batch, unless an earlier call already did.

        A trace is specialized to the shapes, data types, and devices of the
        parameters and of the batch it was created with, but not to their
        values. It is therefore reused for other parameter values and other
        batches of the same format.

        Args:
            kind: Name of the traced function. Distinguishes different functions
                that are traced for the same batch.
            X: Input to the DNN that the function is traced with.
            y: Ground truth that the function is traced with.
            trace: Function without arguments that carries out the tracing.

        Returns:
            What ``trace`` returns, either freshly traced or from an earlier call.
        """
        key = (kind, _signature(self._params), _signature(X), _signature(y))
        if key not in self._traces:
            self._traces[key] = trace()
        return self._traces[key]

    def _compute(
        self,
    ) -> tuple[
        dict[ParamGroupKey, Tensor], dict[ParamGroupKey, Tensor], list[ParamGroup]
    ]:
        """Compute the Kronecker factors. Must be overridden by subclasses.

        Returns:
            Tuple of ``(input_covariances, gradient_covariances, mapping)`` where the
            first two are dictionaries mapping parameter group keys
            (``tuple[str, ...]``) to covariance matrices and ``mapping`` is a
            list of parameter groups.

        Raises:
            NotImplementedError: Always, unless overridden by a subclass.
        """
        raise NotImplementedError


class _EKFACMixin:
    """Mixin for EKFAC computers with shared eigenvalue correction logic.

    Subclasses must implement :meth:`_compute` and inherit from a KFAC computer
    (``HooksKFACComputer`` or ``MakeFxKFACComputer``).
    """

    _SUPPORTED_FISHER_TYPE: tuple[FisherType, ...] = (
        FisherType.TYPE2,
        FisherType.MC,
        FisherType.EMPIRICAL,
    )

    def _compute(
        self,
    ) -> tuple[
        dict[ParamGroupKey, Tensor],
        dict[ParamGroupKey, Tensor],
        dict[ParamGroupKey, Tensor],
        list[ParamGroup],
    ]:
        """Compute eigenvalue-corrected Kronecker factors.

        Must be overridden by subclasses.

        Returns:
            Tuple of ``(input_covariance_eigenvectors, gradient_covariance_eigenvectors,
            corrected_eigenvalues, mapping)`` where the first two are dictionaries
            mapping parameter group keys (``tuple[str, ...]``) to eigenvector
            matrices, the third maps group keys to eigenvalue corrections, and
            ``mapping`` is a list of parameter groups.

        Raises:
            NotImplementedError: Always, unless overridden by a subclass.
        """
        raise NotImplementedError

    @staticmethod
    def _eigenvectors_(
        *dictionaries: dict[Any, Tensor],
    ) -> tuple[dict[Any, Tensor], ...]:
        """Replace all matrix values with their eigenvectors (in-place).

        Args:
            dictionaries: One or more dictionaries mapping parameter group
                keys to square matrices.

        Returns:
            The modified dictionaries with eigenvectors replacing the
            original matrices.
        """
        for dictionary in dictionaries:
            for key, value in dictionary.items():
                dictionary[key] = eigh(value).eigenvectors
        return dictionaries
