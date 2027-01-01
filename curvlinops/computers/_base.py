"""Base class for KFAC/EKFAC computers.

Provides ``_BaseKFACComputer`` with shared validation, setup logic, and utility
methods. Subclasses implement ``compute`` for their specific backend (hooks or
FX graph tracing).
"""

from collections.abc import Callable, Iterable, MutableMapping
from math import sqrt
from typing import Any

from torch import Generator, Tensor, eye
from torch.func import vmap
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
from curvlinops.ggn_utils import make_grad_output_fn
from curvlinops.kfac_utils import FisherType, KFACType

# Type alias for a parameter group: maps roles ("W", "b") to full param names
ParamGroup = dict[str, str]
# Type alias for a parameter group key: tuple of full param names
ParamGroupKey = tuple[str, ...]


class _BaseKFACComputer(_EmpiricalRiskMixin):
    r"""Base class for KFAC computers with shared validation and setup logic.

    Subclasses must implement :meth:`compute`.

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
    # Optional ``(output, y) -> object`` that raises for unsupported model outputs
    _output_check_fn: Callable[[Tensor, Tensor], object] | None = None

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
        kfac_approx: str = KFACType.EXPAND,
        separate_weight_and_bias: bool = True,
        num_data: int | None = None,
        batch_size_fn: Callable[[MutableMapping | Tensor], int] | None = None,
    ):
        """Set up the KFAC computer.

        Warning:
            This is an early proto-type with limitations:
                - Only Linear and Conv2d modules are supported.

        Note:
            The number of per-example loss terms, e.g. the number of tokens in a
            sequence, is read from each batch. The model outputs of a batch have
            ``batch_size * num_per_example_loss_terms * C`` entries, where ``C`` is
            the dimension of the random variable we define the likelihood over --
            for the ``CrossEntropyLoss`` it is the number of classes, for the
            ``MSELoss`` and ``BCEWithLogitsLoss`` it is the size of the last
            dimension of the model outputs/targets (our convention here). The
            number of per-example loss terms must be the same in all batches.

        Args:
            model_func: The neural network's forward pass, defining the functional
                relationship ``(params, X) -> prediction``. Either an ``nn.Module``
                (architecture) or a callable ``(params_dict, X) -> prediction``.
            loss_func: The loss function.
            params: The parameter values at which the Fisher/GGN is approximated.
                A dictionary mapping parameter names to tensors.
            data: A data loader containing the data of the Fisher/GGN.
            progressbar: Whether to show a progress bar when computing the Kronecker
                factors. Defaults to ``False``.
            check_deterministic: Whether to check that the data and model are
                deterministic, which makes additional passes over the data. If
                ``None`` (default), the check runs and a warning points out its
                cost. Pass ``True`` to run it without the warning, or ``False``
                to skip it once you have verified that your model and data are
                deterministic.
            seed: The seed for the random number generator used to draw labels
                from the model's predictive distribution. Defaults to ``2147483647``.
            fisher_type: The type of Fisher/GGN to approximate.
                If ``FisherType.TYPE2``, the exact Hessian of the loss w.r.t. the model
                outputs is used. This requires as many backward passes as the output
                dimension, i.e. the number of classes for classification. This is
                sometimes also called type-2 Fisher. If ``FisherType.MC``, the
                expectation is approximated by sampling ``mc_samples`` labels from the
                model's predictive distribution. If ``FisherType.EMPIRICAL``, the
                empirical gradients are used which corresponds to the uncentered
                gradient covariance, or the empirical Fisher.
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
            num_data: Number of data points. If ``None``, it is inferred from the data
                at the cost of one traversal through the data loader.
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

        self._seed = seed
        self._generator: None | Generator = None
        self._separate_weight_and_bias = separate_weight_and_bias
        self._fisher_type = fisher_type
        self._mc_samples = mc_samples
        self._kfac_approx = kfac_approx

        # Function (prediction_batch, label_batch) -> grad_outputs for backpropagation
        self._grad_outputs_computer = self._set_up_grad_outputs_computer(
            loss_func, fisher_type, mc_samples
        )

        super().__init__(
            model_func,
            loss_func,
            params,
            data,
            progressbar=progressbar,
            check_deterministic=check_deterministic,
            num_data=num_data,
            batch_size_fn=batch_size_fn,
        )

    def _get_num_per_example_loss_terms(
        self, X: Tensor | MutableMapping, y: Tensor, previous: int | None
    ) -> int:
        """Read the number of per-example loss terms from a batch.

        For instance, the number of per-example loss terms is the number of tokens
        in a sequence.

        Args:
            X: Input to the DNN.
            y: Ground truth.
            previous: The previous batch's number of per-example loss terms, or
                ``None`` for the first batch.

        Returns:
            The batch's number of per-example loss terms.

        Raises:
            ValueError: If the batch's number of loss terms is not divisible by its
                batch size, or if its number of per-example loss terms differs from
                that of a previous batch.
        """
        batch_size = self._batch_size_fn(X)
        num_loss_terms = (
            y.numel()
            if isinstance(self._loss_func, CrossEntropyLoss)
            else y.shape[:-1].numel()
        )
        if num_loss_terms % batch_size != 0:
            raise ValueError(
                "The number of loss terms must be divisible by the batch size; "
                f"{num_loss_terms=}, {batch_size=}."
            )
        num_per_example_loss_terms = num_loss_terms // batch_size

        if previous is not None and previous != num_per_example_loss_terms:
            raise ValueError(
                "The number of per-example loss terms must be the same in all "
                f"batches. Got {num_per_example_loss_terms} after {previous}."
            )
        return num_per_example_loss_terms

    def compute(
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

    @staticmethod
    def _set_up_grad_outputs_computer(
        loss_func: MSELoss | CrossEntropyLoss | BCEWithLogitsLoss,
        fisher_type: FisherType,
        mc_samples: int,
        intermediate_as_batch: bool = True,
    ) -> Callable[[Tensor, Tensor, Generator | None], Tensor]:
        """Set up the function that computes network output gradients for KFAC.

        Args:
            loss_func: The loss function.
            fisher_type: The Fisher type.
            mc_samples: Number of MC samples (used when ``fisher_type`` is ``MC``).
            intermediate_as_batch: Whether every entry along the output's
                intermediate (non-batch, non-class) axes is treated as its own
                loss term, like a data point. This determines what kind of
                Fisher/GGN is approximated. ``True`` (default) is KFAC-expand.

        Returns:
            A function ``(output, y, generator) -> grad_outputs`` that computes the
            vectors to be backpropagated from the network's output, with shape
            ``[num_vectors, *output.shape]``. For a loss with mean reduction, they
            are scaled for the average over the batch: each vector carries
            ``1 / sqrt(num_terms)`` with ``num_terms`` the batch's number of loss
            terms.
        """
        grad_output_fn = make_grad_output_fn(loss_func, fisher_type, mc_samples)
        randomness = "different" if fisher_type == FisherType.MC else "same"
        per_term = vmap(
            grad_output_fn, in_dims=(0, 0, None), out_dims=1, randomness=randomness
        )
        # ``CrossEntropyLoss`` expects the class axis second, other losses last
        class_second = isinstance(loss_func, CrossEntropyLoss)

        def grad_outputs_computer(
            output: Tensor, y: Tensor, generator: Generator | None
        ) -> Tensor:
            # Detach: we only need values for the backpropagated vectors
            output = output.detach()
            if not intermediate_as_batch:
                terms, y_terms = output, y
            elif class_second:
                # einops: "batch c ... -> (batch ...) c" and "batch ... -> (batch ...)"
                terms, y_terms = output.movedim(1, -1).flatten(0, -2), y.flatten()
            else:
                # einops: "batch ... c -> (batch ...) c" and same for y
                terms, y_terms = output.flatten(0, -2), y.flatten(0, -2)

            grad_outputs = per_term(terms, y_terms, generator)
            if loss_func.reduction == "mean":
                grad_outputs = grad_outputs / sqrt(terms.shape[0])

            # Undo the rearrangement: the vectors have the output's shape
            if intermediate_as_batch and class_second:
                shape = (output.shape[0], *output.shape[2:])
                return grad_outputs.unflatten(1, shape).movedim(-1, 2)
            return grad_outputs.reshape(grad_outputs.shape[0], *output.shape)

        return grad_outputs_computer

    def _set_gradient_covariances_to_identity(
        self,
        gradient_covariances: dict[ParamGroupKey, Tensor],
        mapping: list[ParamGroup],
    ) -> None:
        """Set gradient covariances to identity for forward-only KFAC.

        For the FOOF/ISAAC method, the gradient covariance is the identity.
        We set it explicitly for simplicity, though this could be more efficient.

        Args:
            gradient_covariances: Dictionary to populate with identity matrices.
            mapping: List of parameter groups.
        """
        for group in mapping:
            param = self._params[next(iter(group.values()))]
            gradient_covariances[tuple(group.values())] = eye(
                param.shape[0], dtype=param.dtype, device=self.device
            )

    @staticmethod
    def _set_or_add_(dictionary: dict[Any, Tensor], key: Any, value: Tensor) -> None:
        """Set or add a value to a dictionary entry (in-place).

        Args:
            dictionary: The dictionary to update.
            key: The key to update.
            value: The value to add.

        Raises:
            ValueError: If the types of the value and the dictionary entry are
                incompatible.
        """
        if key not in dictionary:
            dictionary[key] = value
        elif isinstance(dictionary[key], Tensor) and isinstance(value, Tensor):
            dictionary[key].add_(value)
        else:
            raise ValueError(
                "Incompatible types for addition: dictionary value of type "
                f"{type(dictionary[key])} and value to be added of type {type(value)}."
            )


class _EKFACMixin:
    """Mixin for EKFAC computers with shared eigenvalue correction logic.

    Subclasses must implement :meth:`compute` and inherit from a KFAC computer
    (``HooksKFACComputer`` or ``MakeFxKFACComputer``).
    """

    _SUPPORTED_FISHER_TYPE: tuple[FisherType, ...] = (
        FisherType.TYPE2,
        FisherType.MC,
        FisherType.EMPIRICAL,
    )

    def compute(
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
    def _output_check_fn(output: Tensor, y: Tensor) -> None:
        r"""Reject >2d output for EKFAC.

        EKFAC's individual gradient implementation does not support loss terms
        that depend on each other (i.e., loss terms other than per-data point).

        Args:
            output: The model's prediction.
            y: The labels.

        Raises:
            ValueError: If the output is not 2d and y is not 1d/2d.
        """
        if output.ndim != 2 or y.ndim not in {1, 2}:
            raise ValueError(
                "Only 2d output and 1d/2d target are supported for EKFAC. "
                f"Got {output.ndim=} and {y.ndim=}."
            )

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
