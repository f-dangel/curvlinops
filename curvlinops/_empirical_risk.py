"""Mixin for classes that iterate over data to compute empirical risk quantities."""

from collections.abc import Callable, Iterable, Iterator, MutableMapping
from os import path, sep
from typing import Any
from warnings import warn

from torch import Tensor, device, dtype, tensor, zeros_like
from torch.autograd import grad
from torch.func import grad_and_value
from torch.nn import Module
from tqdm import tqdm

from curvlinops.utils import (
    _enable_requires_grad,
    _infer_device,
    _infer_dtype,
    allclose_report,
    make_functional_call,
)

#: Shown when the determinism check runs because ``check_deterministic`` was not set.
_CHECK_DETERMINISTIC_WARNING = (
    "Running the determinism check, which makes additional passes over the data. "
    "Pass check_deterministic=True to keep the check and silence this warning, or "
    "check_deterministic=False to skip the check once you have verified that your "
    "model and data are deterministic."
)


class _EmpiricalRiskMixin:
    """Mixin for empirical risk computation over a data set.

    Attributes:
        FIXED_DATA_ORDER: Whether the data loader must return batches in a fixed
            order. When ``True``, the deterministic check also verifies that
            each individual mini-batch matches across two passes. Default:
            ``False``.
    """

    FIXED_DATA_ORDER: bool = False

    def __init__(
        self,
        model_func: Module
        | Callable[[dict[str, Tensor], Tensor | MutableMapping], Tensor],
        loss_func: Callable[[Tensor, Tensor], Tensor] | None,
        params: dict[str, Tensor],
        data: Iterable[tuple[Tensor | MutableMapping, Tensor]],
        progressbar: bool = False,
        batch_size_fn: Callable[[MutableMapping | Tensor], int] | None = None,
        num_data: int | None = None,
        check_deterministic: bool | None = None,
    ):
        """Set up the shared state for empirical risk computation.

        Args:
            model_func: The neural network's forward pass, defining the functional
                relationship ``(params, X) -> prediction``. Either an ``nn.Module``
                (architecture) or a callable ``(params_dict, X) -> prediction``.
                If a ``Module``, it will be wrapped via ``make_functional_call``.
            loss_func: Loss function criterion. Maps predictions and mini-batch labels
                to a scalar value. ``None`` means the represented quantity is independent
                of the loss function.
            params: The parameter values at which the matrix is evaluated.
                A dictionary mapping parameter names to tensors (use
                ``dict(model.named_parameters())``).
            data: Source from which mini-batches can be drawn, for instance a list of
                mini-batches ``[(X, y), ...]`` or a torch ``DataLoader``. The result
                is that of one batch containing all data. Hence, all batches must have
                the same number of target entries per data point, for instance the
                same sequence length.
            progressbar: Show a progressbar during computation.
                Default: ``False``.
            batch_size_fn: Function that computes the batch size from input data. If
                ``None``, defaults to ``X.shape[0]``.
            num_data: Number of data points. If ``None``, it is inferred from the data
                at the cost of one traversal through the data loader.
            check_deterministic: Probe that model and data are deterministic, i.e.
                that the data does not use ``drop_last`` or data augmentation. Also, the
                model's forward pass could depend on the order in which mini-batches
                are presented (BatchNorm, Dropout). This safeguard makes additional
                passes over the data. If ``None`` (default), the check runs and a
                warning points out its cost. Pass ``True`` to run it without the
                warning, or ``False`` to skip it once you have verified that your
                model and data are deterministic.

        Raises:
            TypeError: If ``params`` is not a ``dict``.
            ValueError: If ``X`` is a ``MutableMapping`` and ``batch_size_fn`` is not
                specified.
        """
        if isinstance(next(iter(data))[0], MutableMapping) and batch_size_fn is None:
            raise ValueError(
                "When using dict-like custom data, `batch_size_fn` is required."
            )

        if not isinstance(params, dict):
            raise TypeError(
                f"params must be a dict[str, Tensor], got {type(params).__name__}. "
                "Use dict(model.named_parameters()) instead of list(model.parameters())."
            )

        if isinstance(model_func, Module):
            self._model_func = make_functional_call(model_func)
        elif callable(model_func):
            self._model_func = model_func
        else:
            raise ValueError(
                "model_func must be an nn.Module or a callable, "
                f"got {type(model_func).__name__}."
            )
        self._params = params
        self._loss_func = loss_func
        self._data = data
        self._progressbar = progressbar
        self._batch_size_fn = (
            (lambda X: X.shape[0]) if batch_size_fn is None else batch_size_fn
        )

        self._N_data = self._get_num_data(num_data)

        if self._resolve_check_deterministic(check_deterministic):
            self._check_deterministic()

    @staticmethod
    def _resolve_check_deterministic(check_deterministic: bool | None) -> bool:
        """Decide whether to run the determinism check, warning if it was not set.

        Args:
            check_deterministic: The user's choice. ``None`` means it was not set.

        Returns:
            Whether to run the determinism check. ``None`` runs it and warns.
        """
        if check_deterministic is None:
            # Point the warning at the user's code, not at a line in curvlinops.
            # Python then shows it once per place that creates the object.
            warn(
                _CHECK_DETERMINISTIC_WARNING,
                UserWarning,
                skip_file_prefixes=(path.dirname(__file__) + sep,),
            )
            return True
        return check_deterministic

    def _get_num_data(self, num_data: int | None) -> int:
        """Determine the number of data points.

        Traverses the data once, unless the number was explicitly provided.

        Args:
            num_data: Number of data points, or ``None`` to infer.

        Returns:
            The number of data points.
        """
        if num_data is not None:
            return num_data
        return sum(
            self._batch_size_fn(X)
            for X, _ in self._loop_over_data(desc="data_statistics")
        )

    def _check_deterministic(self, rtol: float = 5e-5, atol: float = 1e-6):
        """Check that the data and model are deterministic.

        Two independent passes over the data must yield identical total losses
        and total gradients. If ``FIXED_DATA_ORDER`` is ``True``, also checks
        that each mini-batch yields identical inputs, predictions, losses, and
        gradients.

        Subclasses can override this method to add additional checks (e.g.
        verifying ``vmap`` compatibility). They should call ``super()`` first.

        Args:
            rtol: Relative tolerance for comparison. Default: ``5e-5``.
            atol: Absolute tolerance for comparison. Default: ``1e-6``.

        Raises:
            RuntimeError: If non-deterministic behavior is detected.
        """
        has_loss = self._loss_func is not None

        if has_loss:
            total_grad1 = [zeros_like(p) for p in self._params.values()]
            total_grad2 = [zeros_like(p) for p in self._params.values()]
            total_loss1 = tensor(0.0, device=self.device, dtype=self.dtype)
            total_loss2 = tensor(0.0, device=self.device, dtype=self.dtype)

        for ((X1, y1), pred1, loss1, grad1), ((X2, y2), pred2, loss2, grad2) in zip(
            self._data_prediction_loss_gradient(), self._data_prediction_loss_gradient()
        ):
            if self.FIXED_DATA_ORDER:
                self._check_deterministic_batch(
                    (X1, X2),
                    (y1, y2),
                    (pred1, pred2),
                    (loss1, loss2),
                    (grad1, grad2),
                    has_loss,
                    rtol=rtol,
                    atol=atol,
                )

            if has_loss:
                total_loss1.add_(loss1)
                total_loss2.add_(loss2)
                for tg1, g1 in zip(total_grad1, grad1):
                    tg1.add_(g1)
                for tg2, g2 in zip(total_grad2, grad2):
                    tg2.add_(g2)

        if has_loss:
            if not allclose_report(total_loss1, total_loss2, rtol=rtol, atol=atol):
                raise RuntimeError("Check for deterministic total loss failed.")
            if any(
                not allclose_report(g1, g2, atol=atol, rtol=rtol)
                for g1, g2 in zip(total_grad1, total_grad2)
            ):
                raise RuntimeError("Check for deterministic total gradient failed.")

    @staticmethod
    def _check_deterministic_batch(
        Xs: tuple[Tensor | MutableMapping, Tensor | MutableMapping],
        ys: tuple[Tensor, Tensor],
        predictions: tuple[Tensor, Tensor],
        losses: tuple[Tensor | None, Tensor | None],
        gradients: tuple[list[Tensor] | None, list[Tensor] | None],
        has_loss_func: bool,
        rtol: float = 1e-5,
        atol: float = 1e-8,
    ):
        """Compare two batch outputs of a data-prediction-loss-gradient pass.

        Args:
            Xs: The two data inputs to compare.
            ys: The two data targets to compare.
            predictions: The two predictions to compare.
            losses: The two losses to compare.
            gradients: The two gradients to compare.
            has_loss_func: Whether a loss function is present.
            rtol: Relative tolerance for comparison. Default: ``1e-5``.
            atol: Absolute tolerance for comparison. Default: ``1e-8``.

        Raises:
            RuntimeError: If any of the pairs mismatch.
        """
        X1, X2 = Xs
        if isinstance(X1, MutableMapping) and isinstance(X2, MutableMapping):
            for k in X1:
                v1, v2 = X1[k], X2[k]
                if isinstance(v1, Tensor) and not allclose_report(
                    v1, v2, rtol=rtol, atol=atol
                ):
                    raise RuntimeError("Check for deterministic X failed.")
        elif not allclose_report(X1, X2, rtol=rtol, atol=atol):
            raise RuntimeError("Check for deterministic X failed.")

        y1, y2 = ys
        if not allclose_report(y1, y2, rtol=rtol, atol=atol):
            raise RuntimeError("Check for deterministic y failed.")

        pred1, pred2 = predictions
        if not allclose_report(pred1, pred2, rtol=rtol, atol=atol):
            raise RuntimeError("Check for deterministic batch prediction failed.")

        loss1, loss2 = losses
        grad1, grad2 = gradients
        if has_loss_func:
            if not allclose_report(loss1, loss2, rtol=rtol, atol=atol):
                raise RuntimeError("Check for deterministic batch loss failed.")
            if any(
                not allclose_report(g1, g2, rtol=rtol, atol=atol)
                for g1, g2 in zip(grad1, grad2)
            ):
                raise RuntimeError("Check for deterministic batch gradient failed.")

    @property
    def device(self) -> device:
        """Infer the device from model parameters.

        Returns:
            Inferred device.
        """
        return _infer_device(self._params.values())

    @property
    def dtype(self) -> dtype:
        """Infer the data type from model parameters.

        Returns:
            Inferred data type.
        """
        return _infer_dtype(self._params.values())

    def _loop_over_data(
        self, desc: str | None = None
    ) -> Iterable[tuple[Tensor | MutableMapping, Tensor]]:
        """Yield batches of the data set, loaded to the correct device.

        Args:
            desc: Description for the progress bar. Will be ignored if progressbar is
                disabled.

        Yields:
            Mini-batches ``(X, y)``.

        Raises:
            ValueError: If a batch's number of target entries is not divisible by
                its batch size, or if the number of target entries per data point
                differs between batches.
        """
        data_iter = self._data
        dev = self.device

        if self._progressbar:
            desc = (
                f"{self.__class__.__name__}"
                f"{'' if desc is None else f'.{desc}'}"
                f" (on {str(dev)})"
            )
            data_iter = tqdm(data_iter, desc=desc)

        # We assume that looping over batches equals one pass on the stacked batches.
        # This requires the same number of target entries per data point (e.g. the
        # same sequence length) in all batches.
        previous = None
        for X, y in data_iter:
            if isinstance(X, Tensor):
                X = X.to(dev)
            y = y.to(dev)

            num_entries, batch_size = y.numel(), self._batch_size_fn(X)
            if num_entries % batch_size != 0:
                raise ValueError(
                    "The number of target entries must be divisible by the batch "
                    f"size; {num_entries=}, {batch_size=}."
                )
            per_datum = num_entries // batch_size
            if previous is not None and previous != per_datum:
                raise ValueError(
                    "The number of target entries per data point must be the same "
                    f"in all batches. Got {per_datum} after {previous}."
                )
            previous = per_datum

            yield (X, y)

    def _loop_over_data_and_weights(
        self, desc: str | None = None
    ) -> Iterator[tuple[Tensor | MutableMapping, Tensor, float]]:
        """Yield batches of the data set, each with its weight for :meth:`_accumulate_`.

        Args:
            desc: Description for the progress bar. Will be ignored if progressbar is
                disabled.

        Yields:
            Mini-batches ``(X, y)`` and their weight, which is the batch's share of
            the data points seen so far (including the batch).
        """
        num_data = 0
        for X, y in self._loop_over_data(desc=desc):
            batch_size = self._batch_size_fn(X)
            num_data += batch_size
            yield X, y, batch_size / num_data

    def _accumulate_(
        self,
        total: Tensor | list[Tensor] | dict[Any, Tensor],
        batch: Tensor | list[Tensor] | dict[Any, Tensor],
        weight: float,
        average: bool | None = None,
    ) -> None:
        """Add a batch's quantity to the quantity accumulated over the data (in-place).

        If ``average`` is ``False``, ``batch`` is added to ``total``. Otherwise,
        ``batch`` is an average over the batch and ``total`` the running average
        over the data points seen so far, ``total += weight * (batch - total)``.
        Unlike a sum that is divided by the number of data points at the end, the
        running average does not grow with the number of data points.

        Args:
            total: The quantity accumulated over the previous batches. A tensor,
                or a list or dictionary of tensors. Tensors must be zero before the
                first batch. Entries that are missing in a dictionary are set.
            batch: The batch's quantity. Has the same structure as ``total``.
            weight: The batch's weight from :meth:`_loop_over_data_and_weights`.
            average: Whether to average or to sum. If ``None`` (default), average
                if the loss function uses ``reduction='mean'``.
        """
        if average is None:
            average = self._loss_func.reduction == "mean"

        if isinstance(total, Tensor) and average:
            total.lerp_(batch, weight)
        elif isinstance(total, Tensor):
            total.add_(batch)
        elif isinstance(total, dict):
            for key, value in batch.items():
                if key in total:
                    self._accumulate_(total[key], value, weight, average)
                else:
                    total[key] = value
        else:
            for total_entry, batch_entry in zip(total, batch):
                self._accumulate_(total_entry, batch_entry, weight, average)

    def _get_normalization_factor(self, X: MutableMapping | Tensor, y: Tensor) -> float:
        """Return the correction factor for correct normalization over the data set.

        Args:
            X: Input to the DNN.
            y: Ground truth.

        Returns:
            Normalization factor.
        """
        return {"sum": 1.0, "mean": self._batch_size_fn(X) / self._N_data}[
            self._loss_func.reduction
        ]

    def _data_prediction_loss_gradient(
        self, desc: str = "batch_prediction_loss_gradient"
    ) -> Iterator[
        tuple[
            tuple[Tensor | MutableMapping, Tensor],
            Tensor,
            Tensor | None,
            list[Tensor] | None,
        ]
    ]:
        """Yield (input, label), prediction, loss, and gradient for each batch.

        Args:
            desc: Description for the progress bar (if the progress bar is enabled).
                Default: ``'batch_prediction_loss_gradient'``.

        Yields:
            Tuple of ((input, label), prediction, loss, gradient) for each batch of
            the data.
        """

        def loss_fn(
            params: dict[str, Tensor],
            X: Tensor | MutableMapping,
            y: Tensor,
            normalization_factor: float,
        ) -> tuple[Tensor, Tensor]:
            """Compute normalized loss and prediction.

            Args:
                params: Model parameters.
                X: Input to the model.
                y: Ground truth.
                normalization_factor: Normalization factor for the loss.

            Returns:
                Tuple of (loss, prediction).
            """
            pred = self._model_func(params, X)
            return self._loss_func(pred, y).mul_(normalization_factor), pred

        loss_and_grad_fn = grad_and_value(loss_fn, has_aux=True)

        for X, y in self._loop_over_data(desc=desc):
            if self._loss_func is None:
                prediction = self._model_func(self._params, X).detach()
                yield (X, y), prediction, None, None
            else:
                normalization_factor = self._get_normalization_factor(X, y)
                grad_dict, (loss, prediction) = loss_and_grad_fn(
                    self._params, X, y, normalization_factor
                )
                grad_params = [grad_dict[k].detach() for k in self._params]
                yield (X, y), prediction.detach(), loss.detach(), grad_params

    def _gradient_and_loss(self) -> tuple[list[Tensor], Tensor]:
        """Evaluate the gradient and loss on the data.

        Uses ``autograd.grad`` instead of ``torch.func.grad_and_value`` to avoid
        the ~2x memory overhead of the functional API
        (see `pytorch#134612 <https://github.com/pytorch/pytorch/issues/134612>`_).

        Returns:
            Gradient and loss on the data set.

        Raises:
            ValueError: If there is no loss function.
        """
        if self._loss_func is None:
            raise ValueError("No loss function specified.")

        total_loss = tensor([0.0], device=self.device, dtype=self.dtype).squeeze()
        total_grad = [zeros_like(p) for p in self._params.values()]
        params_list = list(self._params.values())

        with _enable_requires_grad(params_list):
            for X, y in self._loop_over_data(desc="gradient_and_loss"):
                normalization_factor = self._get_normalization_factor(X, y)
                prediction = self._model_func(self._params, X)
                loss = self._loss_func(prediction, y).mul_(normalization_factor)
                grad_params = grad(loss, params_list)
                total_loss.add_(loss.detach())
                for total_g, g in zip(total_grad, grad_params):
                    total_g.add_(g.detach())

        return total_grad, total_loss
