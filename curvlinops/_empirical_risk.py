"""Mixin for classes that iterate over data to compute empirical risk quantities."""

from collections.abc import Callable, Iterable, Iterator, MutableMapping
from os import path, sep
from typing import Any
from warnings import warn

from torch import Tensor, device, dtype, tensor, zeros_like
from torch.autograd import grad
from torch.compiler import disable
from torch.func import grad_and_value
from torch.nn import Module
from torch.utils._pytree import tree_map_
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


@disable
def _next_or_none(iterator: Iterator) -> Any:
    """Advance an iterator outside of the code that ``torch.compile`` compiles.

    Then, ``torch.compile`` does not compile the user's data pipeline, and the
    loop over the data runs in Python instead of being unrolled.

    Args:
        iterator: The iterator.

    Returns:
        The next item, or ``None`` if the iterator is exhausted.
    """
    return next(iterator, None)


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
        params: dict[str, Tensor] | None = None,
        data: Iterable[tuple[Tensor | MutableMapping, Tensor]] | None = None,
        progressbar: bool = False,
        batch_size_fn: Callable[[MutableMapping | Tensor], int] | None = None,
        check_deterministic: bool | None = None,
    ):
        """Set up the shared state for empirical risk computation.

        A class that evaluates at several parameter values or data sets leaves
        ``params`` and ``data`` out, and calls :meth:`_set_params_and_data` before
        each evaluation.

        Args:
            model_func: The neural network's forward pass, defining the functional
                relationship ``(params, X) -> prediction``. Either an ``nn.Module``
                (architecture) or a callable ``(params_dict, X) -> prediction``.
                If a ``Module``, it will be wrapped via ``make_functional_call``.
            loss_func: Loss function criterion. Maps predictions and mini-batch labels
                to a scalar value. ``None`` means the represented quantity is independent
                of the loss function.
            params: The parameter values, see :meth:`_set_params_and_data`. Pass
                both ``params`` and ``data``, or neither.
            data: The data, see :meth:`_set_params_and_data`.
            progressbar: Show a progressbar during computation.
                Default: ``False``.
            batch_size_fn: Function that computes the batch size from input data. If
                ``None``, defaults to ``X.shape[0]``.
            check_deterministic: Whether to probe that model and data are
                deterministic, see :meth:`_set_params_and_data`. Only used if
                ``params`` and ``data`` are passed.

        Raises:
            ValueError: If ``model_func`` is neither an ``nn.Module`` nor a callable.
            ValueError: If only one of ``params`` and ``data`` is passed.
        """
        if isinstance(model_func, Module):
            self._model_func = make_functional_call(model_func)
        elif callable(model_func):
            self._model_func = model_func
        else:
            raise ValueError(
                "model_func must be an nn.Module or a callable, "
                f"got {type(model_func).__name__}."
            )
        self._loss_func = loss_func
        self._progressbar = progressbar
        self._has_default_batch_size_fn = batch_size_fn is None
        self._batch_size_fn = (
            (lambda X: X.shape[0]) if batch_size_fn is None else batch_size_fn
        )
        if (params is None) != (data is None):
            raise ValueError("Pass both `params` and `data`, or neither.")
        if params is not None:
            self._set_params_and_data(params, data, check_deterministic)

    def _set_params_and_data(
        self,
        params: dict[str, Tensor],
        data: Iterable[tuple[Tensor | MutableMapping, Tensor]],
        check_deterministic: bool | None,
    ):
        """Set the parameter values and the data, and run the determinism check.

        The constructor fixes model, loss function and options. The parameter
        values and the data are what changes when a quantity is evaluated again.

        Args:
            params: The parameter values at which the matrix is evaluated.
                A dictionary mapping parameter names to tensors (use
                ``dict(model.named_parameters())``).
            data: Source from which mini-batches can be drawn, for instance a list of
                mini-batches ``[(X, y), ...]`` or a torch ``DataLoader``. The result
                is that of one batch containing all data. Hence, all batches must have
                the same number of target entries per data point, for instance the
                same sequence length.
            check_deterministic: Probe that model and data are deterministic, i.e.
                that the data does not use ``drop_last`` or data augmentation. Also, the
                model's forward pass could depend on the order in which mini-batches
                are presented (BatchNorm, Dropout). This safeguard makes additional
                passes over the data. If ``None``, the check runs and a warning points
                out its cost. Pass ``True`` to run it without the warning, or ``False``
                to skip it once you have verified that your model and data are
                deterministic.

        Raises:
            TypeError: If ``params`` is not a ``dict``.
            ValueError: If ``X`` is a ``MutableMapping`` and ``batch_size_fn`` is not
                specified.
        """
        is_mapping = isinstance(next(iter(data))[0], MutableMapping)
        if is_mapping and self._has_default_batch_size_fn:
            raise ValueError(
                "When using dict-like custom data, `batch_size_fn` is required."
            )

        if not isinstance(params, dict):
            raise TypeError(
                f"params must be a dict[str, Tensor], got {type(params).__name__}. "
                "Use dict(model.named_parameters()) instead of list(model.parameters())."
            )

        self._params = params
        self._data = data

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

        for ((X1, y1), pred1, loss1, grad1, weight1), (
            (X2, y2),
            pred2,
            loss2,
            grad2,
            weight2,
        ) in zip(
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
                self._accumulate_((total_loss1, total_grad1), (loss1, grad1), weight1)
                self._accumulate_((total_loss2, total_grad2), (loss2, grad2), weight2)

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
    ) -> Iterator[tuple[Tensor | MutableMapping, Tensor, float]]:
        """Yield batches of the data set, loaded to the correct device.

        Args:
            desc: Description for the progress bar. Will be ignored if progressbar is
                disabled.

        Yields:
            Mini-batches ``(X, y)`` and their weight for :meth:`_accumulate_`, which
            is the batch's share of the data points seen so far (including the batch).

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
        previous, num_data = None, 0
        data_iter = iter(data_iter)
        while (batch := _next_or_none(data_iter)) is not None:
            X, y = batch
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

            num_data += batch_size
            yield X, y, batch_size / num_data

    # Not compiled: ``weight`` is a Python number that changes with every batch,
    # and ``torch.compile`` would compile again for each of its values
    @disable
    def _accumulate_(
        self, total: Any, batch: Any, weight: float, average: bool | None = None
    ) -> None:
        """Add a batch's quantity to the quantity accumulated over the data (in-place).

        If the loss function uses ``reduction='sum'``, ``batch`` is added to
        ``total``. For ``reduction='mean'``, ``batch`` is an average over the batch
        and ``total`` the running average over the data points seen so far,
        ``total = (1 - weight) * total + weight * batch``. Unlike a sum divided by the
        number of data points at the end, the running average does not grow with
        the number of data points.

        Args:
            total: The quantity accumulated over the previous batches. A tensor,
                or a nested structure (PyTree) of tensors, like a list or a
                dictionary. Tensors must be zero before the first batch. An empty
                dictionary is filled with the first batch's quantity.
            batch: The batch's quantity. Has the same structure as ``total``.
            weight: The batch's weight from :meth:`_loop_over_data`.
            average: Whether to average or to sum. ``None`` (default) infers it from
                the loss function's reduction. Pass it for quantities that do not
                follow the reduction, like KFAC's input covariance.
        """
        if isinstance(total, dict) and not total:  # first batch
            total.update(batch)
            return

        if average is None:
            average = self._loss_func.reduction == "mean"

        def update_(total_leaf: Tensor, batch_leaf: Tensor):
            if average:
                # ``lerp_`` would subtract the two and can overflow
                total_leaf.mul_(1 - weight).add_(batch_leaf, alpha=weight)
            else:
                total_leaf.add_(batch_leaf)

        tree_map_(update_, total, batch)

    def _data_prediction_loss_gradient(
        self, desc: str = "batch_prediction_loss_gradient"
    ) -> Iterator[
        tuple[
            tuple[Tensor | MutableMapping, Tensor],
            Tensor,
            Tensor | None,
            list[Tensor] | None,
            float,
        ]
    ]:
        """Yield (input, label), prediction, loss, gradient, weight for each batch.

        Args:
            desc: Description for the progress bar (if the progress bar is enabled).
                Default: ``'batch_prediction_loss_gradient'``.

        Yields:
            Tuple of ((input, label), prediction, loss, gradient, weight) for each
            batch of the data. Loss and gradient are those of the batch, to be
            accumulated with :meth:`_accumulate_` and the batch's weight.
        """

        def loss_fn(
            params: dict[str, Tensor], X: Tensor | MutableMapping, y: Tensor
        ) -> tuple[Tensor, Tensor]:
            """Compute the batch's loss and prediction.

            Args:
                params: Model parameters.
                X: Input to the model.
                y: Ground truth.

            Returns:
                Tuple of (loss, prediction).
            """
            pred = self._model_func(params, X)
            return self._loss_func(pred, y), pred

        loss_and_grad_fn = grad_and_value(loss_fn, has_aux=True)

        for X, y, weight in self._loop_over_data(desc=desc):
            if self._loss_func is None:
                prediction = self._model_func(self._params, X).detach()
                yield (X, y), prediction, None, None, weight
            else:
                grad_dict, (loss, prediction) = loss_and_grad_fn(self._params, X, y)
                grad_params = [grad_dict[k].detach() for k in self._params]
                yield (X, y), prediction.detach(), loss.detach(), grad_params, weight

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
            for X, y, weight in self._loop_over_data(desc="gradient_and_loss"):
                loss = self._loss_func(self._model_func(self._params, X), y)
                batch = (loss.detach(), list(grad(loss, params_list)))
                self._accumulate_((total_loss, total_grad), batch, weight)

        return total_grad, total_loss
