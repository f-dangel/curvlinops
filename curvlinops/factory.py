"""Factory that creates KFAC-type linear operators without re-tracing the model."""

from collections.abc import Callable, Hashable, Iterable, MutableMapping
from typing import Any

from torch import Tensor
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, Module, MSELoss

from curvlinops._torch_base import PyTorchLinearOperator
from curvlinops.computers._base import _BaseKFACComputer
from curvlinops.kfac_utils import FisherType, KFACType


class LinearOperatorFactory:
    """Creates linear operators for one model, at different parameters and data.

    Creating a :class:`curvlinops.KFACLinearOperator`,
    :class:`curvlinops.EKFACLinearOperator`, or
    :class:`curvlinops.KFOCLinearOperator` with ``backend="make_fx"`` traces the
    model, which takes much longer than computing the operator from a batch.
    Creating many such operators for the same model, for instance one per
    training step, therefore spends most of its time on tracing.

    A factory traces the model once and reuses the traces for all linear
    operators it creates. It is the object that holds the model, the loss
    function, and the traces. The linear operators it returns hold none of them.

    Do not create a factory directly. Use the ``factory`` method of the linear
    operator you want to create, e.g. :meth:`curvlinops.KFACLinearOperator.factory`.

    Note:
        A factory creates linear operators for one set of parameters: every call
        must use the parameter names and shapes of the first call, otherwise an
        error is raised. The parameter values can differ between calls.

        A trace is specialized to the shapes, data types, and devices of the
        parameters and of a batch, and to whether the model's modules are in
        training or evaluation mode. The factory traces again when it sees a new
        combination of them, and keeps all traces.

    Warning:
        The factory assumes that the model and loss function compute the same
        function in every call. It does not notice the following changes and
        would silently return wrong results. Create a new factory after

        - replacing a module, or a buffer or parameter that is not in ``params``
          (changing their values in-place is fine),
        - changing an attribute of a module or of the loss function,
        - adding or removing a hook,
        - switching between training and evaluation mode, if the model is a
          function instead of a ``torch.nn.Module``.

    Example:
        >>> from torch import rand
        >>> from torch.nn import Linear, MSELoss
        >>> from curvlinops import KFACLinearOperator
        >>> model, loss_func = Linear(4, 2), MSELoss()
        >>> params = dict(model.named_parameters())
        >>> factory = KFACLinearOperator.factory(model, loss_func, backend="make_fx")
        >>> data = [(rand(8, 4), rand(8, 2))]
        >>> K = factory.new_linear_operator(params, data)  # traces the model
        >>> new_data = [(rand(8, 4), rand(8, 2))]
        >>> K_new = factory.new_linear_operator(params, new_data)  # reuses the trace
        >>> K.shape == K_new.shape
        True
    """

    def __init__(
        self,
        linop_cls: type[PyTorchLinearOperator],
        model_func: Module
        | Callable[[dict[str, Tensor], Tensor | MutableMapping], Tensor],
        loss_func: MSELoss | CrossEntropyLoss | BCEWithLogitsLoss,
        progressbar: bool = False,
        fisher_type: str = FisherType.MC,
        mc_samples: int = 1,
        kfac_approx: str = KFACType.EXPAND,
        separate_weight_and_bias: bool = True,
        batch_size_fn: Callable[[MutableMapping | Tensor], int] | None = None,
        backend: str = "hooks",
    ):
        """Store everything that is shared by the linear operators to create.

        Args:
            linop_cls: The class of the linear operators to create.
            model_func: The neural network's forward pass. See
                :class:`curvlinops.KFACLinearOperator`.
            loss_func: The loss function.
            progressbar: Whether to show a progress bar when computing a linear
                operator. Defaults to ``False``.
            fisher_type: The type of Fisher/GGN to approximate. See
                :class:`curvlinops.KFACLinearOperator`. Defaults to
                ``FisherType.MC``.
            mc_samples: The number of Monte-Carlo samples to use per data point.
                Defaults to ``1``.
            kfac_approx: The KFAC approximation for linear weight-sharing layers.
                See :class:`curvlinops.KFACLinearOperator`. Defaults to
                ``KFACType.EXPAND``.
            separate_weight_and_bias: Whether to treat weights and biases
                separately. Defaults to ``True``.
            batch_size_fn: If the ``X``'s in the data are not ``torch.Tensor``, this
                needs to be specified. The intended behavior is to consume the first
                entry of the iterates from the data and return their batch size.
            backend: The backend to use for computing the linear operators. See
                :class:`curvlinops.KFACLinearOperator`. Defaults to ``"hooks"``.
                Only ``"make_fx"`` traces the model and benefits from the factory.

        Raises:
            ValueError: If ``backend`` is not supported.
        """
        if backend not in linop_cls._BACKENDS:
            raise ValueError(
                f"Invalid backend: {backend!r}. Supported: {tuple(linop_cls._BACKENDS)}."
            )
        self._linop_cls = linop_cls
        self._computer_cls = linop_cls._BACKENDS[backend]
        self._model_func = model_func
        self._loss_func = loss_func
        self._settings = {
            "progressbar": progressbar,
            "fisher_type": fisher_type,
            "mc_samples": mc_samples,
            "kfac_approx": kfac_approx,
            "separate_weight_and_bias": separate_weight_and_bias,
            "batch_size_fn": batch_size_fn,
        }
        # One trace store for each training/evaluation mode of the model
        self._trace_stores: dict[Hashable, dict[Hashable, Any]] = {}
        # Parameter names and shapes, set by the first linear operator
        self._param_shapes: dict[str, tuple[int, ...]] | None = None

    def new_linear_operator(
        self,
        params: dict[str, Tensor],
        data: Iterable[tuple[Tensor | MutableMapping, Tensor]],
        check_deterministic: bool = True,
        seed: int = 2_147_483_647,
        num_per_example_loss_terms: int | None = None,
        num_data: int | None = None,
    ) -> PyTorchLinearOperator:
        """Create a linear operator at the given parameters and data.

        The model is traced during the first call. Later calls reuse the traces,
        see the class documentation for details.

        Args:
            params: The parameter values at which the Fisher/GGN is approximated.
                A dictionary mapping parameter names to tensors.
            data: A data loader containing the data of the Fisher/GGN.
            check_deterministic: Whether to check that the data and model are
                deterministic. Defaults to ``True``. The check makes additional
                passes over the data. Turn it off after the first call if the
                following calls use the same kind of data.
            seed: The seed for the random number generator used to draw labels
                from the model's predictive distribution. Defaults to ``2147483647``.
            num_per_example_loss_terms: Number of per-example loss terms. See
                :class:`curvlinops.KFACLinearOperator`. Defaults to ``None``.
            num_data: Number of data points. If ``None``, it is inferred from the
                data at the cost of one traversal through the data loader.

        Returns:
            The linear operator. It does not hold the model, the loss function,
            the parameters, or the data.

        Raises:
            ValueError: If the parameter names or shapes differ from those of
                the first call.
        """  # noqa: DOC502
        self._check_params(params)
        computer = self._new_computer(
            params,
            data,
            check_deterministic=check_deterministic,
            seed=seed,
            num_per_example_loss_terms=num_per_example_loss_terms,
            num_data=num_data,
        )
        linop = self._linop_cls.__new__(self._linop_cls)
        linop._init_from_computer(computer)
        return linop

    def _new_computer(
        self,
        params: dict[str, Tensor],
        data: Iterable[tuple[Tensor | MutableMapping, Tensor]],
        check_deterministic: bool,
        seed: int,
        num_per_example_loss_terms: int | None,
        num_data: int | None,
    ) -> _BaseKFACComputer:
        """Create a computer that reuses and extends this factory's traces.

        Args:
            params: The parameter values at which the Fisher/GGN is approximated.
            data: A data loader containing the data of the Fisher/GGN.
            check_deterministic: Whether to check that the data and model are
                deterministic.
            seed: The seed for the random number generator used to draw labels
                from the model's predictive distribution.
            num_per_example_loss_terms: Number of per-example loss terms.
            num_data: Number of data points.

        Returns:
            The computer.
        """
        computer = self._computer_cls(
            self._model_func,
            self._loss_func,
            params,
            data,
            check_deterministic=check_deterministic,
            seed=seed,
            num_per_example_loss_terms=num_per_example_loss_terms,
            num_data=num_data,
            **self._settings,
        )
        computer._trace_store = self._trace_stores.setdefault(self._model_mode(), {})
        return computer

    def _check_params(self, params: dict[str, Tensor]):
        """Check that the parameters have the names and shapes of the first call.

        Args:
            params: The parameters of the linear operator to create.

        Raises:
            ValueError: If the parameter names or shapes differ from those of
                the first call.
        """
        shapes = {name: tuple(p.shape) for name, p in params.items()}
        if self._param_shapes is None:
            self._param_shapes = shapes
            return

        expected = self._param_shapes
        if shapes == expected:
            return
        missing = sorted(expected.keys() - shapes.keys())
        unexpected = sorted(shapes.keys() - expected.keys())
        different = {
            name: f"{shapes[name]} instead of {expected[name]}"
            for name in sorted(expected.keys() & shapes.keys())
            if shapes[name] != expected[name]
        }
        raise ValueError(
            "A factory creates linear operators for one set of parameters, but the "
            "parameters differ from those of the first call. "
            f"Missing: {missing}. Unexpected: {unexpected}. "
            f"Different shape: {different}. "
            "Create a new factory for other parameters."
        )

    def _model_mode(self) -> Hashable:
        """Describe which of the model's modules are in training mode.

        Returns:
            The ``training`` flags of all modules if the model is a ``Module``,
            and ``None`` for a callable, whose mode cannot be inspected.
        """
        model = self._model_func
        if isinstance(model, Module):
            return tuple(module.training for module in model.modules())
        return None
