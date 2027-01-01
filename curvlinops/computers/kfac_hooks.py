"""Hooks-based KFAC computer using forward/backward hooks.

Kronecker-Factored Approximate Curvature (KFAC) was originally introduced for MLPs in

- Martens, J., & Grosse, R. (2015). Optimizing neural networks with Kronecker-factored
  approximate curvature. International Conference on Machine Learning (ICML),

extended to CNNs in

- Grosse, R., & Martens, J. (2016). A kronecker-factored approximate Fisher matrix for
  convolution layers. International Conference on Machine Learning (ICML),

and generalized to all linear layers with weight sharing in

- Eschenhagen, R., Immer, A., Turner, R. E., Schneider, F., Hennig, P. (2023).
  Kronecker-Factored Approximate Curvature for Modern Neural Network Architectures (NeurIPS).
"""

from collections.abc import MutableMapping
from contextlib import contextmanager
from functools import partial
from math import sqrt
from typing import Any

from einops import einsum
from torch import Generator, Tensor, autograd, eye
from torch.nn import Conv2d, Module
from torch.utils.hooks import RemovableHandle

from curvlinops.computers._base import ParamGroup, ParamGroupKey, _BaseKFACComputer
from curvlinops.computers.kfac_math import (
    grad_to_weight_sharing_format,
    input_to_weight_sharing_format,
)
from curvlinops.ggn_utils import make_batch_grad_output_fn
from curvlinops.kfac_utils import FisherType
from curvlinops.utils import _seed_generator


def _module_hyperparams(mod: Module) -> dict[str, Any]:
    """Extract KFAC-relevant hyperparameters from a module.

    Args:
        mod: A supported module (``Linear`` or ``Conv2d``).

    Returns:
        Empty dict for ``Linear``, convolution parameters for ``Conv2d``.
    """
    if isinstance(mod, Conv2d):
        return dict(
            kernel_size=mod.kernel_size,
            stride=mod.stride,
            padding=mod.padding,
            dilation=mod.dilation,
            groups=mod.groups,
        )
    return {}


def _module_name_from_param(param_name: str) -> str:
    """Derive the module name from a fully qualified parameter name.

    Args:
        param_name: Full parameter name, e.g. ``"0.weight"`` or ``"weight"``.

    Returns:
        Module name, e.g. ``"0"`` or ``""`` (root module).
    """
    return param_name.rsplit(".", 1)[0] if "." in param_name else ""


@contextmanager
def _use_params(module: Module, params_dict: dict[str, Tensor]):
    """Temporarily replace a module's parameters with the given values.

    Restores the original parameter data after the context exits.
    Handles weight tying correctly since tied parameters share the same
    ``Parameter`` object — setting ``.data`` once affects all uses.

    Args:
        module: The module whose parameters to replace.
        params_dict: Dictionary mapping parameter names to replacement tensors.

    Yields:
        None.
    """
    originals = {}
    for name, param in module.named_parameters():
        if name in params_dict:
            originals[name] = param.data
            param.data = params_dict[name]
    try:
        yield
    finally:
        for name, param in module.named_parameters():
            if name in originals:
                param.data = originals[name]


class HooksKFACComputer(_BaseKFACComputer):
    r"""Computes KFAC's Kronecker factors using forward/backward hooks.

    KFAC approximates the per-layer Fisher/GGN with a Kronecker product:
    Consider a weight matrix :math:`\\mathbf{W}` and a bias vector :math:`\\mathbf{b}`
    in a single layer. The layer's Fisher :math:`\\mathbf{F}(\\mathbf{\\theta})` for

    .. math::
        \\mathbf{\\theta}
        =
        \\begin{pmatrix}
        \\mathrm{vec}(\\mathbf{W}) \\\\ \\mathbf{b}
        \\end{pmatrix}

    where :math:`\\mathrm{vec}` denotes column-stacking is approximated as

    .. math::
        \\mathbf{F}(\\mathbf{\\theta})
        \\approx
        \\mathbf{A}_{(\\text{KFAC})} \\otimes \\mathbf{B}_{(\\text{KFAC})}

    (see :class:`curvlinops.GGNLinearOperator` with ``mc_samples > 0``).
    """

    def __init__(self, model_func: Module, *args, **kwargs):
        """Initialize and validate that ``model_func`` is an ``nn.Module``.

        The hooks backend requires an ``nn.Module`` to register forward/backward
        hooks. Callable model functions are not supported (use ``backend="make_fx"``).

        Args:
            model_func: The neural network's forward pass. Must be an ``nn.Module``
                for the hooks backend.
            *args: Positional arguments forwarded to ``_BaseKFACComputer``.
            **kwargs: Keyword arguments forwarded to ``_BaseKFACComputer``.

        Raises:
            ValueError: If ``model_func`` is not an ``nn.Module``.
        """
        if not isinstance(model_func, Module):
            raise ValueError(
                "The hooks backend requires model_func to be an nn.Module. "
                "Use backend='make_fx' for callable model functions."
            )
        self._model_module = model_func
        super().__init__(model_func, *args, **kwargs)
        # Random generator that draws the labels of the MC Fisher
        self._generator: None | Generator = None
        # Function (prediction_batch, label_batch) -> grad_outputs for backpropagation
        self._grad_outputs_computer = make_batch_grad_output_fn(
            self._loss_func, self._fisher_type, self._mc_samples
        )

    def _compute(
        self,
    ) -> tuple[
        dict[ParamGroupKey, Tensor], dict[ParamGroupKey, Tensor], list[ParamGroup]
    ]:
        """Compute KFAC's Kronecker factors with module parameters swapped in.

        Returns:
            Tuple of ``(input_covariances, gradient_covariances, mapping)``.
        """
        with _use_params(self._model_module, self._params):
            return self._compute_kronecker_factors()

    def _get_module(self, group: ParamGroup) -> Module:
        """Get the module corresponding to a parameter group.

        Derives the module name from the first parameter's full qualified name.

        Args:
            group: Parameter group (role → param name mapping).

        Returns:
            The module object.
        """
        mod_name = _module_name_from_param(next(iter(group.values())))
        return self._model_module.get_submodule(mod_name)

    def _compute_kronecker_factors(
        self,
    ) -> tuple[
        dict[ParamGroupKey, Tensor], dict[ParamGroupKey, Tensor], list[ParamGroup]
    ]:
        """Compute KFAC's Kronecker factors.

        Returns:
            Tuple of (input_covariances, gradient_covariances, mapping).
        """
        mapping = self.compute_parameter_groups(
            self._params, self._model_module, self._separate_weight_and_bias
        )

        # Create empty dictionaries to be populated by hooks
        input_covariances: dict[ParamGroupKey, Tensor] = {}
        gradient_covariances: dict[ParamGroupKey, Tensor] = {}

        # install forward and backward hooks
        hook_handles: list[RemovableHandle] = []

        for group in mapping:
            module = self._get_module(group)
            hparams = _module_hyperparams(module)

            fwd_hook = partial(
                self._hook_accumulate_input_covariance,
                group=group,
                layer_hyperparams=hparams,
                input_covariances=input_covariances,
            )
            bwd_hook = partial(
                self._register_tensor_hook_on_output_to_accumulate_gradient_covariance,
                group=group,
                layer_hyperparams=hparams,
                gradient_covariances=gradient_covariances,
            )

            if "W" in group:
                hook_handles.append(module.register_forward_pre_hook(fwd_hook))
            hook_handles.append(module.register_forward_hook(bwd_hook))

        # loop over data set, computing the Kronecker factors
        self._generator = _seed_generator(self._generator, self.device, self._seed)

        # The hooks add to the Kronecker factors directly, to avoid a second copy.
        # For running averages, we down-weight the previous batches, then the hooks
        # add the current batch with its weight. The input covariance is always an
        # average over the data, the gradient covariance only for mean reduction.
        average_ggT = self._loss_func.reduction == "mean"
        for X, y, weight in self._loop_over_data(desc="KFAC matrices"):
            for aaT in input_covariances.values():
                aaT.mul_(1 - weight)
            for ggT in gradient_covariances.values() if average_ggT else []:
                ggT.mul_(1 - weight)
            self._input_covariance_weight = weight / self._batch_size_fn(X)
            self._forward_and_backward(X, y, weight)

        # clean up
        for handle in hook_handles:
            handle.remove()

        # Handle FORWARD_ONLY case
        if self._fisher_type == FisherType.FORWARD_ONLY:
            self._set_gradient_covariances_to_identity(gradient_covariances, mapping)

        return input_covariances, gradient_covariances, mapping

    def _forward_and_backward(
        self, X: Tensor | MutableMapping, y: Tensor, weight: float
    ):
        r"""Run the forward pass and the backward pass(es) required for KFAC.

        The hooks accumulate their quantities during these passes.

        Args:
            X: The inputs :math:`\{\mathbf{x}_n\}_{n=1}^N`.
            y: The labels :math:`\{\mathbf{y}_n\}_{n=1}^N`.
            weight: The batch's weight from :meth:`_loop_over_data`.
        """
        output = self._model_module(X)

        # Compute the gradients w.r.t. the network's output that will be
        # backpropagated to compute the KFAC approximation.
        grad_outputs = self._grad_outputs_computer(output, y, self._generator)

        # With mean reduction, the vectors are scaled for the batch's average.
        # The hooks multiply each vector with itself and add the result to the
        # running average, so each vector carries the square root of the batch's
        # weight.
        if self._loss_func.reduction == "mean":
            grad_outputs.mul_(sqrt(weight))

        # Backpropagate all vectors (0 for forward-only, 1 for empirical,
        # mc_samples for MC, and C (number of output features per datum) for TYPE2).
        # Use the module's Parameter objects (not self._params values) because
        # autograd.grad requires tensors that are in the computation graph.
        module_params = dict(self._model_module.named_parameters())
        grad_params = [module_params[n] for n in self._params]
        num_vectors = grad_outputs.shape[0]
        for v in range(num_vectors):
            autograd.grad(
                output,
                grad_params,
                grad_outputs=grad_outputs[v],
                retain_graph=v < num_vectors - 1,
            )

    def _register_tensor_hook_on_output_to_accumulate_gradient_covariance(
        self,
        module: Module,
        inputs: tuple[Tensor],
        output: Tensor,
        group: ParamGroup,
        layer_hyperparams: dict[str, Any],
        gradient_covariances: dict[ParamGroupKey, Tensor],
    ):
        """Register tensor hook on layer's output to accumulate the grad. covariance.

        Note:
            The easier way to compute the gradient covariance would be via a full
            backward hook on the module itself which performs the computation.
            However, this approach breaks down if the output of a layer feeds into an
            activation with `inplace=True` (see
            https://github.com/pytorch/pytorch/issues/61519). Hence we use the
            workaround
            https://github.com/pytorch/pytorch/issues/61519#issuecomment-883524237, and
            install a module hook which installs a tensor hook on the module's output
            tensor, which performs the accumulation of the gradient covariance.

        Args:
            module: Layer onto whose output a tensor hook to accumulate the gradient
                covariance will be installed.
            inputs: The layer's input tensors.
            output: The layer's output tensor.
            group: Parameter group for this layer.
            layer_hyperparams: Pre-computed hyperparameters for this layer.
            gradient_covariances: Dictionary to store gradient covariances.
        """
        tensor_hook = partial(
            self._accumulate_gradient_covariance,
            group=group,
            layer_hyperparams=layer_hyperparams,
            gradient_covariances=gradient_covariances,
        )
        output.register_hook(tensor_hook)

    def _accumulate_gradient_covariance(
        self,
        grad_output: Tensor,
        group: ParamGroup,
        layer_hyperparams: dict[str, Any],
        gradient_covariances: dict[ParamGroupKey, Tensor],
    ):
        """Accumulate the gradient covariance for a layer's output.

        Updates the provided ``gradient_covariances`` dictionary.

        Args:
            grad_output: The gradient w.r.t. the output.
            group: Parameter group for this layer.
            layer_hyperparams: Pre-computed hyperparameters for this layer.
            gradient_covariances: Dictionary to store gradient covariances.
        """
        g = grad_output.data.detach()

        g = grad_to_weight_sharing_format(
            g, self._kfac_approx, layer_hyperparams=layer_hyperparams
        )

        # Note: mc_samples scaling is already handled inside make_grad_output_fn,
        # the loss reduction's scaling in ``_forward_and_backward``.
        covariance = einsum(g, g, "batch shared i, batch shared j -> i j")
        self._set_or_add_(gradient_covariances, tuple(group.values()), covariance)

    def _hook_accumulate_input_covariance(
        self,
        module: Module,
        inputs: tuple[Tensor, ...],
        group: ParamGroup,
        layer_hyperparams: dict[str, Any],
        input_covariances: dict[ParamGroupKey, Tensor],
    ):
        """Pre-forward hook that accumulates the input covariance of a layer.

        Updates the provided ``input_covariances`` dictionary.

        Args:
            module: Module on which the hook is called.
            inputs: Inputs to the module.
            group: Parameter group for this layer.
            layer_hyperparams: Pre-computed hyperparameters for this layer.
            input_covariances: Dictionary to store input covariances.

        Raises:
            ValueError: If the module has multiple inputs.
        """
        if len(inputs) != 1:
            raise ValueError("Modules with multiple inputs are not supported.")
        x = inputs[0].data.detach()

        has_joint_wb = "b" in group and "W" in group

        x = input_to_weight_sharing_format(
            x,
            self._kfac_approx,
            layer_hyperparams=layer_hyperparams,
            bias_pad=1 if has_joint_wb else None,
        )
        scale = self._input_covariance_weight / x.shape[1]
        covariance = einsum(x, x, "batch shared i, batch shared j -> i j").mul_(scale)
        self._set_or_add_(input_covariances, tuple(group.values()), covariance)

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
        """
        if key in dictionary:
            dictionary[key].add_(value)
        else:
            dictionary[key] = value

    @classmethod
    def compute_parameter_groups(
        cls,
        params: dict[str, Tensor],
        model_func: Module,
        separate_weight_and_bias: bool = True,
    ) -> list[ParamGroup]:
        """Construct parameter groups for the model's layers.

        Each supported module produces one group (joint treatment) or two
        groups (separate treatment). Joint treatment (``separate_weight_and_bias
        =False``) stores fewer Kronecker factors and is recommended for
        performance.

        Args:
            params: Dictionary mapping parameter names to tensors.
            model_func: The model function.
            separate_weight_and_bias: Whether to treat weight and bias as
                separate parameter groups.

        Returns:
            List of parameter groups (``dict[str, str]``), one per group.

        Raises:
            NotImplementedError: If parameters are found outside supported layers.
        """
        _role = {"weight": "W", "bias": "b"}

        param_names = set(params.keys())
        groups: list[ParamGroup] = []
        processed: set[str] = set()

        for mod_name, mod in model_func.named_modules():
            if not isinstance(mod, cls._SUPPORTED_MODULES):
                continue
            param_roles: ParamGroup = {}
            for p_name, _ in mod.named_parameters(recurse=False):
                full_name = f"{mod_name}.{p_name}" if mod_name else p_name
                if full_name in param_names:
                    param_roles[_role[p_name]] = full_name
                    processed.add(full_name)
            if param_roles:
                param_dicts = (
                    [{r: n} for r, n in param_roles.items()]
                    if separate_weight_and_bias
                    else [param_roles]
                )
                groups.extend(param_dicts)

        # check that all parameters are in known modules
        if unsupported := param_names - processed:
            raise NotImplementedError(
                f"Parameters {unsupported} are not in supported layers "
                f"({cls._SUPPORTED_MODULES})."
            )

        return groups
