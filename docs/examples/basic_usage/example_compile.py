r"""Monitoring the sharpness during training
========================================

In this tutorial we train a neural network with gradient descent and monitor the
sharpness, that is the largest eigenvalue of the Hessian, during training. We will
see gradient descent at the *edge of stability*
(`Cohen et al., 2021 <https://arxiv.org/abs/2103.00065>`_): the sharpness rises
during training until gradient descent becomes unstable, and then stays around
two divided by the learning rate. We also monitor the largest eigenvalues of the
GGN and KFAC, to see how well these curvature approximations follow the
sharpness.

Monitoring needs new linear operators every time, because the parameters change.
We set this up such that tracing the model, and compiling with
:func:`torch.compile`, happen only once, before training.

First, the imports.
"""

from collections.abc import Callable
from functools import partial
from shutil import which
from statistics import median
from time import perf_counter

import matplotlib.pyplot as plt
import torch
from torch import manual_seed, rand
from torch.nn import CrossEntropyLoss, Linear, Sequential, Tanh
from torch.optim import SGD
from tueplots import bundles

from curvlinops import GGNLinearOperator, HessianLinearOperator, KFACLinearOperator
from curvlinops.examples import power_method

# make deterministic
manual_seed(0)

# Use LaTeX if available
USETEX = which("latex") is not None

# %%
# Setup
# -----
# We train an MLP to classify synthetic data, whose labels come from another,
# randomly initialized, MLP.

N, D_in, D_hidden, C = 512, 20, 64, 10


def make_mlp() -> Sequential:
    """Create an MLP.

    Returns:
        The MLP.
    """
    return Sequential(Linear(D_in, D_hidden), Tanh(), Linear(D_hidden, C))


X = rand(N, D_in)
y = make_mlp()(10 * X).argmax(dim=1)
data = [(X, y)]

model = make_mlp()
params = dict(model.named_parameters())
loss_func = CrossEntropyLoss()

lr = 0.5
optimizer = SGD(model.parameters(), lr=lr)

# %%
# Compiled matrix-vector product
# ------------------------------
# We compile a function that multiplies a linear operator onto a vector, and pass
# the linear operator to it. This way, it works for every linear operator that we
# create during training:

matvec = torch.compile(lambda linop, v: linop @ v)

# %%
# To see what compiling costs and gains, we will time computations with the
# following function. The first compiled call compiles, so we time it separately.
# Then we take the median over 50 calls, compiled and uncompiled:


def compare(
    what: str, compiled: Callable[[], object], uncompiled: Callable[[], object]
):
    """Time a computation on CPU, compiled and uncompiled, and print the result.

    Args:
        what: Name of the computation.
        compiled: Function that runs the compiled computation.
        uncompiled: Function that runs the uncompiled computation.
    """
    start = perf_counter()
    compiled()
    first = perf_counter() - start

    medians = []
    for func in (compiled, uncompiled):
        durations = []
        for _ in range(50):
            start = perf_counter()
            func()
            durations.append(perf_counter() - start)
        medians.append(1e3 * median(durations))

    print(f"{what:<16}{first:>8.1f} s {medians[0]:>8.2f} ms {medians[1]:>8.2f} ms")


header = f"{'':<16}{'first call':>10} {'compiled':>11} {'uncompiled':>11}"

# %%
# Let's measure the Hessian's and the GGN's multiplications:

print(header)
for name, cls in [("Hessian", HessianLinearOperator), ("GGN", GGNLinearOperator)]:
    linop = cls(model, loss_func, params, data, check_deterministic=False)
    v = rand(linop.shape[1])
    compiled = partial(matvec, linop, v)
    uncompiled = partial(linop.__matmul__, v)
    compare(f"{name} product", compiled, uncompiled)

# %%
# After the first call, the compiled product is faster than the uncompiled one.
# However, we also pay initial compile time.
#
# Compiled Kronecker factors
# --------------------------
# KFAC computes its Kronecker factors from the data when it is created. With
# ``backend="make_fx"``, it traces the model for this, which is expensive. To trace
# only once, we create a computer, which holds everything that does not depend on
# the parameter values and the data:

computer = KFACLinearOperator.computer(
    model, loss_func, backend="make_fx", check_deterministic=False
)

# %%
# During training, we create the linear operators from the computer. We compile
# the function that does this, and with it the computation of the Kronecker
# factors:

new_kfac = torch.compile(KFACLinearOperator.from_computer)

# %%
# Again, we compare. KFAC's matrix-vector product uses the compiled ``matvec``
# from above:

print(header)
compiled = partial(new_kfac, computer, params, data)
uncompiled = partial(KFACLinearOperator.from_computer, computer, params, data)
compare("KFAC factors", compiled, uncompiled)

linop = new_kfac(computer, params, data)
v = rand(linop.shape[1])
compiled = partial(matvec, linop, v)
uncompiled = partial(linop.__matmul__, v)
compare("KFAC product", compiled, uncompiled)

# %%
# How much compiling gains depends on your machine and your model. The
# :ref:`benchmark tutorial <sphx_glr_basic_usage_example_benchmark.py>` compares
# compiled and uncompiled linear operators on larger models and a GPU.
#
# Training
# --------
# We now monitor the sharpness (largest eigenvalue) of each curvature during
# training. Every fifth step, we create the three linear operators for the current
# parameters, and compute their largest eigenvalues with power iteration.
#
# Everything we need is compiled by now. To be sure that nothing is compiled again,
# we train inside ``set_stance("fail_on_recompile")``, which makes PyTorch raise an
# error if it would have to compile again.

losses, monitored_steps, times = [], [], []
eigenvalues = {"Hessian": [], "GGN": [], "KFAC": []}

with torch.compiler.set_stance("fail_on_recompile"):
    for step in range(200):
        optimizer.zero_grad()
        loss = loss_func(model(X), y)
        loss.backward()
        losses.append(loss.item())

        if step % 5 == 0:
            start = perf_counter()
            linops = {
                "Hessian": HessianLinearOperator(
                    model, loss_func, params, data, check_deterministic=False
                ),
                "GGN": GGNLinearOperator(
                    model, loss_func, params, data, check_deterministic=False
                ),
                "KFAC": new_kfac(computer, params, data),
            }
            for name, linop in linops.items():
                eigenvalue, _ = power_method(
                    partial(matvec, linop), linop.shape[1], tol=1e-6
                )
                eigenvalues[name].append(eigenvalue.item())
            times.append(perf_counter() - start)
            monitored_steps.append(step)

        optimizer.step()

# %%
# Training ran without an error, so nothing was compiled again, although all linear
# operators were new:

print(f"Monitoring took {1e3 * median(times):.0f} ms (median).")

# %%
# Here is what we monitored. The dotted line is at two divided by the learning
# rate.

# use `tueplots` to make the plot look pretty
plot_config = bundles.icml2024(column="full", ncols=2, usetex=USETEX)

with plt.rc_context(plot_config):
    fig, (ax_loss, ax_sharpness) = plt.subplots(ncols=2)
    ax_loss.semilogy(losses)
    ax_loss.set_ylabel("Loss")
    for (name, values), linestyle in zip(eigenvalues.items(), ["-", "--", "-"]):
        ax_sharpness.plot(monitored_steps, values, linestyle=linestyle, label=name)
    ax_sharpness.axhline(2 / lr, color="black", linestyle=":")
    ax_sharpness.set_ylabel("Largest eigenvalue")
    ax_sharpness.legend()
    for ax in (ax_loss, ax_sharpness):
        ax.set_xlabel("Step")

# %%
# The sharpness rises above the dotted line. Gradient descent then becomes
# unstable: the loss jumps up, and from then on the sharpness moves around the
# dotted line.
#
# After the first steps, the GGN's largest eigenvalue is nearly the sharpness.
# That of KFAC moves like it, but is smaller, mostly because KFAC neglects the
# curvature between layers.
#
# What is compiled again
# ----------------------
#
# - A new batch size, and a new number of columns of the matrix that is
#   multiplied, are compiled once each and then re-used. With
#   ``backend="make_fx"``, the computer also traces the model once per batch size.
# - PyTorch compiles a function at most 8 times, and then runs it uncompiled. The
#   Hessian, the GGN and the empirical Fisher share the function that processes a
#   batch, and therefore this limit.
# - The shape of :class:`curvlinops.JacobianLinearOperator` and
#   :class:`curvlinops.TransposedJacobianLinearOperator` depends on the number of
#   data points. A new number compiles a small part again.
#
# What is not compiled
# --------------------
#
# - The loop over the data runs in Python, so compile time does not grow with the
#   number of batches. What is computed for a batch is compiled. Fetching a batch
#   from your data, and adding up the batches' results, are not.
# - The matrix-vector product of :class:`curvlinops.LSMRInverseLinearOperator`,
#   which calls SciPy.
#
# Therefore, ``torch.compile(..., fullgraph=True)`` raises an error.
