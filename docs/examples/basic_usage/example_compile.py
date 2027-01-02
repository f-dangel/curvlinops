r"""Monitoring the sharpness during training
========================================

In this tutorial we train a neural network with gradient descent and monitor the
sharpness, that is the largest eigenvalue of the Hessian, during training. We will
see gradient descent at the *edge of stability*
(`Cohen et al., 2021 <https://arxiv.org/abs/2103.00065>`_): the sharpness rises
during training until gradient descent becomes unstable, and then stays around
two divided by the learning rate. We also monitor the largest eigenvalues of the
GGN, KFAC and EKFAC, to see how well these curvature approximations follow the
sharpness.

Monitoring needs new linear operators every time, because the parameters change.
We set this up such that tracing the model, and compiling with
:func:`torch.compile`, happen only the first time.

First, the imports.
"""

from functools import partial
from statistics import median
from time import perf_counter

import matplotlib.pyplot as plt
import torch
from torch import manual_seed, nn, rand

from curvlinops import (
    EKFACLinearOperator,
    FisherType,
    GGNLinearOperator,
    HessianLinearOperator,
    KFACLinearOperator,
)
from curvlinops.examples import power_method

# make deterministic
manual_seed(0)

# %%
# Setup
# -----
# We train an MLP to classify synthetic data, whose labels come from another,
# randomly initialized, MLP.

N, D_in, D_hidden, C = 512, 20, 64, 10


def make_mlp() -> nn.Sequential:
    """Create an MLP.

    Returns:
        The MLP.
    """
    return nn.Sequential(nn.Linear(D_in, D_hidden), nn.Tanh(), nn.Linear(D_hidden, C))


X = rand(N, D_in)
y = make_mlp()(10 * X).argmax(dim=1)
data = [(X, y)]

model = make_mlp()
params = dict(model.named_parameters())
loss_func = nn.CrossEntropyLoss()

lr = 0.5
optimizer = torch.optim.SGD(model.parameters(), lr=lr)

# %%
# Compiled matrix-vector product
# ------------------------------
# We compile a function that multiplies a linear operator onto a vector, and pass
# the linear operator to it. This way, it works for every linear operator that we
# create during training:

matvec = torch.compile(lambda linop, v: linop @ v)

# %%
# KFAC and EKFAC with ``backend="make_fx"`` trace the model. To trace only once, we
# create a computer for each, which holds everything that does not depend on the
# parameter values and the data. During training, we create the linear operators
# from the computers:

computer_kwargs = {
    "fisher_type": FisherType.TYPE2,
    "backend": "make_fx",
    "check_deterministic": False,
}
kfac_computer = KFACLinearOperator.computer(model, loss_func, **computer_kwargs)
ekfac_computer = EKFACLinearOperator.computer(model, loss_func, **computer_kwargs)

# %%
# Training
# --------
# Every fifth step, we create the four linear operators for the current
# parameters, and compute their largest eigenvalues with power iteration, which
# multiplies a linear operator onto up to 100 vectors.

losses, monitored_steps, times = [], [], []
eigenvalues = {"Hessian": [], "GGN": [], "KFAC": [], "EKFAC": []}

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
            "KFAC": KFACLinearOperator.from_computer(kfac_computer, params, data),
            "EKFAC": EKFACLinearOperator.from_computer(ekfac_computer, params, data),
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
# Only the first time traces and compiles. All others re-use the result, although
# their linear operators are new:

print(f"Monitoring took {times[0]:.1f} s the first time.")
print(f"After that, it took {1e3 * median(times[1:]):.0f} ms (median).")

# %%
# Here is what we monitored. The dotted line is at two divided by the learning
# rate.

fig, (ax_loss, ax_sharpness) = plt.subplots(ncols=2, figsize=(9, 3))
ax_loss.semilogy(losses)
ax_loss.set_title("Loss")
for (name, values), linestyle in zip(eigenvalues.items(), ["-", "--", "-", "--"]):
    ax_sharpness.plot(monitored_steps, values, linestyle=linestyle, label=name)
ax_sharpness.axhline(2 / lr, color="black", linestyle=":")
ax_sharpness.set_title("Largest eigenvalue")
ax_sharpness.legend(loc="upper left")
for ax in (ax_loss, ax_sharpness):
    ax.set_xlabel("Step")
plt.tight_layout()

# %%
# The sharpness rises above the dotted line. Gradient descent then becomes
# unstable: the loss jumps up, and from then on the sharpness moves around the
# dotted line.
#
# After the first steps, the GGN's largest eigenvalue is nearly the sharpness.
# Those of KFAC and EKFAC move like it, but are smaller, mostly because both
# neglect the curvature between layers.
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
