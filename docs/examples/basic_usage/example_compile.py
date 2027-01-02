r"""Compiling with ``torch.compile``
================================

Some algorithms create a new linear operator in every iteration, for new
parameter values and new data, and compute with it. Examples are second-order
optimizers and monitoring the curvature during training.

This tutorial shows how to set this up with :func:`torch.compile`, such that
tracing and compiling happen only in the first iteration.

First, the imports.
"""

from time import perf_counter

import torch
from torch import manual_seed, nn, rand, randint
from torch.utils.data import DataLoader, TensorDataset

from curvlinops import GGNLinearOperator, KFACLinearOperator
from curvlinops.utils import allclose_report

# make deterministic
manual_seed(0)

# %%
# Setup
# -----
# We use a small MLP with cross-entropy loss. The following function stands for
# one iteration of an algorithm: it returns new parameter values and new data.

D_in, D_hidden, C = 20, 64, 10
model = nn.Sequential(
    nn.Linear(D_in, D_hidden), nn.ReLU(), nn.Linear(D_hidden, C)
).eval()
loss_func = nn.CrossEntropyLoss()


def new_params_and_data(num_data: int = 256, batch_size: int = 64):
    """Create new parameter values and new data.

    Args:
        num_data: Number of data points. Default: ``256``.
        batch_size: Batch size. Default: ``64``.

    Returns:
        The parameter values, and a data loader.
    """
    params = {name: 0.1 * rand(*p.shape) for name, p in model.named_parameters()}
    dataset = TensorDataset(rand(num_data, D_in), randint(0, C, (num_data,)))
    return params, DataLoader(dataset, batch_size=batch_size)


num_params = sum(p.numel() for p in model.parameters())
v = rand(num_params)

# %%
# Matrix-vector products
# ----------------------
# We compile a function that multiplies, and pass the linear operator to it. The
# first iteration compiles. The others re-use the compiled code, although their
# linear operator is a new one:

matvec = torch.compile(lambda linop, v: linop @ v)

for iteration in range(4):
    params, data = new_params_and_data()
    G = GGNLinearOperator(model, loss_func, params, data, check_deterministic=False)

    start = perf_counter()
    Gv = matvec(G, v)
    print(
        f"Iteration {iteration}: compiled product took {perf_counter() - start:.4f} s"
    )

    assert allclose_report(Gv, G @ v, rtol=1e-4, atol=1e-6)

# %%
# This works for all linear operators.
#
# Kronecker-factored linear operators
# -----------------------------------
# :class:`curvlinops.KFACLinearOperator` and
# :class:`curvlinops.EKFACLinearOperator` compute their Kronecker factors when
# they are created. We create a computer once, and the linear operators from it.
# Then the model is traced only once, and ``from_computer`` can be compiled:

computer = KFACLinearOperator.computer(
    model, loss_func, backend="make_fx", check_deterministic=False
)
from_computer = torch.compile(KFACLinearOperator.from_computer)

for iteration in range(4):
    params, data = new_params_and_data()

    start = perf_counter()
    K = from_computer(computer, params, data)
    print(f"Iteration {iteration}: creating KFAC took {perf_counter() - start:.4f} s")

    Kv = matvec(K, v)

# %%
# What is compiled again
# ----------------------
#
# - A new batch size, and a new number of columns of the matrix that is
#   multiplied, are compiled once each and then re-used.
# - PyTorch compiles a function at most 8 times, and then runs it uncompiled. The
#   Hessian, the GGN and the empirical Fisher share the function that processes a
#   batch, and therefore this limit.
# - The shape of :class:`curvlinops.JacobianLinearOperator` and
#   :class:`curvlinops.TransposedJacobianLinearOperator` depends on the number of
#   data points. A new number compiles a small part again.
# - A compiled ``from_computer`` is traced again for a list of batches with another
#   length. Pass a :class:`torch.utils.data.DataLoader`, like above, or lists of
#   the same length.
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
