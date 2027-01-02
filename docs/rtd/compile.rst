Compiling with ``torch.compile``
================================

Curvlinops works with :func:`torch.compile`. A typical use is a loop, like a
training loop, that creates linear operators for new parameter values and new
data in every iteration and computes with them. Tracing and compiling then
happen only in the first iteration.

Matrix-vector products
----------------------

Compile a function that multiplies, and pass the linear operator to it:

.. code:: python

   matvec = torch.compile(lambda linop, v: linop @ v)

   for params, data in ...:
       H = HessianLinearOperator(model, loss_func, params, data)
       Hv = matvec(H, v)  # compiles in the first iteration only

This works for all linear operators.

Kronecker-factored linear operators
-----------------------------------

:class:`curvlinops.KFACLinearOperator` and :class:`curvlinops.EKFACLinearOperator`
compute their Kronecker factors when they are created. Create a computer once,
and the linear operators from it. Then the model is traced only once, and
``from_computer`` can be compiled:

.. code:: python

   computer = KFACLinearOperator.computer(model, loss_func, backend="make_fx")
   from_computer = torch.compile(KFACLinearOperator.from_computer)

   for params, data in ...:
       K = from_computer(computer, params, data)

What is compiled again
----------------------

- A new batch size, and a new number of columns of the matrix that is multiplied,
  are compiled once each and then re-used.
- PyTorch compiles a function at most 8 times, and then runs it uncompiled. The
  Hessian, the GGN and the empirical Fisher share the function that processes a
  batch, and therefore this limit.
- The shape of :class:`curvlinops.JacobianLinearOperator` and
  :class:`curvlinops.TransposedJacobianLinearOperator` depends on the number of data
  points. A new number compiles a small part again.
- A compiled ``from_computer`` is traced again for a list of batches with another
  length. Pass a :class:`torch.utils.data.DataLoader`, or lists of the same length.

What is not compiled
--------------------

- The loop over the data runs in Python, so compile time does not grow with the
  number of batches. What is computed for a batch is compiled. Fetching a batch
  from your data, and adding up the batches' results, are not.
- The matrix-vector product of :class:`curvlinops.LSMRInverseLinearOperator`, which
  calls SciPy.

Therefore, ``torch.compile(..., fullgraph=True)`` raises an error.
