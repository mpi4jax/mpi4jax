Usage examples
==============

Basic example: Global sum
-------------------------

The following computes the sum of an array over several processes (similar to :func:`jax.lax.psum`), using :func:`~mpi4jax.allreduce`:

.. code:: python

   from mpi4py import MPI
   import jax
   import jax.numpy as jnp
   import mpi4jax

   comm = MPI.COMM_WORLD
   rank = comm.Get_rank()

   @jax.jit
   def foo(arr):
      arr = arr + rank
      arr_sum = mpi4jax.allreduce(arr, op=MPI.SUM, comm=comm)
      return arr_sum

   a = jnp.zeros((3, 3))
   result = foo(a)

   if rank == 0:
      print(result)

Most MPI libraries supply a wrapper executable ``mpirun`` to execute a script on several processes:

.. code:: bash

   $ mpirun -n 4 python mpi4jax-example.py
   [[6. 6. 6.]
    [6. 6. 6.]
    [6. 6. 6.]]

The result is an array full of the value 6, because each process adds its rank to the result (4 processes with ranks 0, 1, 2, 3).

Basic example: sending and receiving
------------------------------------

``mpi4jax`` can send and receive data without performing an operation on it. For this, you can use :func:`~mpi4jax.send` and :func:`~mpi4jax.recv`:

.. _example_2:

.. code:: python

    from mpi4py import MPI
    import jax
    import jax.numpy as jnp
    import mpi4jax

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()
    assert size == 2  # make sure we are on 2 processes

    @jax.jit
    def foo(arr):
        arr = arr + rank
        # note: this could also use mpi4jax.sendrecv
        if rank == 0:
            # send, then receive
            mpi4jax.send(arr, dest=1, comm=comm)
            other_arr = mpi4jax.recv(arr, source=1, comm=comm)
        else:
            # receive, then send
            other_arr = mpi4jax.recv(arr, source=0, comm=comm)
            mpi4jax.send(arr, dest=0, comm=comm)

        return other_arr

    a = jnp.zeros((3, 3))
    result = foo(a)

    print(f'r{rank} | {result}')

Executing this shows that each process has received the data from the other process:

.. code:: bash

    $ mpirun -n 2 python mpi4jax-example-2.py
    r1 | [[0. 0. 0.]
     [0. 0. 0.]
     [0. 0. 0.]]
    r0 | [[1. 1. 1.]
     [1. 1. 1.]
     [1. 1. 1.]]

For operations like this, the correct order of the :func:`~mpi4jax.send` / :func:`~mpi4jax.recv` calls is critical to prevent the program from deadlocking (e.g. when both processes wait for data at the same time).

At the edge of a grid, ``MPI.PROC_NULL`` lets the boundary rank call the
same exchange with a missing neighbor. For example, in the two-rank
setup above, this sends a value one step to the right.

.. code:: python

    left = rank - 1 if rank > 0 else MPI.PROC_NULL
    right = rank + 1 if rank < size - 1 else MPI.PROC_NULL
    x = jnp.array(float(rank + 1))
    from_left = mpi4jax.sendrecv(x, x, source=left, dest=right, comm=comm)

Rank 1 receives rank 0's value, ``1.0``. Rank 0 receives ``0.0``
because a receive from ``MPI.PROC_NULL`` returns zeros shaped like the
receive template. A send to ``MPI.PROC_NULL`` has no effect. If you
handle the boundary separately, you can skip the missing send or
receive as long as every real message has a matching call.


.. _two-rank-ad-example:

Automatic differentiation
-------------------------

In a simulation split across ranks, a local stencil can depend on a
neighbor's boundary data. You can use JAX to differentiate through the
exchange. In this two-cell example, rank 1 computes the difference
across the interface using the value sent by rank 0.

.. code-block:: python

    from mpi4py import MPI
    import jax
    import jax.numpy as jnp
    import mpi4jax

    comm = MPI.COMM_WORLD.Dup()
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def interface_difference(x):
        if rank == 0:
            mpi4jax.send(x, dest=1, tag=7, comm=comm)
            return jnp.zeros_like(x)
        left = mpi4jax.recv(x, source=0, tag=7, comm=comm)
        return x - left

    x = jnp.array(float(rank + 1))
    value, derivative = jax.jit(jax.value_and_grad(interface_difference))(x)
    print(f"rank {rank}: difference={value}, derivative={derivative}")

Save this as ``stencil_grad.py`` and run it with two ranks.

.. code-block:: console

    $ mpirun -n 2 python stencil_grad.py
    rank 0: difference=0.0, derivative=-1.0
    rank 1: difference=1.0, derivative=1.0

Rank 1 computes ``2 - 1 = 1``. Increasing the right cell value by one
increases the difference by one. Increasing the left cell value by one
decreases it by one. Rank 0 gets its ``-1`` from rank 1 in the backward
pass, even though its own forward result is zero. Both ranks run the
JAX transform so this exchange can complete. The use of ``x`` as the
receive template is important. See :ref:`ad-matching-mpi-calls`.

Specify the source and tag of each differentiated receive so the
backward pass can route the derivative back to the sender. During
differentiation, :func:`~mpi4jax.recv` and :func:`~mpi4jax.sendrecv` raise
``NotImplementedError`` for wildcard sources or tags on real receives.
With ``sendrecv``, omitting both tags uses tag 0 under AD. For exchanges
with nonzero tags, set ``recvtag`` explicitly to the peer's ``sendtag``.

Differentiating reductions
~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~mpi4jax.allreduce`, :func:`~mpi4jax.reduce`, and
:func:`~mpi4jax.scan` support differentiation with ``MPI.SUM``,
``MPI.PROD``, ``MPI.MIN``, and ``MPI.MAX``. The product and extrema
rules gather inputs on every rank, so their memory use grows with
communicator size. If your objective uses the result of a sum allreduce,
see :ref:`ad-sum-cotangents` for how the backward pass combines derivatives.

Checkpointing local computation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If a differentiated simulation uses too much memory, apply
:func:`jax.checkpoint` to a compute kernel between exchanges. JAX can
then recompute the local intermediates in the backward pass. Keep the
MPI exchange outside the checkpointed function because JAX's
checkpointing does not support mpi4jax's communication effects.

This step uses ``left`` and ``right`` from the grid exchange above.

.. code:: python

    @jax.checkpoint
    def local_update(state, halo):
        return jnp.sin(state + halo) * state

    def step(state):
        halo = mpi4jax.sendrecv(state, state, source=left, dest=right, comm=comm)
        return local_update(state, halo)
