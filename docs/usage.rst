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

For a missing neighbor, such as at the edge of a grid, use ``MPI.PROC_NULL``.
A receive from ``MPI.PROC_NULL`` with :func:`~mpi4jax.recv` or
:func:`~mpi4jax.sendrecv` returns zeros in the shape and dtype of the receive template.


Automatic differentiation
-------------------------

A loss on one rank can depend on an input held by another rank. In this
example, rank 0 sends a value to rank 1, which uses it to compute its loss.

.. code-block:: python

    from mpi4py import MPI
    import jax
    import jax.numpy as jnp
    import mpi4jax

    comm = MPI.COMM_WORLD.Dup()
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def loss(x):
        if rank == 0:
            mpi4jax.send(x, dest=1, tag=7, comm=comm)
            return jnp.zeros_like(x)
        return 2 * mpi4jax.recv(x, source=0, tag=7, comm=comm)

    x = jnp.array(1.0)
    gradient = jax.jit(jax.grad(loss))(x)
    print(f"rank {rank}: {gradient}")

Save this as ``send_grad.py`` and run it with two ranks.

.. code-block:: console

    $ mpirun -n 2 python send_grad.py
    rank 0: 2.0
    rank 1: 0.0

Rank 0 supplies the input to rank 1's loss, so the backward pass sends
the cotangent from rank 1 to rank 0. If only rank 0 runs
``grad``, it waits for a message that never arrives. Every participating
rank must run the differentiated function and invoke any communicating
pullback the same number of times, even with a zero cotangent.

Differentiated receives need a fixed source and tag, as in ``source=0, tag=7``
above. With ``sendrecv``, an omitted receive tag matches tag 0 under AD
when ``sendtag=0``. For nonzero send tags, set ``recvtag`` to the tag used by
the peer.

For both ``jax.grad`` and ``jax.jvp``, each MPI call that needs a
derivative exchange must have an operand that depends on a differentiated
input on that rank. Here, rank 1 passes ``x`` as the receive template.
Replacing it with ``jnp.zeros_like(x)`` can leave the other rank waiting for
a derivative message. The same rule applies to the non-root ``scatter``
template.

If an exchange needs constant buffers, you can wrap it in ``jax.custom_vjp``
and write the backward communication explicitly. On each participating
rank, pass a differentiated input to the wrapper and use its result in
the differentiated computation.

If a differentiated call hangs, run the function without AD first, then
:ref:`compare the MPI calls <debugging-a-hang>` in the failing run.

Summing gradients across ranks
++++++++++++++++++++++++++++++

An ``MPI.SUM`` allreduce gives every rank the same total. Each rank can
then use that total in its own loss. Append the following to the two-rank
example to see how ``sum_cotangents`` changes the gradient.

.. code-block:: python

    def local_loss(x, sum_cotangents=False):
        total = mpi4jax.allreduce(x, MPI.SUM, comm=comm, sum_cotangents=sum_cotangents)
        return (rank + 1) * total

    local = jax.grad(local_loss)(x)
    combined = jax.grad(local_loss)(x, sum_cotangents=True)
    print(f"rank {rank}: default={local}, summed={combined}")
    # rank 0: default=1.0, summed=3.0
    # rank 1: default=2.0, summed=3.0

Rank 0 uses ``total`` and rank 1 uses ``2 * total``, so the sum of their
losses is ``3 * total``. Use ``sum_cotangents=True`` for that global
objective. If every rank computes the same loss from ``total``, such as
``total**2``, the default gives the gradient of one copy.

``allreduce``, ``reduce``, and ``scan`` support AD for ``MPI.SUM``,
``MPI.PROD``, ``MPI.MIN``, and ``MPI.MAX``. The nonlinear rules gather
inputs on every rank, so their memory use grows with communicator size.
For nonlinear ``allreduce``, the pullback sums contributions from all ranks.
Divide a replicated loss by the number of ranks to count it once.
