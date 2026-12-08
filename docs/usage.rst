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
      arr_sum, _ = mpi4jax.allreduce(arr, op=MPI.SUM, comm=comm)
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


Automatic differentiation
-------------------------

mpi4jax lets you differentiate functions that communicate across MPI
ranks. For example, a loss on one rank can depend on a boundary value
from a neighboring rank. With ``jax.jvp`` the tangent follows the forward
message. A pullback from ``jax.vjp`` sends the cotangent back to the rank
that supplied the value.

Match the communication on every rank
+++++++++++++++++++++++++++++++++++++

Use the same JAX transform on all participating ranks and keep the
communication calls matched in both passes. If one rank skips a call
that another rank expects, the other rank can hang waiting for it.
A numerically zero tangent or cotangent is fine. A value that JAX sees
as independent of the differentiated argument can cause it to omit
communication in the derivative.

For example, rank 0 sends its scalar to rank 1, which uses it in its
loss. Rank 1 passes its own differentiated argument as the receive
buffer. Its contents are ignored, but using it as the buffer tells JAX
to include the receive in the derivative. Replacing it with a constant
such as ``jnp.zeros(())`` would drop that dependency and could leave
rank 0 waiting for the cotangent.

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
        received = mpi4jax.recv(x, source=0, tag=7, comm=comm)
        return 2 * received

    local_grad = jax.jit(jax.grad(loss))(jnp.array(1.0))
    print(f"rank {rank}: {local_grad}")  # rank 0: 2.0, rank 1: 0.0

Run this script with ``mpirun -n 2 python send_grad.py``. The same
dependency matters for a shape-only buffer on a non-root ``scatter``
rank.

Collectives and reductions
++++++++++++++++++++++++++

For linear collectives such as ``allgather``, ``alltoall``, ``bcast``,
``gather``, and ``scatter``, the JVP performs the same communication on the
tangent as on the primal, regardless of the input values. For example,
if ``allgather`` receives inputs 2 and 3 with tangents 1 and 4, every rank
gets primal ``[2, 3]`` and tangent ``[1, 4]``. The gather and reduce
rules also preserve the local result on non-root ranks. For instance,
rank 1 keeps tangent 4 in a sum reduction to rank 0, which gets tangent 5.

A ``barrier`` inside the function synchronizes the primal execution
only. Calling the pullback adds no barrier. Call ``mpi4jax.barrier``
explicitly if the ranks need to rendezvous again after the pullback.

``allreduce``, ``reduce``, and ``scan`` support AD for ``MPI.SUM``,
``MPI.PROD``, ``MPI.MIN``, and ``MPI.MAX``. For two scalar inputs and a
tangent of ``(1, 0)``, the JVP depends on the operator.

- ``SUM`` at ``(2, 3)`` gives 1.
- ``PROD`` at ``(0, 3)`` gives 3 because changing the first input
  changes the product even when that input starts at zero.
- ``MIN`` and ``MAX`` at ``(2, 2)`` both give 0.5 because the
  derivative is shared equally by the tied ranks.

The nonlinear rules gather rank values and tangents. For example, with
four ranks and 1,000 values per rank, each gathered array carries 4,000
values on every rank. Integer operations such as ``MPI.BAND`` act on
discrete values with zero tangents. Floating-point user-defined
operations, such as a reduction created with ``MPI.Op.Create``, require
a custom derivative rule. Use ``jax.vjp`` for a nonlinear reduction
because its pullback depends on the primal inputs.

Choosing the sum pullback
~~~~~~~~~~~~~~~~~~~~~~~~~

Use the default VJP of ``allreduce(x, MPI.SUM)`` when every rank holds
the same output cotangent for a single replicated loss. For example,
differentiating ``loss = total**2`` on each rank supplies the same
cotangent ``2 * total`` to its local input.

Use ``sum_cotangents=True`` when ranks contribute separate terms to a
global objective. For example, if rank 0 uses ``total`` in its loss and
rank 1 uses ``2 * total``, their cotangents are 1 and 2. The summing VJP
returns 3 on both ranks, the derivative of the sum of those two loss terms
with respect to either input. With this mode and a single replicated
loss, divide each rank's loss by the number of ranks so it counts once.

Point-to-point exchanges and batching
+++++++++++++++++++++++++++++++++++++

Give each receive a fixed source and the tag used by the sender. The
pullback uses that tag to return the cotangent to the original sender.
For example, the following exchange sends from rank 0 to rank 1 with
tag 7. ``MPI.PROC_NULL`` marks the missing neighbor at each end.
``sendrecv`` returns zero for the missing receive on rank 0.

.. code-block:: python

    from mpi4py import MPI
    import jax
    import jax.numpy as jnp
    import mpi4jax

    comm = MPI.COMM_WORLD.Dup()
    rank = comm.Get_rank()
    assert comm.Get_size() == 2
    source = 0 if rank == 1 else MPI.PROC_NULL
    dest = 1 if rank == 0 else MPI.PROC_NULL

    def exchange(x):
        return mpi4jax.sendrecv(
            x, x, source=source, dest=dest, sendtag=7, recvtag=7, comm=comm
        )

    @jax.jit
    def apply_seeds(x, seeds):
        received, pullback = jax.vjp(exchange, x)
        return received, jax.lax.map(lambda seed: pullback(seed)[0], seeds)

    seeds = jnp.array([2.0, 3.0])
    sizes = MPI.COMM_WORLD.allgather(seeds.shape[0])
    if len(set(sizes)) != 1:
        raise ValueError(f"Different seed counts by rank: {sizes}")

    received, grads = apply_seeds(jnp.array(float(rank + 1)), seeds)
    print(f"rank {rank}: received={received}, gradients={grads}")
    # rank 0: received=0.0, gradients=[2. 3.]
    # rank 1: received=1.0, gradients=[0. 0.]

Run this script with ``mpirun -n 2 python sendrecv_grad.py``.
When both tags are omitted, differentiated ``sendrecv`` uses tag 0 in
both directions. Outside AD the omitted receive tag matches any tag.
Supply a receive tag explicitly for an exchange with nonzero send tags.

``jax.vmap`` packs several directions into one MPI transfer. For example,
if a sender batches two tangents for a scalar message, its receiver must
also batch two. Each side needs a mapped argument that carries the batch
size. Use ``jax.lax.map`` as in the example when a rank has no mapped
output cotangent, such as rank 0 in this exchange. It runs one pullback
per seed with the original message shape.

The seed-count check uses the host communicator ``MPI.COMM_WORLD``,
so every rank reports the same mismatch before JAX launches MPI calls
on the duplicate communicator. For a hang, launch the script with
``MPI4JAX_DEBUG=1`` and compare the last MPI calls printed on the ranks
that are waiting. For example, a send of two elements paired with a
receive of one element points to different batch sizes. The log also
shows peers and tags, which helps identify a missing or misrouted
message.
