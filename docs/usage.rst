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

Check the communication schedule for each pass. Apply the same JAX
transform on all participating ranks and call its pullback the same
number of times when it communicates. Point-to-point calls need matching
peers and tags. Ranks in a collective need to issue the same collectives
in the same order on their communicator.

In this two-rank example, the forward pass sends the value from rank 0
to rank 1. The backward pass sends its cotangent from rank 1 to rank 0.
Rank 1 passes its differentiated argument ``x`` to ``recv`` as a template
with the required shape and dtype. MPI ignores the template's contents.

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

Run this script with ``mpirun -n 2 python send_grad.py``. To reason about
changes to this example, follow the value in the forward pass and the
cotangent in the backward pass.

- **Matching calls.** Rank 0 can return a constant local loss. Its
  ``send(x, ...)`` still participates in AD, so it receives the
  derivative of rank 1's loss. An explicit zero seed passed to an
  already-traced pullback is also fine. The matching call carries zero.
- **Missing derivative call.** Changing rank 1's template to
  ``jnp.zeros_like(x)`` or ``jax.lax.stop_gradient(x)`` removes its
  dependency on the differentiated argument. The forward receive still
  runs. JAX skips its derivative rule, so rank 0's backward receive has
  no matching send. The same issue can arise with a shape-only buffer
  on a non-root ``scatter`` rank.
- **Missing or mismatched calls across ranks.** Running a communicating
  pullback only on rank 0 leaves its peers out of the backward pass.
  Calling it twice on one rank and once on another leaves the second
  call unmatched. The same applies to a backward collective if one rank
  skips it or reaches a different collective first.

JAX builds the derivative program from each rank's local argument
dependencies. Dead-code elimination runs on calls that have already
been staged. The forward MPI call is an ordered effect, so it is kept
when its result is unused. A dead-code elimination rule cannot restore
a derivative call that AD skipped. If the receive template must be
constant, you can define a ``jax.custom_vjp`` for the enclosing function.
Pass that function a differentiated argument on each participating rank
and explicitly match the MPI calls in its backward rule.

Debugging a hang
~~~~~~~~~~~~~~~~

#. Run the forward function alone and wait for it to finish with
   ``jax.effects_barrier()`` on each rank. If it hangs, check the forward
   schedule first. If it finishes, repeat with the differentiated function.
#. Run with ``MPI4JAX_DEBUG=1`` and compare MPI calls across ranks. A call
   that starts without a matching completion is a place to look.

   .. code-block:: bash

       MPI4JAX_DEBUG=1 mpirun -n 2 python send_grad.py

   In this example, rank 0 waiting in ``MPI_Recv`` from rank 1 with tag 7
   is waiting for the cotangent. More generally, check peers and tags,
   then compare message sizes and dtypes. A send of two items paired
   with a receive of one can indicate different batch sizes. For
   collectives, check the order and communicator.
#. If a call is missing, inspect the staged program on each rank without
   executing it. For the example above, print
   ``jax.make_jaxpr(jax.grad(loss))(jnp.array(1.0))``. Rank 0 should show
   ``send_mpi`` followed by ``recv_mpi``, and rank 1 should show the
   reverse. A constant template on rank 1 leaves only ``recv_mpi`` there.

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
on the duplicate communicator.
