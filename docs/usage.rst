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

Apply the same JAX transform on all participating ranks. Each rank's function
takes its local input and returns its local output. A JVP exchanges local
input tangents in the forward pass. A VJP exchanges local output cotangents
in the reverse pass. All ranks must trace matching communication calls,
including ranks with a numerically zero tangent or cotangent. Where one
rank supplies a shape-only buffer, such as for ``recv`` or non-root
``scatter``, pass it as a differentiated argument to keep the corresponding
communication in the trace.

``allgather``, ``alltoall``, ``bcast``, ``gather``, and ``scatter`` have
linear derivative rules. The rules for ``gather`` and ``reduce`` include
their pass-through output on non-root ranks. ``barrier`` executes in the
primal pass and carries no differential data.

``allreduce``, ``reduce``, and ``scan`` support AD for ``MPI.SUM``,
``MPI.PROD``, ``MPI.MIN``, and ``MPI.MAX``. Product derivatives account
for zero-valued factors. At a tied minimum or maximum, the derivative is
split equally among the tied ranks in the reduction. Differentiating a
nonlinear reduction gathers rank values, so its temporary storage grows
with communicator size. MPI user-defined operations have no automatic
derivative rule.

For compatibility, the default VJP of ``allreduce(x, MPI.SUM)`` passes
through each rank's output cotangent. Use ``sum_cotangents=True`` when the
transpose should sum the cotangents across ranks. For a replicated scalar
loss, this means supplying cotangents that sum to one, such as ``1 / nproc``
on each rank.

Differentiated ``send``, ``recv``, and ``sendrecv`` require fixed source
ranks and matching tags on each message. For ``sendrecv`` with both tags
omitted, the differentiated exchange uses tag 0 in both directions. Use
an explicit receive tag when sending with a nonzero tag. The natural
reverse route swaps the source and destination and sends the received
cotangent back using the original tag. ``MPI.PROC_NULL`` can be used for
a missing neighbor.

Batching a derivative with ``jax.vmap`` requires the same batch size on
both sides of an exchange and a mapped argument that carries that size
on each rank. Use ``jax.lax.map`` to apply a series of JVPs or pullbacks
when a rank has no mapped output cotangent, such as a send-only rank.
