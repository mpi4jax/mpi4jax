🔪 The Sharp Bits 🔪
====================

Read ahead for some pitfalls, counter-intuitive behavior, and sharp edges that we had to introduce in order to make this work.

No in-place operations in JAX
-----------------------------

JAX arrays are immutable, which means that functions cannot modify their input arguments. Therefore, unlike in ``mpi4py``, operations like :func:`mpi4jax.recv` use their first argument only to determine the correct shape and dtype of the output, but do not populate it with data.

This means that you *cannot* do:

.. code:: python

    # DO NOT DO THIS
    recv_arr = jnp.zeros((10, 10))
    mpi4jax.recv(recv_arr, comm=comm)
    # recv_arr still only contains 0

Instead, you need to use the returned array from :func:`mpi4jax.recv`:

.. code:: python

    # INSTEAD, DO THIS
    recv_arr = jnp.zeros((10, 10))
    recv_arr = mpi4jax.recv(recv_arr, comm=comm)

Typed random keys
-----------------

Operations that move data, such as :func:`mpi4jax.bcast` and
:func:`mpi4jax.allgather`, preserve the dtype of keys created by
``jax.random.key``. Use the same key implementation on every participating
rank. MPI reductions require numeric arrays.

.. _gpu-usage:

Using CUDA MPI
--------------

When JAX and mpi4jax have CUDA support, mpi4jax asks the running MPI library
whether it accepts CUDA buffers. If the library reports support, mpi4jax passes
GPU buffers directly to MPI. Otherwise, it stages data through host memory.

Set ``MPI4JAX_USE_CUDA_MPI=0`` to force host staging. If your MPI library supports
CUDA buffers and does not expose a capability query, set
``MPI4JAX_USE_CUDA_MPI=1`` to pass device buffers directly.

To see which MPI library mpi4py loaded and which CUDA buffer mode mpi4jax would
select, run this command in the same environment as your MPI job.

.. code:: bash

   python -m mpi4jax.diagnostics

The report includes the MPI library's CUDA, HIP, and Level Zero capabilities.
``unknown`` means the diagnostic could not get a result from the library.
The command queries capabilities without transferring GPU buffers.

If Intel MPI reports a CUDA IPC error such as ``cuIpcGetMemHandle``, set
``I_MPI_OFFLOAD_IPC=0`` before launching MPI. This disables Intel MPI's
intra-node GPU IPC transport.

.. _xpu-usage:

Using Intel XPU aware MPI
~~~~~~~~~~~~~~~~~~~~~~~~~

``mpi4jax`` is able to communicate data directly from and to Intel GPU/XPU
memory. :doc:`This requires that JAX and mpi4jax are built with Intel GPU/XPU
support <installation>`, and an MPI library that can work with Intel GPU/XPU
memory directly.

Currently, we cannot detect whether MPI is XPU/GPU aware. Therefore, by
default, ``mpi4jax`` will not read directly from XPU/GPU memory, but
instead copy to the CPU and back.

If you are certain that the underlying MPI library is XPU/GPU aware, you
can set the following environment variable:

.. code:: bash

   $ export MPI4JAX_USE_SYCL_MPI=1

Data will then be copied directly from XPU to XPU. Some MPI libraries
need GPU support to be enabled explicitly; for example, Intel MPI handles
device buffers only if enabled through ``I_MPI_OFFLOAD`` (see the
`Intel MPI documentation <https://www.intel.com/content/www/us/en/docs/mpi-library/developer-reference-linux/2021-8/gpu-support.html>`__).
If your MPI library cannot work with Intel GPU/XPU buffers, you will
receive a segmentation fault when trying to access GPU/XPU memory.

Using ``mpi4jax`` *and* ``mpi4py``
----------------------------------

.. warning::

    Do not use ``mpi4jax`` and ``mpi4py`` with the same communicator!

Consider the following example, where one process sends some Python data via ``mpi4py`` and JAX data via ``mpi4jax``, and the other process receives it:

.. code:: python

    # DO NOT DO THIS
    import numpy as np
    import jax.numpy as jnp

    from mpi4py import MPI
    import mpi4jax

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    arr_np = np.random.rand(10, 10)
    arr_jax = jnp.zeros((10, 10))

    if rank == 0:
        mpi4jax.send(arr_jax, comm=comm)
        comm.send(arr_np)
    else:
        arr_jax = mpi4jax.recv(arr_jax, comm=comm)
        arr = comm.recv(arr_np)

Because everything is lazily executed in JAX, we cannot rely on a particular execution order. Specifically, we don't know whether the function ``mpi4jax.send`` wille be executed before or after the ``comm.send`` call. In the worst case, this creates a deadlock.

The simplest solution is therefore to stick to *either* ``mpi4py`` *or* ``mpi4jax``. But if you have to use both, make sure that they use different communicators:


.. code:: python

    # INSTEAD, DO THIS
    import numpy as np
    import jax.numpy as jnp

    from mpi4py import MPI
    import mpi4jax

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    # create a new communicator for mpi4jax
    comm_jax = comm.Clone()

    arr_np = np.random.rand(10, 10)
    arr_jax = jnp.zeros((10, 10))

    if rank == 0:
        mpi4jax.send(arr_jax, comm=comm_jax)
        comm.send(arr_np)
    else:
        arr_jax = mpi4jax.recv(arr_jax, comm=comm_jax)
        arr = comm.recv(arr_np)

    comm_jax.Free()


Automatic differentiation
-------------------------

The backward pass can introduce MPI messages of its own. For a reduction,
the gradient also depends on how the ranks' losses make up the objective.

.. _ad-matching-mpi-calls:

Missing derivative messages
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A forward exchange can complete even if JAX skips part of the backward
exchange. In the :ref:`two-rank AD example <two-rank-ad-example>`, a
constant receive template can make rank 1's receive appear independent
of the differentiated inputs. Rank 0 then waits for a cotangent that
rank 1 never sends. Pass ``x`` as the template on rank 1 to keep the
exchange in the trace.

.. code-block:: diff

    - return 2 * mpi4jax.recv(jnp.zeros_like(x), source=0, tag=7, comm=comm)
    + return 2 * mpi4jax.recv(x, source=0, tag=7, comm=comm)

An MPI call that needs a derivative exchange must depend on a
differentiated input on that rank. This applies to ``jax.grad`` and
``jax.jvp``, including shape-only inputs such as a non-root
``scatter`` buffer. Run the differentiated function on every participating
rank and call any communicating pullback the same number of times,
even on ranks that supply zero cotangents.

If an exchange needs constant buffers, wrap it in ``jax.custom_vjp`` and
write the backward communication explicitly. On each participating rank,
pass a differentiated input to the wrapper and use its result in the
differentiated computation.

If AD introduces a hang, run the function without AD first, then
:ref:`compare the MPI calls <debugging-a-hang>` in the failing run.

.. _ad-sum-cotangents:

Summing cotangents across ranks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An ``MPI.SUM`` allreduce gives every rank the same total. Each rank can
then use that total in its own loss. Run this example on two ranks to see
how ``sum_cotangents`` changes the gradient.

.. code-block:: python

    from mpi4py import MPI
    import jax
    import mpi4jax

    comm = MPI.COMM_WORLD.Dup()
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def local_loss(x, sum_cotangents=False):
        total = mpi4jax.allreduce(x, MPI.SUM, comm=comm, sum_cotangents=sum_cotangents)
        return (rank + 1) * total

    x = float(rank + 1)
    local = jax.grad(local_loss)(x)
    combined = jax.grad(local_loss)(x, sum_cotangents=True)
    print(f"rank {rank}: default={local}, summed={combined}")
    # rank 0: default=1.0, summed=3.0
    # rank 1: default=2.0, summed=3.0

The default passes through each rank's cotangent. If every rank computes
the same loss from ``total``, such as ``total**2``, that gives the gradient
of one copy. In this example the two losses sum to ``3 * total``, so
``sum_cotangents=True`` gives the global derivative of 3 on both ranks.

Nonlinear ``allreduce`` rules already sum contributions from all ranks.
If you use a summing pullback for a replicated loss, divide the loss on
each rank by the communicator size to count it once.


.. _debugging-a-hang:

Debugging a hang
----------------

JAX dispatches work asynchronously, so the Python line where a program
stalls may be waiting on an earlier MPI call.

Call ``jax.effects_barrier()`` on each rank after a suspect operation to
wait for pending JAX effects. Rerun with ``MPI4JAX_DEBUG=1`` to log when
each MPI call starts and finishes. For example, run the
:ref:`two-rank send and receive example <example_2>` with logging enabled.

.. code-block:: console

    $ MPI4JAX_DEBUG=1 mpirun -n 2 python mpi4jax-example-2.py
    r0 | rUyQ2Kyh | MPI_Send -> 1 (tag 0, 9 items)
    r0 | rUyQ2Kyh | MPI_Send done with code 0 (2.83e-04s)
    ...

Look for a start line without a completion with the same rank and ID.
For a send and receive, check the peers, tags, message sizes, and dtypes.
A count mismatch under ``jax.vmap`` can mean only one side batched the call.
For collectives, compare their order on each communicator.

If an expected call never starts, inspect ``jax.make_jaxpr(foo)(a)`` on
each rank to see which calls JAX staged without running them.
