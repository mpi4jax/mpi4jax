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


.. _ad-matching-mpi-calls:

MPI calls can hang
------------------

MPI can wait indefinitely when a rank never posts a matching operation.
A common cause is a collective that some ranks skip or a receive whose
sender never posts a matching message. The same can happen in the
backward pass even when the forward pass works.

In the :ref:`two-rank stencil example <two-rank-ad-example>`, a constant
receive template makes the receive independent of the differentiated
input. Rank 1 can compute its local derivative while rank 0 waits for a
message that rank 1 never sends.

.. code:: python

    # DO NOT DO THIS
    left = mpi4jax.recv(jnp.zeros_like(x), source=0, tag=7, comm=comm)

Pass the local differentiated input as the template. The receive uses
its shape and dtype, so rank 1 still receives rank 0's value.

.. code:: python

    # INSTEAD, DO THIS
    left = mpi4jax.recv(x, source=0, tag=7, comm=comm)

The same applies to the receive template on non-root ranks in
:func:`~mpi4jax.scatter`. Run the transform on every participating rank.
If you call a communicating pullback from ``jax.vjp`` directly, call it
the same number of times on each rank, even on ranks with zero cotangents.

See :ref:`debugging-a-hang` for how to find the call that is waiting.


.. _ad-sum-cotangents:

Sum allreduce gradients can miss contributions from other ranks
---------------------------------------------------------------

With :func:`~mpi4jax.allreduce` and ``MPI.SUM``, each rank gets the same
total ``S``. If all ranks compute the same objective, such as ``S**2``,
the default backward pass gives the derivative of one copy. Each rank
already has the same output derivative ``2 * S``.

If rank 0 contributes ``S`` and rank 1 contributes ``2 * S`` to an
objective, the derivative of their sum is 3 with respect to either
rank's input. Set ``sum_cotangents=True`` to add both contributions in the
backward pass.

.. code:: python

    from mpi4py import MPI
    import jax
    import mpi4jax

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2

    def local_term(x, sum_cotangents=False):
        total = mpi4jax.allreduce(x, MPI.SUM, comm=comm, sum_cotangents=sum_cotangents)
        return (rank + 1) * total

    x = float(rank + 1)
    # DO NOT DO THIS for the sum of rank-local terms
    local = jax.grad(local_term)(x)
    # INSTEAD, DO THIS
    combined = jax.grad(local_term)(x, sum_cotangents=True)
    print(f"rank {rank}: default={local}, summed={combined}")

Save this as ``allreduce_grad.py`` and run it with two ranks.

.. code-block:: console

    $ mpirun -n 2 python allreduce_grad.py
    rank 0: default=1.0, summed=3.0
    rank 1: default=2.0, summed=3.0

This option applies to ``allreduce`` with ``MPI.SUM``. With
:func:`~mpi4jax.reduce`, the reduced result is on the root and its
derivative is propagated to every input automatically. If you use an
allreduce that already sums cotangents, such as ``allreduce`` with
``MPI.MAX``, divide a replicated objective by the communicator size to
count it once.
