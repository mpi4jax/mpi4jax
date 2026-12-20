Troubleshooting
===============

.. _debugging-a-hang:

Debugging a hang
----------------

mpi4jax warns once on standard error when a blocking call is still waiting
after 60 seconds. The warning identifies the MPI operation, world rank,
communicator rank, and any relevant peers, tags, roots, or item counts.
A slow rank can trigger the warning even if the call eventually completes.
Set ``MPI4JAX_WARN_AFTER`` to change the threshold in seconds, including
fractional seconds, or set it to ``0`` to disable the warning.

To find the last MPI call on each rank, set ``MPI4JAX_DEBUG=1``
when launching the job to log when each mpi4jax call starts and finishes.
For example, to trace the :ref:`two-rank stencil <two-rank-ad-example>`,
run this command.

.. code-block:: console

    $ MPI4JAX_DEBUG=1 mpirun -n 2 python stencil_grad.py

If you replace ``x`` with a constant receive template in that example,
the output can stop here.

.. code-block:: text

    r0 | taeIwqPs | MPI_Send -> 1 (tag 7, 1 items)
    r0 | taeIwqPs | MPI_Send done with code 0 (9.00e-06s)
    r0 | rsQkUrU9 | MPI_Recv <- 1 (tag 7, 1 items)
    r1 | sNQI6nIX | MPI_Recv <- 0 (tag 7, 1 items)
    r1 | sNQI6nIX | MPI_Recv done with code 0 (1.20e-05s)
    rank 1: difference=1.0, derivative=1.0

Match each start to a completion by rank and call ID. The forward send
from rank 0 and receive on rank 1 both completed. Rank 0's receive
``rsQkUrU9`` is still waiting for a backward message from rank 1. See
:ref:`ad-matching-mpi-calls` for the template that keeps that send in the
backward pass.

* **Point-to-point calls.** Compare the communicator, peers, tags, and
  message sizes of the send and receive. Check the buffer dtypes in the
  code. With ``jax.vmap``, both sides must use the same batch size.
* **Collectives.** Check that every rank in the communicator enters the
  same collectives in the same order, with consistent roots and
  compatible buffer sizes and dtypes.
* **A call never starts.** If the hang only occurs under a JAX transform,
  try the forward function on its own first. Use ``jax.make_jaxpr`` on the
  transformed function on each rank to inspect which calls JAX stages
  without executing them.

JAX can dispatch work asynchronously. If the Python line that stalls
seems unrelated to MPI, add ``jax.effects_barrier()`` on each rank after
the suspect code to wait for pending effects there.
