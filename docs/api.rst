API Reference
=============

Utilities
---------

has_cuda_support
++++++++++++++++

.. autofunction:: mpi4jax.has_cuda_support


Communication primitives
------------------------

allgather
+++++++++

.. autofunction:: mpi4jax.allgather

allreduce
+++++++++

.. autofunction:: mpi4jax.allreduce

For ``MPI.MIN`` and ``MPI.MAX`` in ``allreduce``, ``reduce``, and ``scan``,
the derivative splits evenly among inputs tied at the extremum.

alltoall
++++++++

.. autofunction:: mpi4jax.alltoall

barrier
+++++++

.. autofunction:: mpi4jax.barrier

A barrier in the forward pass adds no barrier to the pullback. Call
``barrier`` explicitly if ranks need to rendezvous after the pullback.

bcast
+++++

.. autofunction:: mpi4jax.bcast

gather
++++++

.. autofunction:: mpi4jax.gather

recv
++++

.. autofunction:: mpi4jax.recv

reduce
++++++

.. autofunction:: mpi4jax.reduce

scan
++++

.. autofunction:: mpi4jax.scan

scatter
+++++++

.. autofunction:: mpi4jax.scatter

send
++++

.. autofunction:: mpi4jax.send

sendrecv
++++++++

.. autofunction:: mpi4jax.sendrecv


Checkpointing
-------------

Checkpointing can save memory when a differentiated simulation does
substantial local work between MPI exchanges. Wrap local compute kernels
in ``jax.checkpoint`` and keep MPI calls outside the checkpointed functions.
