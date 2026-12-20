.. image:: docs/_static/mpi4jax-logo.svg
   :alt: mpi4jax logo
   :width: 320px

.. readme-content

|JOSS paper| |PyPI Version| |Conda Version| |Tests| |codecov| |Documentation Status|

``mpi4jax`` brings MPI communication to `JAX <https://docs.jax.dev/>`_ arrays
inside ``jax.jit``, with forward- and reverse-mode automatic differentiation
through MPI calls.


What you can build
------------------

* **Differentiable MPI solvers.** Fit model parameters or boundary conditions
  from observations by differentiating through exchanges between ranks. The
  two-rank example below fits a boundary value with one gradient step.
* **Distributed simulations.** Split a grid across MPI ranks and exchange halo
  cells inside a jitted time step. The `shallow-water demo
  <https://mpi4jax.readthedocs.io/en/latest/shallow-water.html>`_ shows a full
  solver and an animation of its output.


Projects using mpi4jax
----------------------

* **JAX-AMG** can use mpi4jax to gather rank-local vectors for differentiable
  sparse linear solves across GPUs.
  `Vector gather <https://github.com/jx-wang-s-group/JAX-AMG/blob/main/jaxamg/mpi_utils.py>`__.
* **JERALD** uses mpi4jax to sum training losses across ranks for models that
  generate maps of dark matter, stellar mass, and neutral hydrogen.
  `Training loss reduction <https://github.com/maurorigo/JERALD/blob/main/model.py>`__.
* **Veros** uses mpi4jax to exchange halo cells between subdomains in its JAX
  ocean model.
  `Halo exchange <https://github.com/team-ocean/veros/blob/main/veros/distributed.py>`__.
* **JAX_QMC** uses mpi4jax reductions to combine results across ranks in
  variational Monte Carlo calculations of light nuclei.
  `Monte Carlo reductions <https://github.com/Nuclear-Physics-with-Machine-Learning/JAX_QMC_Public/blob/main/jax_qmc/utils/mpi.py>`__.


Installation
------------

.. code:: bash

   pip install mpi4jax

For conda, use ``conda install -c conda-forge mpi4jax``. Run MPI jobs with the
launcher from the same MPI installation that ``mpi4py`` loads.

The Linux x86-64 wheel includes CUDA support. With CUDA-aware MPI, mpi4jax can
pass GPU buffers directly to MPI. See the `installation guide
<https://mpi4jax.readthedocs.io/en/latest/installation.html>`_ for choosing an
MPI library, building from source, and configuring accelerators.


Fit a boundary value across MPI ranks
-------------------------------------

Two ranks each hold one cell value. Rank 1 measures the difference between its
cell and rank 0's cell, then compares it with a target of 3. Rank 0 uses the
gradient from that loss to update its own value.

.. code:: python

   import jax
   import jax.numpy as jnp
   from mpi4py import MPI

   import mpi4jax

   comm = MPI.COMM_WORLD
   if comm.Get_size() != 2:
       raise SystemExit("Run this example with two MPI ranks.")
   rank = comm.Get_rank()

   def loss(value):
       if rank == 0:
           mpi4jax.send(value, dest=1, tag=0, comm=comm)
           return jnp.zeros_like(value)
       left = mpi4jax.recv(value, source=0, tag=0, comm=comm)
       difference = value - left
       return 0.5 * (difference - 3.0) ** 2

   value = jnp.array(float(rank + 1))
   gradient = jax.jit(jax.grad(loss))(value).block_until_ready()
   if rank == 0:
       updated = value - 0.5 * gradient
       print(f"Gradient {gradient:.1f}, updated left value {updated:.1f}")

Save this as ``fit_boundary.py`` and run it with two ranks. If your installed
release predates MPI autodiff, run ``python -m pip install .`` from a checkout
of this repository first.

.. code:: console

   $ mpirun -n 2 python fit_boundary.py
   Gradient 2.0, updated left value 0.0

The forward pass sends the left cell value to rank 1. In the backward pass,
rank 0 receives a gradient of 2 even though its local loss is zero. The update
increases the difference from 1 to 2, closer to the target of 3.

Both ranks run ``jax.grad`` so the backward exchange can complete. Rank 1
passes its differentiated input as the receive template so JAX includes the
receive in the gradient computation. The
`AD guide <https://mpi4jax.readthedocs.io/en/latest/usage.html#automatic-differentiation>`_
covers how to match communication in both passes. For more operations, see the
`API reference <https://mpi4jax.readthedocs.io/en/latest/api.html>`_.


When to use mpi4jax
-------------------

* **Use mpi4jax for an MPI decomposition.** Each rank can run its own jitted
  code on local arrays, call collectives on ``mpi4py`` subcommunicators, and
  exchange tagged messages with specific peers. Your application matches the
  sends and receives and orders the collectives.
* **Use JAX collectives for a device mesh.** JAX can insert collectives for
  sharded arrays. With ``jax.shard_map``, you can also write them explicitly,
  such as ``jax.lax.psum`` for a sum across a mesh axis or ``jax.lax.ppermute``
  for a fixed neighbor exchange. See the `JAX guide to manual parallelism
  <https://docs.jax.dev/en/latest/201/shard-map.html>`_.
* **Use XLA's MPI backend to run JAX collectives over MPI on CPU.** Set
  ``JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi`` in a JAX build with MPI support.
  The program still uses the device-mesh model. See the `JAX CPU collectives
  setting <https://docs.jax.dev/en/latest/config_options.html#cpu-collectives-implementation>`_.


Community guidelines
--------------------

If you have a question or feature request, or want to report a bug, feel free to `open an issue <https://github.com/mpi4jax/mpi4jax/issues>`_.

We welcome contributions of any kind `through pull requests <https://github.com/mpi4jax/mpi4jax/pulls>`_. For information on running our tests, debugging, and contribution guidelines please `refer to the corresponding documentation page <https://mpi4jax.readthedocs.org/en/latest/developers.html>`_.

How to cite
-----------

If you use ``mpi4jax`` in your work, please consider citing the following article:

::

  @article{mpi4jax,
    doi = {10.21105/joss.03419},
    url = {https://doi.org/10.21105/joss.03419},
    year = {2021},
    publisher = {The Open Journal},
    volume = {6},
    number = {65},
    pages = {3419},
    author = {Dion Häfner and Filippo Vicentini},
    title = {mpi4jax: Zero-copy MPI communication of JAX arrays},
    journal = {Journal of Open Source Software}
  }

.. |Tests| image:: https://github.com/mpi4jax/mpi4jax/workflows/Tests/badge.svg
   :target: https://github.com/mpi4jax/mpi4jax/actions?query=branch%3Amain
.. |codecov| image:: https://codecov.io/gh/mpi4jax/mpi4jax/branch/main/graph/badge.svg
   :target: https://codecov.io/gh/mpi4jax/mpi4jax
.. |PyPI Version| image:: https://img.shields.io/pypi/v/mpi4jax
   :target: https://pypi.org/project/mpi4jax/
.. |Conda Version| image:: https://img.shields.io/conda/vn/conda-forge/mpi4jax.svg
   :target: https://anaconda.org/conda-forge/mpi4jax
.. |Documentation Status| image:: https://readthedocs.org/projects/mpi4jax/badge/?version=latest
   :target: https://mpi4jax.readthedocs.io/en/latest/?badge=latest
.. |JOSS paper| image:: https://joss.theoj.org/papers/10.21105/joss.03419/status.svg
   :target: https://doi.org/10.21105/joss.03419
