.. image:: docs/_static/mpi4jax-logo.svg
   :alt: mpi4jax logo
   :width: 320px

.. |mpi-gradient-diagram| image:: docs/_static/mpi4jax-autodiff.svg
   :alt: Rank 0 sends its left cell value of 1 to rank 1. Rank 1 sends back a
         gradient of +2, which rank 0 uses to update the left cell value to 0.
   :width: 720px

.. readme-content

|JOSS paper| |PyPI Version| |Conda Version| |Tests| |codecov| |Documentation Status|

``mpi4jax`` brings MPI communication to `JAX <https://docs.jax.dev/>`_ arrays
inside ``jax.jit``, with forward- and reverse-mode automatic differentiation
through MPI calls.


Features
--------

* **Communicate from compiled code.** Use MPI sends, receives, halo exchanges,
  and collectives inside ``jax.jit``. See the
  `shallow-water demo <https://mpi4jax.readthedocs.io/en/latest/shallow-water.html>`_
  for a simple example of a distributed solver.
* **Use accelerator-aware MPI.** With a compatible MPI library and build,
  pass CUDA or Intel XPU buffers directly to MPI.
* **Differentiate through MPI.** Use JAX's forward- and reverse-mode autodiff
  through collectives and point-to-point exchanges.

**Choosing a communication model?** See `When to use mpi4jax vs. JAX sharding`_.


Some projects using mpi4jax
---------------------------

* **JAX-AMG** can use mpi4jax to gather rank-local vectors for differentiable
  sparse linear solves across GPUs.
  `Vector gather <https://github.com/jx-wang-s-group/JAX-AMG/blob/92940185b8005c4bc815cbdee01f3b32eca381d1/jaxamg/mpi_utils.py#L19-L46>`__.
* **JERALD** uses mpi4jax to sum training losses across ranks for models that
  generate maps of dark matter, stellar mass, and neutral hydrogen.
  `Training loss reduction <https://github.com/maurorigo/JERALD/blob/96ca2f07c276686f3ecb0111e0abf4b3c457cc95/model.py#L398-L400>`__.
* **Veros** uses mpi4jax to exchange halo cells between subdomains in its JAX
  ocean model.
  `Halo exchange <https://github.com/team-ocean/veros/blob/a33176804f40dc3710ff0e727312c74b73159f78/veros/distributed.py#L297-L326>`__.
* **JAX_QMC** uses mpi4jax reductions to combine results across ranks in
  variational Monte Carlo calculations of light nuclei.
  `Monte Carlo reductions <https://github.com/Nuclear-Physics-with-Machine-Learning/JAX_QMC_Public/blob/c04d7d0d2bd4c0b70a54e67500f7e0e46f521def/jax_qmc/utils/mpi.py#L83-L99>`__.


Installation
------------

.. code:: bash

   pip install mpi4jax

For conda, use ``conda install -c conda-forge mpi4jax``. Run MPI jobs with the
launcher from the same MPI installation that ``mpi4py`` loads.

The Linux x86-64 wheel includes CUDA support. Intel XPU support requires a
source build. With a compatible MPI library, mpi4jax can pass device buffers
directly. See the `installation guide
<https://mpi4jax.readthedocs.io/en/latest/installation.html>`_ for choosing an
MPI library, building from source, and configuring accelerators.


Example: infer a boundary value across two MPI ranks
----------------------------------------------------

To calibrate a distributed simulation, you may need to adjust a parameter on
one rank using a measurement on another. The goal is to shrink the residual,
the difference between the prediction and the observation. The gradient tells
you how to adjust the parameter.

Here, rank 0 owns the unknown value of the left cell. Rank 1 holds the right
cell value and observes a difference of 3 between the cells. Rank 1 computes
the loss from that residual. Rank 0 uses the gradient of the loss to improve
its estimate.

|mpi-gradient-diagram|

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


When to use mpi4jax vs. JAX sharding
------------------------------------

Choose mpi4jax when your application needs MPI-level control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **Port an existing MPI application.** Keep its domain decomposition and
   communicators while moving compute kernels and their communication into JAX.
2. **Give different ranks different jobs.** A coordinator and its workers can
   run separately jitted functions, a multiple-program, multiple-data (MPMD)
   setup. You can also exchange halos between subdomains with different local
   shapes. Select peers and tags directly and match the calls across ranks.
3. **Use your cluster's MPI stack.** Select the MPI installation and runtime
   options you need, for example to use CUDA- or Intel XPU-aware MPI. See the
   `MPI installation guide <https://mpi4jax.readthedocs.io/en/latest/installation.html#selecting-the-mpi-distribution>`_.

Choose JAX sharding for one program across devices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use JAX sharding when your devices run the same program on different pieces
of a global array, for example a simulation on a regularly tiled grid or a
training step on batches split across GPUs. This is the single-program,
multiple-data (SPMD) model. A device mesh is a grid of devices with named axes
that JAX uses to lay out arrays and define groups for communication. See the
`JAX guide to distributed arrays <https://docs.jax.dev/en/latest/parallel.html>`_.

JAX can insert collectives for sharded arrays. With ``jax.shard_map``, you can
also write them explicitly, for example with ``jax.lax.psum`` for a sum across
an axis or ``jax.lax.ppermute`` for a fixed neighbor exchange. See the
`JAX guide to manual parallelism <https://docs.jax.dev/en/latest/201/shard-map.html>`_.

On CPU, JAX supports ``JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi`` to run XLA's
collectives over MPI in builds with MPI support. The program still uses
the device mesh to define communication. See the
`JAX CPU collectives setting <https://docs.jax.dev/en/latest/config_options.html#cpu-collectives-implementation>`_.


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
