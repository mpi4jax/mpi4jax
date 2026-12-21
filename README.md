<img src="docs/_static/mpi4jax-logo.svg" alt="mpi4jax" width="320">

<!-- readme-content -->

[![JOSS paper](https://joss.theoj.org/papers/10.21105/joss.03419/status.svg)](https://doi.org/10.21105/joss.03419)
[![PyPI version](https://img.shields.io/pypi/v/mpi4jax)](https://pypi.org/project/mpi4jax/)
[![Conda version](https://img.shields.io/conda/vn/conda-forge/mpi4jax.svg)](https://anaconda.org/conda-forge/mpi4jax)
[![Tests](https://github.com/mpi4jax/mpi4jax/workflows/Tests/badge.svg)](https://github.com/mpi4jax/mpi4jax/actions?query=branch%3Amain)
[![Codecov](https://codecov.io/gh/mpi4jax/mpi4jax/branch/main/graph/badge.svg)](https://codecov.io/gh/mpi4jax/mpi4jax)
[![Documentation status](https://readthedocs.org/projects/mpi4jax/badge/?version=latest)](https://mpi4jax.readthedocs.io/en/latest/?badge=latest)

`mpi4jax` brings MPI communication to [JAX](https://docs.jax.dev/) arrays
inside `jax.jit`, with forward- and reverse-mode automatic differentiation
through MPI calls.

## Features

- **Communicate from compiled code.** Use MPI sends, receives, halo exchanges,
  and collectives inside `jax.jit`. See the
  [shallow-water demo](https://mpi4jax.readthedocs.io/en/latest/shallow-water.html)
  for a simple example of a distributed solver.
- **Use accelerator-aware MPI.** With a compatible MPI library and build,
  pass CUDA or Intel XPU buffers directly to MPI.
- **Differentiate through MPI.** Use JAX's forward- and reverse-mode autodiff
  through collectives and point-to-point exchanges.

> [!TIP]
> See [When to use mpi4jax vs. JAX sharding](#when-to-use-mpi4jax-vs-jax-sharding) to choose a communication model.

## Some projects using mpi4jax

- **JAX-AMG** can use mpi4jax to gather rank-local vectors for differentiable
  sparse linear solves across GPUs.
  [Vector gather](https://github.com/jx-wang-s-group/JAX-AMG/blob/92940185b8005c4bc815cbdee01f3b32eca381d1/jaxamg/mpi_utils.py#L19-L46).
- **JERALD** uses mpi4jax to sum training losses across ranks for models that
  generate maps of dark matter, stellar mass, and neutral hydrogen.
  [Training loss reduction](https://github.com/maurorigo/JERALD/blob/96ca2f07c276686f3ecb0111e0abf4b3c457cc95/model.py#L398-L400).
- **Veros** uses mpi4jax to exchange halo cells between subdomains in its JAX
  ocean model.
  [Halo exchange](https://github.com/team-ocean/veros/blob/a33176804f40dc3710ff0e727312c74b73159f78/veros/distributed.py#L297-L326).
- **JAX_QMC** uses mpi4jax reductions to combine results across ranks in
  variational Monte Carlo calculations of light nuclei.
  [Monte Carlo reductions](https://github.com/Nuclear-Physics-with-Machine-Learning/JAX_QMC_Public/blob/c04d7d0d2bd4c0b70a54e67500f7e0e46f521def/jax_qmc/utils/mpi.py#L83-L99).

## Installation

```bash
pip install mpi4jax
```

For conda, use `conda install -c conda-forge mpi4jax`. Run MPI jobs with the
launcher from the same MPI installation that `mpi4py` loads.

The Linux x86-64 wheel includes CUDA support. Intel XPU support requires a
source build. With a compatible MPI library, mpi4jax can pass device buffers
directly. See the [installation guide](https://mpi4jax.readthedocs.io/en/latest/installation.html)
for choosing an MPI library, building from source, and configuring accelerators.

## Example: infer a boundary value across two MPI processes

To calibrate a distributed simulation, you may need to adjust a parameter on
one MPI process using a measurement on another. MPI assigns each process a
number within its communicator, called its **rank**. The goal is to shrink the
residual, the difference between the prediction and the observation. The
gradient tells you how to adjust the parameter.

Here, rank 0 owns the unknown value of the left cell. Rank 1 holds the right
cell value and observes a difference of 3 between the cells. Rank 1 computes
the loss from that residual. Rank 0 uses the gradient of the loss to improve
its estimate.

![MPI process 0 sends its left cell value of 1 to process 1. The gradient of +2 comes back, and process 0 updates its value to 0.](docs/_static/mpi4jax-autodiff.svg)

```python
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
```

Save this as `fit_boundary.py` and run it with two ranks. If your installed
release predates MPI autodiff, run `python -m pip install .` from a checkout
of this repository first.

```console
$ mpirun -n 2 python fit_boundary.py
Gradient 2.0, updated left value 0.0
```

The forward pass sends the left cell value to rank 1. In the backward pass,
rank 0 receives a gradient of 2 even though its local loss is zero. The update
increases the difference from 1 to 2, closer to the target of 3.

Both ranks run `jax.grad` so the backward exchange can complete. Rank 1
passes its differentiated input as the receive template so JAX includes the
receive in the gradient computation. The
[AD guide](https://mpi4jax.readthedocs.io/en/latest/usage.html#automatic-differentiation)
covers how to match communication in both passes. For more operations, see the
[API reference](https://mpi4jax.readthedocs.io/en/latest/api.html).

## When to use mpi4jax vs. JAX sharding

✅ **Choose mpi4jax** when you need explicit control over how ranks communicate.

- Keep the domain decomposition and communicators of an existing MPI application
  while moving its compute kernels into JAX.
- Run different programs on different ranks (MPMD), such as a coordinator and
  its workers, or exchange halos between subdomains with different local shapes.
- Choose your MPI build and runtime options, including CUDA- or Intel XPU-aware
  MPI. See the [MPI installation guide](https://mpi4jax.readthedocs.io/en/latest/installation.html#selecting-the-mpi-distribution).

➡️ **Choose JAX sharding** when devices run the same program on slices of a global
array (SPMD), such as training on batches split across GPUs or updating a regularly
partitioned grid.

- Use a device mesh, a grid of devices with named axes, to lay out arrays and
  define groups for communication. See the [JAX guide to distributed arrays](https://docs.jax.dev/en/latest/parallel.html).
- Let JAX insert collectives, or write them with `jax.shard_map`. For example,
  use `jax.lax.psum` for a sum or `jax.lax.ppermute` for a fixed neighbor
  exchange. See the [JAX guide to manual parallelism](https://docs.jax.dev/en/latest/201/shard-map.html).
- To run XLA's CPU collectives over MPI, set
  `JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi` in a JAX build with MPI support.
  The device mesh still defines which devices communicate. See the
  [JAX CPU collectives setting](https://docs.jax.dev/en/latest/config_options.html#cpu-collectives-implementation).

## Community guidelines

If you have a question or feature request, or want to report a bug, feel free to
[open an issue](https://github.com/mpi4jax/mpi4jax/issues).

We welcome contributions of any kind
[through pull requests](https://github.com/mpi4jax/mpi4jax/pulls). For information
on running our tests, debugging, and contribution guidelines, see the
[developer guide](https://mpi4jax.readthedocs.io/en/latest/developers.html).

## How to cite

If you use `mpi4jax` in your work, please consider citing the following article.

```bibtex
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
```
