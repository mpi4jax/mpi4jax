# API Reference

## Utilities

### has_cuda_support

```{eval-rst}
.. autofunction:: mpi4jax.has_cuda_support
```

## Communication primitives

### allgather

```{eval-rst}
.. autofunction:: mpi4jax.allgather
```

### allreduce

```{eval-rst}
.. autofunction:: mpi4jax.allreduce
```

See {ref}`ad-sum-cotangents` for an example of when to set
`sum_cotangents=True`.

For `MPI.MIN` and `MPI.MAX` in `allreduce`, `reduce`, and `scan`,
the derivative splits evenly among inputs tied at the extremum.

### alltoall

```{eval-rst}
.. autofunction:: mpi4jax.alltoall
```

### barrier

```{eval-rst}
.. autofunction:: mpi4jax.barrier
```

A barrier in the forward pass adds no barrier to the pullback. Call
`barrier` explicitly if ranks need to rendezvous after the pullback.

### bcast

```{eval-rst}
.. autofunction:: mpi4jax.bcast
```

### gather

```{eval-rst}
.. autofunction:: mpi4jax.gather
```

### recv

```{eval-rst}
.. autofunction:: mpi4jax.recv
```

### reduce

```{eval-rst}
.. autofunction:: mpi4jax.reduce
```

### scan

```{eval-rst}
.. autofunction:: mpi4jax.scan
```

### scatter

```{eval-rst}
.. autofunction:: mpi4jax.scatter
```

### send

```{eval-rst}
.. autofunction:: mpi4jax.send
```

### sendrecv

```{eval-rst}
.. autofunction:: mpi4jax.sendrecv
```
