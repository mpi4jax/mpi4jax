"""AD helpers for ordered MPI operations."""

import jax
import jax.numpy as jnp
from jax.interpreters import ad, batching
from mpi4py import MPI


def register_linear(primitive, transpose):
    """Keep the transpose communication even for a symbolic zero cotangent."""

    def jvp(primals, tangents, **params):
        return (
            primitive.bind(*primals, **params),
            primitive.bind(*map(ad.instantiate_zeros, tangents), **params),
        )

    ad.primitive_jvps[primitive] = jvp
    ad.primitive_transposes[primitive] = transpose


def aval(value):
    return value.aval if ad.is_undefined_primal(value) else jax.typeof(value)


def zeros(value):
    spec = aval(value)
    return jnp.zeros(spec.shape, spec.dtype)


def buffer_tangent(x, tangent):
    # MPI still needs a buffer of the original dtype for a discrete message.
    return ad.instantiate_zeros(tangent) if is_inexact(x) else zeros(x)


def is_inexact(x):
    return jnp.issubdtype(aval(x).dtype, jnp.inexact)


def nonlinear_reduction_tangent(
    op, x, tangent, comm, *, prefix=None, rank=None, root=None
):
    """Differentiate the same reduction over the participating ranks' values."""
    from .allgather import allgather

    if op == MPI.PROD:
        reduction = jnp.prod
    elif op == MPI.MAX:
        reduction = jnp.max
    elif op == MPI.MIN:
        reduction = jnp.min
    else:
        raise NotImplementedError(
            "MPI reduction AD supports MPI.SUM, MPI.PROD, MPI.MAX, and MPI.MIN"
        )

    def local_result(values):
        reduced = reduction(values[:prefix], axis=0)
        if root is None:
            return reduced
        # Both branches participate in AD even on ranks with a local result.
        return jnp.where(rank == root, reduced, values[rank])

    values = allgather(x, comm=comm)
    tangents = allgather(ad.instantiate_zeros(tangent), comm=comm)
    return jax.jvp(local_result, (values,), (tangents,))[1]


def register_elementwise_batcher(primitive):
    def batch(args, axes, **params):
        (x,) = args
        (axis,) = axes
        result = primitive.bind(jnp.moveaxis(x, axis, 0), **params)
        return result, () if primitive.multiple_results else 0

    batching.primitive_batchers[primitive] = batch
