"""AD helpers for ordered MPI operations."""

from contextvars import ContextVar

import jax
import jax.numpy as jnp
from jax.interpreters import ad, batching
from mpi4py import MPI

from ..utils import unpack_hashable


stage_tangent_effect = ContextVar("mpi_tangent_effect", default=None)


def tangent_bind(primitive, *args, **params):
    stage = stage_tangent_effect.get()
    if stage is None:
        return primitive.bind(*args, **params)
    return stage(primitive, *args, **params)


def register_linear(primitive, transpose):
    """Apply the same linear primitive to primals and tangents."""

    def jvp(primals, tangents, **params):
        return (
            primitive.bind(*primals, **params),
            tangent_bind(primitive, *map(ad.instantiate_zeros, tangents), **params),
        )

    ad.primitive_jvps[primitive] = jvp
    ad.primitive_transposes[primitive] = transpose


def aval(value):
    return value.aval if ad.is_undefined_primal(value) else jax.typeof(value)


def zeros(value):
    spec = aval(value)
    return jnp.zeros(spec.shape, spec.dtype)


def buffer_tangent(x, tangent):
    # Discrete MPI buffers keep their original dtype during AD.
    return ad.instantiate_zeros(tangent) if is_inexact(x) else zeros(x)


def is_inexact(x):
    return jnp.issubdtype(aval(x).dtype, jnp.inexact)


def nonlinear_reduction_tangent(op, x, tangent, comm, *, prefix=None, root=None):
    """Differentiate a reduction over gathered rank values."""
    from .allgather import allgather, mpi_allgather_p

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
        # Non-root ranks must still trace the reduction tangent.
        rank = unpack_hashable(comm).Get_rank()
        return jnp.where(rank == root, reduced, values[rank])

    values = allgather(x, comm=comm)
    tangents = tangent_bind(mpi_allgather_p, ad.instantiate_zeros(tangent), comm=comm)
    return jax.jvp(local_result, (values,), (tangents,))[1]


def register_leading_axis_batcher(primitive):
    def batch(args, axes, **params):
        (x,) = args
        (axis,) = axes
        result = primitive.bind(jnp.moveaxis(x, axis, 0), **params)
        return result, () if primitive.multiple_results else 0

    batching.primitive_batchers[primitive] = batch
