import numpy as _np
from mpi4py import MPI as _MPI

from jax.ffi import ffi_lowering
from jax.interpreters import ad, batching
from jax.core import ShapedArray

from mpi4jax._src.utils import (
    HashableMPIType,
    default_primitive_impl,
    to_dtype_handle,
    to_mpi_handle,
    unpack_hashable,
    wrap_as_hashable,
    ordered_effect,
    NOTSET,
    raise_if_token_is_set,
)
from mpi4jax._src.jax_compat import (
    abstract_token,
    register_lowering,
    get_token_effect,
    set_token_effect,
    Primitive,
)
from mpi4jax._src.decorators import (
    translation_rule_cpu,
    translation_rule_cuda,
    translation_rule_xpu,
)
from mpi4jax._src.validation import enforce_types
from mpi4jax._src.utils import get_default_comm

from ._ad import nonlinear_reduction_tangent


# The Jax primitive
mpi_allreduce_p = Primitive("allreduce_mpi")  # Create the primitive
mpi_allreduce_impl = default_primitive_impl(mpi_allreduce_p)


# This function applies the primitive to an AST
@enforce_types(
    op=(_MPI.Op, HashableMPIType),
    comm=(type(None), _MPI.Intracomm, HashableMPIType),
)
def allreduce(x, op, *, comm=None, token=NOTSET, sum_cotangents=False):
    """Perform an allreduce operation.

    .. note::

       This primitive can be differentiated via :func:`jax.grad` and related functions
       for ``MPI.SUM``, ``MPI.PROD``, ``MPI.MIN``, and ``MPI.MAX``.

    Arguments:
        x: Array or scalar input.
        op (mpi4py.MPI.Op): The reduction operator (e.g :obj:`mpi4py.MPI.SUM`).
        comm (mpi4py.MPI.Comm): The MPI communicator to use (defaults to
            a clone of :obj:`COMM_WORLD`).
        sum_cotangents (bool): For ``MPI.SUM``, sum the output cotangents over
            ranks in reverse mode. The default preserves the local
            cotangent on each rank.

    Returns:
        DeviceArray: Result of the allreduce operation.

    """
    raise_if_token_is_set(token)

    if comm is None:
        comm = get_default_comm()

    op = wrap_as_hashable(op)
    comm = wrap_as_hashable(comm)
    return mpi_allreduce_p.bind(
        x, op=op, comm=comm, transpose=False, sum_cotangents=sum_cotangents
    )


def _mpi_allreduce_xla_encode(ctx, x, op, comm, transpose, sum_cotangents):
    """Common lowering for all platforms using jax.ffi.ffi_lowering."""
    op = unpack_hashable(op)
    comm = unpack_hashable(comm)

    if transpose:
        assert op == _MPI.SUM
        return [x]

    x_aval, *_ = ctx.avals_in
    x_nptype = x_aval.dtype

    nitems = _np.prod(x_aval.shape, dtype=_np.int64)

    token = get_token_effect(ctx, ordered_effect)
    operands = (x, token)

    ctx_with_token = ctx.replace(
        avals_in=(*ctx.avals_in, abstract_token),
        avals_out=(*ctx.avals_out, abstract_token),
    )

    lowering_rule = ffi_lowering(
        "mpi_allreduce_ffi",
        has_side_effect=True,
    )

    results = lowering_rule(
        ctx_with_token,
        *operands,
        nitems=nitems,
        op=_np.int64(to_mpi_handle(op)),
        comm=_np.int64(to_mpi_handle(comm)),
        dtype=_np.int64(to_dtype_handle(x_nptype)),
    )

    results = list(results)
    token = results.pop(-1)
    set_token_effect(ctx, ordered_effect, token)

    return results


# Platform-specific lowering rules (all use the same FFI implementation)
mpi_allreduce_xla_encode_cpu = translation_rule_cpu(_mpi_allreduce_xla_encode)
mpi_allreduce_xla_encode_cuda = translation_rule_cuda(_mpi_allreduce_xla_encode)
mpi_allreduce_xla_encode_xpu = translation_rule_xpu(_mpi_allreduce_xla_encode)


# This function evaluates only the shapes during AST construction
def mpi_allreduce_abstract_eval(xs, op, comm, transpose, sum_cotangents):
    if not transpose:
        return ShapedArray(xs.shape, xs.dtype), {ordered_effect}
    else:
        # The transposition of an allreduce is just the identity, so it can be reordered
        # and does not come with an ordered effect.
        return ShapedArray(xs.shape, xs.dtype), {}


def mpi_allreduce_batch_eval(in_args, batch_axes, op, comm, transpose, sum_cotangents):
    (ax, *_) = batch_axes
    res = mpi_allreduce_p.bind(
        *in_args, op=op, comm=comm, transpose=transpose, sum_cotangents=sum_cotangents
    )
    return res, ax


def mpi_allreduce_value_and_jvp(in_args, tan_args, op, comm, transpose, sum_cotangents):
    (x,) = in_args
    (x_tan, *_) = tan_args

    op_value = unpack_hashable(op)
    params = dict(op=op, comm=comm, transpose=transpose, sum_cotangents=sum_cotangents)
    val = mpi_allreduce_p.bind(x, **params)
    if op_value == _MPI.SUM:
        jvp = mpi_allreduce_p.bind(ad.instantiate_zeros(x_tan), **params)
    else:
        jvp = nonlinear_reduction_tangent(op_value, x, x_tan, comm)
    return val, jvp


def mpi_allreduce_transpose_rule(x_tan, *x_args, op, comm, transpose, sum_cotangents):
    if unpack_hashable(op) != _MPI.SUM:
        raise NotImplementedError("Only MPI.SUM is a linear allreduce")

    res = mpi_allreduce_p.bind(
        ad.instantiate_zeros(x_tan),
        op=op,
        comm=comm,
        transpose=not transpose and not sum_cotangents,
        sum_cotangents=sum_cotangents,
    )
    return (res,)


mpi_allreduce_p.def_impl(mpi_allreduce_impl)
mpi_allreduce_p.def_effectful_abstract_eval(mpi_allreduce_abstract_eval)

batching.primitive_batchers[mpi_allreduce_p] = mpi_allreduce_batch_eval

ad.primitive_jvps[mpi_allreduce_p] = mpi_allreduce_value_and_jvp
ad.primitive_transposes[mpi_allreduce_p] = mpi_allreduce_transpose_rule

# assign to the primitive the correct encoder
register_lowering(mpi_allreduce_p, mpi_allreduce_xla_encode_cpu, platform="cpu")
register_lowering(mpi_allreduce_p, mpi_allreduce_xla_encode_cuda, platform="cuda")
register_lowering(mpi_allreduce_p, mpi_allreduce_xla_encode_xpu, platform="xpu")
