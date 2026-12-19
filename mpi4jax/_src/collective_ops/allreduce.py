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

from ._ad import nonlinear_reduction_tangent, tangent_bind


# The Jax primitive
mpi_allreduce_p = Primitive("allreduce_mpi")  # Create the primitive
mpi_allreduce_impl = default_primitive_impl(mpi_allreduce_p)


# This function applies the primitive to an AST
@enforce_types(
    op=(_MPI.Op, HashableMPIType),
    comm=(type(None), _MPI.Intracomm, HashableMPIType),
)
def allreduce(x, op, *, comm=None, token=NOTSET, sum_cotangents=False):
    """Reduce across ranks and return the result on each rank.

    AD supports ``MPI.SUM``, ``MPI.PROD``, ``MPI.MIN``, and ``MPI.MAX``.

    Arguments:
        x: Array or scalar input.
        op (mpi4py.MPI.Op): The reduction operator (e.g :obj:`mpi4py.MPI.SUM`).
        comm (mpi4py.MPI.Comm): The MPI communicator to use (defaults to
            a clone of :obj:`COMM_WORLD`).
        sum_cotangents (bool): Sum reverse-mode cotangents across ranks for
            ``MPI.SUM``. The default passes through each rank's cotangent.

    Returns:
        DeviceArray: Result of the allreduce operation.

    """
    raise_if_token_is_set(token)

    if comm is None:
        comm = get_default_comm()

    op = wrap_as_hashable(op)
    comm = wrap_as_hashable(comm)
    return mpi_allreduce_p.bind(
        x, op=op, comm=comm, passthrough=False, sum_cotangents=sum_cotangents
    )


def _mpi_allreduce_xla_encode(ctx, x, op, comm, passthrough, sum_cotangents):
    """Common lowering for all platforms using jax.ffi.ffi_lowering."""
    op = unpack_hashable(op)
    comm = unpack_hashable(comm)

    if passthrough:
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
def mpi_allreduce_abstract_eval(xs, op, comm, passthrough, sum_cotangents):
    # The legacy local cotangent path has no MPI effect.
    effects = set() if passthrough else {ordered_effect}
    return ShapedArray(xs.shape, xs.dtype), effects


def mpi_allreduce_batch_eval(in_args, batch_axes, **params):
    (axis,) = batch_axes
    return mpi_allreduce_p.bind(*in_args, **params), axis


def mpi_allreduce_value_and_jvp(in_args, tan_args, *, op, comm, **params):
    (x,) = in_args
    (dx,) = tan_args

    val = mpi_allreduce_p.bind(x, op=op, comm=comm, **params)
    op_value = unpack_hashable(op)
    if op_value == _MPI.SUM:
        jvp = tangent_bind(
            mpi_allreduce_p, ad.instantiate_zeros(dx), op=op, comm=comm, **params
        )
    else:
        jvp = nonlinear_reduction_tangent(op_value, x, dx, comm)
    return val, jvp


def mpi_allreduce_transpose_rule(x_tan, *x_args, op, comm, passthrough, sum_cotangents):
    if unpack_hashable(op) != _MPI.SUM:
        raise NotImplementedError("Only MPI.SUM is a linear allreduce")

    res = mpi_allreduce_p.bind(
        ad.instantiate_zeros(x_tan),
        op=op,
        comm=comm,
        passthrough=not passthrough and not sum_cotangents,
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
register_lowering(mpi_allreduce_p, mpi_allreduce_xla_encode_xpu, platform="oneapi")
