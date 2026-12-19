import numpy as _np
from mpi4py import MPI as _MPI

from jax.ffi import ffi_lowering
from jax.interpreters import ad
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

from ._ad import (
    nonlinear_reduction_tangent,
    register_leading_axis_batcher,
    tangent_bind,
)


# The Jax primitive
mpi_reduce_p = Primitive("reduce_mpi")  # Create the primitive
mpi_reduce_impl = default_primitive_impl(mpi_reduce_p)


# This function applies the primitive to an AST
@enforce_types(
    op=(_MPI.Op, HashableMPIType),
    root=(_np.integer),
    comm=(type(None), _MPI.Intracomm, HashableMPIType),
)
def reduce(x, op, root, *, comm=None, token=NOTSET):
    """Perform a reduce operation.

    Arguments:
        x: Array or scalar input to send.
        op (mpi4py.MPI.Op): The reduction operator (e.g :obj:`mpi4py.MPI.SUM`).
        root (int): Rank of the root MPI process.
        comm (mpi4py.MPI.Comm): The MPI communicator to use (defaults to
            a clone of :obj:`COMM_WORLD`).

    Returns:
        DeviceArray: Result of the reduce operation on root process, otherwise
            unmodified input.
    """
    raise_if_token_is_set(token)

    if comm is None:
        comm = get_default_comm()

    op = wrap_as_hashable(op)
    comm = wrap_as_hashable(comm)
    return mpi_reduce_p.bind(x, op=op, root=root, comm=comm)


def _mpi_reduce_xla_encode(ctx, x, op, root, comm):
    """Common lowering for all platforms using jax.ffi.ffi_lowering."""
    op = unpack_hashable(op)
    comm = unpack_hashable(comm)

    x_aval, *_ = ctx.avals_in
    x_nptype = x_aval.dtype

    nitems = _np.prod(x_aval.shape, dtype=_np.int64)
    dtype_handle = _np.int64(to_dtype_handle(x_nptype))

    token = get_token_effect(ctx, ordered_effect)
    operands = (x, token)

    returns_mpi_output = comm.Get_rank() == root
    result_aval = (
        ctx.avals_out[0] if returns_mpi_output else ShapedArray((0,), x_nptype)
    )
    ctx_with_token = ctx.replace(
        avals_in=(*ctx.avals_in, abstract_token),
        avals_out=(result_aval, abstract_token),
    )

    lowering_rule = ffi_lowering(
        "mpi_reduce_ffi",
        has_side_effect=True,
    )

    results = lowering_rule(
        ctx_with_token,
        *operands,
        nitems=nitems,
        op=_np.int64(to_mpi_handle(op)),
        root=_np.int64(root),
        comm=_np.int64(to_mpi_handle(comm)),
        dtype=dtype_handle,
    )

    results = list(results)
    token = results.pop(-1)
    set_token_effect(ctx, ordered_effect, token)

    return results if returns_mpi_output else [x]


# Platform-specific lowering rules (all use the same FFI implementation)
mpi_reduce_xla_encode_cpu = translation_rule_cpu(_mpi_reduce_xla_encode)
mpi_reduce_xla_encode_cuda = translation_rule_cuda(_mpi_reduce_xla_encode)
mpi_reduce_xla_encode_xpu = translation_rule_xpu(_mpi_reduce_xla_encode)


# This function evaluates only the shapes during AST construction
def mpi_reduce_abstract_eval(xs, op, root, comm):
    if unpack_hashable(comm).Get_rank() != root:
        return xs, {ordered_effect}
    return ShapedArray(xs.shape, xs.dtype), {ordered_effect}


mpi_reduce_p.def_impl(mpi_reduce_impl)
mpi_reduce_p.def_effectful_abstract_eval(mpi_reduce_abstract_eval)

# assign to the primitive the correct encoder
register_lowering(mpi_reduce_p, mpi_reduce_xla_encode_cpu, platform="cpu")
register_lowering(mpi_reduce_p, mpi_reduce_xla_encode_cuda, platform="cuda")
register_lowering(mpi_reduce_p, mpi_reduce_xla_encode_xpu, platform="oneapi")


def _jvp(primals, tangents, *, op, root, comm):
    (x,) = primals
    (dx,) = tangents
    result = mpi_reduce_p.bind(x, op=op, root=root, comm=comm)
    op_value = unpack_hashable(op)
    if op_value == _MPI.SUM:
        tangent = tangent_bind(
            mpi_reduce_p, ad.instantiate_zeros(dx), op=op, root=root, comm=comm
        )
    else:
        tangent = nonlinear_reduction_tangent(op_value, x, dx, comm, root=root)
    return result, tangent


def _transpose(ct, x, *, op, root, comm):
    from .bcast import bcast

    # Nonlinear reductions are transposed through their linearized JVP.
    if unpack_hashable(op) != _MPI.SUM:
        raise NotImplementedError(
            "jax.linear_transpose requires reduce with MPI.SUM. "
            "Use jax.vjp for MPI.PROD, MPI.MIN, or MPI.MAX."
        )

    ct = ad.instantiate_zeros(ct)
    shared = bcast(ct, root, comm=comm)
    return (shared if unpack_hashable(comm).Get_rank() == root else shared + ct,)


ad.primitive_jvps[mpi_reduce_p] = _jvp
ad.primitive_transposes[mpi_reduce_p] = _transpose

register_leading_axis_batcher(mpi_reduce_p)
