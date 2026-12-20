import numpy as _np
from mpi4py import MPI as _MPI

import jax.numpy as jnp
from jax.ffi import ffi_lowering
from jax.interpreters import ad, batching
from jax.core import ShapedArray

from mpi4jax._src.utils import (
    HashableMPIType,
    default_primitive_impl,
    to_dtype_handle,
    to_mpi_handle,
    to_mpi_ptr,
    unpack_hashable,
    wrap_as_hashable,
    ordered_effect,
    NOTSET,
    raise_if_token_is_set,
)
from mpi4jax._src.jax_compat import (
    abstract_token,
    physical_aval,
    register_lowering,
    get_token_effect,
    set_token_effect,
    Primitive,
)
from mpi4jax._src.decorators import (
    translation_rule_cuda,
    translation_rule_xpu,
)
from mpi4jax._src.validation import enforce_types
from mpi4jax._src.utils import get_default_comm

from ._ad import aval, buffer_tangent, is_inexact, zeros

# The Jax primitive
mpi_sendrecv_p = Primitive("sendrecv_mpi")  # Create the primitive
mpi_sendrecv_impl = default_primitive_impl(mpi_sendrecv_p)


# This function applies the primitive to an AST
@enforce_types(
    source=_np.integer,
    dest=_np.integer,
    sendtag=_np.integer,
    recvtag=(type(None), _np.integer),
    comm=(type(None), _MPI.Intracomm, HashableMPIType),
    status=(type(None), _MPI.Status, HashableMPIType),
)
def sendrecv(
    sendbuf,
    recvbuf,
    source,
    dest,
    *,
    sendtag=0,
    recvtag=None,
    comm=None,
    status=None,
    token=NOTSET,
):
    """Send and receive in one MPI operation.

    If the incoming message is shorter than the output array, entries after
    the received data have unspecified values.

    Arguments:
        sendbuf: Array or scalar to send.
        recvbuf: Array or scalar that specifies the receive shape and dtype.
        source (int): Source rank.
        dest (int): Destination rank.
        sendtag (int): Send tag.
        recvtag (int, optional): Receive tag. Omit it for wildcard matching
            outside AD. Under AD, omitting both tags uses tag 0. Supply a
            fixed receive tag when using a nonzero send tag.
        comm (mpi4py.MPI.Comm): Communicator. Defaults to a clone of :obj:`COMM_WORLD`.
        status (mpi4py.MPI.Status): Status object for the received message.

    Returns:
        DeviceArray: New array with the received data, or zeros for ``MPI.PROC_NULL``.
    """
    raise_if_token_is_set(token)

    if comm is None:
        comm = get_default_comm()

    comm = wrap_as_hashable(comm)

    if status is not None:
        status = wrap_as_hashable(status)

    received = mpi_sendrecv_p.bind(
        sendbuf,
        recvbuf,
        source=source,
        dest=dest,
        sendtag=sendtag,
        recvtag=recvtag,
        comm=comm,
        status=status,
    )
    return zeros(recvbuf) if source == _MPI.PROC_NULL else received


def _mpi_sendrecv_xla_encode(
    ctx,
    sendbuf,
    recvbuf,
    source,
    dest,
    sendtag,
    recvtag,
    comm,
    status,
):
    """Common lowering for all platforms using jax.ffi.ffi_lowering."""
    from mpi4jax._src.xla_bridge import MPI_STATUS_IGNORE_ADDR

    comm = unpack_hashable(comm)
    status = unpack_hashable(status)

    send_aval, recv_aval = map(physical_aval, ctx.avals_in)
    send_nptype = send_aval.dtype
    recv_nptype = recv_aval.dtype

    send_nitems = _np.prod(send_aval.shape, dtype=_np.int64)
    send_dtype_handle = _np.int64(to_dtype_handle(send_nptype))

    recv_nitems = _np.prod(recv_aval.shape, dtype=_np.int64)
    recv_dtype_handle = _np.int64(to_dtype_handle(recv_nptype))

    if status is None:
        status_ptr = _np.int64(MPI_STATUS_IGNORE_ADDR)
    else:
        status_ptr = _np.int64(to_mpi_ptr(status))

    comm_handle = _np.int64(to_mpi_handle(comm))

    token = get_token_effect(ctx, ordered_effect)
    operands = (sendbuf, token)

    # sendrecv takes (sendbuf, token) but ctx.avals_in has (sendbuf, recvbuf)
    # Output is (result, token) and ctx.avals_out has (result,)
    ctx_with_token = ctx.replace(
        avals_in=(send_aval, abstract_token),
        avals_out=(physical_aval(ctx.avals_out[0]), abstract_token),
    )

    lowering_rule = ffi_lowering(
        "mpi_sendrecv_ffi",
        has_side_effect=True,
    )

    results = lowering_rule(
        ctx_with_token,
        *operands,
        sendcount=send_nitems,
        dest=_np.int64(dest),
        sendtag=_np.int64(sendtag),
        sendtype=send_dtype_handle,
        recvcount=recv_nitems,
        source=_np.int64(source),
        recvtag=_np.int64(_MPI.ANY_TAG if recvtag is None else recvtag),
        recvtype=recv_dtype_handle,
        comm=comm_handle,
        status=status_ptr,
    )

    results = list(results)
    token = results.pop(-1)
    set_token_effect(ctx, ordered_effect, token)

    return results


# Platform-specific lowering rules (all use the same FFI implementation)
mpi_sendrecv_xla_encode_cuda = translation_rule_cuda(_mpi_sendrecv_xla_encode)
mpi_sendrecv_xla_encode_xpu = translation_rule_xpu(_mpi_sendrecv_xla_encode)


# This function evaluates only the shapes during AST construction
def mpi_sendrecv_abstract_eval(
    sendbuf,
    recvbuf,
    source,
    dest,
    sendtag,
    recvtag,
    comm,
    status,
):
    return ShapedArray(recvbuf.shape, recvbuf.dtype), {ordered_effect}


def mpi_sendrecv_batch_eval(
    in_args,
    batch_axes,
    source,
    dest,
    sendtag,
    recvtag,
    comm,
    status,
):
    sendbuf, recvbuf = in_args

    send_axis, recv_axis = batch_axes
    size = recvbuf.shape[recv_axis] if send_axis is None else sendbuf.shape[send_axis]

    def leading_axis(x, axis):
        return (
            jnp.broadcast_to(x, (size, *aval(x).shape))
            if axis is None
            else jnp.moveaxis(x, axis, 0)
        )

    result = mpi_sendrecv_p.bind(
        leading_axis(sendbuf, send_axis),
        leading_axis(recvbuf, recv_axis),
        source=source,
        dest=dest,
        sendtag=sendtag,
        recvtag=recvtag,
        comm=comm,
        status=status,
    )
    return result, 0


def _fixed_receive_tag(source, sendtag, recvtag):
    if source == _MPI.PROC_NULL:
        return 0
    if source == _MPI.ANY_SOURCE:
        raise NotImplementedError("sendrecv AD needs a fixed source rank")
    # None distinguishes an omitted tag from an explicit wildcard. The
    # transpose needs a fixed tag to route the cotangent back to the sender.
    if recvtag is None and sendtag == 0:
        return 0
    if recvtag is None or recvtag == _MPI.ANY_TAG:
        raise NotImplementedError("sendrecv AD needs a fixed receive tag")
    return recvtag


def mpi_sendrecv_value_and_jvp(
    in_args, tan_args, *, source, dest, sendtag, recvtag, comm, status
):
    sendbuf, recvbuf = in_args
    send_tan, recv_tan = tan_args
    params = dict(
        source=source,
        dest=dest,
        sendtag=sendtag,
        recvtag=_fixed_receive_tag(source, sendtag, recvtag),
        comm=comm,
    )
    val = mpi_sendrecv_p.bind(sendbuf, recvbuf, status=status, **params)
    tangent = mpi_sendrecv_p.bind(
        buffer_tangent(sendbuf, send_tan),
        buffer_tangent(recvbuf, recv_tan),
        status=None,
        **params,
    )
    if not is_inexact(recvbuf):
        tangent = ad.Zero(aval(recvbuf).to_tangent_aval())
    return val, tangent


def mpi_sendrecv_transpose_rule(
    ct, sendbuf, recvbuf, *, source, dest, sendtag, recvtag, comm, status
):
    recvtag = _fixed_receive_tag(source, sendtag, recvtag)
    incoming = mpi_sendrecv_p.bind(
        buffer_tangent(recvbuf, ct),
        zeros(sendbuf),
        source=dest,
        dest=source,
        sendtag=recvtag,
        recvtag=sendtag,
        comm=comm,
        status=None,
    )
    if not is_inexact(sendbuf):
        incoming = ad.Zero(aval(sendbuf).to_tangent_aval())
    elif dest == _MPI.PROC_NULL:
        incoming = zeros(sendbuf)
    return incoming, ad.Zero(aval(recvbuf).to_tangent_aval())


mpi_sendrecv_p.def_impl(mpi_sendrecv_impl)
mpi_sendrecv_p.def_effectful_abstract_eval(mpi_sendrecv_abstract_eval)

batching.primitive_batchers[mpi_sendrecv_p] = mpi_sendrecv_batch_eval

ad.primitive_jvps[mpi_sendrecv_p] = mpi_sendrecv_value_and_jvp
ad.primitive_transposes[mpi_sendrecv_p] = mpi_sendrecv_transpose_rule

# assign to the primitive the correct encoder
register_lowering(mpi_sendrecv_p, _mpi_sendrecv_xla_encode, platform="cpu")
register_lowering(mpi_sendrecv_p, mpi_sendrecv_xla_encode_cuda, platform="cuda")
register_lowering(mpi_sendrecv_p, mpi_sendrecv_xla_encode_xpu, platform="oneapi")
