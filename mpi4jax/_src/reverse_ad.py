"""Reverse-mode participation hooks for stock JAX 0.12.1."""

from functools import partial
from itertools import groupby

import jax
import jax.numpy as jnp
from jax._src import ad_checkpoint, api, config, core, linear_util, pjit
from jax._src.hijax import call_hi_primitive_p
from jax._src.interpreters import ad, batching, partial_eval as pe
from jax._src.state.types import AbstractRef

from .collective_ops import _ad
from .collective_ops.allgather import mpi_allgather_p
from .collective_ops.allreduce import mpi_allreduce_p
from .collective_ops.alltoall import mpi_alltoall_p
from .collective_ops.bcast import mpi_bcast_p
from .collective_ops.gather import mpi_gather_p
from .collective_ops.recv import mpi_recv_p
from .collective_ops.reduce import mpi_reduce_p
from .collective_ops.scan import mpi_scan_p
from .collective_ops.scatter import mpi_scatter_p
from .collective_ops.send import mpi_send_p
from .collective_ops.sendrecv import mpi_sendrecv_p
from .utils import OrderedMPIEffect


# This affects Jaxpr batching, so it must also be part of the trace cache key.
_batch_mpi = config.State(
    "mpi4jax_batch_reverse_effects",
    False,
    "Batch reverse-mode MPI calls even on ranks with unmapped operands.",
    include_in_jit_key=True,
    include_in_trace_context=True,
)


def _mpi_effects(jaxpr):
    return any(isinstance(effect, OrderedMPIEffect) for effect in jaxpr.effects)


def _stage_tangent(trace, primitive, *args, **params):
    if core.trace_ctx.trace is not trace:
        return primitive.bind(*args, **params)
    # A numerical zero is still a message. Keep the node in the tangent Jaxpr
    # and explicitly transpose it even when its local operands are constants.
    inputs = [trace.instantiate_const(trace.to_jaxpr_tracer(x)) for x in args]
    with core.set_current_trace(trace.parent_trace):
        return trace.default_process_primitive(ad.vjp_node(primitive), inputs, params)


def _zero_tangents(primals, *_):
    return list(map(ad.p2tz, primals))


def _linearize_mpi(primitive, is_vjp, nonzeros, *primals, **params):
    if not is_vjp:
        return ad.fallback_linearize_rule(
            primitive, False, nonzeros, *primals, **params
        )
    if not any(jnp.issubdtype(jax.typeof(x).dtype, jnp.inexact) for x in primals):
        result = primitive.bind(*primals, **params)
        if primitive.multiple_results:
            return result, [False] * len(result), result, None, _zero_tangents
        return result, False, result, None, _zero_tangent

    jvp = ad.primitive_jvps[primitive]

    def participating_jvp(primals, tangents, **params):
        state = _ad.stage_tangent_effect.set(
            partial(_stage_tangent, core.trace_ctx.trace)
        )
        try:
            with _batch_mpi(True):
                return jvp(primals, tangents, **params)
        finally:
            _ad.stage_tangent_effect.reset(state)

    rule = linear_util.wrap_init(
        participating_jvp,
        debug_info=ad.debug_info("mpi_linearize", jvp, primals, params),
    )
    return ad.linearize_from_jvp(
        rule, primitive.multiple_results, nonzeros, False, False, primals, params
    )


def _zero_tangent(primal, *_):
    return ad.p2tz(primal)


def _register_primitive(primitive):
    ad.linearize_on_zero_tangents.add(primitive)
    ad.primitive_linearizations[primitive] = partial(_linearize_mpi, primitive)
    transpose = ad.primitive_transposes[primitive]
    batch = batching.fancy_primitive_batchers[primitive]

    def transpose_mpi(*args, **params):
        with _batch_mpi(True):
            return transpose(*args, **params)

    def batch_mpi(axis, values, dims, **params):
        trace = core.trace_ctx.trace
        in_reverse = isinstance(trace, ad.LinearizeTrace) and trace.is_vjp
        if (_batch_mpi.value or in_reverse) and all(dim is None for dim in dims):
            values = [
                batching.broadcast(x, axis.size, 0, axis.explicit_mesh_axis)
                for x in values
            ]
            dims = [0] * len(values)
        return batch(axis, values, dims, **params)

    ad.primitive_transposes[primitive] = transpose_mpi
    batching.fancy_primitive_batchers[primitive] = batch_mpi


def _checkpoint_regions(jaxpr, *primals, policy, prevent_cse):
    # Recompute pure regions without replaying forward MPI during the pullback.
    # Work backwards to find the values each region must pass to later regions.
    env = dict(zip(jaxpr.all_invars, (*jaxpr.consts, *primals)))
    live = {v for v in jaxpr.outvars if isinstance(v, core.Var)}
    groups = [
        (pure, list(eqns))
        for pure, eqns in groupby(jaxpr.eqns, key=lambda e: not e.effects)
    ]
    regions = []
    for pure, eqns in reversed(groups):
        defined = [v for eqn in eqns for v in eqn.outvars]
        local = set(defined)
        inputs = list(
            dict.fromkeys(
                v
                for eqn in eqns
                for v in eqn.invars
                if isinstance(v, core.Var) and v not in local
            )
        )
        outputs = [v for v in defined if v in live]
        live.difference_update(local)
        live.update(inputs)
        region = jaxpr.replace(
            constvars=[],
            invars=inputs,
            outvars=outputs,
            eqns=eqns,
            effects=pe.make_jaxpr_effects([], inputs, outputs, eqns),
            debug_info=jaxpr.debug_info.with_unknown_names(),
        )
        regions.append((pure, region))
    cse_flags = (
        dict(zip(jaxpr.all_invars, prevent_cse))
        if isinstance(prevent_cse, tuple)
        else None
    )
    for pure, region in reversed(regions):
        values = [env[v] for v in region.invars]
        function = core.jaxpr_as_fun(region)
        if pure:
            prevent = (
                tuple(cse_flags.get(v, True) for v in region.invars)
                if cse_flags is not None
                else prevent_cse
            )
            function = jax.checkpoint(function, policy=policy, prevent_cse=prevent)
        env.update(zip(region.outvars, function(*values)))
    return [v.val if isinstance(v, core.Literal) else env[v] for v in jaxpr.outvars]


def _linearize_checkpoint(nonzeros, primals, jaxpr, policy, prevent_cse):
    function = partial(
        _checkpoint_regions, jaxpr, policy=policy, prevent_cse=prevent_cse
    )
    wrapped = linear_util.wrap_init(
        function, debug_info=jaxpr.debug_info.with_unknown_names()
    )
    rewritten, _, consts = pe.trace_to_jaxpr_dynamic(
        wrapped, [jax.typeof(x) for x in primals]
    )
    linearize = ad.primitive_linearizations[core.eval_jaxpr_p]
    return linearize(True, nonzeros, *primals, call_jaxpr=rewritten.with_consts(consts))


def _locally_active(nonzeros, primals):
    return any(nonzeros) or any(isinstance(jax.typeof(x), AbstractRef) for x in primals)


def _constant_call(primitive, primals, params):
    values = primitive.bind(*primals, **params)
    return values, [False] * len(values), values, None, _zero_tangents


def register_reverse_ad():
    """Register the MPI primitives and preserve participation inside JAX calls."""
    for primitive in (
        mpi_allgather_p,
        mpi_allreduce_p,
        mpi_alltoall_p,
        mpi_bcast_p,
        mpi_gather_p,
        mpi_recv_p,
        mpi_reduce_p,
        mpi_scan_p,
        mpi_scatter_p,
        mpi_send_p,
        mpi_sendrecv_p,
    ):
        _register_primitive(primitive)

    # A nested call can contain MPI even when all its inputs are constant.
    jit_p = pjit.jit_p
    remat_p = ad_checkpoint.remat_p
    original_jit = ad.primitive_linearizations[jit_p]
    original_hi = ad.primitive_linearizations[call_hi_primitive_p]
    eval_p = core.eval_jaxpr_p
    original_eval = ad.primitive_linearizations[eval_p]
    already_forced = ad.linearize_on_zero_tangents.copy()
    ad.linearize_on_zero_tangents.update((jit_p, remat_p, eval_p))

    def linearize_jit(is_vjp, nonzeros, *primals, **params):
        if is_vjp and _mpi_effects(params["jaxpr"]):
            # Keep tokens threaded through the JAX call before handing it to XLA.
            if params["inline"] is api.Inline.AUTO:
                params = dict(params, inline=api.Inline.JAX_LATE)
            with _batch_mpi(True):
                return original_jit(is_vjp, nonzeros, *primals, **params)
        if jit_p not in already_forced and not _locally_active(nonzeros, primals):
            return _constant_call(jit_p, primals, params)
        return original_jit(is_vjp, nonzeros, *primals, **params)

    def linearize_remat(is_vjp, nonzeros, *primals, **params):
        jaxpr = params["jaxpr"]
        if is_vjp and _mpi_effects(jaxpr):
            return _linearize_checkpoint(
                nonzeros, primals, jaxpr, params["policy"], params["prevent_cse"]
            )
        if remat_p not in already_forced and not _locally_active(nonzeros, primals):
            return _constant_call(remat_p, primals, params)
        return ad.fallback_linearize_rule(remat_p, is_vjp, nonzeros, *primals, **params)

    def linearize_hi(is_vjp, nonzeros, *primals, _prim):
        if (
            is_vjp
            and isinstance(_prim, ad_checkpoint.RematTraced)
            and _mpi_effects(_prim.jaxpr)
        ):
            return _linearize_checkpoint(
                nonzeros, primals, _prim.jaxpr, _prim.policy, _prim.prevent_cse
            )
        return original_hi(is_vjp, nonzeros, *primals, _prim=_prim)

    def linearize_eval(is_vjp, nonzeros, *primals, **params):
        if is_vjp and _mpi_effects(params["call_jaxpr"]):
            with _batch_mpi(True):
                return original_eval(is_vjp, nonzeros, *primals, **params)
        if eval_p not in already_forced and not _locally_active(nonzeros, primals):
            return _constant_call(eval_p, primals, params)
        return original_eval(is_vjp, nonzeros, *primals, **params)

    ad.primitive_linearizations[eval_p] = linearize_eval
    ad.primitive_linearizations[jit_p] = linearize_jit
    ad.primitive_linearizations[remat_p] = linearize_remat
    ad.primitive_linearizations[call_hi_primitive_p] = linearize_hi
