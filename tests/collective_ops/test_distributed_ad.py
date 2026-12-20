"""Compare MPI derivatives to JAX applied to the full distributed map."""

import jax
import jax.numpy as jnp
from mpi4py import MPI
import numpy as np
import pytest

import mpi4jax

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
root = size - 1


def check_ad(local, reference, inputs, *, batched=True):
    tangents = tuple(x + 1 for x in inputs)
    values, derivatives = jax.jvp(reference, (inputs,), (tangents,))
    # Include zero and unequal seeds to catch local-only or skipped transposes.
    seeds = tuple(
        jnp.arange(y.size, dtype=y.dtype).reshape(y.shape) * (i % 2) + (i % 2) * (i + 1)
        for i, y in enumerate(values)
    )
    if size == 1:
        seeds = (jnp.ones_like(values[0]),)
    _, reference_pullback = jax.vjp(reference, inputs)
    (expected_cts,) = reference_pullback(seeds)
    value, derivative = jax.jit(lambda x, dx: jax.jvp(local, (x,), (dx,)))(
        inputs[rank], tangents[rank]
    )

    def transpose(x, seed):
        _, pullback = jax.vjp(local, x)
        return pullback(seed)[0]

    cotangent = jax.jit(transpose)(inputs[rank], seeds[rank])
    np.testing.assert_allclose(value, values[rank])
    np.testing.assert_allclose(derivative, derivatives[rank])
    np.testing.assert_allclose(cotangent, expected_cts[rank])

    def map_ad(fun, args):
        if batched:
            return jax.vmap(fun)(args)
        return jax.lax.map(fun, args)

    def evaluate_directions(x, directions):
        return map_ad(lambda dx: jax.jvp(local, (x,), (dx,))[1], directions)

    def evaluate_seeds(x, seeds):
        return map_ad(lambda seed: transpose(x, seed), seeds)

    def batch(x):
        return jnp.stack([x, -2 * x])

    mapped_dx = jax.jit(evaluate_directions)(inputs[rank], batch(tangents[rank]))
    mapped_ct = jax.jit(evaluate_seeds)(inputs[rank], batch(seeds[rank]))
    np.testing.assert_allclose(mapped_dx, batch(derivatives[rank]))
    np.testing.assert_allclose(mapped_ct, batch(expected_cts[rank]))


@pytest.mark.parametrize(
    "operation", ["allgather", "alltoall", "bcast", "gather", "scatter"]
)
def test_data_movement(operation):
    inputs = tuple(jnp.array([i, i + 2], dtype=float) for i in range(size))
    options = dict(comm=comm)
    if operation in ("bcast", "gather", "scatter"):
        options["root"] = root

    if operation == "allgather":

        def reference(xs):
            return (jnp.stack(xs),) * size

    elif operation == "alltoall":
        inputs = tuple(jnp.stack([x + i for i in range(size)]) for x in inputs)

        def reference(xs):
            return tuple(jnp.stack([x[i] for x in xs]) for i in range(size))

    elif operation == "bcast":

        def reference(xs):
            return (xs[root],) * size

    elif operation == "gather":

        def reference(xs):
            return (*xs[:root], jnp.stack(xs))

    else:
        inputs = (*inputs[:root], jnp.stack(inputs))

        def reference(xs):
            return tuple(xs[root])

    primitive = getattr(mpi4jax, operation)
    check_ad(lambda x: primitive(x, **options), reference, inputs)


@pytest.mark.parametrize("operation", ["allreduce", "reduce", "scan"])
@pytest.mark.parametrize("op", ["SUM", "PROD", "MAX", "MIN"])
def test_reductions(operation, op):
    # Exercise ties, one zero, and multiple zeros in a product.
    inputs = tuple(jnp.array([i, 1, 0, i + 2], dtype=float) for i in range(size))
    reduce = dict(SUM=jnp.sum, PROD=jnp.prod, MAX=jnp.max, MIN=jnp.min)[op]
    options = dict(comm=comm, op=getattr(MPI, op))
    if operation == "allreduce":
        options["sum_cotangents"] = True

        def reference(xs):
            return (reduce(jnp.stack(xs), axis=0),) * size

    elif operation == "reduce":
        options["root"] = root

        def reference(xs):
            return (*xs[:root], reduce(jnp.stack(xs), axis=0))

    else:

        def reference(xs):
            return tuple(reduce(jnp.stack(xs[: i + 1]), axis=0) for i in range(size))

    primitive = getattr(mpi4jax, operation)
    check_ad(lambda x: primitive(x, **options), reference, inputs)


def test_barrier_orders_differentiated_operations():
    def local(x):
        mpi4jax.barrier(comm=comm)
        return x**2

    inputs = tuple(jnp.array(i + 1, dtype=float) for i in range(size))
    check_ad(local, lambda xs: tuple(x**2 for x in xs), inputs)


@pytest.mark.skipif(size < 2, reason="Requires multiple ranks")
@pytest.mark.parametrize("closed", [False, True])
def test_sendrecv_routes(closed):
    source = (rank - 1) % size if rank or closed else MPI.PROC_NULL
    dest = (rank + 1) % size if rank < size - 1 or closed else MPI.PROC_NULL
    inputs = tuple(jnp.arange(i + 1, dtype=float) for i in range(size))

    def local(x):
        return mpi4jax.sendrecv(
            x,
            jnp.zeros_like(inputs[(rank - 1) % size]),
            source,
            dest,
            sendtag=rank + 10,
            recvtag=(rank - 1) % size + 10,
            comm=comm,
        )

    def reference(xs):
        edge = xs[-1] if closed else jnp.zeros_like(xs[-1])
        return (edge, *xs[:-1])

    check_ad(local, reference, inputs, batched=False)


@pytest.mark.skipif(size < 2, reason="Requires multiple ranks")
def test_send_and_recv():
    def local(x):
        if rank == 0:
            mpi4jax.send(x, dest=1, tag=12, comm=comm)
            return jnp.zeros_like(x)
        elif rank == 1:
            return mpi4jax.recv(x, source=0, tag=12, comm=comm) * 2
        return x * 3

    def reference(xs):
        return (jnp.zeros_like(xs[0]), xs[0] * 2, *(x * 3 for x in xs[2:]))

    inputs = tuple(jnp.array(i + 1, dtype=float) for i in range(size))
    check_ad(local, reference, inputs, batched=False)


@pytest.mark.skipif(size < 2, reason="Requires multiple ranks")
def test_sendrecv_mixed_buffer_dtypes():
    def local(x):
        integer = jnp.array(4, dtype=jnp.int32)
        if rank == 0:
            received = mpi4jax.sendrecv(x, integer, 1, 1, recvtag=0, comm=comm)
            return x * 3 + received
        if rank == 1:
            return mpi4jax.sendrecv(integer, x, 0, 0, recvtag=0, comm=comm) * 2
        return x

    inputs = tuple(jnp.array(i + 1, dtype=float) for i in range(size))
    check_ad(
        local, lambda xs: (xs[0] * 3 + 4, xs[0] * 2, *xs[2:]), inputs, batched=False
    )


@pytest.mark.parametrize("receive", ["recv", "sendrecv"])
def test_wildcard_ad_raises(receive):
    point = jnp.array(1.0)

    def local(x):
        if receive == "recv":
            return mpi4jax.recv(x, source=MPI.ANY_SOURCE, tag=0, comm=comm)
        return mpi4jax.sendrecv(x, x, rank, rank, recvtag=MPI.ANY_TAG, comm=comm)

    with pytest.raises(NotImplementedError, match="fixed"):
        jax.jit(lambda x: jax.jvp(local, (x,), (x,)))(point)


@pytest.mark.skipif(size < 2, reason="Requires multiple ranks")
def test_higher_order_product_at_zero():
    def distributed_product(x):
        return mpi4jax.allreduce(x, MPI.PROD, comm=comm) / size

    direction = jnp.array(rank + 1, dtype=float)
    x = jnp.array(0 if rank < 2 else 1, dtype=float)
    hessian_vector = jax.jit(
        lambda x, dx: jax.jvp(jax.grad(distributed_product), (x,), (dx,))[1]
    )(x, direction)
    np.testing.assert_allclose(hessian_vector, [2, 1][rank] if rank < 2 else 0)


@pytest.mark.skipif(size != 4, reason="Requires a 2 by 2 process grid")
@pytest.mark.parametrize("cyclic", [False, True])
def test_composed_halo_includes_corners(cyclic):
    def peer(i, step, stride):
        coord = (i // stride) % 2
        if not cyclic and not 0 <= coord + step < 2:
            return MPI.PROC_NULL
        return i ^ stride

    def local(x):
        for axis, stride in enumerate((1, 2)):
            for step in (1, -1):
                source = peer(rank, -step, stride)
                dest = peer(rank, step, stride)
                interior = 1 if step == -1 else -2
                edge = 0 if step == 1 else -1
                idx = (interior, slice(None)) if axis == 0 else (slice(None), interior)
                halo = mpi4jax.sendrecv(
                    x[idx], jnp.zeros_like(x[idx]), source, dest, comm=comm
                )
                if source != MPI.PROC_NULL:
                    idx = (edge, slice(None)) if axis == 0 else (slice(None), edge)
                    x = x.at[idx].set(halo)
        return x

    def reference(xs):
        def extended_index(i, k):
            if k in (0, 3) and (cyclic or (i == 1 if k == 0 else i == 0)):
                return 1 - i, 2 if k == 0 else 1
            return i, k

        fields = []
        for j in range(2):
            for i in range(2):
                cells = []
                for x in range(4):
                    for y in range(4):
                        px, ix = extended_index(i, x)
                        py, iy = extended_index(j, y)
                        cells.append(xs[px + 2 * py][ix, iy])
                fields.append(jnp.stack(cells).reshape(4, 4))
        return tuple(fields)

    inputs = tuple(
        jnp.arange(16, dtype=float).reshape(4, 4) + 20 * i for i in range(size)
    )
    check_ad(local, reference, inputs, batched=False)
