"""Check reverse MPI schedules using the public JAX transformations."""

import re

import jax
import jax.numpy as jnp
from mpi4py import MPI
import numpy as np
import pytest

import mpi4jax

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
pytestmark = [
    pytest.mark.skipif(comm.Get_size() != 2, reason="requires two MPI ranks"),
    pytest.mark.skipif(
        jax.__version__ != "0.12.1",
        reason="requires JAX 0.12.1 reverse-mode hooks",
    ),
]


def run_matched(fun, args, expected_calls, batch_sizes=None):
    """Reject unmatched lowering on both ranks before launching MPI kernels."""
    lowered = jax.jit(fun).lower(*args)
    observed = [
        (match[1], line.rsplit(" : ", 1)[-1])
        for line in lowered.as_text().splitlines()
        if (match := re.search(r"@mpi_([a-z]+)_ffi\b", line))
    ]
    schedules = comm.allgather(observed)
    assert [[name for name, _ in calls] for calls in schedules] == expected_calls
    if batch_sizes is not None:
        for calls in schedules:
            for (_, signature), size in zip(calls, batch_sizes, strict=True):
                assert (
                    f"tensor<{size}xf32>" in signature
                    if size
                    else "tensor<f32>" in signature
                ), schedules
    return lowered.compile()(*args)


def point_to_point(x):
    if rank == 0:
        mpi4jax.send(x, dest=1, tag=7, comm=comm)
        return jnp.zeros_like(x)
    return 2 * mpi4jax.recv(jnp.zeros_like(x), source=0, tag=7, comm=comm)


@pytest.mark.parametrize("mode", ["direct", "jit", "checkpoint", "jit-checkpoint"])
def test_constant_receive(mode):
    loss = point_to_point
    if "jit" in mode:
        loss = jax.jit(loss)
    if "checkpoint" in mode:
        loss = jax.checkpoint(loss)
    actual = run_matched(
        jax.grad(loss), (jnp.array(2.0),), [["send", "recv"], ["recv", "send"]]
    )
    np.testing.assert_equal(float(actual), 2.0 if rank == 0 else 0.0)


def test_constant_receive_in_a_jit_with_no_arguments():
    @jax.jit
    def receive():
        return mpi4jax.recv(jnp.array(0.0), source=0, tag=7, comm=comm)

    def loss(x):
        return point_to_point(x) if rank == 0 else 2 * receive()

    actual = run_matched(
        jax.grad(loss), (jnp.array(2.0),), [["send", "recv"], ["recv", "send"]]
    )
    np.testing.assert_equal(float(actual), 2.0 if rank == 0 else 0.0)


@pytest.mark.parametrize("transform", ["map-pullback", "grad-map"])
def test_constant_receive_batched(transform):
    seeds = jnp.array([3.0, -4.0, 0.0], dtype=jnp.float32)
    if transform == "map-pullback":

        def evaluate(x, seeds):
            _, pullback = jax.vjp(point_to_point, x)
            return jax.vmap(lambda seed: pullback(seed)[0])(seeds)

        args = (jnp.array(2.0, dtype=jnp.float32), seeds)
        sizes = (None, 3)
        expected = 2 * seeds if rank == 0 else jnp.zeros_like(seeds)
    else:
        evaluate = jax.grad(lambda xs: jax.vmap(point_to_point)(xs).sum())
        args = (seeds,)
        sizes = (3, 3)
        expected = jnp.full_like(seeds, 2 if rank == 0 else 0)
    result = run_matched(evaluate, args, [["send", "recv"], ["recv", "send"]], sizes)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("op", [MPI.SUM, MPI.PROD])
def test_reduction_with_a_constant_rank(op):
    def loss(x):
        contribution = x if rank == 0 else jnp.array(3.0)
        return mpi4jax.allreduce(contribution, op, comm=comm, sum_cotangents=True)

    ops = (
        ["allreduce", "allreduce"]
        if op == MPI.SUM
        else ["allreduce", "allgather", "allreduce"]
    )
    actual = run_matched(jax.grad(jax.jit(loss)), (jnp.array(2.0),), [ops, ops])
    slope = 1.0 if op == MPI.SUM else 3.0
    np.testing.assert_equal(float(actual), 2 * slope if rank == 0 else 0.0)


def test_constant_send():
    def loss(x):
        if rank == 0:
            mpi4jax.send(jnp.array(4.0), dest=1, tag=7, comm=comm)
            return jnp.zeros_like(x)
        return 2 * mpi4jax.recv(jnp.array(0.0), source=0, tag=7, comm=comm) + 3 * x

    actual = run_matched(
        jax.grad(loss), (jnp.array(2.0),), [["send", "recv"], ["recv", "send"]]
    )
    np.testing.assert_equal(float(actual), 0.0 if rank == 0 else 3.0)


def test_unused_receive_result():
    def loss(x):
        if rank == 0:
            mpi4jax.send(x, dest=1, tag=7, comm=comm)
        else:
            mpi4jax.recv(jnp.zeros_like(x), source=0, tag=7, comm=comm)
        return 3 * x

    actual = run_matched(
        jax.grad(jax.checkpoint(loss)),
        (jnp.array(2.0),),
        [["send", "recv"], ["recv", "send"]],
    )
    np.testing.assert_equal(float(actual), 3.0)


def test_checkpointed_batched_sendrecv():
    def loss(x):
        value = mpi4jax.sendrecv(
            x if rank == 0 else 0.0,
            0.0,
            source=1 - rank,
            dest=1 - rank,
            recvtag=7,
            sendtag=7,
            comm=comm,
        )
        return value**2

    points = jnp.array([2.0, -3.0, 0.0], dtype=jnp.float32)
    actual = run_matched(
        jax.vmap(jax.grad(jax.checkpoint(jax.jit(loss)))),
        (points,),
        [["sendrecv", "sendrecv"], ["sendrecv", "sendrecv"]],
        (3, 3),
    )
    np.testing.assert_array_equal(
        actual, 2 * points if rank == 0 else jnp.zeros_like(points)
    )


def test_scatter_with_a_constant_nonroot_buffer():
    def loss(x):
        payload = x if rank == 0 else jnp.zeros_like(x)
        return mpi4jax.scatter(payload, root=0, comm=comm)

    x = jnp.array([3.0, 5.0]) if rank == 0 else jnp.array(0.0)
    actual = run_matched(
        jax.grad(loss), (x,), [["scatter", "gather"], ["scatter", "gather"]]
    )
    np.testing.assert_array_equal(
        actual, jnp.ones_like(x) if rank == 0 else jnp.zeros_like(x)
    )


def test_second_derivative_through_checkpoint():
    def loss(x):
        if rank == 0:
            mpi4jax.send(x, dest=1, tag=7, comm=comm)
            return jnp.zeros_like(x)
        return jnp.sin(mpi4jax.recv(jnp.zeros_like(x), source=0, tag=7, comm=comm))

    x = jnp.array(0.75)
    actual = run_matched(
        jax.grad(jax.grad(jax.checkpoint(loss))),
        (x,),
        [["send", "recv", "send", "recv"], ["recv", "send", "recv", "send"]],
    )
    np.testing.assert_allclose(actual, -np.sin(x) if rank == 0 else 0.0, rtol=1e-6)
