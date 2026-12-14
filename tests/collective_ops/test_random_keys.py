import jax
import numpy as np
import pytest
from mpi4py import MPI

import mpi4jax

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


@pytest.fixture(params=["threefry2x32", "rbg"])
def keys(request):
    return jax.random.split(jax.random.key(42, impl=request.param), (size, size))


def assert_same_keys(actual, expected):
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(
        jax.random.key_data(actual), jax.random.key_data(expected)
    )


def test_gather_keys(keys):
    key = keys[rank, 0]
    gathered = jax.jit(mpi4jax.allgather)(key)
    assert_same_keys(gathered, keys[:, 0])

    gathered = jax.jit(lambda x: mpi4jax.gather(x, root=0))(key)
    assert_same_keys(gathered, key if rank else keys[:, 0])


def test_bcast_and_scatter_keys(keys):
    key = keys[rank, 0]
    broadcast = jax.jit(lambda x: mpi4jax.bcast(x, root=0))(key)
    assert_same_keys(broadcast, keys[0, 0])

    scattered = jax.jit(lambda x: mpi4jax.scatter(x, root=0))(
        key if rank else keys[:, 0]
    )
    assert_same_keys(scattered, key)


def test_alltoall_keys(keys):
    received = jax.jit(mpi4jax.alltoall)(keys[rank])
    assert_same_keys(received, keys[:, rank])


def test_sendrecv_keys(keys):
    source = (rank - 1) % size
    dest = (rank + 1) % size
    received = jax.jit(lambda x: mpi4jax.sendrecv(x, x, source, dest))(keys[rank])
    assert_same_keys(received, keys[source])


@pytest.mark.skipif(size < 2, reason="requires at least two MPI ranks")
def test_send_and_recv_keys(keys):
    if rank == 0:
        jax.jit(lambda x: mpi4jax.send(x, dest=1))(keys[0, 0])
    elif rank == 1:
        received = jax.jit(lambda x: mpi4jax.recv(x, source=0))(keys[1, 0])
        assert_same_keys(received, keys[0, 0])
