import re
from ctypes import POINTER, c_int, cast
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mpi4jax import diagnostics
from mpi4jax._src import mpi_capabilities
from mpi4jax._src.xla_bridge import mpi_xla_bridge_cpu


@pytest.mark.parametrize("returned, expected", [(1, True), (0, False), (-1, None)])
def test_query_cuda_support(monkeypatch, returned, expected):
    query = Mock(return_value=returned)
    load = Mock(return_value=SimpleNamespace(MPIX_Query_cuda_support=query))
    monkeypatch.setattr(mpi_capabilities, "CDLL", load)

    assert mpi_capabilities.query_cuda_support() is expected
    load.assert_called_once_with(mpi_capabilities.MPI.__file__)
    assert query.argtypes == []
    assert query.restype is c_int


@pytest.mark.parametrize("error", [AttributeError, OSError])
def test_missing_cuda_query(monkeypatch, error):
    load = Mock(side_effect=error)
    monkeypatch.setattr(mpi_capabilities, "CDLL", load)

    assert mpi_capabilities.query_cuda_support() is None


def test_query_requires_active_mpi(monkeypatch):
    load = Mock()
    monkeypatch.setattr(mpi_capabilities, "CDLL", load)
    monkeypatch.setattr(mpi_capabilities.MPI, "Is_finalized", lambda: True)

    assert mpi_capabilities.query_cuda_support() is None
    load.assert_not_called()


@pytest.mark.parametrize("cuda_support", [None, False])
def test_query_gpu_support_uses_mpi_header_constants(monkeypatch, cuda_support):
    monkeypatch.setattr(
        mpi_xla_bridge_cpu, "MPI_GPU_TYPES", {"CUDA": 42, "HIP": 43, "Level Zero": 44}
    )

    def mpich_query(gpu_type, supported):
        cast(supported, POINTER(c_int))[0] = int(gpu_type == 42)
        if gpu_type == 44:
            return mpi_capabilities.MPI.ERR_OTHER
        return mpi_capabilities.MPI.SUCCESS

    load = Mock(return_value=SimpleNamespace(MPIX_GPU_query_support=mpich_query))
    monkeypatch.setattr(mpi_capabilities, "CDLL", load)

    assert mpi_capabilities.query_gpu_support(cuda_support) == {
        "CUDA": cuda_support is None,
        "HIP": False,
        "Level Zero": None,
    }


@pytest.mark.parametrize(
    ("override", "has_extension", "reason"),
    [
        (None, True, "host staging (MPIX_Query_cuda_support unavailable)"),
        ("0", True, "host staging (MPI4JAX_USE_CUDA_MPI=0)"),
        ("1", True, "device buffers (MPI4JAX_USE_CUDA_MPI=1)"),
        ("1", False, "unavailable (mpi4jax CUDA extension unavailable)"),
    ],
)
def test_cuda_policy_report(monkeypatch, capsys, override, has_extension, reason):
    if override is None:
        monkeypatch.delenv("MPI4JAX_USE_CUDA_MPI", raising=False)
    else:
        monkeypatch.setenv("MPI4JAX_USE_CUDA_MPI", override)
    monkeypatch.setenv("MPICH_GPU_SUPPORT_ENABLED", "1")
    monkeypatch.setattr(
        diagnostics.MPI, "get_vendor", lambda: ("Cray MPICH", (9, 2, 0))
    )
    monkeypatch.setattr(
        diagnostics.MPI, "Get_library_version", lambda: "Cray MPICH 9.2.0\n"
    )
    monkeypatch.setattr(diagnostics, "has_cuda_support", lambda: has_extension)
    monkeypatch.setattr(diagnostics, "query_cuda_support", lambda: None)
    monkeypatch.setattr(
        diagnostics,
        "query_gpu_support",
        lambda value: {"CUDA": True, "HIP": False, "Level Zero": None},
    )

    diagnostics.main()

    report = dict(
        re.split(r" {2,}", line, maxsplit=1)
        for line in capsys.readouterr().out.splitlines()
    )
    assert report["MPICH_GPU_SUPPORT_ENABLED"] == "1"
    assert report["MPI library"] == "Cray MPICH 9.2.0"
    assert report["CUDA support"] == "supported"
    assert report["HIP support"] == "unsupported"
    assert report["Level Zero support"] == "unknown"
    assert report["CUDA buffer mode"] == reason
