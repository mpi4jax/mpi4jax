import pytest


def test_envvar_parsing():
    from mpi4jax._src.decorators import _is_falsy, _is_truthy

    assert _is_truthy("1")
    assert not _is_falsy("1")

    assert not _is_truthy("false")
    assert _is_falsy("false")

    assert not _is_truthy("foo")
    assert not _is_falsy("foo")


def test_ensure_cuda_ext(monkeypatch):
    from mpi4jax._src import xla_bridge
    from mpi4jax._src.decorators import ensure_cuda_ext

    with monkeypatch.context() as m:
        m.setattr(xla_bridge, "HAS_CUDA_EXT", False)

        with pytest.raises(ImportError) as excinfo:
            ensure_cuda_ext()

        assert "GPU extensions could not be imported" in str(excinfo.value)


def test_ensure_xpu_ext(monkeypatch):
    from mpi4jax._src import xla_bridge
    from mpi4jax._src.decorators import ensure_xpu_ext

    with monkeypatch.context() as m:
        m.setattr(xla_bridge, "HAS_XPU_EXT", False)

        with pytest.raises(ImportError) as excinfo:
            ensure_xpu_ext()

        assert "XPU extensions could not be imported" in str(excinfo.value)


@pytest.mark.parametrize(
    ("override", "supported", "vendor", "ipc", "stage_on_host", "expect_warning"),
    [
        (None, None, "Open MPI", None, True, False),
        (None, False, "Open MPI", None, True, False),
        (None, True, "Open MPI", None, False, False),
        (None, True, "Intel MPI", None, False, True),
        (None, True, "Intel MPI", "0", False, False),
        (None, True, "Intel MPI", "1", False, False),
        (None, False, "Intel MPI", None, True, False),
        ("0", True, "Intel MPI", None, True, False),
        ("1", False, "Open MPI", None, False, False),
    ],
)
def test_cuda_mpi_setup(
    monkeypatch, override, supported, vendor, ipc, stage_on_host, expect_warning
):
    import os
    import warnings
    from types import SimpleNamespace

    from mpi4jax._src import decorators, xla_bridge

    for name, value in (("MPI4JAX_USE_CUDA_MPI", override), ("I_MPI_OFFLOAD_IPC", ipc)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    def query():
        assert override is None
        return supported

    copy_modes = []
    monkeypatch.setattr(decorators, "_cuda_mpi_setup_done", False)
    monkeypatch.setattr(decorators, "query_cuda_support", query)
    monkeypatch.setattr(decorators.MPI, "get_vendor", lambda: (vendor, ()))
    monkeypatch.setattr(
        xla_bridge,
        "mpi_xla_bridge_cuda",
        SimpleNamespace(set_copy_to_host=copy_modes.append),
        raising=False,
    )

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        decorators.setup_cuda_mpi()
        decorators.setup_cuda_mpi()

    assert copy_modes == [stage_on_host]
    assert len(captured) == int(expect_warning)
    if expect_warning:
        assert "I_MPI_OFFLOAD_IPC=0" in str(captured[0].message)
    assert os.environ.get("I_MPI_OFFLOAD_IPC") == ipc
