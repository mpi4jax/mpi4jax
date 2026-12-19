import os
import warnings
import functools
from threading import Lock

from mpi4py import MPI

from .mpi_capabilities import query_cuda_support

# global variables to keep track of state
_cuda_mpi_setup_done = False
_cuda_mpi_setup_lock = Lock()
_sycl_mpi_setup_done = False


def ensure_cuda_ext():
    from .xla_bridge import HAS_CUDA_EXT

    if not HAS_CUDA_EXT:
        raise ImportError(
            "The mpi4jax GPU extensions could not be imported. "
            "Please re-build mpi4jax with CUDA support and try again."
        )


def ensure_xpu_ext():
    from .xla_bridge import HAS_XPU_EXT

    if not HAS_XPU_EXT:
        raise ImportError(
            "The mpi4jax XPU extensions could not be imported. "
            "Please re-build mpi4jax with SYCL support and try again."
        )


def _is_truthy(str_val):
    return str_val.lower() in ("true", "1", "on")


def _is_falsy(str_val):
    return str_val.lower() in ("false", "0", "off")


def cuda_mpi_policy(report_cuda_support):
    override = os.getenv("MPI4JAX_USE_CUDA_MPI", "")
    enabled = _is_truthy(override)
    if enabled or _is_falsy(override):
        return enabled, f"MPI4JAX_USE_CUDA_MPI={override}"

    supported = report_cuda_support()
    if supported is None:
        return False, "MPIX_Query_cuda_support unavailable"
    return supported, "MPIX_Query_cuda_support"


def setup_cuda_mpi():
    global _cuda_mpi_setup_done

    with _cuda_mpi_setup_lock:
        if _cuda_mpi_setup_done:
            return

        has_cuda_mpi, _ = cuda_mpi_policy(query_cuda_support)

        from .xla_bridge import mpi_xla_bridge_cuda

        if hasattr(mpi_xla_bridge_cuda, "load_cuda_symbols"):
            from .cuda_runtime import load_cudart

            mpi_xla_bridge_cuda.load_cuda_symbols(load_cudart()._handle)

        mpi_xla_bridge_cuda.set_copy_to_host(not has_cuda_mpi)
        _cuda_mpi_setup_done = True

    if (
        has_cuda_mpi
        and MPI.get_vendor()[0] == "Intel MPI"
        and "I_MPI_OFFLOAD_IPC" not in os.environ
    ):
        warnings.warn(
            "Intel MPI's default GPU IPC transport can fail with JAX CUDA arrays. "
            "If you encounter a CUDA IPC error, set I_MPI_OFFLOAD_IPC=0 "
            "before launching MPI.",
            stacklevel=2,
        )


def setup_sycl_mpi():
    global _sycl_mpi_setup_done

    if _sycl_mpi_setup_done:
        return

    _sycl_mpi_setup_done = True

    xpu_copy_behavior = os.getenv("MPI4JAX_USE_SYCL_MPI", "")

    if _is_truthy(xpu_copy_behavior):
        has_sycl_mpi = True
    elif _is_falsy(xpu_copy_behavior):
        has_sycl_mpi = False
    else:
        has_sycl_mpi = False
        warn_msg = (
            "Not using SYCL-enabled MPI. "
            "If you are sure that your MPI library is built with SYCL support, "
            "set MPI4JAX_USE_SYCL_MPI=1. To silence this warning, "
            "set MPI4JAX_USE_SYCL_MPI=0."
        )
        warnings.warn(warn_msg)

    from .xla_bridge import mpi_xla_bridge_xpu

    mpi_xla_bridge_xpu.set_copy_to_host(not has_sycl_mpi)


def translation_rule_cuda(func):
    """XLA primitive translation rule on GPU for mpi4jax custom calls.

    This runs generic setup and boilerplate functions.
    """
    # functions to call before running the translation rule
    setup_funcs = (
        ensure_cuda_ext,
        setup_cuda_mpi,
    )

    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        for f in setup_funcs:
            f()
        return func(*args, **kwargs)

    return wrapped


def translation_rule_xpu(func):
    """XLA primitive translation rule on XPU for mpi4jax custom calls.

    This runs generic setup and boilerplate functions.
    """
    # functions to call before running the translation rule
    setup_funcs = (
        ensure_xpu_ext,
        setup_sycl_mpi,
    )

    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        for f in setup_funcs:
            f()
        return func(*args, **kwargs)

    return wrapped
