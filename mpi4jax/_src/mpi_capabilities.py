from ctypes import CDLL, POINTER, byref, c_int

from mpi4py import MPI


def _mpi_query(symbol, argtypes):
    if not MPI.Is_initialized() or MPI.Is_finalized():
        return None

    try:
        # Resolve the symbol in the MPI library already used by mpi4py.
        query = getattr(CDLL(MPI.__file__), symbol)
    except (OSError, AttributeError):
        return None

    query.argtypes = argtypes
    query.restype = c_int
    return query


def _query_support(symbol):
    query = _mpi_query(symbol, [])
    if query is not None:
        result = query()
        if result in (0, 1):
            return bool(result)
    return None


def query_cuda_support():
    return _query_support("MPIX_Query_cuda_support")


def query_gpu_support(cuda_support):
    from .xla_bridge import mpi_xla_bridge_cpu

    support = {
        "CUDA": cuda_support,
        "HIP": _query_support("MPIX_Query_rocm_support"),
        "Level Zero": None,
    }

    gpu_types = mpi_xla_bridge_cpu.MPI_GPU_TYPES
    if not gpu_types:
        return support

    query = _mpi_query("MPIX_GPU_query_support", [c_int, POINTER(c_int)])
    if query is not None:
        for backend, gpu_type in gpu_types.items():
            if support[backend] is None:
                supported = c_int(-1)
                status = query(gpu_type, byref(supported))
                if status == MPI.SUCCESS and supported.value in (0, 1):
                    support[backend] = bool(supported.value)

    return support
