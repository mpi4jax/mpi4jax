"""Report MPI's GPU capabilities and mpi4jax's CUDA buffer policy."""

import os

from mpi4py import MPI

from . import has_cuda_support
from ._src.decorators import cuda_mpi_policy
from ._src.mpi_capabilities import query_cuda_support, query_gpu_support


def main():
    vendor, _ = MPI.get_vendor()
    library = MPI.Get_library_version().rstrip("\0").strip().partition("\n")[0]
    report = {"MPI library": " ".join(library.split())}
    if MPI.COMM_WORLD.Get_size() > 1:
        report["MPI rank"] = str(MPI.COMM_WORLD.Get_rank())
    if "cray" in vendor.lower():
        report["MPICH_GPU_SUPPORT_ENABLED"] = os.getenv(
            "MPICH_GPU_SUPPORT_ENABLED", "unset"
        )

    cuda_support = query_cuda_support()
    status = {True: "supported", False: "unsupported", None: "unknown"}
    for backend, supported in query_gpu_support(cuda_support).items():
        report[f"{backend} support"] = status[supported]

    if has_cuda_support():
        direct, reason = cuda_mpi_policy(lambda: cuda_support)
        mode = "device buffers" if direct else "host staging"
    else:
        mode, reason = "unavailable", "mpi4jax CUDA extension unavailable"
    report["CUDA buffer mode"] = f"{mode} ({reason})"

    width = max(map(len, report))
    print("\n".join(f"{label:<{width}}  {value}" for label, value in report.items()))


if __name__ == "__main__":
    main()
