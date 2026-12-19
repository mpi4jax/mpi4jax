#ifndef MPI4JAX_MPI_DLOPEN_H_
#define MPI4JAX_MPI_DLOPEN_H_

#include <dlfcn.h>
#include <mpi.h>
#include <nanobind/nanobind.h>

#include <memory>
#include <stdexcept>
#include <string>

#if defined(MPI4JAX_OPENMPI) && !defined(OPEN_MPI)
#error The Open MPI variant requires the Open MPI headers.
#elif defined(MPI4JAX_MPICH) && !defined(MPICH)
#error The MPICH variant requires the MPICH headers.
#endif

namespace mpi4jax {

#define MPI4JAX_MPI_FUNCTIONS(X) \
    X(MPI_Abort) \
    X(MPI_Allgather) \
    X(MPI_Allreduce) \
    X(MPI_Alltoall) \
    X(MPI_Barrier) \
    X(MPI_Bcast) \
    X(MPI_Comm_rank) \
    X(MPI_Comm_size) \
    X(MPI_Error_string) \
    X(MPI_Gather) \
    X(MPI_Get_count) \
    X(MPI_Get_library_version) \
    X(MPI_Recv) \
    X(MPI_Reduce) \
    X(MPI_Scan) \
    X(MPI_Scatter) \
    X(MPI_Send) \
    X(MPI_Sendrecv) \
    X(MPI_Type_size)

// These shadow the global MPI declarations inside the C++ bridge.
#define MPI4JAX_DECLARE(name) inline decltype(&::name) name = nullptr;
MPI4JAX_MPI_FUNCTIONS(MPI4JAX_DECLARE)
#undef MPI4JAX_DECLARE

inline MPI_Comm runtime_comm_world;

template<typename T>
inline T resolve_symbol(void* module, const char* name) {
    void* address = dlsym(module, name);
    if (!address) {
        throw std::runtime_error(std::string("Cannot resolve ") + name + ": " + dlerror());
    }
    return reinterpret_cast<T>(address);
}

inline void load_mpi_symbols() {
    // Search the already-loaded mpi4py extension and its dependencies.
    auto mpi = nanobind::module_::import_("mpi4py.MPI");
    auto filename = nanobind::str(mpi.attr("__file__"));
    auto close_module = [](void* handle) { dlclose(handle); };
    std::unique_ptr<void, decltype(close_module)> module(
        dlopen(filename.c_str(), RTLD_NOW | RTLD_NOLOAD), close_module
    );
    if (!module) {
        throw std::runtime_error(std::string("Cannot locate mpi4py's MPI library: ") + dlerror());
    }

#define MPI4JAX_RESOLVE(name) name = resolve_symbol<decltype(name)>(module.get(), #name);
    MPI4JAX_MPI_FUNCTIONS(MPI4JAX_RESOLVE)
#undef MPI4JAX_RESOLVE

#ifdef MPI4JAX_OPENMPI
    runtime_comm_world = resolve_symbol<MPI_Comm>(module.get(), "ompi_mpi_comm_world");
#else
    runtime_comm_world = MPI_COMM_WORLD;
#endif
}

#undef MPI4JAX_MPI_FUNCTIONS

} // namespace mpi4jax

#endif // MPI4JAX_MPI_DLOPEN_H_
