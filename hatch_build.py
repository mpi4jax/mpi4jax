import fnmatch
import os
import pathlib
import shutil
import sys
import sysconfig
from tempfile import TemporaryDirectory

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from setuptools import Distribution, Extension
from setuptools.command.build_ext import build_ext


CPP_SUBMODULE_NAME = "mpi4jax._src.xla_bridge"
CPP_SUBMODULE_PATH = "mpi4jax/_src/xla_bridge"
# Build on the ABI floor to keep all Python symbols within the advertised ABI.
CPYTHON_ABI3_BUILD = sys.implementation.name == "cpython" and sys.version_info[:2] == (
    3,
    12,
)


def search_on_path(filenames):
    path_dirs = os.getenv("PATH", "").split(os.pathsep)

    for p in path_dirs:
        for filename in filenames:
            full_path = os.path.join(p, filename)
            if os.path.exists(full_path):
                return os.path.abspath(full_path)

    return None


def print_warning(*lines):
    print("**************************************************")
    for line in lines:
        print("*** WARNING: %s" % line)
    print("**************************************************")


def get_mpi_abi_includes():
    includes = {
        abi: os.environ.get(f"MPI4JAX_BUILD_{abi.upper()}_INCLUDE")
        for abi in ("mpich", "openmpi")
    }
    if not any(includes.values()):
        return {}
    if sys.platform not in ("linux", "darwin") or not all(includes.values()):
        raise RuntimeError(
            "The runtime MPI wheel build requires Linux or macOS and both "
            "MPI4JAX_BUILD_MPICH_INCLUDE and MPI4JAX_BUILD_OPENMPI_INCLUDE."
        )
    for path in includes.values():
        if not (pathlib.Path(path) / "mpi.h").is_file():
            raise RuntimeError(f"MPI header mpi.h not found in {path}")
    return includes


class BridgeBuildExt(build_ext):
    runtime_mpi: bool

    def build_extensions(self):
        if self.runtime_mpi:
            # MPI ABI variants need separate object files.
            build_temp = self.build_temp
            try:
                for extension in self.extensions:
                    self.build_temp = os.path.join(build_temp, extension.name)
                    self.build_extension(extension)
            finally:
                self.build_temp = build_temp
            return

        if sys.platform == "win32":
            include_dir = os.environ.get("MSMPI_INC")
            lib_dir = os.environ.get("MSMPI_LIB64")
            if not include_dir or not lib_dir:
                raise RuntimeError(
                    "Building mpi4jax on Windows requires the x64 Microsoft MPI SDK. "
                    "Set MSMPI_INC and MSMPI_LIB64 to its include and library paths."
                )
            for extension in self.extensions:
                extension.include_dirs.append(include_dir)
                extension.library_dirs.append(lib_dir)
                extension.libraries.append("msmpi")
                extension.extra_compile_args = ["/std:c++17", "/Zc:__cplusplus"]
            return super().build_extensions()

        mpi_compiler = shutil.which(os.environ.get("MPI4JAX_BUILD_MPICC", "mpicc"))
        if mpi_compiler is None:
            raise RuntimeError(
                "Set MPI4JAX_BUILD_MPICC to an MPI compiler or add mpicc to PATH."
            )

        for exe in (
            "compiler",
            "compiler_so",
            "compiler_cxx",
            "compiler_so_cxx",
            "linker_so",
            "linker_so_cxx",
        ):
            flags = getattr(self.compiler, exe)[1:]
            self.compiler.set_executable(exe, [mpi_compiler, *flags])

        super().build_extensions()


def get_cuda_paths_from_nvidia_pypi():
    import mpi4py

    depot_path = pathlib.Path(mpi4py.__file__).parent.parent
    maybe_cuda_paths = [
        depot_path / "nvidia" / "cuda_nvcc",
        depot_path / "nvidia" / "cuda_runtime",
    ]
    if all(p.is_dir() for p in maybe_cuda_paths):
        return [str(p) for p in maybe_cuda_paths]
    else:
        return []


# Taken from CUPY (MIT License)
def get_cuda_path():
    nvcc_path = search_on_path(("nvcc", "nvcc.exe"))
    cuda_path_default = None
    if nvcc_path is not None:
        cuda_path_default = os.path.normpath(
            os.path.join(os.path.dirname(nvcc_path), "..")
        )

    cuda_path = os.getenv("CUDA_PATH", "")  # Nvidia default on Windows
    if len(cuda_path) == 0:
        cuda_path = os.getenv("CUDA_ROOT", "")  # Nvidia default on Windows

    if len(cuda_path) > 0 and cuda_path != cuda_path_default:
        print_warning(
            "nvcc path != CUDA_PATH",
            "nvcc path: %s" % cuda_path_default,
            "CUDA_PATH: %s" % cuda_path,
        )

    if os.path.exists(cuda_path):
        _cuda_path = cuda_path
    elif cuda_path_default is not None:
        _cuda_path = cuda_path_default
    elif os.path.exists("/usr/local/cuda"):
        _cuda_path = "/usr/local/cuda"
    else:
        _cuda_path = None

    return _cuda_path


def get_sycl_path():
    sycl_path = os.getenv("CMPLR_ROOT", "")
    if len(sycl_path) > 0 and os.path.exists(sycl_path):
        _sycl_path = sycl_path
    elif os.path.exists("/opt/intel/oneapi/compiler/latest/"):
        _sycl_path = "/opt/intel/oneapi/compiler/latest/"
    else:
        _sycl_path = None

    return _sycl_path


def get_sycl_info():
    sycl_info = {"compile": [], "libdirs": [], "libs": []}
    sycl_path = get_sycl_path()
    if not sycl_path:
        return sycl_info

    include_suffixes = [
        "linux/include/",
        "linux/include/sycl",
        "include/",
        "include/sycl",
    ]

    for inc_suffix in include_suffixes:
        incdir = os.path.join(sycl_path, inc_suffix)
        if os.path.isdir(incdir):
            sycl_info["compile"].append(incdir)

    libdir_suffixes = [
        "linux/lib/",
        "lib/",
    ]
    for libdir_suffix in libdir_suffixes:
        lib_dir = os.path.join(sycl_path, libdir_suffix)
        if os.path.isdir(lib_dir):
            sycl_info["libdirs"].append(lib_dir)

    sycl_info["libs"].append("sycl")
    return sycl_info


def find_files(bases, pattern):
    """Return list of files matching pattern in base folders and subfolders."""
    if isinstance(bases, (str, pathlib.Path)):
        bases = [bases]

    result = []
    for base in bases:
        for root, dirs, files in os.walk(base):
            for name in files:
                if fnmatch.fnmatch(name, pattern):
                    result.append(os.path.join(root, name))
    return result


def get_cuda_info(*, link_runtime=True):
    cuda_info = {"compile": [], "libdirs": [], "libs": [], "rpaths": []}
    cuda_paths = get_cuda_paths_from_nvidia_pypi()
    nvidia_pypi_package = bool(cuda_paths)
    if not cuda_paths:
        cuda_path = get_cuda_path()
        if cuda_path is None:
            return cuda_info
        cuda_paths = [cuda_path]

    for cuda_path in cuda_paths:
        incdir = os.path.join(cuda_path, "include")
        if os.path.isdir(incdir):
            cuda_info["compile"].append(incdir)
    if not link_runtime:
        return cuda_info

    for cuda_path in cuda_paths:
        for libdir in ("lib64", "lib"):
            full_dir = os.path.join(cuda_path, libdir)
            if os.path.isdir(full_dir):
                cuda_info["libdirs"].append(full_dir)

    if not nvidia_pypi_package:
        cuda_info["libs"].append("cudart")
    else:
        # NVIDIA wheels may ship only a versioned libcudart. Link by filename
        # and add its directory to the runtime library search path.
        possible_libcudart = find_files(cuda_paths, "libcudart.so*")
        if possible_libcudart:
            lib_to_link = possible_libcudart[0]
            cuda_info["libs"].append(f":{os.path.basename(lib_to_link)}")
            cuda_info["rpaths"].append(os.path.dirname(lib_to_link))
        else:
            cuda_info["libs"].append("cudart")

    print("\n\nCUDA INFO:", cuda_info, "\n\n")
    return cuda_info


def get_bridge_extension(
    backend, include_dirs, *, abi=None, mpi_include=None, libraries=(), **link_options
):
    import nanobind

    module = f"mpi_xla_bridge_{backend}"
    depends = [f"{CPP_SUBMODULE_PATH}/mpi_ops_common.h"]
    libraries = list(libraries)
    macros = [("OMPI_SKIP_MPICXX", "1"), ("NB_COMPACT_ASSERTIONS", "1")]
    limited_api = abi is not None and CPYTHON_ABI3_BUILD
    if limited_api:
        macros.append(("Py_LIMITED_API", "0x030C0000"))
    if abi:
        module = f"{module}_{abi}"
        include_dirs = [mpi_include, *include_dirs]
        depends.extend([f"{CPP_SUBMODULE_PATH}/mpi_dlopen.h", f"{mpi_include}/mpi.h"])
        if sys.platform == "linux":
            libraries.append("dl")
        macros.extend(
            [
                ("MPI4JAX_RUNTIME_MPI", "1"),
                (f"MPI4JAX_{abi.upper()}", "1"),
                ("MPI4JAX_MODULE_NAME", module),
            ]
        )
    elif sys.platform.startswith("linux"):
        # mpicc may use a C compiler for linking.
        libraries.append("stdc++")

    thread_flags = ["-pthread"] if sys.platform.startswith("linux") else []
    return Extension(
        name=f"{CPP_SUBMODULE_NAME}.{module}",
        sources=[
            f"{CPP_SUBMODULE_PATH}/mpi_xla_bridge_{backend}.cpp",
            os.path.join(nanobind.source_dir(), "nb_combined.cpp"),
        ],
        depends=depends,
        include_dirs=include_dirs,
        libraries=libraries,
        language="c++",
        extra_compile_args=["-std=c++17", "-fvisibility=hidden", *thread_flags],
        extra_link_args=thread_flags,
        define_macros=macros,
        py_limited_api=limited_api,
        **link_options,
    )


def get_extensions(mpi_abi_includes):
    import jax.ffi
    import nanobind

    include_dirs = [
        nanobind.include_dir(),
        os.path.join(os.path.dirname(nanobind.__file__), "ext", "robin_map", "include"),
        jax.ffi.include_dir(),
    ]

    if mpi_abi_includes:
        backends = {"cpu": include_dirs}
        if sys.platform == "linux":
            cuda_include_dirs = get_cuda_info(link_runtime=False)["compile"]
            if cuda_include_dirs:
                backends["cuda"] = include_dirs + cuda_include_dirs

        return [
            get_bridge_extension(backend, dirs, abi=abi, mpi_include=mpi_include)
            for abi, mpi_include in mpi_abi_includes.items()
            for backend, dirs in backends.items()
        ]

    extensions = [get_bridge_extension("cpu", include_dirs)]
    if sys.platform == "win32":
        return extensions

    cuda_info = get_cuda_info()

    if cuda_info["compile"] and cuda_info["libdirs"]:
        extensions.append(
            get_bridge_extension(
                "cuda",
                include_dirs + cuda_info["compile"],
                library_dirs=cuda_info["libdirs"],
                libraries=cuda_info["libs"],
                runtime_library_dirs=cuda_info["rpaths"],
            )
        )
    else:
        print_warning("CUDA path not found", "(GPU extensions will not be built)")

    if os.environ.get("MPI4JAX_BUILD_SYCL") == "0":
        return extensions

    sycl_info = get_sycl_info()
    if sycl_info["compile"] and sycl_info["libdirs"]:
        extensions.append(
            get_bridge_extension(
                "xpu",
                include_dirs + sycl_info["compile"],
                library_dirs=sycl_info["libdirs"],
                libraries=sycl_info["libs"],
            )
        )
    else:
        print_warning(
            "SYCL (Intel Basekit) path not found",
            "(XPU extensions will not be built)",
        )

    return extensions


class NativeBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        mpi_abi_includes = get_mpi_abi_includes()
        extensions = get_extensions(mpi_abi_includes)
        build_data["pure_python"] = False
        if all(extension.py_limited_api for extension in extensions):
            platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
            build_data["tag"] = f"cp312-abi3-{platform}"
        else:
            build_data["infer_tag"] = True

        self.build_dir = TemporaryDirectory(prefix="mpi4jax-")
        build_dir = pathlib.Path(self.build_dir.name)
        command = BridgeBuildExt(Distribution({"ext_modules": extensions}))
        command.runtime_mpi = bool(mpi_abi_includes)
        command.inplace = version == "editable"
        command.build_lib = str(build_dir / "lib")
        command.build_temp = str(build_dir / "temp")
        command.ensure_finalized()
        command.run()

        if not command.inplace:
            for output in command.get_outputs():
                destination = pathlib.Path(output).relative_to(command.build_lib)
                build_data["force_include"][output] = destination.as_posix()

    def finalize(self, version, build_data, artifact_path):
        self.build_dir.cleanup()
