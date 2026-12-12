import os
import sys
import shlex
import shutil

import importlib.util
import pathlib
import fnmatch

from setuptools import setup, find_packages
from setuptools.command.build import build
from setuptools.extension import Extension
from setuptools.command.build_ext import build_ext

here = os.path.abspath(os.path.dirname(__file__))

# ensure vendored versioneer is on path
sys.path.insert(0, here)
import versioneer  # noqa: E402

try:
    import nanobind  # noqa: F401

    HAS_NANOBIND = True
except ImportError:
    HAS_NANOBIND = False

try:
    import mpi4py  # noqa: F401
except ImportError:
    HAS_MPI4PY = False
else:
    HAS_MPI4PY = True


##############
# Requirements

JAX_MINIMUM_VERSION = "0.6.0"

BASE_DEPENDENCIES = ["mpi4py>=3.0.1", "numpy", f"jax>={JAX_MINIMUM_VERSION}"]

DEV_DEPENDENCIES = [
    "pytest>=6",
    "pytest-cov>=2.10.1",
    "coverage[toml]>=5",
    "pre-commit",
    "black==23.9",
    "flake8==3.9.2",
    "tqdm>=4.52",
]

CPP_SUBMODULE_NAME = "mpi4jax._src.xla_bridge"
CPP_SUBMODULE_PATH = "mpi4jax/_src/xla_bridge"


#######
# Utils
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


# /end Utils
############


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


class custom_build(build):
    def initialize_options(self):
        super().initialize_options()
        if get_mpi_abi_includes():
            self.build_base = os.path.join(self.build_base, "mpiabi")


class custom_build_ext(build_ext):
    def build_extensions(self):
        if get_mpi_abi_includes():
            # Both variants compile the same sources with different MPI headers.
            build_temp = self.build_temp
            try:
                for ext in self.extensions:
                    module = ext.name.rsplit(".", 1)[-1]
                    self.build_temp = os.path.join(build_temp, module)
                    self.build_extension(ext)
            finally:
                self.build_temp = build_temp
            return

        mpi_compiler = os.environ.get("MPI4JAX_BUILD_MPICC", shutil.which("mpicc"))
        if mpi_compiler is None or not os.path.exists(mpi_compiler):
            raise RuntimeError(
                "MPI4JAX_BUILD_MPICC invalid and no MPI compiler found in PATH."
                "Please set MPI4JAX_BUILD_MPICC to the path of the MPI compiler."
            )
        mpi_cmd = shlex.split(mpi_compiler)

        for exe in (
            "compiler",
            "compiler_so",
            "compiler_cxx",
            "compiler_so_cxx",
            "linker_so",
            "linker_so_cxx",
        ):
            if not hasattr(self.compiler, exe):
                # compatiblity with older setuptools
                # cxx options require >=72.2.0
                continue

            # peel off compiler executable but keep flags
            current_flags = getattr(self.compiler, exe)[1:]
            self.compiler.set_executable(exe, [*mpi_cmd, *current_flags])

        build_ext.build_extensions(self)


################
# Cuda detection


# partly taken from JAX
# https://github.com/google/jax/blob/4cca2335220dcc953edd2ac764b2387e53527495/jax/_src/lib/__init__.py#L129
def get_cuda_paths_from_nvidia_pypi():
    # try to check if nvidia-cuda-nvcc-cu* is installed
    # we need to get the site-packages of this install. to do so we use
    # mpi4py which must be installed
    mpi4py_spec = importlib.util.find_spec("mpi4py")

    # This should never happen, because we already checked it can be imported
    # But to be on the safe side, we throw this informative error.
    if mpi4py_spec is None:
        raise RuntimeError(
            "When building mpi4jax with --no-build-isolation "
            "you must install the dependencies, such as mpi4py and nanobind, "
            "yourself.\n\n"
            "Just run ``pip install nanobind mpi4py`` to fix this error."
        )

    depot_path = pathlib.Path(os.path.dirname(mpi4py_spec.origin)).parent

    # If the pip package nvidia-cuda-nvcc-cu11 is installed, it should have
    # both of the things XLA looks for in the cuda path, namely bin/ptxas and
    # nvvm/libdevice/libdevice.10.bc
    #
    # The files are split in two sets of directories, so we return both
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


def get_cuda_info():
    cuda_info = {"compile": [], "libdirs": [], "libs": [], "rpaths": []}

    # First check if the nvidia-cuda-nvcc-cu* package is installed. We ignore CUDA_ROOT
    # because that is the same behaviour of jax.
    cuda_paths = get_cuda_paths_from_nvidia_pypi()

    # If not, try to find the CUDA_PATH by hand
    if len(cuda_paths) > 0:
        nvidia_pypi_package = True
    else:
        nvidia_pypi_package = False
        _cuda_path = get_cuda_path()
        if _cuda_path is None:
            cuda_paths = []
        else:
            cuda_paths = [_cuda_path]

    if len(cuda_paths) == 0:
        return cuda_info

    for cuda_path in cuda_paths:
        incdir = os.path.join(cuda_path, "include")
        if os.path.isdir(incdir):
            cuda_info["compile"].append(incdir)

        for libdir in ("lib64", "lib"):
            full_dir = os.path.join(cuda_path, libdir)
            if os.path.isdir(full_dir):
                cuda_info["libdirs"].append(full_dir)

    # We need to link against libcudart.so
    #   - If we are using standard CUDA installations, we simply add a link flag to
    #     libcudart.so
    #   - If we are using the nvidia-cuda-nvcc-cu* package, we need to find the exact
    #     version of libcudart.so to link against because the the package does not provide
    #     a generic binding to libcudart.so but only libcudart.so.XX.
    #
    # Moreover, if we are using nvidia-cuda-nvcc we must add @rpath (runtime search paths)
    # because we do not expect the user to set LD_LIBRARY_PATH to the nvidia-cuda-nvcc
    # package.
    if not nvidia_pypi_package:
        cuda_info["libs"].append("cudart")
    else:
        possible_libcudart = find_files(cuda_paths, "libcudart.so*")

        if "libcudart.so" in possible_libcudart:
            # If generic symlink is present, use standard linker flag.
            # In theory with nvidia-cuda-nvcc-cu12 we should never reach this point
            # But in the future they might fix it.
            cuda_info["libs"].append("cudart")
        elif len(possible_libcudart) > 0:
            # This should be the standard case for nvidia-cuda-nvcc-cu*
            # where we find a library libcudart.so.XX . The syntax to link to a
            # specific version is -l:libcudart.so.XX
            # We arbitrarily choose the first one
            # and we add the runtime search path accordingly
            lib_to_link = possible_libcudart[0]
            cuda_info["libs"].append(f":{os.path.basename(lib_to_link)}")
            cuda_info["rpaths"].append(os.path.dirname(lib_to_link))
        else:
            # If we cannot find libcudart.so, we cannot build the extension
            # This should never happen with nvidia-cuda-nvcc-cu* package
            cuda_info["libs"].append("cudart")

    print("\n\nCUDA INFO:", cuda_info, "\n\n")
    return cuda_info


# /end Cuda detection
#####################


def get_nanobind_include_dirs():
    """Get include directories required for nanobind."""
    nb_dir = os.path.dirname(nanobind.__file__)
    return [
        nanobind.include_dir(),
        os.path.join(nb_dir, "ext", "robin_map", "include"),
    ]


def get_nanobind_source():
    """Get the nb_combined.cpp source file path."""
    return os.path.join(nanobind.source_dir(), "nb_combined.cpp")


def get_bridge_extension(include_dirs, abi=None, mpi_include=None, backend="cpu"):
    module = f"mpi_xla_bridge_{backend}"
    depends = [f"{CPP_SUBMODULE_PATH}/mpi_ops_common.h"]
    # OMPI_SKIP_MPICXX disables the deprecated Open MPI C++ bindings.
    macros = [("OMPI_SKIP_MPICXX", "1"), ("NB_COMPACT_ASSERTIONS", "1")]
    if abi:
        module = f"{module}_{abi}"
        include_dirs = [mpi_include, *include_dirs]
        depends.extend([f"{CPP_SUBMODULE_PATH}/mpi_dlopen.h", f"{mpi_include}/mpi.h"])
        libraries = ["dl"] if sys.platform == "linux" else []
        macros.extend(
            [(f"MPI4JAX_{abi.upper()}", "1"), ("MPI4JAX_MODULE_NAME", module)]
        )
    else:
        # On Linux mpicc typically uses a C compiler and needs libstdc++ explicitly.
        libraries = ["stdc++"] if sys.platform.startswith("linux") else []

    return Extension(
        name=f"{CPP_SUBMODULE_NAME}.{module}",
        sources=[
            f"{CPP_SUBMODULE_PATH}/mpi_xla_bridge_{backend}.cpp",
            get_nanobind_source(),
        ],
        depends=depends,
        include_dirs=include_dirs,
        libraries=libraries,
        language="c++",
        extra_compile_args=["-std=c++17", "-fvisibility=hidden"],
        define_macros=macros,
    )


def get_extensions():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    require_extensions = any(
        cmd.startswith(subcmd) for subcmd in ("install", "build", "bdist", "develop")
    )

    if not HAS_MPI4PY or not HAS_NANOBIND:
        # this should only happen when using python setup.py
        # or pip install --no-build-isolation
        if require_extensions:
            print_warning(
                "mpi4py and/or nanobind are not installed.",
                "When using pip install --no-build-isolation or python setup.py, ",
                "they MUST be installed BEFORE attempting to install mpi4jax.",
                "",
                "To fix this error, install mpi4py and nanobind.",
            )
            raise RuntimeError("Building mpi4jax requires mpi4py and nanobind")
        else:
            return []

    extensions = []

    # Get jaxlib include directory for XLA FFI headers (required for C++ extensions)
    jaxlib_include = None
    try:
        import jax.ffi

        jaxlib_include = jax.ffi.include_dir()
    except (ImportError, AttributeError):
        pass

    # Add nanobind-based C++ extension for CPU with XLA FFI support
    # This is required - fail the build if not available
    if not jaxlib_include:
        if require_extensions:
            raise RuntimeError(
                "Building mpi4jax requires jax.ffi.include_dir() to be available. "
                f"Please ensure jax >= {JAX_MINIMUM_VERSION} is installed."
            )
    else:
        include_dirs = get_nanobind_include_dirs() + [jaxlib_include]

        mpi_abi_includes = get_mpi_abi_includes()
        if mpi_abi_includes:
            backends = {"cpu": include_dirs}
            if sys.platform == "linux":
                cuda_include_dirs = get_cuda_info()["compile"]
                if cuda_include_dirs:
                    backends["cuda"] = include_dirs + cuda_include_dirs

            return [
                get_bridge_extension(dirs, abi, mpi_include, backend)
                for abi, mpi_include in mpi_abi_includes.items()
                for backend, dirs in backends.items()
            ]
        extensions.append(get_bridge_extension(include_dirs))

    cuda_info = get_cuda_info()

    # Add nanobind-based C++ extension for CUDA with XLA FFI support
    if (
        HAS_NANOBIND
        and jaxlib_include
        and cuda_info["compile"]
        and cuda_info["libdirs"]
    ):
        cuda_cpp_include_dirs = (
            get_nanobind_include_dirs() + [jaxlib_include] + cuda_info["compile"]
        )

        cuda_cpp_extra_args = {}
        if len(cuda_info["rpaths"]) > 0:
            cuda_cpp_extra_args["runtime_library_dirs"] = cuda_info["rpaths"]

        # On Linux, we need to explicitly link against libstdc++ when using mpicc
        cuda_cpp_libs = list(cuda_info["libs"])
        if sys.platform.startswith("linux"):
            cuda_cpp_libs.append("stdc++")

        cuda_cpp_extension = Extension(
            name=f"{CPP_SUBMODULE_NAME}.mpi_xla_bridge_cuda",
            sources=[
                f"{CPP_SUBMODULE_PATH}/mpi_xla_bridge_cuda.cpp",
                get_nanobind_source(),
            ],
            include_dirs=cuda_cpp_include_dirs,
            library_dirs=cuda_info["libdirs"],
            libraries=cuda_cpp_libs,
            language="c++",
            extra_compile_args=["-std=c++17", "-fvisibility=hidden"],
            # OMPI_SKIP_MPICXX: ignore deprecated OpenMPI C++ bindings
            # NB_COMPACT_ASSERTIONS: nanobind compact assertion mode
            define_macros=[("OMPI_SKIP_MPICXX", "1"), ("NB_COMPACT_ASSERTIONS", "1")],
            **cuda_cpp_extra_args,
        )
        extensions.append(cuda_cpp_extension)
    else:
        print_warning("CUDA path not found", "(GPU extensions will not be built)")

    # Add nanobind-based C++ extension for XPU/SYCL with XLA FFI support
    sycl_info = get_sycl_info()
    if (
        HAS_NANOBIND
        and jaxlib_include
        and sycl_info["compile"]
        and sycl_info["libdirs"]
    ):
        xpu_cpp_include_dirs = (
            get_nanobind_include_dirs() + [jaxlib_include] + sycl_info["compile"]
        )

        xpu_cpp_libs = list(sycl_info["libs"])
        if sys.platform.startswith("linux"):
            xpu_cpp_libs.append("stdc++")

        xpu_cpp_extension = Extension(
            name=f"{CPP_SUBMODULE_NAME}.mpi_xla_bridge_xpu",
            sources=[
                f"{CPP_SUBMODULE_PATH}/mpi_xla_bridge_xpu.cpp",
                get_nanobind_source(),
            ],
            include_dirs=xpu_cpp_include_dirs,
            library_dirs=sycl_info["libdirs"],
            libraries=xpu_cpp_libs,
            language="c++",
            extra_compile_args=["-std=c++17", "-fvisibility=hidden"],
            # OMPI_SKIP_MPICXX: ignore deprecated OpenMPI C++ bindings
            # NB_COMPACT_ASSERTIONS: nanobind compact assertion mode
            define_macros=[("OMPI_SKIP_MPICXX", "1"), ("NB_COMPACT_ASSERTIONS", "1")],
        )
        extensions.append(xpu_cpp_extension)
    else:
        print_warning(
            "SYCL (Intel Basekit) path not found",
            "(XPU extensions will not be built)",
        )

    return extensions


# get the long description from the README file
with open(os.path.join(here, "README.rst"), encoding="utf-8") as f:
    long_description = f.read()


cmdclass = versioneer.get_cmdclass()
cmdclass.update(build=custom_build, build_ext=custom_build_ext)

setup(
    name="mpi4jax",
    author="Filippo Vicentini",
    author_email="filippovicentini@gmail.com",
    description=(
        "Zero-copy MPI communication of JAX arrays, "
        "for turbo-charged HPC applications in Python ⚡"
    ),
    long_description=long_description,
    url="https://github.com/mpi4jax/mpi4jax",
    license="MIT",
    version=versioneer.get_version(),
    cmdclass=cmdclass,
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: C++",
        "Development Status :: 3 - Alpha",
        "Environment :: GPU :: NVIDIA CUDA",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: MacOS :: MacOS X",
        "Operating System :: POSIX :: Linux",
        "Operating System :: Unix",
        "Topic :: Scientific/Engineering",
    ],
    packages=find_packages(),
    ext_modules=get_extensions(),
    python_requires=">=3.10",
    install_requires=BASE_DEPENDENCIES,
    extras_require={
        "dev": DEV_DEPENDENCIES,
    },
    package_data={"mpi4jax": ["_src/_latest_jax_version.txt"]},
    zip_safe=False,
)
