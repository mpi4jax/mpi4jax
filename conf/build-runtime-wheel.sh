#!/usr/bin/env bash
set -euo pipefail

build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT

python -m venv "$build_dir/build"
source "$build_dir/build/bin/activate"
# Use the oldest supported XLA FFI headers so newer JAX runtimes can load the wheel.
python -m pip install hatchling hatch-vcs "setuptools>=82.0.1" mpi4py nanobind "jax==0.6.2" abi3audit
if [[ "$(uname -s)" == Linux ]]; then
    python -m pip install auditwheel nvidia-cuda-nvcc-cu12 nvidia-cuda-runtime-cu12
fi
for mpi in mpich openmpi; do
    python -m venv "$build_dir/$mpi"
    "$build_dir/$mpi/bin/python" -m pip install "$mpi"
done

MPI4JAX_BUILD_MPICH_INCLUDE="$build_dir/mpich/include" \
MPI4JAX_BUILD_OPENMPI_INCLUDE="$build_dir/openmpi/include" \
    python -m pip wheel --no-build-isolation --no-deps . -w "$build_dir/wheels"

wheel=("$build_dir"/wheels/*-cp312-abi3-*.whl)
if [[ "$(uname -s)" == Linux ]]; then
    auditwheel repair --plat "manylinux_2_28_$(uname -m)" -w dist "${wheel[0]}"
else
    mkdir -p dist
    cp "${wheel[0]}" dist/
fi
abi3audit --strict dist/*-cp312-abi3-*.whl
