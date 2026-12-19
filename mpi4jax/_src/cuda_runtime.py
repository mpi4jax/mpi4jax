import os
from ctypes import CDLL
from ctypes.util import find_library
from functools import cache
from importlib.util import find_spec
from pathlib import Path


@cache
def load_cudart():
    nvidia = find_spec("nvidia")
    candidates = []
    if nvidia is not None:
        for location in nvidia.submodule_search_locations or ():
            candidates.extend(
                str(path)
                for path in sorted(
                    Path(location).glob("*/lib/libcudart.so.*"), reverse=True
                )
            )

    system_library = find_library("cudart")
    if system_library:
        candidates.append(system_library)
    candidates.extend(
        ("libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0", "libcudart.so")
    )

    candidates = tuple(dict.fromkeys(candidates))
    # Reuse a loaded runtime before opening another copy.
    for mode in (os.RTLD_NOLOAD, os.RTLD_LOCAL):
        for candidate in candidates:
            try:
                return CDLL(candidate, mode=mode)
            except OSError:
                continue
    raise ImportError("Cannot load libcudart from an NVIDIA wheel or the system.")
