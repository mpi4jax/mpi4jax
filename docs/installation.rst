Installation
============

Basic installation
------------------

Start by `installing a suitable version of JAX and jaxlib <https://github.com/google/jax#installation>`_. If you don't plan on using ``mpi4jax`` on GPU, the following will do:

.. code:: bash

   $ pip install 'jax[cpu]'

.. note::

   Much of the functionality we need has recently been added to JAX, which itself is changing frequently. Therefore, ``mpi4jax`` has somewhat strict requirements on the supported versions of JAX and jaxlib. Be prepared to upgrade!

Install mpi4jax with pip or conda. For a conda installation, install MPI,
mpi4py, and mpi4jax in the same environment through conda.

.. code:: bash

   $ pip install mpi4jax
   $ conda install -c conda-forge mpi4jax

Prebuilt wheels are available for GIL-enabled CPython 3.12 and later on Linux
x86-64 and Apple Silicon macOS. If pip finds no compatible wheel, it builds
mpi4jax from source.

.. warning::

   We advise against using the conda installation in HPC environments because it is not possible to change the MPI library ``mpi4py`` is linked against.

And that is it! If you are familiar with MPI, you should in principle be able to get started right away. However, we recommend that you have a look at :doc:`sharp-bits`, to make sure that you are aware of some of the pitfalls of ``mpi4jax``.

Building from source
--------------------

A source build requires a C++17 compiler and an MPI development installation
that provides ``mpicc``. Build from source for XPU support or to use an MPI
implementation beyond those supported by the wheels.

.. code:: bash

   $ pip install --no-binary=mpi4jax mpi4jax


Selecting the MPI distribution
------------------------------

The prebuilt wheels use the MPI library loaded by ``mpi4py``. They support
MPICH and Open MPI, plus Intel MPI on Linux. Use the launcher from the same
MPI installation as ``mpi4py``.

For a source build, the build uses ``mpicc`` from your ``PATH`` by default.
Set :envvar:`MPI4JAX_BUILD_MPICC` to choose a different wrapper. Use the
wrapper from the same MPI installation that ``mpi4py`` loads at runtime.

.. code:: bash

   $ MPI4JAX_BUILD_MPICC=/path/to/mpi/bin/mpicc pip install --no-binary=mpi4jax mpi4jax

To see which MPI library ``mpi4py`` loads, run the following command.

.. code:: bash

   $ python -c "from mpi4py import MPI; print(MPI.Get_library_version())"

.. seealso::

   See the `mpi4py installation guide <https://mpi4py.readthedocs.io/en/stable/install.html>`_
   for instructions on selecting the MPI library used by ``mpi4py``.


Installation with NVIDIA GPU support (CUDA)
-------------------------------------------

The Linux x86-64 wheel includes the CUDA bridge. It loads the CUDA runtime
from an NVIDIA Python package or a system installation when first used.

To build CUDA support from source, you also need the CUDA headers and runtime
library. For a local toolkit, set :envvar:`CUDA_ROOT` to its installation
directory.

.. code:: bash

   $ CUDA_ROOT=/usr/local/cuda pip install --no-binary=mpi4jax mpi4jax

If you use the NVIDIA packages installed by ``jax[cuda12]``, install the
build dependencies first and use ``--no-build-isolation`` so the build can
find those packages in your Python environment.

.. code:: bash

   $ pip install hatchling hatch-vcs 'setuptools>=82.0.1' mpi4py nanobind
   $ pip install --no-binary=mpi4jax --no-build-isolation mpi4jax

To pass GPU buffers directly to MPI, use a CUDA-aware MPI installation with
``mpi4py``. See :ref:`gpu-usage` for capability detection and overrides.


Installation with Intel GPU/XPU support
---------------------------------------

``mpi4jax`` supports communication of JAX arrays stored in Intel GPU/XPU memory, via JAX's ``xpu`` backend.

**Requirements:**

- `Intel extension for OpenXLA <https://github.com/intel/intel-extension-for-openxla>`__ at least in version 0.3.0.
- SYCL headers and libraries, which come as part of the `Intel oneAPI Base Toolkit <https://www.intel.com/content/www/us/en/developer/tools/oneapi/ai-analytics-toolkit.html>`__.
- Optionally, `Intel MPI <https://software.intel.com/content/www/us/en/develop/tools/oneapi/components/mpi-library.html>`__ with Intel XPU/GPU support.
  To leverage this, you also need to rebuild `mpi4py <https://mpi4py.readthedocs.io/en/stable/install.html>`__ to ensure it is linked to the XPU/GPU aware MPI implementation.

An example setup is found in the `mpi4jax test suite <https://github.com/mpi4jax/mpi4jax/tree/main/.github/workflows/build-xpu-ext.yml>`__.

If oneAPI is installed and you only need CPU or CUDA support, set
:envvar:`MPI4JAX_BUILD_SYCL` to ``0`` to skip the XPU extension when building
from source.

.. code:: bash

   $ MPI4JAX_BUILD_SYCL=0 python -m pip install --no-binary=mpi4jax mpi4jax
