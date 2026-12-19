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

A source build requires a C++17 compiler and an MPI development installation.
Build from source for XPU support or to use an MPI implementation beyond those
supported by the wheels.

.. code:: bash

   $ pip install --no-binary=mpi4jax mpi4jax


Selecting the MPI distribution
------------------------------

The prebuilt wheels use the MPI library loaded by ``mpi4py``. They support
MPICH and Open MPI, plus Intel MPI on Linux. Use the launcher from the same
MPI installation as ``mpi4py``.

On Linux and macOS, a source build uses ``mpicc`` from your ``PATH`` by
default. Set :envvar:`MPI4JAX_BUILD_MPICC` to choose a different wrapper. Use
the wrapper from the same MPI installation that ``mpi4py`` loads at runtime.

.. code:: bash

   $ MPI4JAX_BUILD_MPICC=/path/to/mpi/bin/mpicc pip install --no-binary=mpi4jax mpi4jax

To see which MPI library ``mpi4py`` loads, run the following command.

.. code:: bash

   $ python -c "from mpi4py import MPI; print(MPI.Get_library_version())"

.. seealso::

   See the `mpi4py installation guide <https://mpi4py.readthedocs.io/en/stable/install.html>`_
   for instructions on selecting the MPI library used by ``mpi4py``.


Native Windows installation
---------------------------

The native Windows build supports x64 CPU execution with
`Microsoft MPI <https://learn.microsoft.com/en-us/message-passing-interface/microsoft-mpi>`_.
Install both the MS-MPI runtime and SDK, plus the
`Microsoft C++ Build Tools <https://learn.microsoft.com/en-us/cpp/build/building-on-the-command-line>`_
with the Desktop development with C++ workload.

From an x64 Developer PowerShell, check that ``mpiexec`` is on ``PATH`` and
that :envvar:`MSMPI_INC` and :envvar:`MSMPI_LIB64` point to the SDK's include
and x64 library directories. With x64 Python active, build from the mpi4jax
source checkout. Then verify that both ranks can import it.

.. code:: powershell

   python -m pip install 'jax[cpu]'
   python -m pip install .
   mpiexec -n 2 python -c "from mpi4py import MPI; import mpi4jax; print(MPI.COMM_WORLD.Get_rank())"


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

``mpi4jax`` supports communication of JAX arrays stored in Intel GPU/XPU memory, via JAX's ``oneapi`` backend.

**Requirements:**

- JAX with the Intel oneAPI PJRT plugin, installed via ``pip install "jax[oneapi]"``.
- SYCL headers and libraries, which come as part of the `Intel oneAPI Base Toolkit <https://www.intel.com/content/www/us/en/developer/tools/oneapi/ai-analytics-toolkit.html>`__.

By default, ``mpi4jax`` copies data through host memory before passing it to MPI, so it does not require a GPU-aware MPI library.

.. seealso::

   Read :ref:`here <xpu-usage>` on how to use zero-copy XPU communication after installation.

An example setup is found in the `mpi4jax test suite <https://github.com/mpi4jax/mpi4jax/tree/main/.github/workflows/build-xpu-ext.yml>`__.

If oneAPI is installed and you only need CPU or CUDA support, set
:envvar:`MPI4JAX_BUILD_SYCL` to ``0`` to skip the XPU extension when building
from source.

.. code:: bash

   $ MPI4JAX_BUILD_SYCL=0 python -m pip install --no-binary=mpi4jax mpi4jax
