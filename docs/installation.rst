Installation
============

Basic installation
------------------

Start by `installing a suitable version of JAX and jaxlib <https://github.com/google/jax#installation>`_. If you don't plan on using ``mpi4jax`` on GPU, the following will do:

.. code:: bash

   $ pip install 'jax[cpu]'

.. note::

   Much of the functionality we need has recently been added to JAX, which itself is changing frequently. Therefore, ``mpi4jax`` has somewhat strict requirements on the supported versions of JAX and jaxlib. Be prepared to upgrade!

We recommend that you use ``pip`` to install mpi4jax (but a distribution is also available via ``conda`` which will work if MPI, mpi4py and mpi4jax are all installed through conda ):

.. code:: bash

   $ pip install mpi4jax
   $ conda install -c conda-forge mpi4jax

On supported platforms, pip installs a prebuilt wheel for GIL-enabled CPython
3.12 and later. The Linux x86-64 wheel targets manylinux_2_28. The macOS wheel
targets Apple Silicon. Both use the CPython stable ABI and load MPI from the
installation used by ``mpi4py``.

To build against a specific MPI or CUDA installation, request the source
distribution. A source build requires a working MPI installation.

.. code:: bash

   $ pip install --no-binary=mpi4jax mpi4jax

Other Python versions and platforms can also build from source. Conda can
install MPI with mpi4jax in the same environment.

.. warning::

   We advise against using the conda installation in HPC environments because it is not possible to change the MPI library ``mpi4py`` is linked against.

And that is it! If you are familiar with MPI, you should in principle be able to get started right away. However, we recommend that you have a look at :doc:`sharp-bits`, to make sure that you are aware of some of the pitfalls of ``mpi4jax``.

Selecting the MPI distribution
------------------------------

For a source build, use the same MPI installation for ``mpicc`` and for
``mpi4py`` at runtime.

.. warning::

   When building against an existing ``mpi4py`` installation, use ``--no-build-isolation``.

   .. code:: bash

      # if mpi4py and JAX are already installed
      $ pip install hatchling hatch-vcs 'setuptools>=82.0.1' nanobind
      $ pip install --no-binary=mpi4jax --no-build-isolation mpi4jax

To check which MPI library both libraries link to, run the following command in your
prompt.

.. code:: bash

	$ python -c "import mpi4py; print(mpi4py.get_config())"

If you wish to use a specific MPI library (only possible when using ``pip``), it is
usually sufficient to specify the ``MPICC`` environment variable *before* installing
``mpi4py``.

.. seealso::

   In doubt, please refer to `the mpi4py documentation <https://mpi4py.readthedocs.io/en/stable/install.html>`_.


Building a wheel with runtime MPI selection
-------------------------------------------

On Linux and macOS, build with the MPICH and Open MPI native ABI headers.

.. code:: bash

   MPI4JAX_BUILD_MPICH_INCLUDE=/path/to/mpich/include \
   MPI4JAX_BUILD_OPENMPI_INCLUDE=/path/to/openmpi/include \
     python -m pip wheel --no-deps .

The wheel supports MPICH and Open MPI on Linux and macOS, plus Intel MPI on
Linux. Use the launcher from the same MPI installation as ``mpi4py``.

To include the CUDA bridge on Linux, set :envvar:`CUDA_ROOT` to a CUDA toolkit
directory, or install ``nvidia-cuda-nvcc-cu12`` and ``nvidia-cuda-runtime-cu12``
in the build environment and pass ``--no-build-isolation``. The bridge finds
``libcudart`` in an NVIDIA wheel or on the system when first used.

Use a source build for XPU or other MPI ABIs.


Installation with NVIDIA GPU support (CUDA)
-------------------------------------------

For a source build against the NVIDIA packages installed by ``jax[cuda12]``,
install the build dependencies and disable build isolation.

.. code:: bash

   $ pip install hatchling hatch-vcs 'setuptools>=82.0.1' nanobind
   $ pip install --no-build-isolation --no-binary=mpi4jax mpi4jax

For a source build against a local CUDA toolkit, set :envvar:`CUDA_ROOT`.

.. code:: bash

   $ CUDA_ROOT=/usr/local/cuda pip install --no-build-isolation --no-binary=mpi4jax mpi4jax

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
