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

Building from source via ``pip`` requires a working MPI installation. If you don't already have MPI and want to get started as quickly as possible, try ``conda``, which bundles the MPI library (but remember `not to mix pip and conda <https://www.anaconda.com/blog/using-pip-in-a-conda-environment>`_).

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
      $ pip install nanobind
      $ pip install mpi4jax --no-build-isolation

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

On Linux and macOS, set both variables to the directories containing the MPICH
and Open MPI native ABI ``mpi.h`` files.

.. code:: bash

   MPI4JAX_BUILD_MPICH_INCLUDE=/path/to/mpich/include \
   MPI4JAX_BUILD_OPENMPI_INCLUDE=/path/to/openmpi/include \
     python -m pip wheel --no-deps .

Use the wheel with MPICH or Open MPI on Linux and macOS, or Intel MPI on Linux.
Use the launcher from the same MPI installation as ``mpi4py``.

On Linux, wheels built with CUDA headers also include the CUDA bridge. Set
:envvar:`CUDA_ROOT` to a CUDA toolkit directory at build time or install the
NVIDIA CUDA 12 compiler and runtime packages in the build environment. The
bridge loads ``libcudart`` when first used and can find it in an NVIDIA runtime
wheel or on the system. Use a source build for XPU or other MPI ABIs.


Installation with NVIDIA GPU support (CUDA)
-------------------------------------------

.. note::

   There are 3 ways to install jax with CUDA support:
   - using a pypi-distributed CUDA installation (suggested by jax developers) ``pip install -U 'jax[cuda12]'`` 
   - using the locally-installed CUDA version, which must be compatible with jax. ``pip install -U 'jax[cuda12_local]'`` 
   The procedure to install ``mpi4jax`` for the two situations is different.

To use ``mpi4jax`` with pypi-distributed nvidia packages, which is the preferred way to install jax, you **must** install ``mpi4jax`` disabling
the build-time-isolation in order for it to link to the libraries in the nvidia-cuda-nvcc-cu12 package. To do so, run the following command:

.. code:: bash

   # assuming pip install -U 'jax[cuda12]' has been run
   $ pip install nanobind
   $ pip install mpi4jax --no-build-isolation

Alternatively, if you want to install ``mpi4jax`` with a locally-installed CUDA version, you can run the following command we need 
to be able to locate the CUDA headers on your system. If they are not detected automatically, you can set the environment 
variable :envvar:`CUDA_ROOT` when installing ``mpi4jax``::

   $ CUDA_ROOT=/usr/local/cuda pip install --no-build-isolation mpi4jax

Direct communication from GPU memory requires a CUDA-aware MPI library.
Use that library with ``mpi4py`` and launch ranks with its MPI launcher.
When MPI reports CUDA support, mpi4jax passes CUDA buffers directly to MPI.
For other configurations, mpi4jax stages data through host memory.

.. seealso::

   Read :ref:`here <gpu-usage>` on how to use zero-copy GPU communication after installation.


Installation with Intel GPU/XPU support
---------------------------------------

``mpi4jax`` supports communication of JAX arrays stored in Intel GPU/XPU memory, via JAX's ``xpu`` backend.

**Requirements:**

- `Intel extension for OpenXLA <https://github.com/intel/intel-extension-for-openxla>`__ at least in version 0.3.0.
- SYCL headers and libraries, which come as part of the `Intel oneAPI Base Toolkit <https://www.intel.com/content/www/us/en/developer/tools/oneapi/ai-analytics-toolkit.html>`__.
- Optionally, `Intel MPI <https://software.intel.com/content/www/us/en/develop/tools/oneapi/components/mpi-library.html>`__ with Intel XPU/GPU support.
  To leverage this, you also need to rebuild `mpi4py <https://mpi4py.readthedocs.io/en/stable/install.html>`__ to ensure it is linked to the XPU/GPU aware MPI implementation.

An example setup is found in the `mpi4jax test suite <https://github.com/mpi4jax/mpi4jax/tree/main/.github/workflows/build-xpu-ext.yml>`__.
