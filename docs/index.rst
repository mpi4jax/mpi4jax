.. image:: _static/mpi4jax-logo.png
   :alt: mpi4jax logo
   :width: 320px

.. |mpi-gradient-diagram| image:: _static/mpi4jax-autodiff.svg
   :alt: Rank 0 sends its left cell value of 1 to rank 1. Rank 1 sends back a
         gradient of +2, which rank 0 uses to update the left cell value to 0.
   :width: 720px

.. include:: ../README.rst
   :start-after: .. readme-content

.. toctree::
   :maxdepth: 2
   :caption: Contents

   installation
   usage
   shallow-water
   sharp-bits
   troubleshooting
   api
   developers
   Release notes <https://github.com/mpi4jax/mpi4jax/releases>

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
