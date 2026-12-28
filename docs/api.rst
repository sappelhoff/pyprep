:orphan:

.. _api_documentation:

=================
API Documentation
=================

The :class:`~pyprep.NoisyChannels` class
----------------------------------------

.. currentmodule:: pyprep

.. autosummary::
   :toctree: generated/

   NoisyChannels

The :class:`~pyprep.Reference` class
------------------------------------

.. autosummary::
   :toctree: generated/

   Reference

The :class:`~pyprep.PrepPipeline` class
---------------------------------------

.. autosummary::
   :toctree: generated/

   PrepPipeline

The :mod:`~pyprep.ransac` module
================================

.. automodule:: pyprep.ransac
   :no-members:
   :no-inherited-members:

.. currentmodule:: pyprep.ransac

.. autosummary::
   :toctree: generated/

   find_bad_by_ransac

Logging
=======

pyprep uses the standard :mod:`logging` module, with a logger named ``pyprep``. By
default, only warnings and errors are shown. To see what the pipeline decides, call:

.. code-block:: python

   pyprep.setup_logging("info")

If your application configures logging itself, it receives the records of pyprep
anyway. Then only set their level:

.. code-block:: python

   pyprep.set_log_level("info")

MNE's messages and the progress bar of RANSAC are controlled by
:func:`mne.set_log_level`.

.. currentmodule:: pyprep

.. autosummary::
   :toctree: generated/

   setup_logging
   set_log_level
