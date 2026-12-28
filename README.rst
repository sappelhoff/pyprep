

.. image:: https://github.com/sappelhoff/pyprep/workflows/Python%20build/badge.svg
   :target: https://github.com/sappelhoff/pyprep/actions?query=workflow%3A%22Python+build%22
   :alt: Python build


.. image:: https://github.com/sappelhoff/pyprep/workflows/Python%20tests/badge.svg
   :target: https://github.com/sappelhoff/pyprep/actions?query=workflow%3A%22Python+tests%22
   :alt: Python tests


.. image:: https://codecov.io/gh/sappelhoff/pyprep/branch/main/graph/badge.svg
   :target: https://codecov.io/gh/sappelhoff/pyprep
   :alt: Test coverage

.. image:: https://readthedocs.org/projects/pyprep/badge/?version=latest
   :target: https://pyprep.readthedocs.io/en/latest/?badge=latest
   :alt: Documentation Status


.. image:: https://badge.fury.io/py/pyprep.svg
   :target: https://badge.fury.io/py/pyprep
   :alt: PyPI version

.. image:: https://img.shields.io/conda/vn/conda-forge/pyprep.svg
   :target: https://anaconda.org/conda-forge/pyprep
   :alt: Conda version

.. image:: https://zenodo.org/badge/129240824.svg
   :target: https://doi.org/10.5281/zenodo.6363575
   :alt: Zenodo archive

PyPREP
======

For documentation, see the:

- `stable documentation <https://pyprep.readthedocs.io/en/stable/>`_
- `latest (development) documentation <https://pyprep.readthedocs.io/en/latest/>`_

.. docs_readme_include_label

``pyprep`` is a Python implementation of the
`Preprocessing Pipeline (PREP) <https://doi.org/10.3389/fninf.2015.00016>`_
for EEG data, working with `MNE-Python <https://mne.tools>`_.

Average referencing can spread the noise of a single bad channel to the whole
recording, and finding bad channels by eye is slow and subjective.
PREP removes line noise, detects and interpolates bad channels automatically,
and re-references the data to an average that is not contaminated by them.
The original implementation requires MATLAB. ``pyprep`` makes the method
available in Python, operates directly on MNE-Python ``Raw`` objects, and has an
optional mode that closely follows the computations of the MATLAB version (see
`Differences from PREP
<https://pyprep.readthedocs.io/en/stable/matlab_differences.html>`_).

``pyprep`` is intended for researchers who want to clean EEG recordings
reproducibly, and for developers who need automated bad channel detection in
their own pipelines.

New to ``pyprep``? Start with the
`user guide <https://pyprep.readthedocs.io/en/latest/user_guide.html>`_.

Installation
============

``pyprep`` runs on Python version 3.11 or higher.

We recommend to run ``pyprep`` in a dedicated virtual environment
(for example using `conda <https://docs.conda.io/en/latest/miniconda.html>`_).

For installing the **stable** version of ``pyprep``, call:

.. code-block:: Text

   python -m pip install --upgrade pyprep

or if you use `conda <https://docs.conda.io/en/latest/miniconda.html>`_:

.. code-block:: Text

   conda install --channel conda-forge pyprep

For installing the **latest (development)** version of ``pyprep``, call:

.. code-block:: Text

   python -m pip install --upgrade https://github.com/sappelhoff/pyprep/archive/refs/heads/main.zip

Both the *stable* and the *latest* installation will additionally install
all required dependencies automatically.
The dependencies are defined in the ``pyproject.toml`` file under the
``dependencies`` and ``project.optional-dependencies`` sections.

Logging
=======

``pyprep`` logs through the standard ``logging`` module and configures nothing
when it is imported, so it is quiet by default but never silent: warnings and
errors reach ``stderr`` without any setup.
Call ``pyprep.setup_logging("info")`` to see what the pipeline decided, or
``pyprep.set_log_level("info")`` if your application already routes logging
somewhere of its own.

See the `Logging section of the API documentation
<https://pyprep.readthedocs.io/en/stable/api.html#logging>`_ for the details.

Getting help
============

If you have a question about using ``pyprep`` or found a bug, please
`open an issue on GitHub <https://github.com/sappelhoff/pyprep/issues/new/choose>`_.
For general questions about MNE-Python, please use the
`MNE Forum <https://mne.discourse.group>`_.

Contributing
============

The development of ``pyprep`` is taking place on
`GitHub <https://github.com/sappelhoff/pyprep>`_.

For more information, please see
`CONTRIBUTING.md <https://github.com/sappelhoff/pyprep/blob/main/.github/CONTRIBUTING.md>`_.

Citing
======

If you use this software in academic work, please cite it using the `Zenodo entry <https://doi.org/10.5281/zenodo.6363575>`_.
Please also consider citing the original publication on PREP (see "References" below).
Metadata is encoded in the `CITATION.cff` file.

References
==========

1. Bigdely-Shamlo, N., Mullen, T., Kothe, C., Su, K.-M., & Robbins, K. A.
   (2015). The PREP pipeline: standardized preprocessing for large-scale EEG
   analysis. Frontiers in Neuroinformatics, 9, 16. doi:
   `10.3389/fninf.2015.00016 <https://doi.org/10.3389/fninf.2015.00016>`_
