# Contributions

Contributions are welcome in the form of feedback and discussion in issues,
or pull requests for changes to the code.
Please follow the [code of conduct](https://github.com/sappelhoff/pyprep/blob/main/.github/CODE_OF_CONDUCT.md).

Once the implementation of a piece of functionality is considered to be free of
bugs and properly documented, it can be incorporated into the `main` branch.

## Getting help and reporting bugs

Please [open an issue](https://github.com/sappelhoff/pyprep/issues/new/choose)
for questions about using `pyprep`, bug reports, and feature requests.
General questions about MNE-Python are best asked on the
[MNE Forum](https://mne.discourse.group).

## Install the development version

To help developing `pyprep`,
you will need a few adjustments to your installation as shown below.

First make a fork of the repository under your `USERNAME` GitHub account.
Then, in your Python environment follow these steps:

```Shell
git clone https://github.com/USERNAME/pyprep
cd pyprep
git fetch --tags --prune --prune-tags
python -m pip install -e ".[dev]"
pre-commit install
```

You may also clone the repository via ssh, depending on your preferred workflow
(`git clone git@github.com:USERNAME/pyprep.git`).

Note that we are working with "pre-commit hooks".
See https://pre-commit.com/ for more information.

## Running tests and coverage

If you have followed the steps to get the development version,
you can run tests as follows.
From the project root, call:

- `pytest` to run tests and coverage
- `pre-commit run -a` to run style checks (Ruff and some additional hooks)

## Logging conventions

What pyprep's logging does, and how a user turns it on, is documented in the
[Logging section of the API documentation](https://pyprep.readthedocs.io/en/stable/api.html#logging).
The rules below are the ones library code has to follow to keep that true.

- one `logger = logging.getLogger(__name__)` per module, at module level, so
  records carry the module they came from
- never `print` from library code, and never configure the root logger, add a
  handler, or touch another package's logger (including MNE's). Those are the
  application's calls to make; `setup_logging` and `set_log_level` exist so that
  it can make them in one line
- pass arguments to the logging call (`logger.info("Found %s bads", n)`) rather
  than formatting the string yourself, so the work is skipped when the level is
  off
- log values with a label. A bare `logger.info(some_number)` produces an
  unreadable line, and the examples render their log output into the docs

Do not add a `NullHandler` to the `pyprep` logger, even though older advice
says a library should. A `NullHandler` satisfies the handler search in
`logging.Logger.callHandlers`, which stops `logging.lastResort` from firing and
would silently drop warnings and errors instead of merely hiding `"INFO"`. We
want quiet, not silent, and `tests/test_logging.py` enforces both properties
from a clean interpreter.

`pyprep/_logging.py` is a verbatim copy of the same module in a few sibling
projects, save for the package name in `LOGGER_NAME` and the docstrings. If you
change its behavior, the copies need to stay in sync.

## Building the documentation

The documentation can be built using [Sphinx](https://www.sphinx-doc.org).

The publicly accessible documentation is built and hosted by
[Read the Docs](https://readthedocs.org/).
Credentials for Read the Docs are currently held by:

- [@sappelhoff](https://github.com/sappelhoff/)

## Info about versioning

We follow a [semantic versioning scheme](https://semver.org/).
This is implemented via [hatch-vcs](https://github.com/ofek/hatch-vcs).

## Making a release on GitHub, PyPi, and Conda-Forge

- needs admin rights
- we are using [semver](https://semver.org/) (see section on versioning)
- we are using [GitHub Actions to deploy](./workflows/release.yml)

Follow this workflow:

1. go to your python environment for `pyprep`
1. make sure all tests pass and the docs are built cleanly
1. update `docs/changelog.rst`, renaming the "current" headline to the new
   version, and update the authors in `CITATION.cff`. Authors are all people
   who committed code or in other ways contributed to `pyprep` (e.g., by
   reviewing PRs, moderating discussions).
1. commit the change and `git push` to main (or make a pull request).
   Start your commit message with `[REL]`.
1. make an annotated tag `git tag -a -m "1.2.3" 1.2.3 upstream/main` (This
   assumes that you have a git remote configured with the name "upstream" and
   pointing to https://github.com/sappelhoff/pyprep).
1. `git push --follow-tags upstream`
1. make a release on GitHub, using the git tag from the previous step (e.g.,
   `1.2.3`). Fill the tag name into all fields of the release.
1. a bot then opens a pull request in the
   [conda-forge feedstock](https://github.com/conda-forge/pyprep-feedstock).
   It only updates the version, so compare the dependencies in
   `recipe/meta.yaml` with `pyproject.toml` before merging.

Then the release is done and main has to be prepared for development of the
next release:

1. add a "current" headline to `docs/changelog.rst`
1. commit the changes and `git push` to main (or make a pull request)
