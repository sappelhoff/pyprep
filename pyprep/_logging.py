"""Configure the logging of pyprep."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

import logging
import sys

LOGGER_NAME = "pyprep"
DEFAULT_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


class _StreamHandler(logging.StreamHandler):
    """Marker subclass identifying the handler that this package installed."""


def _as_level(level):
    """Accept a name in any case, or a stdlib constant like logging.DEBUG."""
    return level.upper() if isinstance(level, str) else level


def set_log_level(level, return_old_level=False):
    """Set the level of the ``pyprep`` logger, without changing where the records go.

    Parameters
    ----------
    level : int | str
        A name in any case (e.g., ``"info"``), or a constant such as
        :data:`logging.INFO`.
    return_old_level : bool
        Whether to return the previous level. Defaults to ``False``.

    Returns
    -------
    old_level : int | None
        The previous level, if ``return_old_level`` is ``True``.

    Notes
    -----
    Records below ``"WARNING"`` need a handler to be shown: call
    :func:`pyprep.setup_logging`, or configure logging in your application.
    """
    logger = logging.getLogger(LOGGER_NAME)
    old_level = logger.level
    logger.setLevel(_as_level(level))
    if return_old_level:
        return old_level


def setup_logging(level="info", *, stream=None, fmt=DEFAULT_FORMAT):
    """Show the log records of pyprep.

    Do not call this if your application configures logging itself: it receives the
    records of pyprep anyway. Use :func:`pyprep.set_log_level` to choose their level.

    Parameters
    ----------
    level : int | str
        A name in any case, or a constant such as :data:`logging.INFO`. Defaults to
        ``"info"``.
    stream : file-like | None
        Where to write the records. If ``None`` (default), :data:`sys.stdout`.
    fmt : str
        The format of the records, see :class:`logging.Formatter`. By default, they
        start with the time, the level, and the name of the logger.

    Returns
    -------
    logger : logging.Logger
        The ``pyprep`` logger. It does not propagate records to other loggers anymore.
        To undo this, clear its ``handlers`` and set ``propagate`` to ``True``.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(_as_level(level))

    # Replace our own handler instead of adding a second one, and leave handlers
    # alone that the application attached, such as a FileHandler.
    for handler in [h for h in logger.handlers if isinstance(h, _StreamHandler)]:
        logger.removeHandler(handler)
        handler.close()

    handler = _StreamHandler(sys.stdout if stream is None else stream)
    handler.setFormatter(logging.Formatter(fmt))
    logger.addHandler(handler)
    logger.propagate = False
    return logger
