"""Order the examples in the gallery."""

# Authors: The PyPREP developers
# SPDX-License-Identifier: MIT

ORDER = [
    "run_full_prep.py",
    "run_prep_in_stages.py",
    "run_bad_channel_detection.py",
    "run_scalp_reference.py",
    "run_restore_reference.py",
]


def sort_key(filename):
    """Return the position of an example in the gallery."""
    if filename not in ORDER:
        raise ValueError(
            f"Add {filename!r} to ORDER in docs/sphinxext/gallery_order.py."
        )
    return ORDER.index(filename)
