"""Record evidence from the raw (unreconstructed) plan — the ground truth.

This records the raw ground truth e.g. what a plan produces in the current Python environment as it is built before any
serialisation. It is a companion to `04_generate_package_evidence.py`, which records what a *loaded
package* produces. The outputs from these two scripts are used by `05_compare_evidence.py` to compares the package
recordings against the raw evidence.

Generated files are output into the ``evidence`` directory.

These are the files which are generated
``evidence_raw.csv`` - allows comparison of the input data, classifications (CURB-65 and mortality) and probabilities.

``explanation_raw.csv`` - allows comparison of the explainer's weight per patient and feature allowing
 weights to differ by up to :data:`EXPLANATION_TOLERANCE` due to slight variation in LIME's surrogate model
  when used across platforms/builds.

``measures_raw.csv`` — allows comparison of performance measures a package stores in its visual
metadata for equality. They are straightforward package metadata and restored on load
rather than recomputed, so any difference means loading lost or changed them.

Run from this directory, (if needed after `02_generate_data.py`):

    uv run python 03_generate_raw_evidence.py [output-template]

If not provided, the [output-template] is populated with ``{kind}_raw``.
Where ``{kind}`` is a placeholder for the type of file generated (e.g. evidence)

"""

from __future__ import annotations

import sys
from ipso.example import TEST_DATASET_FILENAME


import record_evidence
import os

DEFAULT_OUTPUT = "evidence/{kind}_raw.csv"

def main(output: str = DEFAULT_OUTPUT) -> int:
    if os.path.exists(TEST_DATASET_FILENAME) is False:
        print(f"Test data set file ({TEST_DATASET_FILENAME}) is required to generate raw evidence ")
        return 1

    return record_evidence.main("raw", output)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
