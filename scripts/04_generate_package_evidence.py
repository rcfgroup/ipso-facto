"""Record evidence from the loaded package, in the current environment and in the one it records.

This script loads the saved package, runs the synthetic data through the CURB65 and mortality algorithms, and
records what is produced (predictions, explanations). It also outputs overall model performance metrics from the package.

The outputs include:
- ``data/evidence|explanation|measures_{host}_v{version}.csv``
  in the current environment;
- the same with a ``_package-env`` suffix, in the environment the package records:
  `ipso.run` rebuilds that from the package's `env/` (its Python version and pinned
  dependencies) and records there.

See `03_generate_raw_evidence.py` for more details of how the files are used.

Once this script has been run, `05_compare_evidence.py` can be used to compare these files against the ground truth
(produced by `03_generate_raw_evidence.py`).

Run from this directory:

    uv run python 04_generate_package_evidence.py [output-template]

If not provided, the [output-template] is populated with ``{kind}``, ``{host}``, ``{version}`` and
``{environment}``, from the environment that produced the evidence.
Where ``{kind}`` is a placeholder for the type of file (e.g. evidence)
"""

from __future__ import annotations

import sys
from pathlib import Path

import record_evidence
from ipso.example import CAP_PKG_FILENAME
from ipso.runner import run

RECORDER = Path(__file__).parent / "record_evidence.py"
DEFAULT_OUTPUT = "evidence/{kind}_{host}_v{version}{environment}.csv"


def main(output: str = DEFAULT_OUTPUT) -> int:
    in_current_environment = record_evidence.main("package", output)
    in_recorded_environment = run(
        CAP_PKG_FILENAME, RECORDER, args=["package", output], check=False
    )
    return in_current_environment or in_recorded_environment.returncode


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
