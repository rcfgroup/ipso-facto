"""Build the example packages into ``packages/``.

    uv run python scripts/01_build_example_packages.py

Builds the CAP package — with the LIME explainer and the model performance
measures when they are supplied — and the diabetes package. Both are derived from
a reference cohort the package does not distribute, so the explainer is built
separately (`build_explainer.py`) and passed in; the cohort is passed as a CSV with
the model's schema columns, including its outcome, and is used only to score the
model. Without them, the CAP package ships without an explainer or metrics.

"""

import logging
from pathlib import Path

from ipso.example import (DIABETES_PKG_FILENAME, CAP_PKG_FILENAME, build_diabetes_package,
                          build_cap_package, TEST_DATASET_FILENAME)
import os

HERE = Path(__file__).parent

def main() -> None:
    logging.basicConfig(level=logging.INFO)

    if os.path.exists(TEST_DATASET_FILENAME) is False:
        print(f"Cannot build CAP package as test data set file ({TEST_DATASET_FILENAME}) is required to generate raw evidence ")
    else:
        cap = build_cap_package()
        cap.save(CAP_PKG_FILENAME, no_version_increment=True, overwrite=True)

    diabetes = build_diabetes_package()
    diabetes.save(DIABETES_PKG_FILENAME, no_version_increment=True, overwrite=True)


if __name__ == "__main__":
    main()
