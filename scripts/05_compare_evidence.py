"""Compare the validation evidence files and report any differences.

    uv run python scripts/05_compare_evidence.py [directory]

All similarly prefixed files in ``scripts/data/`` are compared with their _raw suffixed file.
The script determines whether each file is identical (in terms of bytes or numeric representation), holds the same data,
or differs (whether this is within a defined ).

First, generate evidence on a machine with ``03_generate_raw_evidence.py`` (the plan as
built) and then generate evidence from re-loading a package on one or more machines using
``04_generate_package_evidence.py``. Comparing the
two shows whether the package reconstructs correctly. See ``03_generate_raw_evidence.py`` for more details of the
file types compared.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
DATA = HERE / "evidence"
PATTERN = "evidence_*.csv"

#: The score column the report calls out explicitly.
SCORES = "curb65_result"

#: The recording of the plan as built — the ground truth everything else is compared
#: against (see 03_generate_raw_evidence.py).
GROUND_TRUTH = "evidence_raw.csv"

#: The explanations, recorded alongside the evidence.
EXPLANATION_PATTERN = "explanation_*.csv"
EXPLANATION_GROUND_TRUTH = "explanation_raw.csv"

#: The performance measures a package stores in its visual metadata.
MEASURES_PATTERN = "measures_*.csv"

#: Slack for explanation weights. The same machine reproduces them exactly; a
#: different BLAS build need not, and a weight is a surrogate's coefficient, not an
#: output the model was fitted to reproduce.
EXPLANATION_TOLERANCE = 1e-6

LOG = logging.getLogger(__name__)


def evidence_files(directory: Path = DATA) -> list[Path]:
    """The evidence recordings, the ground truth first."""
    files = sorted(directory.glob(PATTERN))
    return ([path for path in files if path.name == GROUND_TRUTH]
            + [path for path in files if path.name != GROUND_TRUTH])


def digest(path: Path) -> str:
    """Short content hash, to tell byte-identical files from merely equal ones."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def compare_evidence(baseline: pd.DataFrame, other: pd.DataFrame) -> list[str]:
    """Differences between two evidence frames, as printable one-line findings.

    Columns are matched by name. Numeric columns report the largest difference and
    where it is; anything else reports the first differing value. An empty list means
    the two agree.
    """
    findings = []

    missing = [column for column in baseline.columns if column not in other.columns]
    extra = [column for column in other.columns if column not in baseline.columns]
    if missing:
        findings.append(f"missing columns: {', '.join(missing)}")
    if extra:
        findings.append(f"extra columns: {', '.join(extra)}")

    if len(baseline) != len(other):
        findings.append(f"rows: {len(baseline)} vs {len(other)}")
        return findings

    for column in [name for name in baseline.columns if name in other.columns]:
        left, right = baseline[column], other[column]
        # Values, not text: a re-formatted file compares equal. A missing value on
        # both sides is agreement, not a difference.
        differing = (left != right) & ~(left.isna() & right.isna())
        count = int(differing.sum())
        if not count:
            continue

        row = differing.idxmax()
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            largest = (left[differing].astype(float) - right[differing].astype(float)).abs().max()
            findings.append(
                f"{column}: {count}/{len(left)} rows differ, largest {largest:.3g} "
                f"(row {row}: {left[row]!r} vs {right[row]!r})"
            )
        else:
            findings.append(
                f"{column}: {count}/{len(left)} rows differ "
                f"(row {row}: {left[row]!r} vs {right[row]!r})"
            )

    return findings


def compare_scores(baseline: pd.DataFrame, other: pd.DataFrame,
                   label: str = "baseline") -> str:
    """Whether the recorded CURB65 scores agree, as a line for the report."""
    if SCORES not in baseline.columns or SCORES not in other.columns:
        return f"{SCORES} not recorded in both files"

    findings = compare_evidence(baseline[[SCORES]], other[[SCORES]])
    return f"identical to the {label}" if not findings else "; ".join(findings)


def score_summary(frame: pd.DataFrame) -> str:
    """A one-line summary of a recording's CURB65 scores."""
    if SCORES not in frame.columns:
        return f"no {SCORES} column"

    scores = frame[SCORES]
    distribution = ", ".join(
        f"{score:g}:{count}" for score, count in scores.value_counts().sort_index().items()
    )
    return f"{len(scores)} rows, {scores.min():g}–{scores.max():g} ({distribution})"


def explanation_files(directory: Path = DATA) -> list[Path]:
    """The explanation recordings, the ground truth first."""
    files = sorted(directory.glob(EXPLANATION_PATTERN))
    return ([path for path in files if path.name == EXPLANATION_GROUND_TRUTH]
            + [path for path in files if path.name != EXPLANATION_GROUND_TRUTH])


def compare_explanations(baseline: pd.DataFrame, other: pd.DataFrame) -> list[str]:
    """Differences between two explanation frames, as printable one-line findings.

    Explanations are keyed on ``(patient, feature)``; weights are compared within
    :data:`EXPLANATION_TOLERANCE`. An empty list means the two agree.
    """
    keys = ["patient", "feature"]
    for frame, name in ((baseline, "baseline"), (other, "other")):
        missing = [key for key in keys if key not in frame.columns]
        if missing:
            return [f"{name} has no {', '.join(missing)} column"]

    expected = set(map(tuple, baseline[keys].itertuples(index=False)))
    found = set(map(tuple, other[keys].itertuples(index=False)))
    findings = []
    if expected - found:
        findings.append(f"{len(expected - found)} explanations missing "
                        f"(first: {sorted(expected - found)[0]})")
    if found - expected:
        findings.append(f"{len(found - expected)} extra explanations "
                        f"(first: {sorted(found - expected)[0]})")

    common = baseline.merge(other, on=keys, suffixes=("_baseline", "_other"))
    if len(common):
        difference = (common["weight_baseline"] - common["weight_other"]).abs()
        largest = difference.max()
        if largest > EXPLANATION_TOLERANCE:
            worst = common.loc[difference.idxmax()]
            findings.append(
                f"weight differs by {largest:.3g} (patient {worst['patient']}, "
                f"{worst['feature']!r}: {worst['weight_baseline']!r} vs "
                f"{worst['weight_other']!r}), tolerance {EXPLANATION_TOLERANCE:g}"
            )
    return findings


def report_explanations(directory: Path = DATA) -> bool:
    """Compare the explanation recordings; return whether any differ."""
    files = explanation_files(directory)
    if not files:
        print("\nNo explanation recordings — the plan carries no explainer.")
        return False
    if len(files) < 2:
        print(f"\nNeed two explanation files to compare; found {len(files)}.")
        return False

    baseline_path = files[0]
    baseline = pd.read_csv(baseline_path)
    baseline_digest = digest(baseline_path)
    subject = ("ground truth" if baseline_path.name == EXPLANATION_GROUND_TRUTH
               else "baseline")
    print(f"\n{subject}: {baseline_path.name} — {len(baseline)} weights "
          f"({baseline['patient'].nunique()} patients, sha256 {baseline_digest})")

    differences = False
    for path in files[1:]:
        if digest(path) == baseline_digest:
            print(f"  {path.name}: byte-identical")
            continue

        findings = compare_explanations(baseline, pd.read_csv(path))
        if not findings:
            print(f"  {path.name}: weights agree (within {EXPLANATION_TOLERANCE:g}, "
                  f"not byte-identical)")
            continue

        differences = True
        print(f"  {path.name}: DIFFERS")
        for finding in findings:
            print(f"    - {finding}")
    return differences


def compare_measures(baseline: pd.DataFrame, other: pd.DataFrame) -> list[str]:
    """Differences between two measures recordings, as printable one-line findings.

    Keyed on ``(visual, measure)`` and compared exactly: the values are stored in the
    package, so a recording either restores them or does not.
    """
    keys = ["visual", "measure"]
    for frame, name in ((baseline, "baseline"), (other, "other")):
        missing = [key for key in keys if key not in frame.columns]
        if missing:
            return [f"{name} has no {', '.join(missing)} column"]

    expected = {tuple(row): value for *row, value in baseline[keys + ["value"]].itertuples(index=False)}
    found = {tuple(row): value for *row, value in other[keys + ["value"]].itertuples(index=False)}

    findings = []
    if expected.keys() - found.keys():
        missing = sorted(expected.keys() - found.keys())
        findings.append(f"{len(missing)} measures missing (first: {missing[0]})")
    if found.keys() - expected.keys():
        extra = sorted(found.keys() - expected.keys())
        findings.append(f"{len(extra)} extra measures (first: {extra[0]})")

    for key in sorted(expected.keys() & found.keys()):
        if expected[key] != found[key]:
            findings.append(f"{key[0]}/{key[1]}: {expected[key]!r} vs {found[key]!r}")
    return findings


def report_measures(directory: Path = DATA) -> bool:
    """Compare the measures recordings; return whether any differ."""
    files = sorted(directory.glob(MEASURES_PATTERN))
    if not files:
        print("\nNo measure recordings — the plan stores no performance measures.")
        return False
    if len(files) < 2:
        print(f"\nNeed two measure files to compare; found {len(files)}.")
        return False

    baseline_path = files[0]
    baseline = pd.read_csv(baseline_path)
    baseline_digest = digest(baseline_path)
    print(f"\nstored measures: {baseline_path.name} — {len(baseline)} measures "
          f"(sha256 {baseline_digest})")

    differences = False
    for path in files[1:]:
        if digest(path) == baseline_digest:
            print(f"  {path.name}: byte-identical")
            continue

        findings = compare_measures(baseline, pd.read_csv(path))
        if not findings:
            print(f"  {path.name}: measures agree (not byte-identical)")
            continue

        differences = True
        print(f"  {path.name}: DIFFERS")
        for finding in findings:
            print(f"    - {finding}")
    return differences


def report(files: list[Path], directory: Path = DATA) -> bool:
    """Print the comparison of ``files``; return an exit status."""
    if len(files) < 2:
        print(f"Need at least two evidence files in {directory}; found {len(files)}.")
        return False

    baseline_path = files[0]
    baseline = pd.read_csv(baseline_path)
    baseline_digest = digest(baseline_path)
    subject = "ground truth" if baseline_path.name == GROUND_TRUTH else "baseline"
    print(f"{subject}: {baseline_path.name} — {len(baseline)} rows, sha256 {baseline_digest}")
    print(f"  CURB65 scores: {score_summary(baseline)}")

    differences = False
    for path in files[1:]:
        frame = pd.read_csv(path)
        scores = compare_scores(baseline, frame, subject)

        if digest(path) == baseline_digest:
            print(f"\n{path.name}: byte-identical to the {subject}")
            print(f"  CURB65 scores: {scores}")
            continue

        findings = compare_evidence(baseline, frame)
        if not findings:
            print(f"\n{path.name}: same data (not byte-identical — the file differs in "
                  f"formatting or metadata)")
            print(f"  CURB65 scores: {scores}")
            continue

        differences = True
        print(f"\n{path.name}: DIFFERS")
        print(f"  CURB65 scores: {scores}")
        for finding in findings:
            print(f"  - {finding}")

    return differences


def main(directory: Path = DATA) -> int:
    logging.basicConfig(level=logging.INFO)

    differences = report(evidence_files(directory), directory)
    if report_explanations(directory):
        differences = True
    if report_measures(directory):
        differences = True

    print("\nDifferences found." if differences else "\nAll recordings agree.")
    return 1 if differences else 0


if __name__ == "__main__":
    location = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    sys.exit(main(location))
