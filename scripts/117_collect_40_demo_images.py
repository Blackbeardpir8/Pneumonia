"""
Collect 40 demonstration chest X-ray images from the CDSS test dataset.

Selection:
- 10 Normal, 10 Viral, 10 Bacterial, 10 COVID
- Actual class must match threshold_predicted_class
- Rank by probability assigned to the actual class
- Copy original processed images without modifying them

Run from the project root:
    python scripts/56_collect_40_demo_images.py

Optional:
    python scripts/117_collect_40_demo_images.py --csv "path\to\original_threshold_0_250_predictions.csv"
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


CLASS_PROBABILITY_COLUMNS = {
    "Normal": "prob_normal",
    "Viral": "prob_viral",
    "Bacterial": "prob_bacterial",
    "COVID": "prob_covid",
}

EXPECTED_COLUMNS = {
    "processed_path",
    "actual_class",
    "threshold_predicted_class",
    *CLASS_PROBABILITY_COLUMNS.values(),
}

CSV_FILENAME = "original_threshold_0_250_predictions.csv"
OUTPUT_DIRNAME = "pneumonia_demo_40"


def find_csv(project_root: Path) -> Path:
    """Find the evaluation CSV, excluding virtual environments and Git folders."""
    matches = []
    excluded = {"venv", "venv311", ".venv", ".git", "__pycache__"}

    for path in project_root.rglob(CSV_FILENAME):
        if any(part.lower() in excluded for part in path.parts):
            continue
        matches.append(path)

    if len(matches) == 1:
        return matches[0]

    if not matches:
        raise FileNotFoundError(
            f"Could not find {CSV_FILENAME} under:\n{project_root}\n"
            "Pass its location using --csv."
        )

    print("More than one matching CSV was found:")
    for index, path in enumerate(matches, start=1):
        print(f"  {index}. {path}")
    raise RuntimeError(
        "Multiple evaluation CSV files found. Run again with --csv and "
        "specify the exact file."
    )


def resolve_image_path(raw_path: str, project_root: Path) -> Path:
    """Resolve a CSV image path, including paths recorded on another machine."""
    raw_path = str(raw_path).strip().strip('"')
    candidate = Path(raw_path)

    # First try the exact path recorded in the CSV.
    if candidate.is_file():
        return candidate

    # If the CSV path contains the known project-relative suffix, rebuild it
    # under the current project root. This also handles a different drive.
    normalized = raw_path.replace("/", "\\")
    marker = "\\data\\processed\\classification\\test\\"
    lower_normalized = normalized.lower()
    marker_index = lower_normalized.find(marker)

    if marker_index >= 0:
        suffix = normalized[marker_index + len(marker):]
        rebuilt = project_root / "data" / "processed" / "classification" / "test"
        for part in suffix.split("\\"):
            rebuilt = rebuilt / part
        if rebuilt.is_file():
            return rebuilt

    # Try a path relative to the project root.
    relative_candidate = project_root / raw_path
    if relative_candidate.is_file():
        return relative_candidate

    return candidate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to original_threshold_0_250_predictions.csv",
    )
    args = parser.parse_args()

    # This script is expected to be saved in <project_root>/scripts/.
    project_root = Path(__file__).resolve().parents[1]

    csv_path = args.csv if args.csv else find_csv(project_root)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")

    print(f"Project root : {project_root}")
    print(f"Evaluation CSV: {csv_path}")

    df = pd.read_csv(csv_path)

    missing_columns = EXPECTED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            "The CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    output_root = project_root / OUTPUT_DIRNAME
    output_root.mkdir(parents=True, exist_ok=True)

    selected_rows = []
    missing_images = []

    for class_name, probability_column in CLASS_PROBABILITY_COLUMNS.items():
        candidates = df[
            (df["actual_class"].astype(str).str.strip() == class_name)
            & (
                df["threshold_predicted_class"].astype(str).str.strip()
                == class_name
            )
        ].copy()

        candidates[probability_column] = pd.to_numeric(
            candidates[probability_column], errors="coerce"
        )
        candidates = candidates.dropna(subset=[probability_column])
        candidates = candidates.sort_values(
            probability_column, ascending=False
        )

        class_output_dir = output_root / class_name
        class_output_dir.mkdir(parents=True, exist_ok=True)

        copied_for_class = 0

        for _, row in candidates.iterrows():
            if copied_for_class >= 10:
                break

            source_path = resolve_image_path(
                row["processed_path"], project_root
            )

            if not source_path.is_file():
                missing_images.append({
                    "class": class_name,
                    "processed_path": row["processed_path"],
                    "reason": "File not found",
                })
                continue

            # Prefix with rank to make the selection easy to inspect.
            destination_name = (
                f"{copied_for_class + 1:02d}_"
                f"{source_path.name}"
            )
            destination_path = class_output_dir / destination_name

            shutil.copy2(source_path, destination_path)

            selected_rows.append({
                "demo_class": class_name,
                "rank_in_class": copied_for_class + 1,
                "actual_class": row["actual_class"],
                "threshold_predicted_class": row[
                    "threshold_predicted_class"
                ],
                "selected_class_probability": row[probability_column],
                "source_dataset": row.get("source_dataset", ""),
                "source_path": str(source_path),
                "copied_path": str(destination_path),
            })

            copied_for_class += 1

        print(
            f"{class_name:10s}: copied {copied_for_class}/10 "
            f"(eligible rows: {len(candidates)})"
        )

    manifest_path = output_root / "selected_40_images_manifest.csv"
    pd.DataFrame(selected_rows).to_csv(manifest_path, index=False)

    missing_report_path = output_root / "missing_images_report.csv"
    pd.DataFrame(
        missing_images,
        columns=["class", "processed_path", "reason"],
    ).to_csv(missing_report_path, index=False)

    total_copied = len(selected_rows)

    print("\n----------------------------------------")
    print(f"Total images copied: {total_copied}/40")
    print(f"Output folder      : {output_root}")
    print(f"Manifest           : {manifest_path}")
    print(f"Missing report     : {missing_report_path}")
    print("----------------------------------------")

    if total_copied == 40:
        print("SUCCESS: All 40 demonstration images were collected.")
    else:
        print(
            "WARNING: Fewer than 40 images were copied. "
            "Check the missing report and the class folders."
        )


if __name__ == "__main__":
    main()


# to run from project root:
# python scripts/117_collect_40_demo_images.py
