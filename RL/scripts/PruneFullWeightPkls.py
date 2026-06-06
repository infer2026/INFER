"""
Remove PKL files from a full_weight folder that are not in a datasets list file.

Matching is exact on the dataset name embedded in ``gen_<name>_<idx>.pkl``
(case-insensitive equality to the path stem in the datasets file). Names like
``bank`` and ``bank32nh`` are treated as different datasets.
"""

import argparse
import os
import shutil

from RL.scripts.AnalyzePklAuc import (
    _extract_dataset_name_from_filename,
    dataset_name_matches_allowed_stem,
    load_dataset_stems_from_file,
)
from Utils.Logger import Logger


def prune_full_weight_pkls(
    full_weight_dir: str,
    datasets_file: str,
    *,
    dry_run: bool = False,
    move_to: str | None = None,
) -> None:
    if not os.path.isdir(full_weight_dir):
        raise FileNotFoundError(f"Not a directory: {full_weight_dir}")

    allowed_stems = load_dataset_stems_from_file(datasets_file)

    kept = 0
    removed = 0
    seen_kept_names: set[str] = set()

    if move_to and not dry_run:
        os.makedirs(move_to, exist_ok=True)

    for name in sorted(os.listdir(full_weight_dir)):
        if not name.endswith(".pkl"):
            continue
        path = os.path.join(full_weight_dir, name)
        if not os.path.isfile(path):
            continue
        dataset_name = _extract_dataset_name_from_filename(name)
        if dataset_name_matches_allowed_stem(dataset_name, allowed_stems):
            kept += 1
            seen_kept_names.add(dataset_name)
            continue

        removed += 1
        if dry_run:
            continue
        if move_to:
            shutil.move(path, os.path.join(move_to, name))
        else:
            os.remove(path)

    missing = sorted(
        stem
        for stem in allowed_stems
        if not any(n.casefold() == stem.casefold() for n in seen_kept_names)
    )

    Logger.Log(
        f"{'[dry-run] ' if dry_run else ''}Kept {kept} PKLs "
        f"({len(seen_kept_names)} datasets), removed {removed}"
    )
    if missing:
        Logger.Warn(f"No PKLs kept for stems: {', '.join(missing)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Keep only full_weight PKLs whose dataset name matches a stem in datasets_file"
    )
    parser.add_argument(
        "--full_weight_dir",
        required=True,
        help="Directory containing gen_<dataset>_<idx>.pkl files",
    )
    parser.add_argument(
        "--datasets_file",
        required=True,
        help="File with dataset paths (one per line); stems used for exact matching",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print actions without deleting or moving files",
    )
    parser.add_argument(
        "--move_to",
        default=None,
        help="Move removed PKLs here instead of deleting (created if needed)",
    )
    args = parser.parse_args()
    prune_full_weight_pkls(
        args.full_weight_dir,
        args.datasets_file,
        dry_run=args.dry_run,
        move_to=args.move_to,
    )


if __name__ == "__main__":
    main()
