"""Verify the end-of-run metrics and weight-file contract."""

import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from v18_at1.labels import ACTIVE_LABELS
from projects.sa2va.v18_retrain_plan import (BEST_FILENAMES, BEST_NAME, DICE_KEYS, LESION_FLOOR, SCALES,
                                            SUMMARY_NAME, checkpoint_rank, validation_steps)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(root, mode):
    smoke = mode == "smoke"
    steps = validation_steps(smoke)
    report = read_json(root / "preflight.json")
    native = read_json(root / "v18_medsam3_audit.json")
    if (report["status"] != "PASS" or report["train_length"] != 70000 or report["val_length"] != 512
            or native["iterations"] != steps[-1] or native["smoke"] is not smoke):
        raise RuntimeError("Incomplete V18 retrain input or training audit.")

    summary = root / SUMMARY_NAME
    with summary.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    samples = 8 if smoke else 512
    if (tuple(int(row["iteration"]) for row in rows) != steps
            or len({row["ground_truth_sha256"] for row in rows}) != 1
            or any(int(row["samples"]) != samples or int(row["forwards"]) != len(SCALES) * samples
                   or (not smoke and int(row["labels_evaluated"]) != len(ACTIVE_LABELS))
                   for row in rows)):
        raise RuntimeError("Incomplete or inconsistent AT1 validations.")

    saved = {path for path in root.rglob("*") if path.suffix.lower() in {".pt", ".pth", ".safetensors", ".ckpt"}
             or path.name in {"latest", "last_checkpoint"} or ".pth." in path.name}
    expected = set() if smoke else {root / name for name in BEST_FILENAMES.values()}
    if saved != expected:
        raise RuntimeError(f"Unexpected V18 retrain weight files: {sorted(saved)}.")
    if smoke:
        if (root / BEST_NAME).exists() or not all(native["updated"].values()) or not all(native["nonzero_gradient"].values()):
            raise RuntimeError("V18 retrain smoke checkpoint or gradient checks failed.")
    else:
        receipt = read_json(root / BEST_NAME)
        if receipt.keys() != BEST_FILENAMES.keys():
            raise RuntimeError("Expected exactly three best-weight records.")
        for row in rows:
            for key in DICE_KEYS:
                row[key] = float(row[key])
        for kind, filename in BEST_FILENAMES.items():
            picked = max(rows, key=lambda row: checkpoint_rank(kind, row))
            best = receipt[kind]
            if (best["policy"] != "AT1" or best["label_ids"] != sorted(ACTIVE_LABELS)
                    or best["iteration"] != int(picked["iteration"]) or best["filename"] != filename
                    or any(best[key] != picked[key] for key in DICE_KEYS)
                    or best["lesion_qualified"] is not (picked["lesion_macro_dice"] >= LESION_FLOOR)):
                raise RuntimeError(f"The V18 {kind} weight receipt does not match its ranking.")
            with ZipFile(root / filename) as checkpoint:
                names = checkpoint.namelist()
                if (not any(name.endswith("/data.pkl") for name in names)
                        or not any("/data/" in name for name in names)):
                    raise RuntimeError(f"Incomplete V18 retrain model weight: {filename}")
    print(f"V18_RETRAIN_{mode.upper()}=PASS; SAVED_WEIGHTS={len(saved)}; RESULTS={summary}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2])
