"""Download and build MATH-500 (full + stratified pilot) and AMC23 benchmarks."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

from tts_edge.utils.logging_utils import write_jsonl


def _normalize_math500_row(row: dict[str, Any], idx: int) -> dict[str, Any]:
    level_raw = row.get("level", 0)
    if isinstance(level_raw, str):
        digits = "".join(ch for ch in level_raw if ch.isdigit())
        level = int(digits) if digits else 0
    else:
        level = int(level_raw)
    return {
        "id": str(row.get("unique_id", f"math500_{idx:04d}")),
        "source": "MATH-500",
        "level": level,
        "subject": str(row.get("subject", "Unknown")),
        "problem": str(row["problem"]).strip(),
        "answer": str(row["answer"]).strip(),
        "solution": str(row.get("solution", "")).strip(),
    }


def build_stratified_pilot(
    records: list[dict[str, Any]],
    per_level: int = 10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select an equal number of problems from each MATH level (1..5), diversifying subjects."""
    rng = random.Random(seed)
    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_level[int(rec["level"])].append(rec)

    pilot: list[dict[str, Any]] = []
    for level in sorted(by_level.keys()):
        if level < 1 or level > 5:
            continue
        bucket = list(by_level[level])
        # Group by subject within each level for round-robin diversity
        by_subj: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in bucket:
            by_subj[item["subject"]].append(item)
        subjects = sorted(by_subj.keys())
        for subj in subjects:
            rng.shuffle(by_subj[subj])

        chosen: list[dict[str, Any]] = []
        subj_idx = 0
        while len(chosen) < per_level and any(by_subj[s] for s in subjects):
            s = subjects[subj_idx % len(subjects)]
            if by_subj[s]:
                chosen.append(by_subj[s].pop())
            subj_idx += 1
        pilot.extend(chosen)

    return pilot


def prepare_math500(data_dir: str | Path, pilot_per_level: int = 10, seed: int = 42) -> dict[str, Any]:
    """Download HuggingFaceH4/MATH-500 and save full + stratified pilot JSONL."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    full_records = [_normalize_math500_row(row, i) for i, row in enumerate(ds)]
    pilot_records = build_stratified_pilot(full_records, per_level=pilot_per_level, seed=seed)

    full_path = out_dir / "math500_full.jsonl"
    pilot_path = out_dir / f"math500_pilot{len(pilot_records)}.jsonl"
    write_jsonl(full_path, full_records)
    write_jsonl(pilot_path, pilot_records)

    level_counts = defaultdict(int)
    for rec in full_records:
        level_counts[rec["level"]] += 1

    return {
        "full_path": str(full_path),
        "full_count": len(full_records),
        "full_level_counts": dict(sorted(level_counts.items())),
        "pilot_path": str(pilot_path),
        "pilot_count": len(pilot_records),
    }


def prepare_amc23(data_dir: str | Path) -> dict[str, Any]:
    """Download AMC23 (40 competition math problems) with HuggingFace fallbacks."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        ("math-ai/amc23", "test"),
        ("knoveleng/AMC-23", "train"),
        ("zwhe99/amc23", "test"),
    ]
    ds = None
    used_repo = None
    last_err: Exception | None = None
    for repo_id, split in candidates:
        try:
            ds = load_dataset(repo_id, split=split)
            used_repo = repo_id
            break
        except Exception as exc:  # noqa: BLE001
            last_err = exc

    if ds is None:
        raise RuntimeError(f"Failed to download AMC23 from all candidate repos: {last_err}")

    records: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        prob = row.get("question") or row.get("problem") or ""
        ans = row.get("answer", "")
        records.append(
            {
                "id": str(row.get("id", f"amc23_{i:03d}")),
                "source": "AMC23",
                "level": 6,  # Competition tier beyond MATH Level 5
                "subject": "Competition",
                "problem": str(prob).strip(),
                "answer": str(ans).strip(),
                "solution": str(row.get("solution", "")).strip(),
            }
        )

    amc_path = out_dir / "amc23.jsonl"
    write_jsonl(amc_path, records)
    return {
        "repo": used_repo,
        "amc_path": str(amc_path),
        "amc_count": len(records),
    }
