"""
Utilities for the reproducible thesis evaluation notebook.

Defines:
  - REPO_ROOT / ARTIFACTS_DIR — paths relative to this file
  - PATHS — named paths to every artifact the notebook touches
  - REQUIRED_PATHS — flat list of items that MUST exist after download
  - verify_artifacts() — fail-fast check before running long evaluations
  - apply_st_compat_shim() — workaround for sentence-transformers version drift
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Paths — all relative to this file so the folder is fully portable.
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

PATHS = {
    # Fine-tuned models (must be in archive).
    "ce_finetuned":    ARTIFACTS_DIR / "models" / "final" / "cross-encoder",
    "bi_rosberta_ft":  ARTIFACTS_DIR / "models" / "final" / "bi-encoder",
    "bi_e5_ft":        ARTIFACTS_DIR / "models" / "bi-encoder-e5-finetuned",

    # Prebuilt LanceDB vector tables (50k posts × 5 encoders).
    "lancedb":              ARTIFACTS_DIR / "lancedb_store",
    "lance_e5_base":        ARTIFACTS_DIR / "lancedb_store" / "e5-base-base-50k.lance",
    "lance_e5_ft":          ARTIFACTS_DIR / "lancedb_store" / "e5-base-fine-tuned-50k.lance",
    "lance_rosberta_base":  ARTIFACTS_DIR / "lancedb_store" / "rosberta-base-50k.lance",
    "lance_rosberta_ft":    ARTIFACTS_DIR / "lancedb_store" / "rosberta-fine-tuned-50k.lance",
    "lance_bge_m3":         ARTIFACTS_DIR / "lancedb_store" / "bge-m3-base-50k.lance",

    # Evaluation data.
    "golden_eval":     ARTIFACTS_DIR / "data" / "golden" / "golden_eval.parquet",
    "golden_full":     ARTIFACTS_DIR / "data" / "golden" / "golden_pairs.csv",
    "pool_candidates": ARTIFACTS_DIR / "benchmark" / "pipeline" / "pool_candidates.json",
    "pool_truth":      ARTIFACTS_DIR / "benchmark" / "pipeline" / "ground_truth_pool.json",
    "gt_pairs":        ARTIFACTS_DIR / "ground_truth_pairs.json",
    "gt_posts":        ARTIFACTS_DIR / "ground_truth_posts.json",
}

# Items that MUST exist after extracting the artifacts archive.
# Ordered roughly by section in the notebook.
REQUIRED_PATHS: List[str] = [
    # Cross-encoder section
    "models/final/cross-encoder",
    "data/golden/golden_eval.parquet",
    "data/golden/golden_pairs.csv",

    # Bi-encoder section
    "models/final/bi-encoder",
    "models/bi-encoder-e5-finetuned",

    # Pipeline section — needs all 5 LanceDB tables
    "lancedb_store/e5-base-base-50k.lance",
    "lancedb_store/e5-base-fine-tuned-50k.lance",
    "lancedb_store/rosberta-base-50k.lance",
    "lancedb_store/rosberta-fine-tuned-50k.lance",
    "lancedb_store/bge-m3-base-50k.lance",
    "benchmark/pipeline/pool_candidates.json",
    "benchmark/pipeline/ground_truth_pool.json",

    # Baselines section
    "ground_truth_pairs.json",
    "ground_truth_posts.json",
]


def verify_artifacts(verbose: bool = True) -> Tuple[bool, List[str]]:
    """Check every REQUIRED_PATHS entry exists. Returns (ok, missing_paths)."""
    missing = []
    for rel in REQUIRED_PATHS:
        if not (ARTIFACTS_DIR / rel).exists():
            missing.append(rel)

    if verbose:
        if missing:
            print(f"FAIL  {len(missing)} artifact(s) missing in {ARTIFACTS_DIR}:")
            for m in missing:
                print(f"   - {m}")
            print("\nRun the download cell above before continuing.")
        else:
            print(f"OK    all {len(REQUIRED_PATHS)} required artifacts present.")
            print(f"      root: {ARTIFACTS_DIR}")

    return (not missing), missing


def apply_st_compat_shim() -> None:
    """
    Workaround for sentence-transformers / transformers version drift.

    Fine-tuned models were trained with sentence-transformers 5.3.0 which
    expects `transformers.PreTrainedModel` to be importable at load time.
    Some transformers versions moved it. This rebinds the symbol so model
    loading does not crash.
    """
    try:
        import transformers
        try:
            from transformers.modeling_utils import PreTrainedModel
        except ImportError:
            from transformers import PreTrainedModel
        transformers.PreTrainedModel = PreTrainedModel
    except Exception as exc:
        print(f"WARN  could not apply st-compat shim: {exc!r}")
