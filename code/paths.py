"""Resolve dataset and local-run directories for this release folder.

Dataset files live under ``dataset/``. Anything a script writes (predictions,
timing logs) goes under ``runs/``, which is not part of the release.
"""

from __future__ import annotations

import os
from pathlib import Path


# This file lives in iclr_repo/code/.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = Path(os.environ.get("SEETHEFLOW_DATA", REPO_ROOT / "dataset"))
OUTPUT_ROOT = Path(os.environ.get("SEETHEFLOW_OUT", REPO_ROOT / "runs"))
