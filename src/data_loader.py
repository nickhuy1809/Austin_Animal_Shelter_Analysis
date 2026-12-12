"""Data download, SHA-256 verification, and source table loading helpers."""

from __future__ import annotations

import os
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

SNAPSHOT_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "aaronschlegel/austin-animal-center-shelter-intakes-and-outcomes?datasetVersionNumber=1"
)
ARCHIVE_URL = (
    "https://raw.githubusercontent.com/KathrynMercer/Austin-Animal-Center-Data/"
    "b4b074e27e47c91ce47b59f9798714d1efd8a350/"
)

CORE_CHECKSUMS = {
    "aac_intakes_outcomes.csv": "1810fc9abbaf62cb706acab54dd2a1392fffc04951274358581a79bf6b2dcdab",
    "aac_intakes.csv": "e2533003483573ee67c3cf0f04249ee633784d85fc87cffa014afbf2bd512de5",
    "aac_outcomes.csv": "a64dc2ad497c3309b1fff80600d4bfe8e2ae4c2d0a7fe3935859825de38479b3",
}

LATER_CHECKSUMS = {
    "Austin_Animal_Center_Intakes_20240701.csv": "382135a4bc6ea33ddd932bc587bc11d0db9fa47ef6c57a5f3bc8c5714f7afb49",
    "Austin_Animal_Center_Outcomes_20240701.csv": "3b7ecb21a0adae822db3c500c9008e91f882cf1fb3b6c6d300e9dbeaf5cb15d8",
}


def resolve_raw_dir(default_dir: str | Path | None = None) -> Path:
    """Resolve the raw data directory via AAC_DATA_DIR, data/raw, or aac_data."""
    if env_dir := os.environ.get("AAC_DATA_DIR"):
        return Path(env_dir)
    if default_dir is not None:
        return Path(default_dir)
    repo_raw = Path(__file__).resolve().parent.parent / "data" / "raw"
    if (repo_raw / "aac_intakes_outcomes.csv").is_file():
        return repo_raw
    if Path("aac_data").is_dir():
        return Path("aac_data")
    return repo_raw


def download_bytes(url: str, timeout: int = 90) -> bytes:
    """Fetch binary payload from a public HTTP source."""
    req = Request(url, headers={"User-Agent": "AAC-EDA-notebook/1.0"})
    with urlopen(req, timeout=timeout) as response:
        return response.read()


def verify_sha256(name: str, payload: bytes, digest: str) -> None:
    """Verify exact SHA-256 checksum for reproducibility."""
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {name}. Please re-download or set AAC_DATA_DIR.")


def ensure_core_csvs(data_dir: Path | None = None) -> Path:
    """Ensure all 3 core Kaggle CSV files exist locally and match SHA-256 digests."""
    target_dir = resolve_raw_dir(data_dir)
    needed = [name for name in CORE_CHECKSUMS if not (target_dir / name).is_file()]
    if needed:
        target_dir.mkdir(parents=True, exist_ok=True)
        with ZipFile(BytesIO(download_bytes(SNAPSHOT_URL))) as archive:
            for name in needed:
                payload = archive.read(name)
                verify_sha256(name, payload, CORE_CHECKSUMS[name])
                (target_dir / name).write_bytes(payload)
    for name, digest in CORE_CHECKSUMS.items():
        verify_sha256(name, (target_dir / name).read_bytes(), digest)
    return target_dir


def load_source_tables(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load joined, standalone intakes, and standalone outcomes DataFrames with parsed timestamps."""
    resolved = ensure_core_csvs(data_dir)
    raw_df = pd.read_csv(resolved / "aac_intakes_outcomes.csv", low_memory=False)
    intakes = pd.read_csv(resolved / "aac_intakes.csv", low_memory=False).drop_duplicates().copy()
    outcomes = pd.read_csv(resolved / "aac_outcomes.csv", low_memory=False).drop_duplicates().copy()
    for frame in (intakes, outcomes):
        frame["datetime"] = pd.to_datetime(frame["datetime"], format="ISO8601")
    for col in ("intake_datetime", "outcome_datetime", "date_of_birth"):
        raw_df[col] = pd.to_datetime(raw_df[col], format="ISO8601")
    return raw_df, intakes, outcomes
