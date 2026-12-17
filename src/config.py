import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
OUT = ROOT / "artifacts"
K = 20
SEED = 42
BUCKET = "yambda-50m"
ENDPOINT = os.getenv("S3_ENDPOINT", "http://127.0.0.1:9000")
DATASET_REPO = "yandex/yambda"
DATASET_FILE = "flat/50m/multi_event.parquet"
DATASET_CONFIG = "flat-multievent-50m"
ALS_CANDIDATE_MULTIPLIER = 10
ALS_MIN_CANDIDATES = 100
# Historical 80th percentile for the checksum-pinned 50M snapshot.
CUTOFF = 22_102_085
