import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from src.config import BUCKET, DATASET_FILE, DATASET_REPO, OUT, WORK

REVISION = "4dcfdd370180347ac75f6ece07d76cac196e3da4"
SHA256 = "b92f6c97277a554c8a7d6cfea900eca51639fd53a3e6c4fa58b82e35fd35804d"


def _verify(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Invalid Yambda 50M checksum: {path}")
    return path


def download(s3, out=OUT):
    raw = WORK / "raw"
    # A manual copy is stored flat, while hf_hub_download with a nested repo
    # path writes raw/flat/50m/multi_event.parquet. Check every existing copy
    # so a corrupted file is reported instead of silently downloaded again.
    candidates = (raw / "yambda.parquet", raw / Path(DATASET_FILE))
    existing = [path for path in candidates if path.is_file()]
    for path in existing:
        _verify(path)
    if existing:
        p = existing[0]
    else:
        p = Path(
            hf_hub_download(
                DATASET_REPO,
                DATASET_FILE,
                repo_type="dataset",
                revision=REVISION,
                local_dir=raw,
            )
        )
        _verify(p)
    if s3 is not None:
        s3.upload_file(str(p), BUCKET, "raw/multi_event.parquet")
    (out / "source.json").write_text(
        json.dumps(
            {
                "repo": DATASET_REPO,
                "revision": REVISION,
                "file": DATASET_FILE,
                "size_bytes": p.stat().st_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return p
