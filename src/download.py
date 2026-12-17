import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from src.config import BUCKET, DATASET_FILE, DATASET_REPO, OUT, WORK


def download(s3, out=OUT):
    revision = "4dcfdd370180347ac75f6ece07d76cac196e3da4"
    p = WORK / "raw" / "yambda.parquet"
    if not p.exists():
        p = Path(
            hf_hub_download(
                DATASET_REPO,
                DATASET_FILE,
                repo_type="dataset",
                revision=revision,
                local_dir=WORK / "raw",
            )
        )
    with p.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != "b92f6c97277a554c8a7d6cfea900eca51639fd53a3e6c4fa58b82e35fd35804d"
        ):
            raise ValueError("Invalid Yambda 50M checksum")
    if s3 is not None:
        s3.upload_file(str(p), BUCKET, "raw/multi_event.parquet")
    (out / "source.json").write_text(
        json.dumps(
            {
                "repo": DATASET_REPO,
                "revision": revision,
                "file": DATASET_FILE,
                "size_bytes": Path(p).stat().st_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return p
