import boto3
from botocore.config import Config

from src.config import BUCKET, ENDPOINT


def client():
    s3 = boto3.client(
        "s3",
        endpoint_url=ENDPOINT,
        region_name="us-east-1",
        config=Config(s3={"addressing_style": "path"}),
    )
    if BUCKET not in [b["Name"] for b in s3.list_buckets()["Buckets"]]:
        s3.create_bucket(Bucket=BUCKET)
    return s3


def upload_tree(s3, root, prefix):
    for p in root.rglob("*"):
        if p.is_file() and not p.name.endswith(".crc"):
            s3.upload_file(str(p), BUCKET, f"{prefix}/{p.relative_to(root).as_posix()}")
