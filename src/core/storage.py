import os

BACKEND = os.getenv("STORAGE_BACKEND", "local")
BUCKET = os.getenv("S3_BUCKET")
REGION = os.getenv("AWS_DEFAULT_REGION", "ap-south-1")
_client = None

def enabled() -> bool:
    return BACKEND == "s3" and bool(BUCKET)

def _s3():
    global _client
    if _client is None:
        import boto3
        from botocore.config import Config
        _client = boto3.client(
            "s3",
            region_name=REGION,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "virtual"},
            ),
        )
    return _client

def put(local_path, key, content_type=None):
    if not enabled():
        return
    extra = {"ContentType": content_type} if content_type else {}
    _s3().upload_file(str(local_path), BUCKET, key, ExtraArgs=extra)

def presigned_if_exists(key, expires=3600):
    if not enabled():
        return None
    try:
        _s3().head_object(Bucket=BUCKET, Key=key)
        return _s3().generate_presigned_url(
            "get_object", Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=expires)
    except Exception:
        return None