import os
os.environ["DEEPGUARD_SKIP_WARMUP"]="1"
import uuid
from fastapi.testclient import TestClient
from src.api.main import app

def test_rejects_bad_extension():
    with TestClient(app) as c:
        r= c.post("/v1/analyze", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert r.status_code == 400

def test_rejects_unreadable_video():
    with TestClient(app) as c:
        r = c.post("/v1/analyze", files={"file": ("fake.mp4", b"not a video", "video/mp4")})
        assert r.status_code == 400

def test_unknown_task_is_404():
    with TestClient(app) as c:
        assert c.get(f"/v1/report/{uuid.uuid4()}").status_code == 404