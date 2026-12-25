from src.core import storage

def test_local_mode_never_touches_s3(monkeypatch):
    monkeypatch.setattr(storage, "BACKEND", "local")
    assert storage.enabled() is False
    assert storage.presigned_if_exists("uploads/x.mp4") is None
    storage.put("does-not-exist.mp4", "uploads/x.mp4")