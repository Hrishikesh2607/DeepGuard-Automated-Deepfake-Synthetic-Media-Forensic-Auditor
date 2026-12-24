from src.agents.report import Narrative, build_facts, check, generate_report, template_narrative

RESULT = {"status": "ok", "verdict": "likely_manipulated", "manipulation_score": 0.91, "score_source": "lstm",
          "cnn_score": 0.88, "lstm_score": 0.91, "analyzed_until_s": 8.0, "frames_analyzed": 40,
          "frames": [{"timestamp_s": 1.0, "smoothed_prob": 0.9}, {"timestamp_s": 2.0, "smoothed_prob": 0.2}],
          "suspicious_segments": [{"start_s": 1.0, "end_s": 3.0, "peak_prob": 0.95}], "warnings": []}

def test_template_fallback_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r = generate_report(RESULT)
    assert r["generated_by"] == "template" and r["verdict"] == "likely_manipulated"

def test_check_rejects_overclaiming_and_fake_timestamps():
    f = build_facts(RESULT)
    bad = Narrative(headline="This proves it.", summary="Tampering at 99 seconds.",
                    key_findings=["x"], recommended_actions=["y"])
    assert len(check(bad, f)) == 2

def test_no_face_report():
    r = generate_report({"status": "no_face_detected", "warnings": []})
    assert "could not be analyzed" in r["headline"]