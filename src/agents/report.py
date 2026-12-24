import json, logging, os, re
from pydantic import BaseModel, Field

log = logging.getLogger("deepguard.agent")

LIMITATIONS = [
    "Scores are model outputs, not calibrated probabilities that a video is fake.",
    "Only the single most prominent face was analyzed; other people in the video were not.",
    "The detector was trained on FaceForensics++ (c23 compression). Accuracy on other manipulation methods, "
    "heavy compression, or newer generators may be lower.",
    "Only visual artifacts in the face region were analyzed; audio and non-face edits were not.",
]
DISCLAIMER = (
    "Automated screening result. It should support, not replace, review by a qualified human "
    "analyst, and is not evidence on its own."
)
BANNED = ("proves", "proven", "definitely", "certainly", "100%", "guarantee", "conclusively")

SYSTEM = """You are a forensic media analyst writing for non-technical executives (newsroom editors, legal, compliance).
You receive JSON with the outputs of an automated deepfake detector. Rules:
- Use ONLY facts present in the JSON. Never claim to have watched or listened to the video.
- Never name a person, a manipulation technique, or a cause. You only know what the detector scored.
- The score is a model output where higher means more likely manipulated, not a probability of truth.
- Mention timestamps only if they appear in the JSON, in seconds.
- Do not overstate certainty. If the verdict is "inconclusive", say human review is required.
- Do not use words like "proves", "definitely", or "conclusively".
- Reply with ONLY a JSON object with these keys:
  "headline": one sentence (max 200 chars),
  "summary": 3-5 sentences,
  "key_findings": list of 2-5 short strings, each tied to a number in the data,
  "recommended_actions": list of 2-4 short strings appropriate for the verdict."""


class Narrative(BaseModel):
    headline: str = Field(max_length=200)
    summary: str = Field(max_length=1500)
    key_findings: list[str] = Field(min_length=1, max_length=6)
    recommended_actions: list[str] = Field(min_length=1, max_length=5)


def build_facts(result: dict) -> dict:
    if result.get("status") != "ok":
        return {"verdict": result.get("status", "error"), "analyzed_seconds": 0}
    frames = result["frames"]
    peak = max(frames, key=lambda f: f["smoothed_prob"])
    return {
        "verdict": result["verdict"],
        "manipulation_score": result["manipulation_score"],
        "score_source": result["score_source"],
        "cnn_score": result["cnn_score"],
        "lstm_score": result["lstm_score"],
        "analyzed_seconds": result["analyzed_until_s"],
        "frames_analyzed": result["frames_analyzed"],
        "frames_above_0.5": sum(f["smoothed_prob"] >= 0.5 for f in frames),
        "suspicious_segments": result["suspicious_segments"][:8],
        "peak_frame": {"timestamp_s": peak["timestamp_s"], "prob": peak["smoothed_prob"]},
        "verdict_bands": {
            "likely_authentic": "score <= 0.30",
            "inconclusive": "0.30 to 0.70",
            "likely_manipulated": "score >= 0.70",
        },
        "warnings": result.get("warnings", []),
    }


def check(n: Narrative, facts: dict) -> list[str]:
    text = " ".join([n.headline, n.summary, *n.key_findings, *n.recommended_actions])
    problems = [f"banned word: {w}" for w in BANNED if w in text.lower()]
    limit = facts["analyzed_seconds"] + 0.5
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:s\b|sec|seconds)", text.lower()):
        if float(m.group(1)) > limit:
            problems.append(f"timestamp {m.group(1)}s outside analyzed range")
    return problems


def template_narrative(f: dict) -> Narrative:
    v = f["verdict"]
    if v not in ("likely_manipulated", "likely_authentic", "inconclusive"):
        return Narrative(
            headline="The video could not be analyzed.",
            summary="No usable face was detected, so the detector could not produce a score. "
                    "This is not evidence that the video is authentic or manipulated.",
            key_findings=["No face detected in the analyzed portion of the video."],
            recommended_actions=["Review the video manually.", "Try a clip with a clearly visible face."],
        )
    segs = ", ".join(
        f"{s['start_s']}s to {s['end_s']}s (peak {s['peak_prob']})"
        for s in f["suspicious_segments"][:5]
    ) or "none"
    head = {
        "likely_manipulated": "The detector flags this video as likely manipulated.",
        "likely_authentic": "The detector found no strong signs of manipulation.",
        "inconclusive": "The detector result is inconclusive.",
    }[v]
    action = {
        "likely_manipulated": [
            "Do not publish or rely on this video until verified.",
            "Send it for expert review and try to locate the original source.",
        ],
        "likely_authentic": ["Treat this as one signal, not a clearance; verify provenance as usual."],
        "inconclusive": [
            "Human review is required before any decision.",
            "Seek the original file or source if possible.",
        ],
    }[v]
    return Narrative(
        headline=head,
        summary=(
            f"Over the first {f['analyzed_seconds']} seconds, the manipulation score was "
            f"{f['manipulation_score']} on a 0 to 1 scale, where higher means more likely manipulated. "
            f"{f['frames_above_0.5']} of {f['frames_analyzed']} analyzed frames scored above 0.5."
        ),
        key_findings=[
            f"Overall manipulation score: {f['manipulation_score']}.",
            f"Suspicious segments: {segs}.",
            f"Peak frame score {f['peak_frame']['prob']} at {f['peak_frame']['timestamp_s']}s.",
        ],
        recommended_actions=action,
    )

def call_llm(facts: dict) -> tuple[Narrative, str]:
    from google import genai
    from google.genai import types

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    resp = client.models.generate_content(
        model=model_name,
        contents="Detector output (JSON):\n" + json.dumps(facts),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=Narrative,
        ),
    )
    return Narrative.model_validate_json(resp.text), model_name


def generate_report(result: dict) -> dict:
    facts, by, model = build_facts(result), "template", None
    narrative = None
    if os.getenv("GEMINI_API_KEY") and result.get("status") == "ok":
        try:
            n, used_model = call_llm(facts)
            problems = check(n, facts)
            if problems:
                log.warning("LLM report rejected: %s", problems)
            else:
                narrative, by, model = n, "llm", used_model
        except Exception:
            log.exception("LLM report failed; using template")
    narrative = narrative or template_narrative(facts)
    return {
        "verdict": facts["verdict"],
        "manipulation_score": facts.get("manipulation_score"),
        "generated_by": by,
        "model": model,
        **narrative.model_dump(),
        "limitations": LIMITATIONS + facts.get("warnings", []),
        "disclaimer": DISCLAIMER,
    }

def render_markdown(report: dict, result: dict, filename: str) -> str:
    score = report["manipulation_score"]
    L = [
        f"# Forensic Analysis: {filename}",
        "",
        f"**Verdict:** {report['verdict'].replace('_', ' ')}  ",
        f"**Manipulation score:** {'n/a' if score is None else score} (0 = authentic-looking, 1 = manipulated-looking)  ",
        f"**Report written by:** {report['generated_by']}",
        "",
        "## Summary",
        report["headline"],
        "",
        report["summary"],
        "",
        "## Key findings",
        *[f"- {x}" for x in report["key_findings"]],
        "",
    ]
    segs = result.get("suspicious_segments") or []
    if segs:
        L += [
            "## Suspicious segments",
            "| Start (s) | End (s) | Peak score |",
            "|---|---|---|",
            *[f"| {s['start_s']} | {s['end_s']} | {s['peak_prob']} |" for s in segs],
            "",
        ]
    L += [
        "## Recommended actions",
        *[f"- {x}" for x in report["recommended_actions"]],
        "",
        "## Limitations",
        *[f"- {x}" for x in report["limitations"]],
        "",
        f"_{report['disclaimer']}_",
    ]
    return "\n".join(L)