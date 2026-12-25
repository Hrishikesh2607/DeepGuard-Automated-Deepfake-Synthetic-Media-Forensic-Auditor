import os
import time
import uuid

import httpx
import streamlit as st
import streamlit.components.v1 as components

from timeline_component import timeline_html   

API = os.getenv("DEEPGUARD_API_URL", "http://localhost:8000")            
PUBLIC_API = os.getenv("DEEPGUARD_PUBLIC_API_URL", API)                  
POLL_SECONDS, TIMEOUT_SECONDS = 2, 15 * 60

VERDICTS = {
    "likely_manipulated": ("Likely manipulated", "error"),
    "inconclusive": ("Inconclusive: human review required", "warning"),
    "likely_authentic": ("No strong signs of manipulation", "success"),
    "no_face_detected": ("No face detected", "info"),
}

st.set_page_config(page_title="DeepGuard", page_icon="🛡️", layout="wide")


def api_get(path):
    r = httpx.get(f"{API}{path}", timeout=30, follow_redirects=True)
    r.raise_for_status()
    return r


def fetch_report(task_id):
    try:
        return api_get(f"/v1/report/{task_id}").json()
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            return {"status": "unknown"}
        raise


@st.cache_data(show_spinner=False, max_entries=64)
def fetch_bytes(path: str) -> bytes:
    return api_get(path).content


def current_task():
    raw = st.session_state.get("task_id") or st.query_params.get("task")
    try:
        return str(uuid.UUID(str(raw))) if raw else None
    except ValueError:
        return None


def reset():
    st.session_state.pop("task_id", None)
    st.query_params.clear()


def render_upload():
    st.subheader("Check a video")
    up = st.file_uploader("Drag and drop a video (MP4, AVI or MOV, up to 200 MB)", type=["mp4", "avi", "mov"])
    if up is None:
        st.caption("Only the most prominent face is analyzed, and only the first few seconds of the video.")
        return
    if st.button("Analyze", type="primary"):
        with st.spinner("Uploading..."):
            try:
                r = httpx.post(f"{API}/v1/analyze", timeout=300,
                               files={"file": (up.name, up.getvalue(), up.type or "video/mp4")})
            except httpx.HTTPError:
                st.error("Can't reach the DeepGuard API. Is it running?")
                st.stop()
        if r.status_code == 202:
            tid = r.json()["task_id"]
            st.session_state["task_id"] = tid
            st.query_params["task"] = tid        
            st.rerun()
        try:
            detail = r.json().get("detail", "Upload failed")
        except ValueError:
            detail = "Upload failed"
        st.error(detail)

def wait_for_job(task_id):
    try:
        data = fetch_report(task_id)
        note, start = st.empty(), time.time()
        while data["status"] in ("queued", "processing"):
            if time.time() - start > TIMEOUT_SECONDS:
                note.warning("Still running. Reload this page later; the page address keeps your result.")
                st.stop()
            note.info(f"⏳ {data['status'].capitalize()}... keep this tab open, or come back later using this "
                      "page's address.")
            time.sleep(POLL_SECONDS)
            data = fetch_report(task_id)
        note.empty()
        return data
    except httpx.HTTPError:
        st.error("Lost contact with the DeepGuard API.")
        st.stop()


def render_task(task_id):
    data = wait_for_job(task_id)
    if data["status"] == "unknown":
        st.error("Unknown analysis ID.")
        st.button("Start over", on_click=reset)
        return
    if data["status"] == "failed":
        st.error(data.get("error", "Analysis failed."))
        st.button("Try another video", on_click=reset)
        return

    result, rep = data["result"], data.get("forensic_report")
    label, kind = VERDICTS.get(result["verdict"] if result["status"] == "ok" else result["status"],
                               ("Unknown result", "info"))
    if result["status"] != "ok":
        getattr(st, kind)(f"**{label}**")
        st.write("The detector couldn't find a usable face, so it produced no score. "
                 "This is not evidence that the video is authentic or manipulated.")
        return

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        getattr(st, kind)(f"**{label}**")
    c2.metric("Manipulation score", f"{result['manipulation_score']:.2f}",
              help="0 = looks authentic, 1 = looks manipulated. A model output, not a probability of truth.")
    c3.metric("Analyzed", f"{result['analyzed_until_s']:.1f}s",
              help="Only the first part of the video is analyzed.")
    c4.metric("Frames scored", result["frames_analyzed"])
    for w in result.get("warnings", []):
        st.caption(f"⚠️ {w}")

    st.subheader("Timeline")
    video_url = f"{PUBLIC_API}/v1/report/{task_id}/video"
    components.html(timeline_html(result["frames"], result["suspicious_segments"],
                                  result["analyzed_until_s"], video_url), height=570)
    st.caption("Each bar is one analyzed frame (green = looks fine, red = looks manipulated); the blue line is "
               "the smoothed score and red bands are suspicious segments. Click or drag the graph to seek.")

    shots = sorted([f for f in result["frames"] if f.get("heatmap_url")], key=lambda f: -f["cnn_prob"])

    def gallery():
        cols = st.columns(3)
        for i, f in enumerate(shots):
            with cols[i % 3]:
                st.image(fetch_bytes(f["heatmap_url"]),
                         caption=f"{f['timestamp_s']:.1f}s | frame score {f['cnn_prob']:.2f}")
        st.caption("Left: face crop. Right: regions that most influenced the model's score. This shows where the "
                   "model looked, not a verified location of editing.")

    st.subheader("Most suspicious frames")
    if result["verdict"] == "likely_authentic":
        with st.expander("Show anyway (scores are low)"):
            gallery()
    else:
        gallery()

    
    st.subheader("Forensic analysis")
    if rep:
        st.markdown(f"**{rep['headline']}**")
        st.write(rep["summary"])
        st.markdown("**Key findings**\n" + "\n".join(f"- {x}" for x in rep["key_findings"]))
        st.markdown("**Recommended actions**\n" + "\n".join(f"- {x}" for x in rep["recommended_actions"]))
        with st.expander("Limitations"):
            st.markdown("\n".join(f"- {x}" for x in rep["limitations"]))
        who = f"AI model ({rep['model']})" if rep["generated_by"] == "llm" else "template (AI narrative unavailable)"
        st.caption(f"Report written by: {who}. {rep['disclaimer']}")
        try:
            st.download_button("Download dossier (.md)", fetch_bytes(f"/v1/report/{task_id}/dossier.md"),
                               file_name=f"deepguard_{task_id[:8]}.md", mime="text/markdown")
        except httpx.HTTPError:
            pass
    else:
        st.info("No report was generated for this analysis.")


with st.sidebar:
    st.header("🛡️ DeepGuard")
    st.caption("Automated screening for synthetic media. A decision-support tool, not proof.")
    st.button("New analysis", on_click=reset)

st.title("DeepGuard")
task = current_task()
render_upload() if task is None else render_task(task)