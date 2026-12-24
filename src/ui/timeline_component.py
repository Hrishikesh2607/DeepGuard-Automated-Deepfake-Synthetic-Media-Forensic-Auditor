import json

TEMPLATE = r"""
<div style="font-family:system-ui,sans-serif;color:#888">
  <video id="v" controls playsinline preload="metadata"
         style="display:none;width:100%;max-height:300px;background:#000;border-radius:6px"></video>
  <div id="vmsg" style="display:none;font-size:13px;margin:4px 0"></div>
  <canvas id="c" style="width:100%;height:190px;cursor:pointer;margin-top:8px;touch-action:none"></canvas>
  <div id="read" style="font-size:13px;min-height:20px;margin-top:4px"></div>
</div>
<script>
const D = __DATA__;
const v = document.getElementById('v'), cv = document.getElementById('c');
const read = document.getElementById('read'), vmsg = document.getElementById('vmsg');
const ctx = cv.getContext('2d');
const frames = D.frames, PAD = {l: 34, r: 8, t: 8, b: 22};
const step = frames.length > 1 ? (frames[frames.length-1].t - frames[0].t) / (frames.length - 1) : 0.2;
let videoOk = false, duration = 0, marker = 0, hoverT = null, dragging = false, raf = null;

const maxT = () => Math.max(duration, D.analyzed + step);
const plotW = () => cv.clientWidth - PAD.l - PAD.r;
const plotH = () => cv.clientHeight - PAD.t - PAD.b;
const X = t => PAD.l + (t / maxT()) * plotW();
const Y = p => PAD.t + (1 - p) * plotH();
const tFromX = x => Math.min(maxT(), Math.max(0, (x - PAD.l) / plotW() * maxT()));
const color = p => `hsl(${120 * (1 - p)},70%,45%)`;
const currentT = () => videoOk ? v.currentTime : marker;

function draw() {
  const W = cv.clientWidth, H = cv.clientHeight;
  ctx.clearRect(0, 0, W, H);
  ctx.font = '11px system-ui';
  if (maxT() > D.analyzed + step * 1.5) {            // part of the video was never analyzed
    const xa = X(D.analyzed + step / 2);
    ctx.fillStyle = '#8882'; ctx.fillRect(xa, PAD.t, W - PAD.r - xa, plotH());
    ctx.fillStyle = '#888'; ctx.fillText('not analyzed', xa + 6, PAD.t + 12);
  }
  ctx.strokeStyle = '#8885'; ctx.fillStyle = '#888'; ctx.lineWidth = 1;
  for (const p of [0, 0.5, 1]) {
    ctx.setLineDash(p === 0.5 ? [4, 4] : []);
    ctx.beginPath(); ctx.moveTo(PAD.l, Y(p)); ctx.lineTo(W - PAD.r, Y(p)); ctx.stroke();
    ctx.fillText(p.toFixed(1), 4, Y(p) + 4);
  }
  ctx.setLineDash([]);
  ctx.fillStyle = '#e5393530';                        // suspicious segments
  for (const s of D.segments) {
    const x1 = X(s.start_s - step / 2), x2 = X(s.end_s + step / 2);
    ctx.fillRect(x1, PAD.t, x2 - x1, plotH());
  }
  const bw = Math.max(2, X(step) - X(0) - 1);          // one colored bar per analyzed frame
  for (const f of frames) { ctx.fillStyle = color(f.p); ctx.fillRect(X(f.t) - bw / 2, Y(f.p), bw, Y(0) - Y(f.p)); }
  ctx.strokeStyle = '#4a90e2'; ctx.lineWidth = 2; ctx.beginPath();   // smoothed score
  frames.forEach((f, i) => { i ? ctx.lineTo(X(f.t), Y(f.s)) : ctx.moveTo(X(f.t), Y(f.s)); });
  ctx.stroke(); ctx.lineWidth = 1;
  const m = maxT(), tick = m <= 10 ? 1 : m <= 30 ? 5 : m <= 120 ? 10 : 30;
  ctx.fillStyle = '#888';
  for (let t = 0; t <= m; t += tick) ctx.fillText(t + 's', X(t) - 8, H - 6);
  const x = X(currentT());                             // playhead
  ctx.strokeStyle = '#888'; ctx.lineWidth = 2; ctx.beginPath();
  ctx.moveTo(x, PAD.t); ctx.lineTo(x, H - PAD.b); ctx.stroke(); ctx.lineWidth = 1;
  if (hoverT !== null) {
    ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(hoverT), PAD.t); ctx.lineTo(X(hoverT), H - PAD.b);
    ctx.stroke(); ctx.setLineDash([]);
  }
}

function readout(t) {
  let best = null, bd = 1e9;
  for (const f of frames) { const d = Math.abs(f.t - t); if (d < bd) { bd = d; best = f; } }
  const inSeg = D.segments.some(s => t >= s.start_s - step / 2 && t <= s.end_s + step / 2);
  if (t > D.analyzed + step) read.textContent = `t = ${t.toFixed(1)}s: beyond the analyzed portion`;
  else if (best && bd <= step) read.textContent =
    `t = ${t.toFixed(1)}s: frame score ${best.p.toFixed(2)} (smoothed ${best.s.toFixed(2)})` +
    (inSeg ? ' | inside a suspicious segment' : '');
  else read.textContent = `t = ${t.toFixed(1)}s`;
}

function setup() {
  const dpr = window.devicePixelRatio || 1;
  cv.width = cv.clientWidth * dpr; cv.height = cv.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw(); readout(currentT());
}

function seek(e) {
  const t = tFromX(e.clientX - cv.getBoundingClientRect().left);
  marker = t;
  if (videoOk) v.currentTime = Math.min(t, (v.duration || t) - 0.01);
  draw(); readout(t);
}
cv.addEventListener('pointerdown', e => { dragging = true; cv.setPointerCapture(e.pointerId); seek(e); });
cv.addEventListener('pointermove', e => {
  if (dragging) return seek(e);
  hoverT = tFromX(e.clientX - cv.getBoundingClientRect().left); draw(); readout(hoverT);
});
cv.addEventListener('pointerup', () => { dragging = false; });
cv.addEventListener('pointerleave', () => { hoverT = null; draw(); readout(currentT()); });
window.addEventListener('resize', setup);

duration = D.analyzed;
if (D.video) {
  v.style.display = 'block'; v.src = D.video;
  v.addEventListener('loadedmetadata', () => { videoOk = true; duration = v.duration || duration; setup(); });
  v.addEventListener('error', () => {
    videoOk = false; v.style.display = 'none'; vmsg.style.display = 'block';
    vmsg.textContent = "This video can't be played in your browser (the format may be unsupported, e.g. AVI, " +
                       "or the API address isn't reachable from the browser). The graph still works: click it to place a marker.";
    duration = D.analyzed; setup();
  });
  const loop = () => { draw(); readout(v.currentTime); raf = requestAnimationFrame(loop); };
  v.addEventListener('play', () => { if (!raf) loop(); });
  const stop = () => { if (raf) cancelAnimationFrame(raf); raf = null; draw(); readout(v.currentTime); };
  v.addEventListener('pause', stop); v.addEventListener('ended', stop);
  v.addEventListener('seeked', () => { draw(); readout(v.currentTime); });
}
setup();
</script>
"""

def timeline_html(frames, segments, analyzed_until, video_url=None):
    payload = {
        "frames": [{"t": f["timestamp_s"], "p": f["cnn_prob"], "s": f["smoothed_prob"]} for f in frames],
        "segments": [{"start_s": s["start_s"], "end_s": s["end_s"]} for s in segments],
        "analyzed": analyzed_until,
        "video": video_url,
    }
    return TEMPLATE.replace("__DATA__", json.dumps(payload).replace("</", "<\\/"))