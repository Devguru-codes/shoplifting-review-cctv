// The page works without this file. It adds jumping along the frame strip, shortcut keys, and live camera state.
const $ = s => document.querySelector(s), video = $("video"), frames = [...document.querySelectorAll(".strip button")];

if (video) {
  const last = () => (video.duration || 0) - 0.05;
  frames.forEach((b, i) => b.onclick = () => { video.pause(); video.currentTime = last() * i / (frames.length - 1); });
  video.ontimeupdate = () => {
    const now = Math.round(video.currentTime / last() * (frames.length - 1));
    frames.forEach((b, i) => i === now ? b.setAttribute("aria-current", "true") : b.removeAttribute("aria-current"));
  };
  video.onloadedmetadata = () => $(".work").style.setProperty("--shape", video.videoWidth / video.videoHeight);
  if (video.readyState) video.onloadedmetadata();
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) video.play().catch(() => {});
}

document.onkeydown = e => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
  $(`.decide [data-key="${CSS.escape(e.key.toLowerCase())}"]`)?.click();
};

// One decision per clip, even on a double click.
document.onsubmit = e => { if (e.target.dataset.sent) e.preventDefault(); e.target.dataset.sent = "1"; };
onpageshow = () => document.querySelectorAll("form").forEach(f => delete f.dataset.sent);

async function refresh() {
  try {
    const r = await fetch("/status", { signal: AbortSignal.timeout(4000) });
    if (!r.ok) throw 0;
    const s = await r.json();
    if ($("#cameras").innerHTML !== s.cameras) $("#cameras").innerHTML = s.cameras;    // built and escaped by the server
    $("#waiting").textContent = s.waiting;
    const fresh = s.newest > Number(document.body.dataset.newest);
    if (fresh && !$("#new a")) $("#new").innerHTML = '<a href="/">New clips have arrived. Show them</a>';
    $("#lost").hidden = true;
  } catch { $("#lost").hidden = false; }
}
setInterval(refresh, 5000);
