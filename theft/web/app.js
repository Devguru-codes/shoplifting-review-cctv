// Without this file the page still works, with the browser's own video controls. It adds the film strip, keys and live pictures.
const $ = s => document.querySelector(s), video = $("video"), bar = $(".film input");

if (video && bar) {
  const film = $(".film"), end = () => Math.max(0.1, (video.duration || 0) - 0.05);
  const toggle = () => video.paused ? video.play().catch(() => {}) : video.pause();
  const show = () => {
    const at = Math.min(1, video.currentTime / end());
    bar.value = at * 1000; film.style.setProperty("--at", at * 100 + "%");
    bar.setAttribute("aria-valuetext", `${video.currentTime.toFixed(1)} of ${end().toFixed(1)} seconds`);
    if (!video.paused) requestAnimationFrame(show);
  };
  video.controls = false; film.classList.add("on"); bar.hidden = false;
  video.onclick = toggle; video.onplay = video.onseeked = video.onpause = show;
  bar.oninput = () => { const to = bar.value / 1000; video.pause(); video.currentTime = to * end(); film.style.setProperty("--at", to * 100 + "%"); };
  document.addEventListener("keydown", e => { if (e.key === " " && !e.target.closest("button, a")) { e.preventDefault(); toggle(); } });
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) toggle();
}

document.addEventListener("keydown", e => {
  if (!e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat) $(`[data-key="${CSS.escape(e.key.toLowerCase())}"]`)?.click();
});

// One decision per clip, even on a double click.
document.onsubmit = e => { if (e.target.dataset.sent) e.preventDefault(); e.target.dataset.sent = "1"; };
onpageshow = () => document.querySelectorAll("form").forEach(f => delete f.dataset.sent);

async function refresh() {
  try {
    const r = await fetch("/status", { signal: AbortSignal.timeout(4000) });
    if (!r.ok) throw 0;
    const s = await r.json();
    for (const [where, html] of [["#cameras", s.summary], ...s.labels.map((h, i) => [`#cam${i} p`, h])])    // built and escaped by the server
      if ($(where) && $(where).innerHTML !== html) $(where).innerHTML = html;
    s.kinds.forEach((kind, i) => { const tile = $(`#cam${i}`); if (tile) tile.className = kind; });
    $("#waiting").textContent = s.waiting;
    if (s.newest > Number(document.body.dataset.newest) && !$("#new a")) $("#new").innerHTML = '<a href="/">New clips have arrived. Show them</a>';
    $("#lost").hidden = true;
  } catch { $("#lost").hidden = false; }
}
setInterval(refresh, 5000);

// Each live picture asks for the next one once it has loaded, so a slow link never piles up requests.
document.querySelectorAll(".wall img").forEach(img => {
  const next = wait => setTimeout(() => document.hidden ? next(1000) : img.src = img.dataset.src + "?" + Date.now(), wait);
  img.onload = () => { img.hidden = false; next(400); };
  img.onerror = () => { img.hidden = true; next(2000); };
  next(0);
});
