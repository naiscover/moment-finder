const $ = (s) => document.querySelector(s), video = $("#video"), list = $("#list"), strip = $("#strip"), status = $("#status");
const WHY = { said: "said", seen: "seen", both: "said and seen" };
const clock = (s) => { s = Math.floor(s); const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, x = String(s % 60).padStart(2, "0"); return h ? `${h}:${String(m).padStart(2, "0")}:${x}` : `${m}:${x}`; };
const make = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
let film = null, latest = 0, moments = [], picked = false; // picked: the number of the result someone clicked

function choose(i, play = true) {
  const m = moments[i]; if (!m) return;
  video.currentTime = m.at; if (play) video.play().catch(() => {});
  if (play) picked = i + 1;
  mark(i);
}
const mark = (i) => document.querySelectorAll("#list button, #strip button").forEach((b) => b.classList.toggle("on", +b.dataset.i === i));
function show(found) {
  moments = found; strip.querySelectorAll("button").forEach((b) => b.remove());
  list.replaceChildren(...found.map((m, i) => {
    const text = make("span", { className: "lines" }); m.lines.forEach((x) => text.append(x.hit ? make("mark", { textContent: x.text }) : x.text, " "));
    if (!m.lines.length) text.textContent = "No one is talking here.";
    const b = make("button", { type: "button", onclick: () => choose(i) }, make("img", { src: `/api/videos/${film.id}/still/${Math.floor(m.at + 1)}`, alt: "", loading: "lazy" }),
      make("span", {}, make("span", { className: "when" }, clock(m.at), make("small", { textContent: WHY[m.why] })), text));
    b.dataset.i = i; return make("li", {}, b);
  }));
  found.forEach((m, i) => {
    const b = make("button", { type: "button", title: clock(m.at), onclick: () => choose(i) }); b.setAttribute("aria-label", `Result ${i + 1}, ${clock(m.at)}`); b.dataset.i = i;
    b.style.left = `${(m.at / film.seconds) * 100}%`; b.style.setProperty("--h", `${100 - 75 * (i / 8)}%`); strip.append(b);
  });
}
async function find() {
  const q = $("#q").value.trim(), mode = $("[name=mode]:checked").value, mine = ++latest; if (!q || !film) return;
  const ask = async (closely) => { const r = await fetch(`/api/videos/${film.id}/search?${new URLSearchParams({ q, mode, closely })}`); if (closely && r.status === 503) return null; if (!r.ok) throw new Error(r.status); return r.json(); };
  status.textContent = "Searching..."; picked = false; const from = performance.now();
  try {
    let found = await ask(false); if (mine !== latest) return; // a newer search has started
    show(found); choose(0, false);
    if (mode === "seen") { // with speech mixed in, the closer look made the first result worse (see README)
      status.textContent = "First guesses. Watching the likeliest clips again...";
      const better = await ask(true); if (mine !== latest) return;
      if (!better) { status.textContent = `${found.length} quick matches. Another program is using the graphics card, so the closer look was skipped.`; return; }
      found = better;
      const at = picked && moments[picked - 1]?.at; show(found); // keep the video where it is if someone already chose a result
      const same = picked ? found.findIndex((m) => Math.abs(m.at - at) < 3) : 0; picked ? mark(same) : choose(0, false);
    }
    status.textContent = found.length ? `${found.length} closest moments, best first (${((performance.now() - from) / 1000).toFixed(1)} seconds)` : "Nothing matched. Try describing it another way.";
  } catch (e) { console.warn(e); if (mine === latest) { show([]); status.textContent = "The search didn't work. Check that the server is still running."; } }
}
function open(v) {
  film = v; video.src = `/api/videos/${v.id}/file`; $("#film").textContent = v.title; $("#length").textContent = clock(v.seconds); show([]);
  status.textContent = `Try something like "someone hides in a desk", or a line you half remember.`;
}
$("#ask").onsubmit = (e) => { e.preventDefault(); find(); };
document.querySelectorAll("[name=mode]").forEach((r) => { r.onchange = find; });
video.ontimeupdate = () => { if (film) $("#head").style.left = `${(video.currentTime / film.seconds) * 100}%`; };
addEventListener("keydown", (e) => { if (e.key === "/" && document.activeElement !== $("#q")) { e.preventDefault(); $("#q").select(); } });

const videos = await fetch("/api/videos").then((r) => r.json()).catch(() => []);
if (videos.length) {
  const pick = $("#videos"); pick.replaceChildren(...videos.map((v) => make("option", { value: v.id, textContent: v.title }))); pick.hidden = videos.length < 2;
  pick.onchange = () => { open(videos.find((v) => v.id === pick.value)); find(); }; open(videos[0]);
} else status.textContent = "No videos yet. Add one with: python -m finder.index path/to/video.mp4";
