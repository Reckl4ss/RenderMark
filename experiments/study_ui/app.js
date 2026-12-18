"use strict";
const $ = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const videos = all("video");
const canvases = all("canvas");
const fps = 30;
let result, order, item, choice, confidence, start, choiceTime, maxZoom;
let ready = false, playing = false, looping = true, epoch = 0, transport = 0;
let zoom = 1, x = 0.5, y = 0.5, drag = null;

// Replayed independently by the analysis program. Each draw is unsigned.
function schedule(seed) {
  function draw(n) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return Math.floor(seed * n / 4294967296);
  }
  const rows = [];
  for (let block = 0; block < 2; block++) {
    const ids = Array.from({length:12}, (_, i) => 12 * block + i + 1);
    for (let i = 11; i > 0; i--) {
      const j = draw(i + 1);
      [ids[i], ids[j]] = [ids[j], ids[i]];
    }
    for (const trial of ids) rows.push({trial, a:draw(2) ? "x" : "y"});
  }
  return rows;
}
function show(id) {
  for (const s of all("main section")) s.hidden = s.id !== id;
  window.scrollTo(0, 0);
}
function select(selector, key, value) {
  for (const button of all(selector)) button.setAttribute("aria-pressed", String(button.dataset[key] === String(value)));
}
function controls() {
  select(".pick", "choice", choice);
  select("[data-level]", "level", confidence);
  $("next").disabled = !ready || !choice || (item.trial <= 12 && !confidence);
  $("play").textContent = playing ? "Pause" : "Play";
}
function choose(side) {
  if (!ready) return;
  if (choice !== side) choiceTime = Math.round(performance.now() - start);
  choice = side;
  controls();
}
function magnify(scale) {
  zoom = scale;
  maxZoom = Math.max(maxZoom, zoom);
  if (zoom === 1) x = y = 0.5;
  const style = $("pair").style;
  style.setProperty("--zoom", zoom);
  style.setProperty("--x", x * 100 + "%");
  style.setProperty("--y", y * 100 + "%");
  for (const view of all(".viewport")) view.style.cursor = zoom === 1 ? "default" : "grab";
  select("[data-zoom]", "zoom", zoom);
}
for (const view of all(".viewport")) {
  view.onpointerdown = e => {
    if (zoom === 1 || !ready) return;
    view.setPointerCapture(e.pointerId);
    drag = {px:e.clientX, py:e.clientY, x, y};
  };
  view.onpointermove = e => {
    if (!drag || !view.hasPointerCapture(e.pointerId) || zoom === 1) return;
    const clamp = v => Math.min(1, Math.max(0, v));
    x = clamp(drag.x + (drag.px - e.clientX) / view.clientWidth / (zoom - 1));
    y = clamp(drag.y + (drag.py - e.clientY) / view.clientHeight / (zoom - 1));
    magnify(zoom);
  };
  view.onlostpointercapture = () => { drag = null; };
}

// A small rolling buffer on each decoder allows both views to be painted
// together at the same media timestamp even when callbacks arrive separately.
const buffers = videos.map(() => Array.from({length:5}, () => {
  const c = document.createElement("canvas");
  c.width = 1280;
  c.height = 720;
  return {image:c, frame:-1};
}));
let last = -1, callbacks = [], urls = [];
function clearFrames() {
  last = -1;
  for (const slot of buffers.flat()) slot.frame = -1;
}
function capture(i, frame) {
  if (frame <= last) return;
  const slot = buffers[i][frame % 5];
  slot.image.getContext("2d").drawImage(videos[i], 0, 0);
  slot.frame = frame;
  if (buffers[1-i][frame % 5].frame !== frame) return;
  canvases.forEach((c, j) => c.getContext("2d").drawImage(buffers[j][frame % 5].image, 0, 0));
  last = frame;
  const duration = videos[0].duration;
  $("timeline").value = (frame + 1) / (fps * duration);
  $("time").textContent = ((frame + 1) / fps).toFixed(1) + " / " + duration.toFixed(1) + "s";
}
function watch(i, token) {
  const v = videos[i];
  function tick(_, info) {
    if (token !== epoch) return;
    if (playing && !v.seeking && v.readyState >= 2) {
      const frame = info ? Math.round(info.mediaTime * fps) : Math.floor(v.currentTime * fps);
      capture(i, frame);
      // Correct sustained decoder drift without exposing unmatched frames.
      if (i === 0 && Math.abs(v.currentTime - videos[1].currentTime) > 3 / fps && !videos[1].seeking) {
        videos[1].currentTime = v.currentTime;
      }
    }
    callbacks[i] = v.requestVideoFrameCallback ? v.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
  }
  tick();
}
function pause() {
  transport++;
  playing = false;
  videos.forEach(v => v.pause());
  controls();
}
function stop() {
  ready = false;
  epoch++;
  pause();
  videos.forEach((v, i) => {
    v.onended = v.onerror = v.oncanplay = null;
    if (callbacks[i] != null) {
      if (v.cancelVideoFrameCallback) v.cancelVideoFrameCallback(callbacks[i]);
      else cancelAnimationFrame(callbacks[i]);
    }
    v.removeAttribute("src");
    v.load();
  });
  urls.forEach(url => URL.revokeObjectURL(url));
  urls = [];
  callbacks = [];
  clearFrames();
}
function fail(token) {
  if (token !== epoch) return;
  stop();
  $("loading").textContent = "Pair unavailable";
  $("loading").hidden = false;
  $("error").hidden = false;
}
async function play(rewind = false) {
  if (!ready) return;
  const turn = ++transport;
  if (rewind || videos.some(v => v.ended)) {
    clearFrames();
    videos.forEach(v => { v.currentTime = 0; });
  }
  playing = true;
  controls();
  try {
    await Promise.all(videos.map(v => v.play()));
  } catch (e) {
    if (turn !== transport) return;
    if (e.name === "NotAllowedError") pause();
    else fail(epoch);
  }
}
async function loadClip(v, suffix, token) {
  let src = "clips/trial_" + String(item.trial).padStart(2, "0") + "_" + suffix + ".mp4";
  // A complete blob keeps seeking reliable on basic servers without byte ranges.
  if (location.protocol !== "file:") {
    const response = await fetch(src);
    if (!response.ok) throw Error("Clip unavailable");
    const blob = await response.blob();
    if (token !== epoch) return;
    src = URL.createObjectURL(blob);
    urls.push(src);
  }
  return new Promise((resolve, reject) => {
    v.onerror = reject;
    v.oncanplay = () => { v.oncanplay = null; resolve(); };
    v.src = src;
    v.load();
  });
}
async function present() {
  const index = result.responses.length;
  item = order[index];
  stop();
  const token = epoch;
  const first = index < 12;
  choice = confidence = choiceTime = null;
  maxZoom = 1;
  magnify(1);
  $("status").textContent = "Pair " + (index + 1) + " of 24";
  $("part").textContent = first ? "Part 1 / 2  ·  Detect a change" : "Part 2 / 2  ·  Compare quality";
  $("prompt").textContent = first ? "Which video looks slightly altered or watermarked?" :
    "Which video has cleaner, sharper flat regions and fewer visual artifacts?";
  $("instruction").textContent = first ?
    "Look for color flicker or texture noise. Choose A or B, then rate your confidence. Guess if they look identical." :
    "Choose A or B. If they look identical, make your best guess.";
  $("certainty").hidden = !first;
  $("next").textContent = index === 23 ? "Finish →" : index === 11 ? "Continue →" : "Next pair →";
  $("loading").textContent = "Preparing both videos…";
  $("loading").hidden = false;
  $("error").hidden = true;
  $("timeline").value = 0;
  $("time").textContent = "";
  controls();
  show("trial");
  try {
    await Promise.all([loadClip(videos[0], item.a, token), loadClip(videos[1], item.a === "x" ? "y" : "x", token)]);
    if (token !== epoch) return;
    videos.forEach((v, i) => {
      v.onerror = () => fail(token);
      v.onended = () => {
        if (token !== epoch || !videos.every(o => o.ended)) return;
        if (looping) play(true);
        else pause();
      };
      capture(i, 0);
      watch(i, token);
    });
    $("loading").hidden = true;
    ready = true;
    start = performance.now();
    if (!document.hidden) play();
  } catch { fail(token); }
}
function submit() {
  if (!ready || $("next").disabled) return;
  result.responses.push({...item, choice, confidence, rt_ms:choiceTime,
    elapsed_ms:Math.round(performance.now() - start), max_zoom:maxZoom});
  stop();
  const count = result.responses.length;
  $("progress").value = count;
  if (count === 12) {
    $("status").textContent = "Halfway";
    show("break");
  } else if (count < 24) present();
  else {
    result.finished = new Date().toISOString();
    $("status").textContent = "Complete";
    show("thanks");
    const link = $("save");
    link.download = "response_" + result.participant_id + "_" + Date.now() + ".json";
    $("filename").textContent = link.download;
    link.href = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], {type:"application/json"}));
    link.click();
  }
}
$("start").onsubmit = event => {
  event.preventDefault();
  result = {version:11, study_id:STUDY_ID, participant_id:$("pid").value,
    display:$("display").value, viewport:[innerWidth, innerHeight], pixel_ratio:devicePixelRatio,
    seed:crypto.getRandomValues(new Uint32Array(1))[0], started:new Date().toISOString(), responses:[]};
  order = schedule(result.seed);
  present();
};
for (const b of all(".pick")) b.onclick = () => choose(b.dataset.choice);
for (const b of all("[data-level]")) b.onclick = () => {
  if (ready) { confidence = Number(b.dataset.level); controls(); }
};
for (const b of all("[data-zoom]")) b.onclick = () => { if (ready) magnify(Number(b.dataset.zoom)); };
$("play").onclick = () => playing ? pause() : play();
$("restart").onclick = () => play(true);
$("loop").onclick = () => {
  looping = !looping;
  $("loop").setAttribute("aria-pressed", String(looping));
};
$("next").onclick = submit;
$("resume").onclick = $("retry").onclick = present;
document.addEventListener("visibilitychange", () => { if (document.hidden && playing) pause(); });
// Mouse activation should leave Enter available to confirm the whole trial.
// Keyboard users retain focus and native Enter activation when tabbing.
$("trial").addEventListener("click", e => {
  if (e.detail > 0) e.target.closest("button")?.blur();
});
document.addEventListener("keydown", e => {
  if ($("trial").hidden || e.altKey || e.ctrlKey || e.metaKey) return;
  const key = e.key.toLowerCase();
  if (!["a","b","1","2"," ","enter"].includes(key)) return;
  if (key === "enter" && e.target.tagName === "BUTTON" && e.target.matches(":focus-visible")) return;
  e.preventDefault();
  if (!ready || e.repeat) return;
  if (key === " ") $("play").click();
  else if (key === "enter") submit();
  else choose(["a","1"].includes(key) ? "A" : "B");
});
