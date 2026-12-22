/* Second Look – interpretation station front-end (no external libraries) */
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
let LABELS = {};
let queue = [];
let current = null;        // scan on screen
let mode = "first";        // first | edit | result
let shownAt = 0;           // for measuring reading time
const trail = [];          // scans finished in this session, for "← Previous scan"
const imgUrl = (s) => `/images/${s.image_file}?v=${encodeURIComponent(s.scanned_at || "")}`;
// names a person reads: "Sheet-3" -> "Sheet 3", "Meir_run_14" -> "Meir run 14"; a sample -> "Sheet 3 · Sample 9"
const nice = (id) => String(id || "").replace(/[_-]+/g, " ").trim();
const sampleName = (s) => s.sheet_id ? `${nice(s.sheet_id)} · Sample ${s.sheet_position}` : nice(s.sample_id);
function whenText(t) {                     // "2026-12-21 16:27:09" -> "Today, 16:27" / "21 Dec 2026, 16:27"
  const d = new Date(String(t || "").replace(" ", "T"));
  if (isNaN(d)) return t || "";
  const hm = d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  const day = new Date(); day.setHours(0, 0, 0, 0);
  const diff = Math.round((new Date(d).setHours(0, 0, 0, 0) - day) / 864e5);
  if (diff === 0) return `Today, ${hm}`;
  if (diff === -1) return `Yesterday, ${hm}`;
  return `${d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })}, ${hm}`;
}
const sheetLine = () => "";
const HEAVY = { G: "IgG", A: "IgA", M: "IgM" }, LIGHT = { K: "κ", L: "λ" };
// status -> [badge class, short text]
const STATUS = {
  pending: ["wait", "Open"], answered: ["mid", "To confirm"], done: ["yes", "Done"], retake: ["retake", "Retake"],
};
const LOW_CONF = 0.7;      // below this the answer is flagged "low confidence" (cross-validation on the training photos: right 98.7-99.9% above 0.7, 76-96% below)

/* ---------------- helpers ---------------- */
async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  if (r.status === 401) { showWelcome(); throw new Error("signed out"); }
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return r.json();
}
const post = (url, body) => api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
async function send(url, body) {          // POST that returns {ok, data} and shows server messages
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  if (r.status === 401) { showWelcome(); return null; }
  const d = await r.json().catch(() => ({}));
  if (!r.ok) toast(d.error || `Error ${r.status}`);
  return r.ok ? d : null;
}
function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), 3200);
}
const labelText = (l) => LABELS[l] || l || "—";
const pct = (v) => (v === null || v === undefined || v === "") ? "–" : Math.round(v * 100) + "%";
function esc(s) { return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function show(state) {
  ["stateEmpty", "stateRead", "stateCompare"].forEach((id) => $("#" + id).classList.toggle("hidden", id !== state));
  $(".stage").scrollTop = 0;
}
const modelText = (l) => !l ? "—" : l === "negative" ? "Negative" : l === "review" ? "Unclear" : `Positive · ${labelText(l)}`;

/* ---------------- operator ---------------- */
const opInput = $("#operator");          // filled from the sign-in; the server records the signed-in reader
function requireOperator() {
  if (opInput.value.trim()) return true;
  showWelcome(); return false;
}

/* ---------------- welcome / sign-in ---------------- */
let wMode = "in", started = false;
function setWMode(m) {
  wMode = m;
  $("#welcome").classList.toggle("new", m === "new");
  $$(".w-tabs button").forEach((b) => { b.classList.toggle("on", b.dataset.w === m); b.setAttribute("aria-selected", b.dataset.w === m); });
  $("#wGo").textContent = m === "new" ? "Create account" : "Sign in";
  $("#wPass").autocomplete = m === "new" ? "new-password" : "current-password";
  $("#wErr").textContent = "";
  (m === "new" ? $("#wName") : $("#wUser")).focus();
}
$$(".w-tabs button").forEach((b) => b.onclick = () => setWMode(b.dataset.w));
$("#wEye").onclick = () => {
  const show = $("#wPass").type === "password";
  ["#wPass", "#wPass2"].forEach((q) => $(q).type = show ? "text" : "password");
  $("#wEye").setAttribute("aria-pressed", show);
};
function wFail(msg) {
  $("#wErr").textContent = msg;
  const c = $(".w-card"); c.classList.remove("shake"); void c.offsetWidth; c.classList.add("shake");
}
$("#wForm").onsubmit = async (e) => {
  e.preventDefault();
  const body = { username: $("#wUser").value.trim(), password: $("#wPass").value };
  if (!body.username || !body.password) return wFail("Enter your username and password.");
  if (wMode === "new") {
    body.name = $("#wName").value.trim();
    if (!body.name) return wFail("Enter your full name.");
    if (body.password !== $("#wPass2").value) return wFail("The two passwords are not the same.");
  }
  $("#wGo").disabled = true;
  try {
    const r = await fetch(wMode === "new" ? "/api/auth/register" : "/api/auth/login",
      { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) return wFail(d.error || "Could not sign in.");
    signedIn(d.user);
  } finally { $("#wGo").disabled = false; }
};
function showWelcome() {
  if (document.body.classList.contains("signed-out")) return;
  document.body.classList.add("signed-out");
  opInput.value = "";
  $("#wPass").value = $("#wPass2").value = "";
  setWMode("in");
}
function signedIn(u) {
  opInput.value = u.name;
  $("#userName").textContent = u.name;
  $("#userAvatar").textContent = u.name.split(" ").map((w) => w[0]).slice(0, 2).join("").toUpperCase();
  $("#wPass").value = $("#wPass2").value = "";
  document.body.classList.remove("signed-out");
  toast(`Welcome, ${u.name.split(" ")[0]}`);
  if (!started) { started = true; startApp(); } else { current = null; refreshQueue(); }
}
$("#logoutBtn").onclick = async () => {
  await fetch("/api/auth/logout", { method: "POST" });
  current = null;
  showWelcome();
};

/* ---------------- tabs ---------------- */
$$(".tab").forEach((b) => b.addEventListener("click", () => {
  $$(".tab").forEach((x) => x.classList.toggle("active", x === b));
  ["read", "history", "model"].forEach((v) => $("#view-" + v).classList.toggle("hidden", b.dataset.view !== v));
  if (b.dataset.view === "history") loadHistory();
  if (b.dataset.view === "model") loadModel();
}));

/* ---------------- queue + polling ---------------- */
async function refreshQueue() {
  if (document.body.classList.contains("signed-out")) return;
  try {
    const q = await api(`/api/queue?me=${encodeURIComponent(opInput.value.trim())}`);
    const known = new Set(queue.map((x) => x.scan_id));
    const fresh = q.pending.filter((x) => !known.has(x.scan_id));
    queue = q.pending;
    sheetInfo = q.sheets || {};
    renderQueue();
    $("#statEngine").textContent = q.model ? `model ${q.model_version}` : "rules";
    $("#tabDot").classList.toggle("hidden", !q.candidate_waiting);
    if (!current) {
      const next = queue[0];
      next ? openScan(next.scan_id) : show("stateEmpty");      // new scan opens by itself
    } else if (fresh.length && refreshQueue.ready) {
      toast(`New scan received: ${sampleName(fresh[0])}`);
    }
    refreshQueue.ready = true;
    refreshStats();
  } catch (e) { console.warn(e); }
}
let sheetInfo = {};       // sheet -> {empty: places with no sample, places}
const EMPTY_TILE = (p) => `<button class="tile empty" disabled aria-label="Place ${p}: no sample on the sheet" title="No sample in this place"><b>${p}</b><small>Empty</small></button>`;
function renderQueue() {
  $("#statPending").textContent = queue.length;
  $("#chipPending").classList.toggle("live", queue.length > 0);
  $("#queueCount").textContent = queue.length ? `${queue.length}` : "";
  $("#queueEmpty").classList.toggle("hidden", queue.length > 0);
  const groups = [];
  queue.forEach((s) => {
    const key = s.sheet_id || "";
    let g = groups.find((x) => x.key === key && key);
    if (!g) { g = { key, items: [] }; groups.push(g); }
    g.items.push(s);
  });
  const tag = (s) => s.status === "pending" ? "" : `<span class="badge sec">${STATUS[s.status][1]}</span>`;
  const item = (s) => `
    <li data-id="${esc(s.scan_id)}" class="${current && current.scan_id === s.scan_id ? "active" : ""}">
      <div class="q-id">${s.sheet_id ? `<span class="q-pos">${esc(s.sheet_position)}</span>Sample ${esc(s.sheet_position)}` : esc(nice(s.sample_id))} ${tag(s)}</div>
      <div class="q-t">${esc(s.scan_id)} · ${esc(s.scanned_at.slice(11, 16))}</div>
    </li>`;
  // a sheet = one card (the map in the header shows its samples); single gels stay one per line
  const card = (g) => {
    const open = new Set(g.items.map((s) => +s.sheet_position));
    const here = current && current.sheet_id === g.key;
    const info = sheetInfo[g.key] || {}, empty = new Set(info.empty || []);
    const n = Math.max(info.places || 9, ...open);
    const order = n === 9 ? [7, 8, 9, 4, 5, 6, 1, 2, 3] : Array.from({ length: n }, (_, i) => i + 1);
    const first = [...g.items].sort((a, b) => a.sheet_position - b.sheet_position)[0];
    const mini = order.map((p) => `<i class="${here && +current.sheet_position === p ? "now" : open.has(p) ? "open" : empty.has(p) ? "empty" : "read"}"></i>`).join("");
    return `<li class="q-card${here ? " active" : ""}" data-id="${esc(here ? current.scan_id : first.scan_id)}" title="Open this sheet">
      <span class="q-mini" style="grid-template-columns:repeat(${n === 9 ? 3 : Math.min(n, 5)},1fr)">${mini}</span>
      <span class="q-info"><b><bdi>${esc(nice(g.key))}</bdi></b><small>${g.items.length} of ${n - empty.size} left${empty.size ? ` · ${n - empty.size} samples` : ""}</small></span>
      <button class="q-view" data-sheet="${esc(g.key)}" title="View the whole sheet" aria-label="View the whole sheet">▦</button></li>`;
  };
  // the sheet on screen is the map above; the list holds the other sheets
  const others = groups.filter((g) => !(g.key && current && g.key === current.sheet_id));
  $("#queueList").innerHTML = (others.length && current && current.sheet_id ? '<li class="q-label">Next sheets</li>' : "")
    + others.map((g) => g.key ? card(g) : g.items.map(item).join("")).join("");
  $$("#queueList li[data-id]").forEach((li) => li.addEventListener("click", () => openScan(li.dataset.id)));
  $$("#queueList .q-view").forEach((b) => b.addEventListener("click", (e) => { e.stopPropagation(); openSheet(b.dataset.sheet); }));
}
async function refreshStats() {
  const s = await api("/api/stats");
  $("#statMatch").textContent = pct(s.match_rate);
}

/* ---------------- open a scan ---------------- */
async function openScan(id) {
  const s = await api(`/api/scan/${id}`);
  current = s;
  setReveal(null);                                  // no band marks from the previous scan
  $("#sheetLine").textContent = sheetLine(s);
  $("#sheetBtn").classList.toggle("hidden", !s.sheet_id);
  setPrev($("#prevBtn"), s.scan_id);
  $("#scanId").textContent = s.scan_id;
  $("#sampleId").textContent = sampleName(s);
  $("#sampleId").title = `Sample ID: ${s.sample_id}`;
  $("#scanTime").textContent = `Scanned ${whenText(s.scanned_at)}`;
  show("stateRead");
  if (loadImage.src !== imgUrl(s)) loadImage(imgUrl(s));
  renderStrip(s);
  renderQueue();
  if (s.status === "pending") startForm("first");
  else showResult(s);
}

/* sheet tracker: 3x3 map of the sheet (7 8 9 / 4 5 6 / 1 2 3), status of every sample, hover preview */
const IF9_ORDER = [7, 8, 9, 4, 5, 6, 1, 2, 3];
const TILE_TXT = { pending: "Open", answered: "To confirm", retake: "Retake" };
const tracker = { sheet: null, seen: {}, pct: 0 };
async function renderStrip(s) {
  const el = $("#strip");
  if (!s.sheet_id) { el.classList.add("hidden"); return; }
  const sh = await api(`/api/sheet/${encodeURIComponent(s.sheet_id)}`);
  if (!current || current.sheet_id !== s.sheet_id) return;
  if (tracker.sheet !== s.sheet_id) { tracker.sheet = s.sheet_id; tracker.seen = {}; tracker.pct = 0; }
  const xs = sh.samples, n = xs.length;
  const read = xs.filter((x) => x.status === "done" || x.status === "retake").length;
  const nine = sh.layout === "if9" && n + sh.empty.length === 9;
  const order = nine ? IF9_ORDER.map((p) => xs.find((x) => x.position === p) || p) : xs;
  const cols = nine ? 3 : Math.min(n, 5);
  const nextOpen = xs.find((x) => x.scan_id !== current.scan_id && x.status === "pending");
  const tile = (x) => {
    if (typeof x === "number") return EMPTY_TILE(x);
    const here = x.scan_id === current.scan_id;
    const was = tracker.seen[x.scan_id];
    const pop = was && was !== x.status && (x.status === "done" || x.status === "retake");
    tracker.seen[x.scan_id] = x.status;
    const txt = x.status === "done" ? (x.result || "Done") : TILE_TXT[x.status] || x.status;
    return `<button class="tile st-${esc(x.status)}${here ? " here" : ""}${pop ? " pop" : ""}" data-id="${esc(x.scan_id)}"
      data-img="${esc(x.image_file || "")}" data-v="${esc(x.scanned_at || "")}" aria-current="${here}"
      aria-label="Sample ${x.position}: ${esc(txt)}${x.agree === "no" ? " · differs from the computer" : ""}" tabindex="${here ? 0 : -1}">
      ${x.agree === "no" ? '<span class="diff" title="You and the computer disagreed">≠</span>' : ""}
      <b>${x.position}</b><span class="dot" aria-hidden="true"></span><small><bdi>${esc(txt)}</bdi></small></button>`;
  };
  const pct = n ? Math.round((read / n) * 100) : 0;
  el.innerHTML = `
    <div class="tr-head"><span class="tr-title" title="${esc(nice(s.sheet_id))}"><bdi>${esc(nice(s.sheet_id))}</bdi></span>
      <span class="tr-count">${read === n ? "✓ Sheet complete" : `<b>${read}</b> / ${n} read`}</span></div>
    ${sh.empty.length ? `<div class="tr-empty">${n} samples on this sheet · ${sh.empty.length} empty ${sh.empty.length === 1 ? "place" : "places"}</div>` : ""}
    <div class="tr-bar"><i style="width:${tracker.pct}%"></i></div>
    <div class="tr-grid" style="grid-template-columns:repeat(${cols},1fr)">${order.map(tile).join("")}</div>
    <div class="tr-foot">
      <span class="tr-legend"><i class="dot l-pending"></i>Open<i class="dot l-answered"></i>To confirm<i class="dot l-done"></i>Done<i class="dot l-retake"></i>Retake${xs.some((x) => x.agree === "no") ? '<i class="l-diff">≠</i>Differs' : ""}</span>
      ${nextOpen ? `<button class="link tr-next" data-id="${esc(nextOpen.scan_id)}" title="Next unread sample on this sheet (N)">Next open ›</button>` : ""}
    </div>
    <div class="tr-pop hidden" aria-hidden="true"><img alt=""><span></span></div>`;
  el.classList.remove("hidden");
  requestAnimationFrame(() => { const b = el.querySelector(".tr-bar i"); if (b) b.style.width = pct + "%"; });
  tracker.pct = pct;
  const tiles = [...el.querySelectorAll(".tile")];
  const pop = el.querySelector(".tr-pop");
  tiles.forEach((b, k) => {
    if (b.disabled) return;                    // empty place
    b.onclick = () => { if (b.dataset.id !== current.scan_id) openScan(b.dataset.id); };
    b.onmouseenter = b.onfocus = () => {
      if (!b.dataset.img || b.classList.contains("here")) { pop.classList.add("hidden"); return; }
      pop.querySelector("img").src = `/images/${b.dataset.img}?v=${encodeURIComponent(b.dataset.v)}`;
      pop.querySelector("span").textContent = b.getAttribute("aria-label");
      const r = b.getBoundingClientRect(), m = el.getBoundingClientRect();   // to the right of the map, level with the tile
      pop.style.left = (m.right + 12) + "px";
      pop.style.top = (r.top + r.height / 2) + "px";
      pop.classList.remove("hidden");
    };
    b.onmouseleave = b.onblur = () => pop.classList.add("hidden");
    b.onkeydown = (e) => {             // arrow keys move around the sheet like on paper
      const d = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols }[e.key];
      if (d === undefined) return;
      e.preventDefault(); e.stopPropagation();
      let j = k + d;
      while (tiles[j] && tiles[j].disabled) j += d;            // jump over empty places
      const t = tiles[j];
      if (t) { b.tabIndex = -1; t.tabIndex = 0; t.focus(); }
    };
  });
  const nx = el.querySelector(".tr-next");
  if (nx) nx.onclick = () => openScan(nx.dataset.id);
}
document.addEventListener("keydown", (e) => {     // N = next open sample on this sheet
  if (e.key !== "n" && e.key !== "N") return;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  if ($("#stateRead").classList.contains("hidden") || !$("#chooseDlg").classList.contains("hidden")) return;
  const nx = $("#strip .tr-next"); if (nx) nx.click();
});


/* ---------------- zoom / pan viewer ---------------- */
const viewer = $("#viewer"), img = $("#gelImg"), guide = $("#guide");
const V = { s: 1, x: 0, y: 0, fit: 1 };
const layer = $("#gelLayer");
function applyT() {
  layer.style.transform = `translate(${V.x}px,${V.y}px) scale(${V.s})`;
  $("#zoomBadge").textContent = Math.round((V.s / V.fit) * 100) + "%";
  viewer.classList.toggle("pixel", V.s > 3);
}
function fit() {
  const W = viewer.clientWidth, H = viewer.clientHeight;
  const iw = img.naturalWidth || 1, ih = img.naturalHeight || 1;
  V.fit = V.s = Math.min(W / iw, H / ih) * 0.96;
  V.x = (W - iw * V.s) / 2; V.y = (H - ih * V.s) / 2; applyT();
}
function zoomAt(f, cx, cy) {
  const ns = Math.min(Math.max(V.s * f, V.fit * 0.5), V.fit * 12);
  const k = ns / V.s;
  V.x = cx - (cx - V.x) * k; V.y = cy - (cy - V.y) * k; V.s = ns; applyT();
}
function loadImage(src) {
  loadImage.src = src; $("#annotToggle").checked = false;
  img.onload = () => { layer.style.width = img.naturalWidth + "px"; layer.style.height = img.naturalHeight + "px"; fit(); };
  img.src = src; resetFilters();
}
viewer.addEventListener("wheel", (e) => {
  e.preventDefault();
  const r = viewer.getBoundingClientRect();
  zoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - r.left, e.clientY - r.top);
}, { passive: false });
let drag = null;
viewer.addEventListener("pointerdown", (e) => { drag = { x: e.clientX - V.x, y: e.clientY - V.y }; viewer.setPointerCapture(e.pointerId); viewer.classList.add("dragging"); });
viewer.addEventListener("pointermove", (e) => {
  const r = viewer.getBoundingClientRect();
  if ($("#guideToggle").checked) { guide.style.display = "block"; guide.style.top = (e.clientY - r.top) + "px"; }
  if (!drag) return;
  V.x = e.clientX - drag.x; V.y = e.clientY - drag.y; applyT();
});
viewer.addEventListener("pointerup", () => { drag = null; viewer.classList.remove("dragging"); });
viewer.addEventListener("pointerleave", () => { guide.style.display = "none"; });
viewer.addEventListener("dblclick", (e) => { const r = viewer.getBoundingClientRect(); zoomAt(2, e.clientX - r.left, e.clientY - r.top); });
const center = () => [viewer.clientWidth / 2, viewer.clientHeight / 2];
$("#zoomIn").onclick = () => zoomAt(1.3, ...center());
$("#zoomOut").onclick = () => zoomAt(1 / 1.3, ...center());
$("#zoomFit").onclick = fit;
window.addEventListener("resize", () => { if (!$("#stateRead").classList.contains("hidden")) fit(); });
function applyFilters() {
  const c = $("#contrast").value, b = $("#brightness").value, inv = $("#invertToggle").checked ? 1 : 0;
  img.style.filter = `contrast(${c}%) brightness(${b}%) invert(${inv})`;
}
function resetFilters() { $("#contrast").value = 100; $("#brightness").value = 100; $("#invertToggle").checked = false; applyFilters(); }
["contrast", "brightness", "invertToggle"].forEach((id) => $("#" + id).addEventListener("input", applyFilters));
$("#resetFilters").onclick = resetFilters;
document.addEventListener("keydown", (e) => {
  if ($("#stateRead").classList.contains("hidden") || !$("#sheetDlg").classList.contains("hidden")) return;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  if (!$("#chooseDlg").classList.contains("hidden")) return;
  if (mode !== "result" && ["1", "2", "3"].includes(e.key)) {
    pickV({ 1: "neg", 2: "pos", 3: "unc" }[e.key]); return;
  }
  if (e.key === "+" || e.key === "=") $("#zoomIn").click();
  if (e.key === "-") $("#zoomOut").click();
  if (e.key === "0") fit();
});


/* ---------------- model marking on the computer's image ---------------- */
function setReveal(s) {
  const b = s && s.ai_band;
  const band = $("#band");
  document.querySelectorAll(".band.extra").forEach((e) => e.remove());   // marks of a previous scan
  $("#bandToggle").parentElement.classList.toggle("hidden", !b);
  const place = (el, x) => {
    el.style.left = x.x0 * 100 + "%"; el.style.width = (x.x1 - x.x0) * 100 + "%";
    el.style.top = x.y0 * 100 + "%"; el.style.height = (x.y1 - x.y0) * 100 + "%";
  };
  if (b && $("#bandToggle").checked && !$("#annotToggle").checked) {
    place(band, b);
    band.classList.toggle("hidden", false);
    (b.more || []).forEach((x) => {          // "More than one antibody": one mark per band height
      const el = band.cloneNode(false);
      el.removeAttribute("id"); el.classList.add("extra");
      place(el, x); band.parentElement.appendChild(el);
    });
  } else band.classList.toggle("hidden", true);
}
$("#bandToggle").onchange = () => setReveal(current);
$("#annotToggle").onchange = (e) => {
  if (!current || !current.annotated) return;
  $("#aiImg").src = e.target.checked ? current.annotated : imgUrl(current);
  setReveal(current);
};
$("#humanImg").onclick = $("#aiImg").onclick = (e) => {
  $("#lightboxImg").src = e.target.src; $("#lightbox").classList.toggle("hidden", false);
};
$("#lightbox").onclick = () => $("#lightbox").classList.toggle("hidden", true);

/* ---------------- reading (blind reading, correction) ---------------- */
let A;   // the reading being built
const blank = () => ({ v: null, list: [], h: null, l: null, rare: false, why: null, issue: null });

function startForm(m, prefill) {
  mode = m;
  A = prefill || blank();
  $("#note").value = prefill ? (current.notes || "") : "";
  show("stateRead");
  closeChoose();
  const banner = $("#stageBanner");
  const txt = {
    edit: "<b>Correcting your reading.</b> Your first (blind) answer stays recorded.",
  }[m];
  banner.innerHTML = txt || "";
  banner.classList.toggle("hidden", !txt);
  $("#retakeV").classList.toggle("hidden", m === "edit");
  $("#cancelWrap").classList.toggle("hidden", m !== "edit");
  $("#lockBtn").textContent = m === "edit" ? "Save corrected reading" : "Confirm and show the computer's result";
  shownAt = Date.now();
  if (m === "edit") setTimeout(fit, 0);
}

// Negative is saved at once; Positive / Unclear / retake open the details window
function pickV(v) {
  if (mode === "result" || (v === "retake" && mode === "edit")) return;
  if (mode !== "edit" && !requireOperator()) return;
  if (A.v !== v) { const list = v === "pos" ? A.list : []; A = { ...blank(), list }; }
  A.v = v;
  if (v === "neg") { submitReading(); return; }
  if (v === "retake") { A.why = "bad"; }
  $("#formTitle").textContent = { pos: "Choose the combination you identified", unc: "Why is it unclear?",
                                  retake: "What is wrong with the photo or sample?" }[v];
  $("#chooseDlg").classList.toggle("hidden", false);
  renderForm();
}
function closeChoose() { $("#chooseDlg").classList.toggle("hidden", true); }
$("#chooseClose").onclick = closeChoose;
$("#chooseDlg").addEventListener("click", (e) => { if (e.target.id === "chooseDlg") closeChoose(); });
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { closeChoose(); $("#lightbox").classList.toggle("hidden", true); }
});
$$("#vBtns button").forEach((b) => b.onclick = () => pickV(b.dataset.v));
$$("#heavyRow button").forEach((b) => b.onclick = () => { if (!b.disabled) { A.h = A.h === b.dataset.h ? null : b.dataset.h; renderForm(); } });
$$("#lightRow button").forEach((b) => b.onclick = () => { if (!b.disabled) { A.l = A.l === b.dataset.l ? null : b.dataset.l; renderForm(); } });
$("#rareBtn").onclick = () => { A.rare = !A.rare; renderForm(); };
$("#addAb").onclick = () => {
  if (!A.h || !A.l) return;
  A.list.push([A.h, A.l]); A.h = A.l = null; renderForm();
};
$$("[data-why]").forEach((b) => b.onclick = () => { A.why = b.dataset.why; if (A.why === "edge") A.issue = null; renderForm(); });
$$("[data-issue]").forEach((b) => b.onclick = () => { A.issue = b.dataset.issue; renderForm(); });
$("#note").oninput = () => updateLock();
$("#cancelEdit").onclick = () => showResult(current);
$("#sheetBtn2").onclick = () => current && openSheet(current.sheet_id, +current.sheet_position);

const abText = (h, l) => h === "-" ? `${LIGHT[l]} only` : l === "-" ? `${HEAVY[h]}, no light chain` : `${HEAVY[h]} ${LIGHT[l]}`;
const sameAb = (a, h, l) => a[0] === h && a[1] === l;
function allAbs() { return A.h && A.l ? [...A.list, [A.h, A.l]] : [...A.list]; }

function renderForm() {
  const v = A.v === "retake" ? "unc" : A.v;
  $("#posBox").classList.toggle("hidden", A.v !== "pos");
  $("#uncBox").classList.toggle("hidden", v !== "unc");
  $("#uncBox fieldset").classList.toggle("hidden", A.v === "retake");
  // positive: antibodies already kept
  $("#kept").innerHTML = A.list.map(([h, l], i) => `<div><span>Antibody ${i + 1}: <b>${abText(h, l)}</b></span>
    <button class="link" data-del="${i}">Remove</button></div>`).join("");
  $$("[data-del]").forEach((b) => b.onclick = () => { A.list.splice(+b.dataset.del, 1); renderForm(); });
  $("#abTitle").textContent = `Antibody ${A.list.length + 1}${A.h && A.l ? ": " + abText(A.h, A.l) : ""}`;
  // "Not visible" only in one of the two chains; the same antibody cannot be chosen twice
  $$("#heavyRow button").forEach((b) => {
    const h = b.dataset.h;
    b.setAttribute("aria-pressed", A.h === h);
    b.disabled = (h === "-" && A.l === "-") || (A.l && A.list.some((a) => sameAb(a, h, A.l)));
  });
  $$("#lightRow button").forEach((b) => {
    const l = b.dataset.l;
    b.setAttribute("aria-pressed", A.l === l);
    b.disabled = (l === "-" && A.h === "-") || (A.h && A.list.some((a) => sameAb(a, A.h, l)));
  });
  $("#addAb").disabled = !(A.h && A.l) || A.list.length >= 3;
  $("#rareBtn").setAttribute("aria-pressed", A.rare);
  const tips = [];
  if (A.h === "-" || A.l === "-") tips.push("No chain visible at all? Choose <b>Negative</b>.");
  const abs = allAbs();
  if (abs.length && abs.every(([h]) => h === "-") && !A.rare)
    tips.push("Light chain only: consider IgD and IgE testing, according to the lab procedure.");
  if (abs.length > 1) tips.push("The model gives a single type — it can only match one of these antibodies.");
  $("#posTip").innerHTML = tips.join("<br>");
  $("#posTip").classList.toggle("hidden", !tips.length);
  // unclear
  $$("[data-why]").forEach((b) => b.setAttribute("aria-pressed", A.why === b.dataset.why));
  $("#issueSet").classList.toggle("hidden", A.why !== "bad");
  $$("[data-issue]").forEach((b) => b.setAttribute("aria-pressed", A.issue === b.dataset.issue));
  $$("[data-why=bad]").forEach((b) => b.classList.toggle("hidden", mode === "edit"));
  updateLock();
}

function missing() {
  if (!A || !A.v) return "Choose Negative, Positive or Unclear.";
  if (A.v === "pos") {
    if ((A.h && !A.l) || (!A.h && A.l)) return "Choose both the heavy and the light chain.";
    if (!allAbs().length) return "Choose the heavy and the light chain.";
  }
  if (A.v === "unc" || A.v === "retake") {
    if (!A.why) return "Choose a reason.";
    if (A.why === "bad" && !A.issue) return "Choose what is wrong with the sample or photo.";
    if (A.issue === "other" && !$("#note").value.trim()) return "Describe the problem in the note.";
  }
  return "";
}
function updateLock() {
  if (!A) return;
  const m = missing();
  $("#lockBtn").disabled = !!m;
  $("#lockWhy").textContent = m || (mode === "first" ? "The model's answer is shown only after you lock your reading." : "");
}

function answerBody() {
  const v = A.v === "unc" && A.why === "bad" ? "retake" : A.v;
  return {
    v, why: A.why, issue: A.issue, rare: A.v === "pos" && A.rare,
    antibodies: A.v === "pos" ? allAbs().map(([h, l]) => ({ h, l })) : [],
    note: $("#note").value.trim(), operator: opInput.value.trim(),
    seconds: Math.round((Date.now() - shownAt) / 1000),
  };
}

$("#lockBtn").onclick = () => submitReading();
async function submitReading() {
  if (missing() || !current) { if (A.v === "neg") toast(missing()); return; }
  if (mode !== "edit" && !requireOperator()) return;
  closeChoose();
  const url = mode === "edit" ? "edit-human" : "human";
  const s = await send(`/api/scan/${current.scan_id}/${url}`, answerBody());
  if (!s) return;
  if (mode !== "edit") trail.push(s.scan_id);
  queue = queue.filter((q) => q.scan_id !== s.scan_id);
  renderQueue();
  if (s.status === "retake") { toast(`${sampleName(s)}: marked for photo retake`); return goNext(true); }
  current = s;
  showResult(s);
  renderStrip(s);
}

/* ---------------- result: agreement, model, next step ---------------- */
function showResult(s) {
  mode = "result";
  current = s;
  closeChoose();
  show("stateCompare");
  const hide = (id, h) => $(id).classList.toggle("hidden", h);
  const st = s.status;
  const hasModel = !!s.ai_label;

  // header
  $("#cmpSheetLine").textContent = sheetLine(s);
  $("#cmpScanId").textContent = s.scan_id;
  $("#cmpSample").textContent = sampleName(s);
  setPrev($("#prevBtn2"), s.scan_id);
  hide("#sheetBtn2", !s.sheet_id);

  // images: left = the scan as read, right = the same scan with the model's band marked
  $("#humanImg").src = imgUrl(s);
  $("#annotToggle").checked = false;
  $("#aiImg").src = imgUrl(s);
  setReveal(s);
  hide(".vs", !hasModel);
  $(".compare").classList.toggle("one", !hasModel);

  // match badge
  const mb = $("#matchBadge");
  if (st === "retake") { mb.className = "match-badge partial"; mb.textContent = "📷 Repeat test — not compared"; }
  else if (s.auto_match === "yes") { mb.className = "match-badge yes"; mb.textContent = "✓ Full agreement"; }
  else if (s.human_label && s.ai_label && !["negative", "review"].includes(s.human_label)
           && !["negative", "review"].includes(s.ai_label)) { mb.className = "match-badge partial"; mb.textContent = "≈ Both positive, different type"; }
  else { mb.className = "match-badge no"; mb.textContent = "✗ No agreement"; }

  // reader details
  $("#humanMeta").innerHTML = `
    <dt>Reader</dt><dd>${esc(s.operator || "—")}</dd>
    <dt>Time</dt><dd>${esc(s.human_at)}</dd>
    ${s.notes ? `<dt>Note</dt><dd>${esc(s.notes)}</dd>` : ""}`;

  // cards
  $("#youLbl").textContent = "Human reading";
  $("#youRes").textContent = s.human_result || "—";
  $("#youMeta").innerHTML = s.human_edited ? `<span class="edited">Corrected after seeing the model — first answer: ${esc(s.human_first_text)}</span>` : "";
  $("#modelCard").classList.toggle("hidden", !hasModel);
  if (hasModel) {
    const conf = parseFloat(s.ai_confidence) || 0;
    $("#modelRes").textContent = modelText(s.ai_label);
    $("#confFill").style.width = "0";
    requestAnimationFrame(() => setTimeout(() => $("#confFill").style.width = Math.round(conf * 100) + "%", 30));
    const top = Object.entries(s.ai_top3 || {}).sort((a, b) => b[1] - a[1]);   // JSON keys arrive sorted by name
    const second = top.find(([k]) => k !== s.ai_label);
    $("#modelConf").innerHTML = s.ai_label === "review"
      ? `<span class="low">Not sure enough to answer.</span> Most likely: ${top.slice(0, 2).map(([k, v]) => `${esc(labelText(k))} (${pct(v)})`).join(", ")}`
      : conf < LOW_CONF
      ? `<span class="low">Low confidence, ${pct(conf)}.</span>${second ? ` Second option: ${esc(labelText(second[0]))} (${pct(second[1])})` : ""}`
      : `Confidence ${pct(conf)}`;
  }

  // retake: nothing to compare
  const retake = st === "retake";
  hide("#retakeCard", !retake);
  hide("#verdictCard", retake);
  if (retake) $("#retakeWhy").textContent = `${s.human_result}. Not compared and not used for training.`;

  // "Was the computer's identification correct?" - as at the start
  const sel = $("#finalLabel");
  const opts = { ...LABELS };
  delete opts.retake;
  sel.innerHTML = Object.keys(opts).map((k) => `<option value="${k}">${esc(k === s.human_label ? s.human_result : modelText(k))}</option>`).join("");
  sel.value = s.final_label || s.human_label;
  $("#notes").value = s.notes || "";
  verdictSel = s.verdict || (s.auto_match === "yes" ? "correct" : null);
  markVerdict();
  $("#saveVerdict").textContent = st === "done" ? "Save changes" : "Save and go to next scan";

  // model details
  hide("#whyModel", !hasModel);
  if (hasModel) {
    const top = Object.entries(s.ai_top3 || {}).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${esc(labelText(k))} ${pct(v)}`).join(" · ");
    $("#aiMeta").innerHTML = `
      <dt>Engine</dt><dd>${s.ai_source === "model" ? `model ${esc(s.ai_model_version || "")}` : "interpretation rules"}</dd>
      ${top ? `<dt>Top options</dt><dd>${top}</dd>` : ""}
      ${s.ai_source === "model" ? "" : `<dt>Rules say</dt><dd>${esc(labelText(s.ai_rule_label))}</dd>`}`;
    $("#aiReasons").innerHTML = (s.ai_reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
  }
}

let verdictSel = null;
function markVerdict() {
  $$(".pill").forEach((p) => p.classList.toggle("sel", p.dataset.verdict === verdictSel));
  $("#saveVerdict").disabled = !verdictSel;
}
$$(".pill").forEach((p) => p.onclick = () => {
  verdictSel = p.dataset.verdict;
  if (verdictSel === "correct" && current && current.ai_label) $("#finalLabel").value = current.ai_label;
  if (verdictSel === "incorrect" && current) $("#finalLabel").value = current.human_label;
  markVerdict();
});
$("#saveVerdict").onclick = async () => {
  const was = current.status;
  const s = await send(`/api/scan/${current.scan_id}/verdict`,
    { verdict: verdictSel, final_label: $("#finalLabel").value, notes: $("#notes").value });
  if (!s) return;
  toast(was === "done" ? "Changes saved ✓" : "Saved ✓");
  if (!trail.includes(s.scan_id)) trail.push(s.scan_id);
  goNext(was !== "done");
};
$("#editBtn").onclick = () => {
  const s = current;
  const v = { no: "neg", yes: "pos", unclear: "unc" }[s.human_detected] || null;
  if (v === "pos") toast("Choose Positive again to change the chains, or pick another answer");
  const list = (s.antibodies || []).map(([h, l]) => [h, l]);
  startForm("edit", { v, list, h: null, l: null, rare: s.human_rare === "yes", why: s.human_reason || null, issue: null });
};
$("#reopenBtn").onclick = async () => {
  const d = await send(`/api/scan/${current.scan_id}/reopen`);
  if (!d) return;
  toast(`${sampleName(d)} is back in the queue`);
  await refreshQueue();
  openScan(d.scan_id);
};
$("#nextBtn").onclick = () => goNext();
// after saving: next unread sample on the SAME sheet (1, 2, 3 …); when the sheet is finished, its summary
async function goNext(saved = false) {
  const prev = current;
  current = null;
  setReveal(null);
  if (prev && prev.sheet_id) {
    const sh = await api(`/api/sheet/${encodeURIComponent(prev.sheet_id)}`).catch(() => null);
    if (sh) {
      const next = [...sh.samples].sort((a, b) => a.position - b.position).find((x) => x.status === "pending");
      if (next) { await openScan(next.scan_id); return refreshQueue(); }
      if (saved && sh.samples.every((x) => x.status === "done" || x.status === "retake")) showSummary(prev.sheet_id, sh);
    }
  }
  refreshQueue();
}

const kindOf = (l) => l === "negative" ? "neg" : l === "retake" ? "ret" : l === "review" ? "unc" : "pos";
function showSummary(id, sh) {
  const xs = sh.samples, n = xs.length;
  const c = { pos: 0, neg: 0, unc: 0, ret: 0 };
  xs.forEach((x) => c[kindOf(x.final_label)]++);
  const judged = xs.filter((x) => x.agree === "yes" || x.agree === "no");
  const agree = judged.filter((x) => x.agree === "yes").length;
  const diff = xs.filter((x) => x.agree === "no");
  $("#sumTitle").innerHTML = `<span class="ok">✓</span> ${esc(nice(id))} complete`;
  $("#sumStats").innerHTML = [["pos", "Positive"], ["neg", "Negative"], ["unc", "Unclear"], ["ret", "Retake"]]
    .map(([k, t]) => `<div class="${k}"><b>${c[k]}</b><span>${t}</span></div>`).join("");
  const p = judged.length ? Math.round((agree / judged.length) * 100) : 0;
  $("#sumAgree").innerHTML = judged.length
    ? `<span>Computer agreed on <b>${agree} of ${judged.length}</b></span><div class="tr-bar"><i style="width:0"></i></div><b>${p}%</b>`
    : `<span class="muted">No samples were compared.</span>`;
  const nine = sh.layout === "if9" && n + (sh.empty || []).length === 9;
  const order = nine ? IF9_ORDER.map((q) => xs.find((x) => x.position === q) || q) : xs;
  $("#sumGrid").style.gridTemplateColumns = `repeat(${nine ? 3 : Math.min(n, 5)},1fr)`;
  $("#sumGrid").innerHTML = order.map((x) => typeof x === "number" ? EMPTY_TILE(x) : `<button class="tile st-${esc(x.status)}" data-id="${esc(x.scan_id)}"
      aria-label="Sample ${x.position}: ${esc(x.result)}">${x.agree === "no" ? '<span class="diff">≠</span>' : ""}
      <b>${x.position}</b><small><bdi>${esc(x.result || "—")}</bdi></small></button>`).join("");
  $$("#sumGrid .tile:not(.empty)").forEach((b) => b.onclick = () => { closeSummary(); openScan(b.dataset.id); });
  $("#sumNote").classList.toggle("hidden", !diff.length);
  $("#sumNote").textContent = diff.length
    ? `≠ ${diff.length === 1 ? "Sample" : "Samples"} ${diff.map((x) => x.position).join(", ")}: you and the computer disagreed. Click a sample to look again.` : "";
  $("#sumSheet").onclick = () => { closeSummary(); openSheet(id); };
  $("#sumDlg").classList.remove("hidden");
  requestAnimationFrame(() => requestAnimationFrame(() => { const b = $("#sumAgree .tr-bar i"); if (b) b.style.width = p + "%"; }));
  $("#sumNext").focus();
}
function closeSummary() { $("#sumDlg").classList.add("hidden"); }
$("#sumClose").onclick = $("#sumNext").onclick = closeSummary;
$("#sumExport").onclick = () => $("#exportBtn").click();
$("#sumDlg").addEventListener("click", (e) => { if (e.target.id === "sumDlg") closeSummary(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSummary(); });

/* ---------------- going back ---------------- */
function prevOf(id) {
  const i = trail.lastIndexOf(id);
  if (i === -1) return trail[trail.length - 1] || null;
  return i > 0 ? trail[i - 1] : null;
}
function setPrev(btn, id) {
  const p = prevOf(id);
  btn.classList.toggle("hidden", !p);
  btn.onclick = () => { if (p) openScan(p); };
}

/* ---------- desktop app integration (pywebview) ---------- */
const desktop = () => window.pywebview && window.pywebview.api;
[["#exportBtn", "report"], ["#exportFullBtn", "full"]].forEach(([sel, kind]) =>
  $(sel).addEventListener("click", async (e) => {
    if (!desktop()) return;                     // in a browser: normal download
    e.preventDefault();
    const r = await window.pywebview.api.export_csv(kind);
    if (r && r.ok) toast(`File saved: ${r.path}`);
  }));
$("#inboxBtn").onclick = async () => {
  try { await api("/api/open-inbox", { method: "POST" }); }
  catch { const i = await api("/api/info"); toast(`Scans folder: ${i.inbox}`); }
};

/* ---------------- camera: film the sheet (Logitech C920 first), take the photo, send it ---------------- */
// The window's own camera is used when it can (it knows the cameras' names, so the C920 is picked
// by name); otherwise the station opens the camera itself (/api/camera/server/*).
const CAM = { mode: null, stream: null, server: null, timer: null, blob: null, guide: null, busy: false };
const CAM_PREF = /c920|logitech/i;
const camOpen = () => !$("#camDlg").classList.contains("hidden");
function camStatus(text, seen) {
  $("#camStatus span").textContent = text;
  $("#camStage").classList.toggle("seen", !!seen);
}
function camMessage(html) {
  $("#camMsg").innerHTML = html || "";
  $("#camMsg").classList.toggle("hidden", !html);
}
async function camGuide() {
  if (!CAM.guide) CAM.guide = await api("/api/camera/guide");
  const g = CAM.guide, [a, b, c, d] = g.box, pad = 30;
  const f = $("#gFrame");
  f.setAttribute("x", a - pad); f.setAttribute("y", b - pad);
  f.setAttribute("width", c - a + 2 * pad); f.setAttribute("height", d - b + 2 * pad);
  f.setAttribute("rx", 18);
  $("#gDim").setAttribute("d", `M0 0H${g.w}V${g.h}H0Z M${a - pad} ${b - pad}V${d + pad}H${c + pad}V${b - pad}Z`);
  $("#gSamples").innerHTML = g.samples.map((q) => {
    const xs = q.map((p) => p[0]), ys = q.map((p) => p[1]);
    const x = Math.min(...xs), y = Math.min(...ys);
    return `<rect x="${x}" y="${y}" width="${Math.max(...xs) - x}" height="${Math.max(...ys) - y}" rx="6"/>`;
  }).join("");
}
function camStop() {
  clearInterval(CAM.timer); CAM.timer = null;
  if (CAM.stream) CAM.stream.getTracks().forEach((t) => t.stop());
  CAM.stream = null;
  const im = $("#camServer"); im.removeAttribute("src"); im.classList.add("hidden");   // ends the server stream
  $("#camVideo").srcObject = null;
}
async function openCamera() {
  if (camOpen()) return;
  $("#camDlg").classList.remove("hidden");
  camReviewMode(false);
  camMessage("");
  camStatus("Starting the camera…", false);
  $("#camShoot").disabled = true;
  camGuide().catch(() => {});
  await camStart(localStorage.getItem("sl_camera") || null);
}
function closeCamera() {
  camStop();
  $("#camDlg").classList.add("hidden");
  CAM.blob = null;
}
function camFillSelect(list, chosen) {
  $("#camSelect").innerHTML = list.map((c) => `<option value="${esc(c.value)}"${c.value === chosen ? " selected" : ""}>${esc(c.label)}</option>`).join("");
  $("#camSelect").disabled = list.length < 2;
}
async function camStart(wanted) {
  camStop();
  camMessage("");
  // 1) the window's camera
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error("no camera API in this window");
    const want = (id) => ({ audio: false, video: { ...(id ? { deviceId: { exact: id } } : {}), width: { ideal: 1920 }, height: { ideal: 1080 } } });
    const saved = wanted && wanted.startsWith("b:") ? wanted.slice(2) : null;
    let stream = await navigator.mediaDevices.getUserMedia(want(saved)).catch((e) => {
      if (saved) return navigator.mediaDevices.getUserMedia(want(null));       // that camera is gone: any camera
      throw e;
    });
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    let cur = stream.getVideoTracks()[0].getSettings().deviceId;
    const pref = cams.find((d) => CAM_PREF.test(d.label));
    if (!saved && pref && pref.deviceId !== cur) {                      // no choice yet -> the Logitech
      stream.getTracks().forEach((t) => t.stop());
      stream = await navigator.mediaDevices.getUserMedia(want(pref.deviceId));
      cur = pref.deviceId;
    }
    CAM.mode = "browser"; CAM.stream = stream;
    const v = $("#camVideo"); v.classList.remove("hidden"); v.srcObject = stream; await v.play().catch(() => {});
    camFillSelect(cams.map((d, k) => ({ value: "b:" + d.deviceId, label: d.label || `Camera ${k + 1}` })), "b:" + cur);
    const label = (cams.find((d) => d.deviceId === cur) || {}).label || "Camera";
    camLiveReady(label);
    return;
  } catch (e) {
    console.warn("window camera:", e);
    CAM.browserError = e && e.name;
  }
  // 2) the station opens the camera itself
  try {
    camStatus("Looking for cameras…", false);
    const l = await api("/api/camera/server/list");
    if (!l.cameras.length) throw new Error("none");
    const saved = wanted && wanted.startsWith("s:") ? +wanted.slice(2) : null;
    const i = l.cameras.some((c) => c.index === saved) ? saved : l.preferred;
    CAM.mode = "server"; CAM.server = i;
    $("#camVideo").classList.add("hidden");
    const im = $("#camServer"); im.classList.remove("hidden");
    await new Promise((ok, bad) => { im.onload = ok; im.onerror = bad; im.src = `/api/camera/server/stream?i=${i}&t=${Date.now()}`; setTimeout(ok, 4000); });
    camFillSelect(l.cameras.map((c) => ({ value: "s:" + c.index, label: c.name })), "s:" + i);
    camLiveReady((l.cameras.find((c) => c.index === i) || {}).name || "Camera");
  } catch (e) {
    camStatus("No camera", false);
    const denied = CAM.browserError === "NotAllowedError";
    camMessage(`<div><b>The camera could not be opened</b>
      ${denied ? "Camera access was refused. On the Mac: System Settings → Privacy &amp; Security → Camera → turn on <i>Second Look</i>, then try again."
               : "Check that the Logitech camera is plugged in (USB) and not in use by another app (Photo Booth, Zoom…), then try again."}
      <br><button class="btn" style="margin-top:14px" onclick="camStart(null)">Try again</button></div>`);
  }
}
function camLiveReady(label) {
  $("#camShoot").disabled = false;
  camStatus(`${label.replace(/\s*\([0-9a-f]{4}:[0-9a-f]{4}\)\s*$/i, "")} · looking for the sheet…`, false);
  CAM.label = label;
  clearInterval(CAM.timer);
  CAM.timer = setInterval(camCheck, 1200);
  setTimeout(camCheck, 500);
}
// the picture, as the 4:3 photo the model expects (centre of a wide camera picture) - what the frame shows
function camFrame(w) {
  const v = $("#camVideo"), vw = v.videoWidth, vh = v.videoHeight;
  if (!vw) return null;
  let sw = vw, sh = vh;
  if (vw / vh > 4 / 3) sw = vh * 4 / 3; else sh = vw * 3 / 4;
  const c = document.createElement("canvas"); c.width = w; c.height = w * 3 / 4;
  c.getContext("2d").drawImage(v, (vw - sw) / 2, (vh - sh) / 2, sw, sh, 0, 0, c.width, c.height);
  return c;
}
const toBlob = (c, q) => new Promise((ok) => c.toBlob(ok, "image/jpeg", q));
async function camCheck() {
  if (!camOpen() || CAM.busy || !$("#camShot").classList.contains("hidden")) return;
  CAM.busy = true;
  try {
    let r;
    if (CAM.mode === "browser") {
      const c = camFrame(600); if (!c) return;
      const fd = new FormData(); fd.append("frame", await toBlob(c, 0.8), "frame.jpg");
      r = await fetch("/api/camera/check", { method: "POST", body: fd }).then((x) => x.json());
    } else if (CAM.mode === "server") {
      r = await api(`/api/camera/server/check?i=${CAM.server}`);
    }
    if (!r || !camOpen()) return;
    const seen = r.found, k = 1800 / r.w;
    const poly = $("#gSeen");
    poly.classList.toggle("hidden", !seen);
    if (seen) poly.setAttribute("points", r.box.map(([x, y]) => `${x * k},${y * k}`).join(" "));
    camStatus(seen ? "Sheet in view ✓ — hold still and take the photo" : "Looking for the sheet… line it up with the frame", seen);
  } catch (e) { /* a missed check is fine */ } finally { CAM.busy = false; }
}
function camReviewMode(on) {
  $("#camLive").classList.toggle("hidden", on);
  $("#camReview").classList.toggle("hidden", !on);
  $("#camStage").classList.toggle("shot", on);
  $("#camShot").classList.toggle("hidden", !on);
  $("#camSelect").disabled = on || $("#camSelect").options.length < 2;
  $("#camHint").textContent = on ? "Check the photo: the whole sheet sharp and readable, no glare."
                                 : "Lay the sheet flat and line it up with the frame. Even light, no glare.";
}
async function camShoot() {
  if ($("#camShoot").disabled) return;
  let blob = null;
  if (CAM.mode === "browser") { const c = camFrame(1800); if (c) blob = await toBlob(c, 0.92); }
  else if (CAM.mode === "server") {
    const r = await fetch(`/api/camera/server/snap?i=${CAM.server}`, { method: "POST" });
    if (r.ok) blob = await r.blob();
  }
  if (!blob) return toast("The camera gave no picture — try again");
  const fl = $("#camFlash"); fl.classList.remove("go"); void fl.offsetWidth; fl.classList.add("go");
  CAM.blob = blob;
  const im = $("#camShot"); if (im.src) URL.revokeObjectURL(im.src); im.src = URL.createObjectURL(blob);
  camMessage("");
  camReviewMode(true);
  camStatus("Photo taken", true);
}
async function camUse() {
  if (!CAM.blob) return;
  const b = $("#camUse"); b.disabled = true; b.textContent = "Finding the 9 samples…";
  try {
    const t = new Date(), p = (n) => String(n).padStart(2, "0");
    const fd = new FormData();
    fd.append("file", CAM.blob, `camera_${t.getFullYear()}${p(t.getMonth() + 1)}${p(t.getDate())}_${p(t.getHours())}${p(t.getMinutes())}${p(t.getSeconds())}.jpg`);
    fd.append("mode", "sheet");
    const r = await fetch("/api/upload", { method: "POST", body: fd });
    const res = await r.json().catch(() => ({}));
    if (r.status === 401) return showWelcome();
    if (!r.ok) {
      camMessage(`<div><b>The sheet was not found in this photo</b>Place the whole sheet inside the frame, flat and evenly lit, and take it again.
        <br><button class="btn" style="margin-top:14px" onclick="camRetake()">↺ Retake</button></div>`);
      return;
    }
    closeCamera();
    toast(`Photo saved — ${res.length} samples cut and analysed`);
    current = null;
    await refreshQueue();
    if (res.length) openScan(res[0].scan_id);
  } finally { b.disabled = false; b.textContent = "Use this photo →"; }
}
function camRetake() { camMessage(""); camReviewMode(false); camStatus(`${CAM.label || "Camera"} · looking for the sheet…`, false); }
$("#camBtn").onclick = openCamera;
$("#camClose").onclick = closeCamera;
$("#camShoot").onclick = camShoot;
$("#camRetake").onclick = camRetake;
$("#camUse").onclick = camUse;
$("#camSelect").onchange = (e) => { localStorage.setItem("sl_camera", e.target.value); camStart(e.target.value); };
$("#camDlg").addEventListener("click", (e) => { if (e.target.id === "camDlg") closeCamera(); });
document.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  if (camOpen()) {
    if (e.key === "Escape") closeCamera();
    else if (e.key === " " && !$("#camLive").classList.contains("hidden")) { e.preventDefault(); camShoot(); }
    else if (e.key === "Enter" && !$("#camReview").classList.contains("hidden")) { e.preventDefault(); camUse(); }
    e.stopImmediatePropagation();
    return;
  }
  if ((e.key === "c" || e.key === "C") && !document.body.classList.contains("signed-out")
      && $("#chooseDlg").classList.contains("hidden")) openCamera();
}, true);

/* ---------------- upload / drag-drop ---------------- */
async function uploadFiles(files) {
  const fd = new FormData();
  [...files].forEach((f) => fd.append("file", f));
  fd.append("mode", $("#inputMode").value);
  toast($("#inputMode").value === "sheet" ? "Cutting the sheet and analysing each sample…" : "Analysing scan…");
  const r = await fetch("/api/upload", { method: "POST", body: fd });
  const res = await r.json();
  if (!r.ok) { toast(res.error || "Upload failed"); return; }
  const sheets = [...new Set(res.map((x) => x.sheet_id).filter(Boolean))];
  toast(sheets.length ? `${sheets.length} sheet(s) cut into ${res.length} samples — the computer's results are saved`
                      : `${res.length} scan(s) received — the computer's result is saved`);
  await refreshQueue();
  if (!current && res.length) openScan(res[0].scan_id);
}
$("#fileInput").onchange = (e) => { if (e.target.files.length) uploadFiles(e.target.files); e.target.value = ""; };
["dragover", "dragenter"].forEach((ev) => document.addEventListener(ev, (e) => { e.preventDefault(); $("#dropZone").classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => document.addEventListener(ev, (e) => { e.preventDefault(); $("#dropZone").classList.remove("over"); }));
document.addEventListener("drop", (e) => { if (e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files); });


/* ---------------- history ---------------- */
let historyRows = [];
async function loadHistory() {
  const [rows, s] = await Promise.all([api("/api/records"), api("/api/stats")]);
  historyRows = rows;
  $("#kpis").innerHTML = [
    ["Total scans", s.total, `${s.pending} not read · ${s.retake || 0} retake needed`],
    ["Agreement reader ↔ model", pct(s.match_rate), `of ${s.answered} read · target 90%`],
    ["Computer correct (judged)", pct(s.correct_rate), "as marked by the interpreter"],
    ["Average reading time", s.avg_seconds ? `${s.avg_seconds} s` : "–", "from image shown to answer"],
  ].map(([l, v, sub]) => `<div class="kpi"><div class="k-l">${l}</div><div class="k-v">${v}</div><div class="k-s">${sub}</div></div>`).join("");
  renderHistory();
}
function renderHistory() {
  const q = $("#search").value.trim().toLowerCase(), f = $("#filter").value;
  const rows = historyRows.filter((r) =>
    (!q || [r.sample_id, r.scan_id, r.operator, r.sheet_id].join(" ").toLowerCase().includes(q)) &&
    (!f || (f === "match" && r.auto_match === "yes") || (f === "mismatch" && r.auto_match === "no") ||
     (f === "pending" && r.status === "pending") || (f === "retake" && r.status === "retake")));
  const vt = { correct: '<span class="badge yes">Correct</span>', incorrect: '<span class="badge no">Incorrect</span>',
               inconclusive: '<span class="badge sec">Inconclusive</span>' };
  $("#historyBody").innerHTML = rows.map((r) => {
    const [cls, txt] = STATUS[r.status] || ["", r.status];
    const read = r.status !== "pending";
    const model = !read ? '<span class="muted">Hidden</span>' : r.status === "retake" ? '<span class="muted">Not shown</span>'
      : `<bdi>${esc(modelText(r.ai_label))}</bdi> <span class="muted">${pct(r.ai_confidence)}</span>`;
    return `<tr data-id="${esc(r.scan_id)}" style="cursor:pointer">
      <td>${r.sheet_id ? `${esc(nice(r.sheet_id))} · <b>${esc(r.sheet_position)}</b>` : `<b>${esc(r.sample_id)}</b>`}<div class="muted small">${esc(r.scan_id)}</div></td>
      <td>${esc(r.scanned_at)}</td><td>${esc(r.operator || "—")}</td>
      <td>${read ? `<bdi>${esc(r.human_result)}</bdi>${r.human_edited ? ' <span class="edited" title="Corrected after seeing the computer">✎</span>' : ""}` : "—"}</td>
      <td>${model}</td><td>${vt[r.verdict] || "—"}</td>
      <td>${["done", "retake"].includes(r.status) ? `<b><bdi>${esc(r.final_text)}</bdi></b>` : "—"}</td>
      <td><span class="badge ${cls}">${txt}</span></td>
      <td><button class="del" data-del-scan="${esc(r.scan_id)}" title="Delete this scan">🗑</button></td>
    </tr>`;
  }).join("") || `<tr><td colspan="9" class="muted">No data yet</td></tr>`;
  $$("[data-del-scan]").forEach((b) => b.onclick = async (e) => {
    e.stopPropagation();
    const id = b.dataset.delScan;
    if (!confirm(`Delete scan ${id}? Its image and record are removed for good.`)) return;
    if (await send(`/api/scan/${id}/delete`)) {
      toast(`Scan ${id} deleted`);
      if (current && current.scan_id === id) current = null;
      loadHistory(); refreshQueue();
    }
  });
  $$("#historyBody tr[data-id]").forEach((tr) => tr.onclick = () => {
    $$(".tab")[0].click(); openScan(tr.dataset.id);
  });
}
$("#deleteAllBtn").onclick = async () => {
  const t = prompt("This deletes ALL scans, images, sheets and records (the models are kept).\nIt cannot be undone. Export first if you need the data.\n\nType DELETE to confirm:");
  if (t === null) return;
  if (t.trim() !== "DELETE") { toast("Not deleted — you need to type DELETE"); return; }
  if (await send("/api/data/delete-all", { confirm: "DELETE" })) {
    toast("All data deleted");
    current = null; queue = []; trail.length = 0;
    loadHistory(); refreshQueue();
  }
};
$("#search").oninput = renderHistory;
$("#filter").onchange = renderHistory;

/* ---------------- model updates (semi-automatic) ---------------- */
const mgr = $("#mgrName");
mgr.value = localStorage.getItem("sl_manager") || "";
mgr.addEventListener("input", () => { localStorage.setItem("sl_manager", mgr.value.trim()); mgr.classList.remove("need"); });
function requireManager() {
  if (mgr.value.trim()) return mgr.value.trim();
  mgr.classList.add("need"); mgr.focus(); toast("Please enter the lab manager's name to approve");
  return null;
}
const accTxt = (m) => (m ? pct(m.accuracy) : "–");
const statusTxt = { active: "Active", candidate: "Awaiting approval", retired: "Previous", rejected: "Rejected", superseded: "Superseded" };
let modelPoll = null, lastModel = null;

async function loadModel() {
  const s = await api("/api/model/status");
  lastModel = s;
  const act = s.versions.find((v) => v.version === s.active) || {};
  $("#activeVer").textContent = s.active;
  $("#activeMeta").innerHTML = `${act.approved_by ? `Approved by <b>${esc(act.approved_by)}</b> · ${esc(act.approved_at)}<br>` : esc(act.trigger || "") + "<br>"}
    ${act.n_base ? `${act.n_base} base examples` : ""}${act.n_lab ? ` + ${act.n_lab} lab gels` : ""}`;

  const c = s.counts;
  $("#newCount").textContent = c.new;
  $("#thrCount").textContent = c.threshold;
  if (document.activeElement !== $("#thrInput")) $("#thrInput").value = c.threshold;
  $("#newBar").style.width = Math.min(100, (c.new / c.threshold) * 100) + "%";
  $("#dataMeta").innerHTML = `
    <dt>Verified gels</dt><dd><b>${c.verified}</b></dd>
    <dt>For training</dt><dd>${c.train}</dd>
    <dt>Fixed test set</dt><dd>${c.gold}</dd>
    <dt>Disagreements (weight ×3)</dt><dd>${c.disagreements}</dd>`;
  const gw = $("#goldWarn");
  gw.classList.toggle("hidden", c.gold >= s.min_gold);
  gw.textContent = `The test set is small (${c.gold} gels). At least ${s.min_gold} are recommended for a reliable comparison.`;

  // training progress
  const st = s.state;
  $("#trainingBox").classList.toggle("hidden", !st.running);
  $("#trainStage").textContent = st.stage ? `· ${st.stage}` : "";
  $("#trainBar").style.width = Math.round((st.progress || 0) * 100) + "%";
  $("#trainNow").disabled = st.running;
  $("#trainError").classList.toggle("hidden", !st.error);
  $("#trainError").textContent = st.error ? `Training failed: ${st.error}` : "";

  renderCandidate(s.candidate, s);
  renderVersions(s);
  $("#tabDot").classList.toggle("hidden", !s.candidate);

  clearTimeout(modelPoll);
  if (!$("#view-model").classList.contains("hidden")) modelPoll = setTimeout(loadModel, st.running ? 1000 : 4000);
}

function renderCandidate(cd, s) {
  $("#candBox").classList.toggle("hidden", !cd);
  if (!cd) return;
  $("#candVer").textContent = cd.version;
  $("#candMeta").innerHTML = `${esc(cd.trigger)} · created ${esc(cd.created_at)}<br>
    Training data: ${cd.n_base} base examples + <b>${cd.n_lab}</b> lab gels (${cd.n_disagreements || 0} disagreements weighted ×3)`;
  const rec = cd.recommendation || {};
  $("#candRec").className = `banner ${rec.level || "warn"}`;
  $("#candRec").textContent = rec.text || "";
  $("#oldVerLbl").textContent = cd.compared_with; $("#newVerLbl").textContent = cd.version;

  const o = cd.active_metrics, n = cd.metrics;
  const delta = (a, b, higherBetter) => {
    if (a == null || b == null) return "";
    if (a === b) return '<span class="delta same">No change</span>';
    const good = higherBetter ? b > a : b < a;
    return `<span class="delta ${good ? "up" : "down"}">${good ? "▲ Better" : "▼ Worse"}</span>`;
  };
  $("#cmpBody").innerHTML = n ? `
    <tr><td>Test set size</td><td>${o ? o.n : "–"}</td><td>${n.n}</td><td></td></tr>
    <tr><td>Accuracy (vs. final diagnosis)</td><td>${accTxt(o)}</td><td>${accTxt(n)}</td><td>${delta(o && o.accuracy, n.accuracy, true)}</td></tr>
    <tr><td>Missed monoclonal bands</td><td>${o ? o.missed_positive : "–"}</td><td>${n.missed_positive}</td><td>${delta(o && o.missed_positive, n.missed_positive, false)}</td></tr>
    <tr><td>False positive bands</td><td>${o ? o.false_positive : "–"}</td><td>${n.false_positive}</td><td>${delta(o && o.false_positive, n.false_positive, false)}</td></tr>`
    : `<tr><td colspan="4" class="muted">No gels in the fixed test set yet</td></tr>`;
  const classes = n ? Object.keys(n.per_class) : [];
  $("#classBody").innerHTML = classes.map((k) => {
    const a = o && o.per_class[k] ? pct(o.per_class[k].recall) : "–";
    return `<tr><td><bdi>${esc(labelText(k))}</bdi></td><td>${n.per_class[k].n}</td><td>${a}</td><td><b>${pct(n.per_class[k].recall)}</b></td></tr>`;
  }).join("") || `<tr><td colspan="4" class="muted">—</td></tr>`;

  const needAck = !rec.ok || rec.level === "warn";
  $("#ackWrap").classList.toggle("hidden", !needAck);
  $("#approveBtn").dataset.version = cd.version;
  $("#rejectBtn").dataset.version = cd.version;
}

function renderVersions(s) {
  $("#verBody").innerHTML = s.versions.map((v) => `
    <tr>
      <td><b class="lbl">${esc(v.version)}</b></td>
      <td>${esc(v.created_at)}</td>
      <td class="small">${esc(v.trigger || "")}</td>
      <td class="small">${v.n_base || 0} base${v.n_lab ? ` + ${v.n_lab} lab` : ""}</td>
      <td>${v.metrics ? `${pct(v.metrics.accuracy)} <span class="muted small">(n=${v.metrics.n})</span>` : "–"}</td>
      <td>${v.metrics ? v.metrics.missed_positive : "–"}</td>
      <td><span class="st ${v.status}">${statusTxt[v.status] || v.status}</span></td>
      <td>${esc(v.approved_by || "—")}${v.notes ? `<div class="small muted">${esc(v.notes)}</div>` : ""}</td>
      <td>${v.status === "retired" ? `<button class="link" data-rollback="${esc(v.version)}">Roll back to this</button>` : ""}</td>
    </tr>`).join("");
  $$("[data-rollback]").forEach((b) => b.onclick = async () => {
    const name = requireManager(); if (!name) return;
    if (!confirm(`Make version ${b.dataset.rollback} the active model again?`)) return;
    await post("/api/model/approve", { version: b.dataset.rollback, name, note: "Rollback to previous version" });
    toast(`Active model rolled back to ${b.dataset.rollback}`); loadModel(); refreshQueue();
  });
}

$("#trainNow").onclick = async () => {
  const c = lastModel && lastModel.counts;
  if (c && c.new < c.threshold && !confirm(`Only ${c.new} new gels (threshold is ${c.threshold}). Train anyway?`)) return;
  await post("/api/model/train", { name: mgr.value.trim() });
  loadModel();
};
$("#thrSave").onclick = async () => { await post("/api/model/settings", { threshold: +$("#thrInput").value }); toast("Threshold saved"); loadModel(); };
$("#approveBtn").onclick = async (e) => {
  const name = requireManager(); if (!name) return;
  if (!$("#ackWrap").classList.contains("hidden") && !$("#ackBox").checked) { toast("Please tick the box to approve despite the warning"); return; }
  const v = e.currentTarget.dataset.version;
  await post("/api/model/approve", { version: v, name, note: $("#approveNote").value.trim() });
  $("#approveNote").value = ""; $("#ackBox").checked = false;
  toast(`Model ${v} is now active ✓ — new scans will use it`); loadModel(); refreshQueue();
};
$("#rejectBtn").onclick = async (e) => {
  const name = requireManager(); if (!name) return;
  await post("/api/model/reject", { version: e.currentTarget.dataset.version, name, reason: $("#approveNote").value.trim() });
  $("#approveNote").value = ""; toast("Candidate rejected. The active model did not change."); loadModel();
};


/* ---------------- whole sheet ---------------- */
let sheetOpen = null;
async function openSheet(id, highlight) {
  const sh = await api(`/api/sheet/${id}`);
  sheetOpen = sh;
  $("#sheetTitle").textContent = nice(id);
  $("#sheetImg").src = `/sheets/${encodeURIComponent(id)}/preview.png?hl=${highlight || ""}&t=${Date.now()}`;
  const st = STATUS;
  const cols = sh.layout === "if9" ? 3 : Math.min(+sh.layout.split("x")[1] || 3, 5);
  $("#sheetGrid").style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
  // a 9 IF sheet is numbered from the bottom row up: show the cells where they are on the sheet
  const IF9 = [7, 8, 9, 4, 5, 6, 1, 2, 3];
  const cells = sh.layout === "if9"
    ? [...sh.samples].sort((a, b) => IF9.indexOf(+a.position) - IF9.indexOf(+b.position)) : sh.samples;
  $("#sheetGrid").innerHTML = cells.map((x) => {
    const [cls, txt] = st[x.status] || ["", x.status];
    return `<button class="cell ${x.position === highlight ? "here" : ""}" data-id="${esc(x.scan_id)}">
      <b>${x.position}</b><span class="badge ${cls}">${txt}</span>
      <small>${esc(x.result) || "&nbsp;"}</small></button>`;
  }).join("");
  $$("#sheetGrid .cell").forEach((c) => c.onclick = () => { closeSheet(); $$(".tab")[0].click(); openScan(c.dataset.id); });
  $("#layoutSel").value = sh.layout;
  $("#layoutSel").disabled = $("#resplitBtn").disabled = !sh.can_resplit;
  $("#resplitNote").textContent = sh.can_resplit
    ? "Choose how the samples are arranged on the sheet and cut again."
    : "Locked: samples on this sheet were already read. Mark a badly cut sample as \"Photo retake needed\".";
  $("#sheetDlg").classList.remove("hidden");
}
function closeSheet() { $("#sheetDlg").classList.add("hidden"); }
$("#sheetClose").onclick = closeSheet;
$("#sheetDlg").addEventListener("click", (e) => { if (e.target.id === "sheetDlg") closeSheet(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSheet(); });
$("#sheetBtn").onclick = () => current && openSheet(current.sheet_id, +current.sheet_position);
$("#resplitBtn").onclick = async () => {
  if (!sheetOpen) return;
  const r = await fetch(`/api/sheet/${encodeURIComponent(sheetOpen.sheet_id)}/resplit`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ layout: $("#layoutSel").value }) });
  const d = await r.json();
  if (!r.ok) { toast(d.error || "Re-cut failed"); return; }
  toast(`Sheet re-cut into ${d.samples.length} samples`);
  current = null;
  await refreshQueue();
  if (d.samples.length) openScan(d.samples[0].scan_id);
  openSheet(sheetOpen.sheet_id, 1);
};


/* ---------------- init: sign in first, then the station ---------------- */
(async () => {
  const [me, st] = await Promise.all([fetch("/api/me").then((r) => r.json()), fetch("/api/auth/state").then((r) => r.json())]);
  if (me.user) return signedIn(me.user);
  setWMode(st.has_users ? "in" : "new");          // very first start: make the first account
})();
async function startApp() {
  LABELS = await api("/api/labels");
  const st = await api("/api/settings");
  if (st.input_mode !== "sheet") post("/api/settings", { input_mode: "sheet" });   // single-gel mode was removed
  await refreshQueue();
  setInterval(refreshQueue, 2500);
}
