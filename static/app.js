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
const LOW_CONF = 0.7;      // answers of the earlier engine only (the networks say "Unclear" by themselves): below this the answer is flagged "low confidence" (cross-validation on the training photos: right 98.7-99.9% above 0.7, 76-96% below)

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
function toast(msg, ms = 3200) {
  const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), ms);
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
  closeChoose();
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
    renderQueue();
    $("#statEngine").textContent = q.model ? `model ${q.model_version}` : "rules";
    $("#tabDot").classList.toggle("hidden", !q.candidate_waiting);
    if (!current) {
      const next = q.confirm_first || (queue[0] && queue[0].scan_id);   // a sample waiting for confirmation comes first
      next ? openScan(next) : show("stateEmpty");      // new scan opens by itself
    } else if (fresh.length && refreshQueue.ready) {
      toast(`New scan received: ${sampleName(fresh[0])}`);
    }
    refreshQueue.ready = true;
    refreshStats();
  } catch (e) { console.warn(e); }
}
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
    const n = g.items[0].sheet_size || Math.max(9, ...open);
    const order = n === 9 ? [7, 8, 9, 4, 5, 6, 1, 2, 3] : Array.from({ length: n }, (_, i) => i + 1);
    const first = [...g.items].sort((a, b) => a.sheet_position - b.sheet_position)[0];
    const mini = order.map((p) => `<i class="${here && +current.sheet_position === p ? "now" : open.has(p) ? "open" : "read"}"></i>`).join("");
    return `<li class="q-card${here ? " active" : ""}" data-id="${esc(here ? current.scan_id : first.scan_id)}" title="Open this sheet">
      <span class="q-mini" style="grid-template-columns:repeat(${n === 9 ? 3 : Math.min(n, 5)},1fr)">${mini}</span>
      <span class="q-info"><b><bdi>${esc(nice(g.key))}</bdi></b><small>${n === 1 ? "1 sample" : `${g.items.length} of ${n} left`}</small></span>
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
  if (s.confirm_first && s.confirm_first !== id) {   // no new sample before the computer's last answer is judged
    toast("First confirm the computer's answer for this sample");
    if (current && current.scan_id === s.confirm_first && !$("#stateCompare").classList.contains("hidden")) return askConfirm();
    await openScan(s.confirm_first);
    return askConfirm();
  }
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
  const nine = n === 9 && sh.layout === "if9";
  const order = nine ? IF9_ORDER.map((p) => xs.find((x) => x.position === p)).filter(Boolean) : xs;
  const cols = nine ? 3 : Math.min(n, 5);
  const nextOpen = xs.find((x) => x.scan_id !== current.scan_id && x.status === "pending");
  const tile = (x) => {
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
      const t = tiles[k + d];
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
  const all = b ? [b, ...(b.more || [])] : [];
  const place = (el, x) => {
    // the name goes under the box when another marked band sits right above it
    el.classList.toggle("under", all.some((o) => o !== x && Math.abs(o.x0 - x.x0) < .02 && o.y0 < x.y0 && x.y0 - o.y1 < .08));
    el.style.left = x.x0 * 100 + "%"; el.style.width = (x.x1 - x.x0) * 100 + "%";
    el.style.top = x.y0 * 100 + "%"; el.style.height = (x.y1 - x.y0) * 100 + "%";
  };
  if (b && $("#bandToggle").checked && !$("#annotToggle").checked) {
    place(band, b);
    band.classList.toggle("hidden", false);
    band.classList.toggle("lane", b.name !== undefined);          // the networks mark the lane itself
    band.firstElementChild.textContent = b.name === undefined ? "Model marking" : b.name;
    (b.more || []).forEach((x) => {          // "More than one antibody": one mark per band height
      const el = band.cloneNode(false);
      el.removeAttribute("id"); el.classList.add("extra");
      place(el, x); band.parentElement.appendChild(el);
      el.innerHTML = x.name === "" ? "" : `<span>${esc(x.name || "Model marking")}</span>`;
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

// Negative is saved at once; Positive / Unclear / retake open the details panel on the right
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
  makeRoom();
  placeChoose();
}
function closeChoose() { $("#chooseDlg").classList.toggle("hidden", true); makeRoom(); }
$("#chooseClose").onclick = closeChoose;

/* The panel opens on the right and the gel moves aside for it, so that it never covers the picture; the gel can
   still be zoomed and dragged meanwhile. The panel itself can be dragged by its title and stays where it was put
   for the next samples too. Double-click on the title = back to the right. */
const choosePos = { x: 0, y: 0 };
const chooseMoved = () => !!(choosePos.x || choosePos.y);
function makeRoom() {
  const on = !$("#chooseDlg").classList.contains("hidden") && !chooseMoved();
  if (document.body.classList.contains("choosing") === on) return;
  const fitted = Math.abs(V.s - V.fit) < 1e-6, w = viewer.clientWidth;
  document.body.classList.toggle("choosing", on);
  if (fitted) fit();
  else { V.x += (viewer.clientWidth - w) / 2; applyT(); }              // zoomed in: the same spot stays in the middle
}
function placeChoose() {
  const box = $("#chooseDlg .dialog"), edge = 8;
  if ($("#chooseDlg").classList.contains("hidden")) return;
  $("#chooseDlg").style.setProperty("--top", `${Math.round($(".stage").getBoundingClientRect().top)}px`);
  // offsetLeft/Top = its place on the right, before the move; it never leaves the screen
  const keep = (v, start, size, room) => Math.max(Math.min(edge - start, 0), Math.min(v, Math.max(room - edge - size - start, 0)));
  const x = keep(choosePos.x, box.offsetLeft, box.offsetWidth, innerWidth);
  const y = keep(choosePos.y, box.offsetTop, box.offsetHeight, innerHeight);
  box.style.translate = `${x}px ${y}px`;
  $("#chooseDlg").classList.toggle("moved", chooseMoved());
  return { x, y };
}
{
  const bar = $("#formTitle");
  let from = null;
  bar.addEventListener("pointerdown", (e) => {
    if (e.button) return;
    const at = placeChoose();
    from = { x: e.clientX - at.x, y: e.clientY - at.y };
    bar.setPointerCapture(e.pointerId);
  });
  bar.addEventListener("pointermove", (e) => {
    if (!from) return;
    choosePos.x = e.clientX - from.x; choosePos.y = e.clientY - from.y;
    placeChoose();
  });
  const drop = () => {
    if (!from) return;
    from = null;
    Object.assign(choosePos, placeChoose());
    if (Math.hypot(choosePos.x, choosePos.y) < 40) choosePos.x = choosePos.y = 0;      // hardly moved: stays on the right
    placeChoose(); makeRoom();
  };
  bar.addEventListener("pointerup", drop);
  bar.addEventListener("pointercancel", drop);
  bar.addEventListener("dblclick", () => { choosePos.x = choosePos.y = 0; placeChoose(); makeRoom(); });
  new ResizeObserver(placeChoose).observe($("#chooseDlg .dialog"));   // grows with a second antibody
  addEventListener("resize", placeChoose);
}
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
  if (abs.length > 1) tips.push("Counts as agreement only if the computer finds exactly the same antibodies.");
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

  // same answer = green, different = red, the computer is not sure = orange (frame of its card + badge)
  const agree = st === "retake" || !hasModel ? "" : s.ai_label === "review" ? "unsure" : s.auto_match === "yes" ? "same" : "differ";
  $("#modelCard").className = `side ai ${agree}`;
  const mb = $("#matchBadge");
  const bothPos = ![s.human_label, s.ai_label].some((l) => !l || l === "negative" || l === "review");
  mb.className = "match-badge " + ({ same: "yes", differ: "no" }[agree] || "partial");
  mb.textContent = !agree ? "📷 Repeat test — not compared"
    : agree === "unsure" ? (s.human_label === "review" ? "? You and the computer are both unsure" : "? The computer is not sure")
    : agree === "same" ? "✓ Full agreement"
    : (s.shared || []).length ? `✗ Only partly the same: ${s.shared.join(", ")}`
    : bothPos ? "✗ Both positive, different type" : "✗ No agreement";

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
    const nets = !!s.has_evidence;
    $("#modelRes").textContent = nets ? s.computer_result : modelText(s.ai_label);
    $("#confFill").style.width = "0";
    requestAnimationFrame(() => setTimeout(() => $("#confFill").style.width = Math.round(conf * 100) + "%", 30));
    const top = Object.entries(s.ai_top3 || {}).sort((a, b) => b[1] - a[1]);   // JSON keys arrive sorted by name
    const second = top.find(([k]) => k !== s.ai_label);
    $("#modelConf").innerHTML = nets ? netsConfidence(s, conf) : s.ai_label === "review"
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
  // several antibodies are named one by one: "ab:G-K;--L" = the reader's list or the computer's list
  const named = [];
  if ((s.antibodies || []).length > 1) named.push([abKey(s.antibodies), s.human_result]);
  if (s.ai_label === "biclonal" && s.ai_antibodies && !named.some(([k]) => sameList(k, s.ai_antibodies))) named.push(["ab:" + s.ai_antibodies, s.computer_result]);
  sel.innerHTML = named.map(([k, t]) => `<option value="${esc(k)}">${esc(t)}</option>`).join("")
    + Object.keys(opts).map((k) => `<option value="${k}">${esc(k === "biclonal" ? (named.length ? "Positive · Another combination" : modelText(k)) : k === s.human_label ? s.human_result : modelText(k))}</option>`).join("");
  sel.value = !s.final_label ? humanFinal(s) : s.final_label === "biclonal" && s.final_antibodies
    ? (named.find(([k]) => sameList(k, s.final_antibodies)) || ["biclonal"])[0] : s.final_label;
  $("#notes").value = s.notes || "";
  verdictSel = s.verdict || null;                    // the reader judges the computer's answer - never pre-chosen
  markVerdict();
  $("#saveVerdict").textContent = st === "done" ? "Save changes" : "Save and go to next scan";

  // model details
  hide("#whyModel", !hasModel || s.has_evidence);
  hide("#annotWrap", !!s.has_evidence);
  openEvidence(s);
  if (hasModel) {
    const top = Object.entries(s.ai_top3 || {}).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${esc(labelText(k))} ${pct(v)}`).join(" · ");
    $("#aiMeta").innerHTML = `
      <dt>Engine</dt><dd>${s.ai_source === "model" ? `model ${esc(s.ai_model_version || "")}` : "interpretation rules"}</dd>
      ${top ? `<dt>Top options</dt><dd>${top}</dd>` : ""}
      ${s.ai_source === "model" ? "" : `<dt>Rules say</dt><dd>${esc(labelText(s.ai_rule_label))}</dd>`}`;
    $("#aiReasons").innerHTML = (s.ai_reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
  }
}

const abKey = (list) => "ab:" + list.map(([h, l]) => `${h}-${l}`).join(";");
const sameList = (a, b) => { const f = (x) => x.replace("ab:", "").split(";").sort().join(";"); return f(a) === f(b); };
const humanFinal = (s) => (s.antibodies || []).length > 1 ? abKey(s.antibodies) : s.human_label;
function computerFinal(s) {            // the option that holds the computer's answer
  if (s.ai_label !== "biclonal" || !s.ai_antibodies) return s.ai_label;
  const mine = (s.antibodies || []).length > 1 ? abKey(s.antibodies) : "";
  return mine && sameList(mine, s.ai_antibodies) ? mine : "ab:" + s.ai_antibodies;
}
/* how sure the networks are, in words */
function netsConfidence(s, conf) {
  const [yes, all] = (s.ai_votes || "").split("/").map(Number);
  const votes = all ? ` · ${yes === all ? "all" : `${yes} of`} ${all} networks agree` : "";
  if (s.ai_unsure === "not an IFE sample") return `<span class="low">No answer: this does not look like an IFE sample.</span>`;
  if (s.ai_label !== "review") return `Confidence ${pct(conf)}${votes}`;
  const guess = (s.ai_antibodies || "").split(";").filter(Boolean).map((x) => abText(x[0], x[2])).join(" + ") || "Negative";
  return `<span class="low">Not sure enough to answer (${pct(conf)}).</span> Closest: ${esc(guess)}`;
}

/* ---------------- evidence: what the networks saw ---------------- */
let EV = null, evK = 0;
function openEvidence(s) {
  const box = $("#evBox");
  EV = null;
  box.classList.toggle("hidden", !s.has_evidence);
  if (!s.has_evidence) return;
  // opens by itself when there is something to look into; stays out of the way when both agree
  const look = s.auto_match === "no" || s.ai_label === "review";
  $("#evHint").textContent = look ? "" : "the evidence behind the computer's answer";
  $("#evWhy").innerHTML = (s.ai_reasons || []).map((t) => `<li>${esc(t)}</li>`).join("");
  $("#evGrid").classList.add("hidden");
  $("#evFoot").textContent = "";
  box.open = look;
  if (look) loadEvidence();
}
$("#evBox").addEventListener("toggle", () => { if ($("#evBox").open && !EV) loadEvidence(); });
async function loadEvidence() {
  const id = current && current.scan_id;
  if (!id || loadEvidence.busy === id) return;
  loadEvidence.busy = id;
  $("#evFoot").textContent = "Working out the evidence…";
  try {
    const r = await fetch(`/api/scan/${id}/evidence`);
    if (r.status === 401) return showWelcome();
    const d = await r.json().catch(() => ({}));
    if (!current || current.scan_id !== id || mode !== "result") return;
    if (!r.ok) { $("#evFoot").textContent = d.error || "The evidence could not be worked out."; return; }
    EV = d;
    evK = d.scores.indexOf(Math.max(...d.scores));
    $("#evWhy").innerHTML = d.why.map((t) => `<li>${esc(t)}</li>`).join("");
    $("#evFoot").textContent = `Model ${current.ai_model_version} · average of ${d.networks} networks. This shows what the model used, not whether it is right.`;
    $("#evGrid").classList.remove("hidden");
    drawEvidence();
  } catch (e) { $("#evFoot").textContent = "The evidence could not be loaded."; }
  finally { if (loadEvidence.busy === id) loadEvidence.busy = null; }
}
function drawEvidence() {
  const d = EV, k = evK, W = d.w, H = d.h, top = 20, f2 = (v) => v.toFixed(2);
  $("#evBars").innerHTML = d.names.map((n, i) => `<button class="ev-bar" aria-pressed="${i === k}" data-k="${i}"
      title="${esc(n)}: ${f2(d.scores[i])}. Single networks: ${f2(d.low[i])} to ${f2(d.high[i])}">
      <span>${esc(n)}</span><span class="ev-track"><i class="${d.scores[i] >= d.cut ? "on" : ""}" style="width:${d.scores[i] * 100}%"></i>
      <u style="left:${d.low[i] * 100}%;width:${(d.high[i] - d.low[i]) * 100}%"></u><em style="left:${d.cut * 100}%"></em></span><b>${f2(d.scores[i])}</b></button>`).join("");
  $$("#evBars button").forEach((b) => b.onclick = () => { evK = +b.dataset.k; drawEvidence(); $(`#evBars [data-k="${evK}"]`).focus(); });
  const svg = (label, body) => `<svg class="ev-plot" viewBox="0 0 ${W} ${H + top}" role="img" aria-label="${esc(label)}">${body}</svg>`;
  // score by height, one column per antibody
  const n = d.by_height[0].length, cw = W / 8, rh = H / n;
  $("#evRows").innerHTML = svg("Score of each antibody by height", d.names.map((name, i) =>
    `<text x="${i * cw + cw / 2}" y="13" text-anchor="middle" class="${i === k ? "on" : ""}">${esc(name.replace("Ig", "").replace(" only", "").replace(" ", ""))}</text>
     <rect x="${i * cw + 1}" y="${top}" width="${cw - 2}" height="${H}" class="ev-col"/>`
    + d.by_height[i].map((v, r) => v < .02 ? "" : `<rect x="${i * cw + 1}" y="${top + r * rh}" width="${cw - 2}" height="${rh + .3}" class="ev-hit" fill-opacity="${v}"><title>${esc(name)} at this height: ${f2(v)}</title></rect>`).join("")).join(""));
  // what the chosen antibody depends on, over the very picture the networks received
  const m = d.maps[k], want = d.expected[k];
  $("#evMapTitle").textContent = m ? `What ${d.names[k]} depends on` : "What the networks received";
  $("#evMapText").textContent = m ? "Each small piece was smoothed away in turn. Orange: the score falls without it."
    : `${d.names[k]} scores only ${f2(d.scores[k])}, so there is nothing to map.`;
  $("#evMap").innerHTML = svg($("#evMapTitle").textContent,
    d.lanes.map((l) => `<text x="${l.x}" y="13" text-anchor="middle" class="${m && want.includes(l.name) ? "on" : ""}">${l.name}</text>`).join("")
    + `<image href="${d.image}" x="0" y="${top}" width="${W}" height="${H}" preserveAspectRatio="none"${m ? ' class="grey"' : ""}/>`
    + (m ? d.centres.map((c, i) => d.cols.map(([a, b, name], j) => m.loss[i][j] < .03 ? "" : `<rect x="${a}" y="${top + c - d.step / 2}" width="${b - a}" height="${d.step}"
        class="ev-need" fill-opacity="${(m.loss[i][j] * .85).toFixed(3)}"><title>${name === "gap" ? "Gap between lanes" : "Lane " + name}: ${esc(d.names[k])} goes from ${f2(d.scores[k])} to ${f2(m.without[i][j])} without this piece</title></rect>`).join("")).join("") : ""));
}

let verdictSel = null;
function markVerdict() {
  $$(".pill").forEach((p) => p.classList.toggle("sel", p.dataset.verdict === verdictSel));
  $("#saveVerdict").disabled = !verdictSel;
  $("#mustConfirm").classList.toggle("hidden", !!verdictSel);
}
function askConfirm() {                  // show where the answer is missing
  const c = $("#verdictCard");
  c.scrollIntoView({ behavior: "smooth", block: "center" });
  c.classList.remove("ask"); void c.offsetWidth; c.classList.add("ask");
}
$$(".pill").forEach((p) => p.onclick = () => {
  verdictSel = p.dataset.verdict;
  if (verdictSel === "correct" && current && current.ai_label) $("#finalLabel").value = computerFinal(current);
  if (verdictSel === "incorrect" && current) $("#finalLabel").value = humanFinal(current);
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
  const nine = n === 9 && sh.layout === "if9";
  const order = nine ? IF9_ORDER.map((q) => xs.find((x) => x.position === q)).filter(Boolean) : xs;
  $("#sumGrid").style.gridTemplateColumns = `repeat(${nine ? 3 : Math.min(n, 5)},1fr)`;
  $("#sumGrid").innerHTML = order.map((x) => `<button class="tile st-${esc(x.status)}" data-id="${esc(x.scan_id)}"
      aria-label="Sample ${x.position}: ${esc(x.result)}">${x.agree === "no" ? '<span class="diff">≠</span>' : ""}
      <b>${x.position}</b><small><bdi>${esc(x.result || "—")}</bdi></small></button>`).join("");
  $$("#sumGrid .tile").forEach((b) => b.onclick = () => { closeSummary(); openScan(b.dataset.id); });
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
    const r = await window.pywebview.api.export_csv(kind, $("#userName").textContent || null);
    if (r && r.ok) toast(`File saved: ${r.path}`);
  }));
$("#inboxBtn").onclick = async () => {
  try { await api("/api/open-inbox", { method: "POST" }); }
  catch { const i = await api("/api/info"); toast(`Scans folder: ${i.inbox}`); }
};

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

/* ---------------- camera: a photo goes straight to the queue ---------------- */
const cam = { stream: null, busy: false, turn: 0 };
const camOpen = () => !$("#camDlg").classList.contains("hidden");
const camSay = (t) => { $("#camMsg").textContent = t; $("#camMsg").classList.toggle("hidden", !t); };
const camFail = (t) => { $("#camErr").textContent = t; $("#camErr").classList.toggle("hidden", !t); };
const fixedCamera = (label) => /logitech|c920/i.test(label);         // the station's own camera, before a built-in one

function stopCamera() {
  cam.turn++;                                                        // an answer still on its way is ignored
  if (cam.stream) cam.stream.getTracks().forEach((t) => { t.onended = null; t.stop(); });
  cam.stream = $("#camVideo").srcObject = null;
  $("#camShoot").disabled = true;
}
function closeCamera() { if (cam.busy) return; stopCamera(); $("#camDlg").classList.add("hidden"); }

const camList = async () => (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
const camStream = (id) => navigator.mediaDevices.getUserMedia({ audio: false,
  video: { ...(id ? { deviceId: { exact: id } } : {}), width: { ideal: 1920 }, height: { ideal: 1080 } } });

async function startCamera(id) {
  stopCamera();
  const turn = cam.turn;
  $("#camShot").classList.add("hidden");
  camFail(""); camSay("Starting the camera…"); $("#camInfo").textContent = "";
  let stream = null;
  try {
    if (!navigator.mediaDevices) throw new Error("no camera support");
    const saved = (await api("/api/settings")).camera;
    const pick = (list) => list.find((d) => saved && d.label === saved) || list.find((d) => fixedCamera(d.label)) || list[0];
    let list = await camList();
    if (!id && list.some((d) => d.label)) id = pick(list).deviceId;
    stream = await camStream(id);
    list = await camList();                                          // the names are known only after permission was given
    const now = () => stream.getVideoTracks()[0].getSettings().deviceId;
    if (!id && pick(list) && pick(list).deviceId !== now()) {
      stream.getTracks().forEach((t) => t.stop());
      stream = await camStream(pick(list).deviceId);
    }
    if (turn !== cam.turn || !camOpen()) { stream.getTracks().forEach((t) => t.stop()); return; }
    cam.stream = stream;
    const track = stream.getVideoTracks()[0];
    track.onended = () => { stopCamera(); camSay(""); camFail("The camera was disconnected. Connect it again."); };
    $("#camSel").innerHTML = list.map((d, i) => `<option value="${esc(d.deviceId)}">${esc(d.label || `Camera ${i + 1}`)}</option>`).join("");
    $("#camSel").value = now();
    const v = $("#camVideo");
    v.srcObject = stream;
    await v.play();
    if (turn !== cam.turn) return;
    camSay("");
    $("#camInfo").textContent = `${v.videoWidth} × ${v.videoHeight}`
      + (saved && track.label !== saved ? ` · "${saved}" is not connected, showing another camera`
        : !list.some((d) => fixedCamera(d.label)) ? " · the Logitech camera is not connected" : "");
    $("#camShoot").disabled = false;
  } catch (e) {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (turn !== cam.turn) return;
    camSay("");
    camFail({ NotAllowedError: "The camera is blocked. Allow Second Look in System Settings → Privacy & Security → Camera, then open this window again.",
              NotFoundError: "No camera was found. Connect the camera to the computer.",
              OverconstrainedError: "This camera is no longer connected. Connect it again.",
              NotReadableError: "The camera is used by another program. Close it there and try again." }[e.name]
            || "The camera could not be started. You can still upload a file.");
  }
}

async function takePhoto() {
  const v = $("#camVideo"), c = $("#camShot");
  if (cam.busy || $("#camShoot").disabled || !v.videoWidth) return;
  cam.busy = true;
  $("#camShoot").disabled = $("#camSel").disabled = $("#camClose").disabled = true;
  c.width = v.videoWidth; c.height = v.videoHeight;                  // the full picture of the camera, not the one on screen
  const g = c.getContext("2d");
  g.translate(c.width, c.height); g.rotate(Math.PI);                 // turned by 180° like the live picture (.cam-view video)
  g.drawImage(v, 0, 0);
  c.classList.remove("hidden");
  camFail(""); camSay("Finding the gels, cutting and analysing…");
  let res = null, error = "";
  try {
    const fd = new FormData();
    fd.append("photo", await new Promise((ok) => c.toBlob(ok, "image/png")), "photo.png");
    fd.append("name", $("#camName").value.trim());
    const r = await fetch("/api/capture", { method: "POST", body: fd });
    if (r.status === 401) { cam.busy = false; closeCamera(); showWelcome(); return; }
    const body = await r.json().catch(() => ({}));
    if (r.ok) res = body; else error = body.error || "The photo could not be read. Take it again.";
  } catch { error = "The photo was not saved. Take it again."; }
  finally {
    cam.busy = false;
    $("#camSel").disabled = $("#camClose").disabled = false;
    camSay("");
  }
  if (!res) {                                                        // live picture again, ready for the next try
    c.classList.add("hidden");
    $("#camShoot").disabled = !cam.stream;
    camFail(error);
    return;
  }
  $("#camName").value = "";
  closeCamera();
  await refreshQueue();
  await openScan(res.samples[0].scan_id);
  toast(!res.sure ? `${nice(res.sheet_id)}: the samples were not located with certainty. Check "View sheet", or take the photo again`
    : res.small ? `${nice(res.sheet_id)}: cut into ${res.samples.length} samples. The sheet is small in the picture; bring the camera closer for sharper bands`
    : `${nice(res.sheet_id)}: photographed and cut into ${res.samples.length} samples`, res.sure && !res.small ? 3200 : 8000);
}

$$(".cam-open").forEach((b) => b.onclick = () => {
  document.activeElement.blur();                                     // Space = take the photo, not this button again
  $("#camDlg").classList.remove("hidden");
  startCamera();
});
$("#camClose").onclick = closeCamera;
$("#camShoot").onclick = takePhoto;
$("#camSel").onchange = async (e) => {
  const o = e.target.selectedOptions[0];
  e.target.blur();
  await post("/api/settings", { camera: o.textContent });            // remembered for the next time
  startCamera(o.value);
};
if (navigator.mediaDevices) navigator.mediaDevices.addEventListener("devicechange", () => {
  if (camOpen() && !cam.busy && !cam.stream) startCamera();          // plugged in while the window is open
});
// while the camera is open the keys belong to it, not to the reading behind it
document.addEventListener("keydown", (e) => {
  if (!camOpen()) return;
  e.stopImmediatePropagation();
  if (e.key === "Escape") closeCamera();
  else if ((e.key === " " || e.key === "Enter") && !["SELECT", "BUTTON"].includes(e.target.tagName)
           && !(e.key === " " && e.target.id === "camName")) { e.preventDefault(); takePhoto(); }
}, true);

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
      : `<bdi>${esc(r.ai_antibodies || r.ai_unsure ? r.computer_result : modelText(r.ai_label))}</bdi> <span class="muted">${pct(r.ai_confidence)}</span>`;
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
    ${act.n_base ? `Trained on ${act.n_base.toLocaleString("en")} samples` : ""}${act.n_lab ? ` + ${act.n_lab} lab gels` : ""}`;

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
    Shipped networks adapted to <b>${cd.n_lab}</b> lab gels (${cd.n_disagreements || 0} disagreements weighted ×3)`;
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
    <tr><td>Left to the reader (Unclear)</td><td>${o ? o.unclear ?? "–" : "–"}</td><td>${n.unclear ?? "–"}</td><td>${delta(o && o.unclear, n.unclear, false)}</td></tr>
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
