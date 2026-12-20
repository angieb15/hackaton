/* Second Look – interpretation station front-end (no external libraries) */
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
let LABELS = {};
let queue = [];
let current = null;        // scan being read
let shownAt = 0;           // for measuring reading time
let choice = { h: null, l: null, special: null };
let verdictSel = null;
let editMode = false;       // chooser used to correct a reading after the reveal
const trail = [];           // scans finished in this session, for "← Previous scan"
const sheetLine = (s) => s.sheet_id ? `Set ${s.sheet_id} · sample ${s.sheet_position} · ` : "";
const LATIN = new Set(["G-K","G-L","A-K","A-L","M-K","M-L"]);

/* ---------------- helpers ---------------- */
async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return r.json();
}
function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), 2600);
}
const labelText = (l) => LABELS[l] || l || "—";
const pct = (v) => (v === null || v === undefined || v === "") ? "–" : Math.round(v * 100) + "%";
function esc(s) { return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function setResult(el, label, extra) {
  el.textContent = labelText(label) + (extra ? ` · ${extra}` : "");
  el.classList.toggle("he", !LATIN.has(label));
}
function show(state) {
  ["stateEmpty", "stateRead", "stateCompare"].forEach((id) => $("#" + id).classList.toggle("hidden", id !== state));
}

/* ---------------- operator ---------------- */
const opInput = $("#operator");
opInput.value = localStorage.getItem("sl_operator") || "";
opInput.addEventListener("input", () => { localStorage.setItem("sl_operator", opInput.value.trim()); opInput.classList.remove("need"); });
function requireOperator() {
  if (opInput.value.trim()) return true;
  opInput.classList.add("need"); opInput.focus(); toast("Please enter the interpreter's name first");
  return false;
}

/* ---------------- tabs ---------------- */
$$(".tab").forEach((b) => b.addEventListener("click", () => {
  $$(".tab").forEach((x) => x.classList.toggle("active", x === b));
  ["read", "history", "model"].forEach((v) => $("#view-" + v).classList.toggle("hidden", b.dataset.view !== v));
  if (b.dataset.view === "history") loadHistory();
  if (b.dataset.view === "model") loadModel();
}));

/* ---------------- queue + polling ---------------- */
async function refreshQueue() {
  try {
    const q = await api("/api/queue");
    const known = new Set(queue.map((x) => x.scan_id));
    const fresh = q.pending.filter((x) => !known.has(x.scan_id));
    queue = q.pending;
    renderQueue();
    $("#statEngine").textContent = q.model ? `model ${q.model_version}` : "rules";
    $("#tabDot").classList.toggle("hidden", !q.candidate_waiting);
    const idle = !current && $("#stateCompare").classList.contains("hidden");
    if (idle) {
      queue.length ? openScan(queue[0].scan_id) : show("stateEmpty");   // new scan opens by itself
    } else if (fresh.length && refreshQueue.ready) {
      toast(`New scan received: ${fresh[0].sample_id}`);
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
  const item = (s) => `
    <li data-id="${esc(s.scan_id)}" class="${current && current.scan_id === s.scan_id ? "active" : ""}">
      <div class="q-id">${s.sheet_id ? `<span class="q-pos">${esc(s.sheet_position)}</span>Sample ${esc(s.sheet_position)}` : esc(s.sample_id)}</div>
      <div class="q-t">${esc(s.scan_id)} · ${esc(s.scanned_at.slice(11, 16))}</div>
    </li>`;
  $("#queueList").innerHTML = groups.map((g) => g.key
    ? `<li class="q-group"><div class="q-sheet" data-sheet="${esc(g.key)}" title="View the whole sheet">▦ ${esc(g.key)}<span>${g.items.length} left</span></div><ol>${g.items.map(item).join("")}</ol></li>`
    : g.items.map(item).join("")).join("");
  $$("#queueList li[data-id]").forEach((li) => li.addEventListener("click", () => openScan(li.dataset.id)));
  $$("#queueList .q-sheet").forEach((h) => h.addEventListener("click", () => openSheet(h.dataset.sheet)));
  $$("#queueList li").forEach((li) => li.addEventListener("click", () => openScan(li.dataset.id)));
}
async function refreshStats() {
  const s = await api("/api/stats");
  $("#statMatch").textContent = pct(s.match_rate);
}

/* ---------------- open a scan ---------------- */
async function openScan(id) {
  const s = await api(`/api/scan/${id}`);
  if (s.human_label) { showCompare(s); return; }
  current = s;
  $("#sheetLine").textContent = sheetLine(s);
  $("#sheetBtn").classList.toggle("hidden", !s.sheet_id);
  setPrev($("#prevBtn"), s.scan_id);
  $("#scanId").textContent = s.scan_id;
  $("#sampleId").textContent = s.sample_id;
  $("#scanTime").textContent = `Scanned ${s.scanned_at}`;
  show("stateRead");
  loadImage(`/images/${s.image_file}`);
  shownAt = Date.now();
  renderQueue();
}

/* ---------------- zoom / pan viewer ---------------- */
const viewer = $("#viewer"), img = $("#gelImg"), guide = $("#guide");
const V = { s: 1, x: 0, y: 0, fit: 1 };
function applyT() {
  img.style.transform = `translate(${V.x}px,${V.y}px) scale(${V.s})`;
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
function loadImage(src) { img.onload = fit; img.src = src; resetFilters(); }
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
  if ($("#stateRead").classList.contains("hidden") || !$("#chooseDlg").classList.contains("hidden") || !$("#sheetDlg").classList.contains("hidden")) return;
  if (["INPUT", "SELECT"].includes(document.activeElement.tagName)) return;
  if (e.key === "+" || e.key === "=") $("#zoomIn").click();
  if (e.key === "-") $("#zoomOut").click();
  if (e.key === "0") fit();
});

/* ---------------- human answer ---------------- */
$("#btnYes").onclick = () => { if (requireOperator()) openChoose(); };
$("#btnNo").onclick = () => { if (requireOperator()) submitHuman("no"); };
$("#btnUnclear").onclick = () => { if (requireOperator()) submitHuman("unclear"); };
$("#btnRetake").onclick = () => { if (requireOperator()) submitHuman("retake"); };

function openChoose(edit = false) {
  editMode = edit;
  $("#chooseTitle").textContent = edit ? "Correct your reading" : "Choose the combination you identified";
  $("#editOnly").classList.toggle("hidden", !edit);
  choice = { h: null, l: null, special: null };
  $$(".opt").forEach((o) => o.classList.remove("sel"));
  $("#otherText").value = ""; $(".other").open = false;
  updateChoice();
  $("#chooseDlg").classList.remove("hidden");
}
function closeChoose() { $("#chooseDlg").classList.add("hidden"); }
$("#chooseClose").onclick = closeChoose;
$("#chooseDlg").addEventListener("click", (e) => { if (e.target.id === "chooseDlg") closeChoose(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeChoose(); });
$$("#heavyOpts .opt").forEach((b) => b.onclick = () => { choice.h = b.dataset.h; choice.special = null; updateChoice(); });
$$("#lightOpts .opt").forEach((b) => b.onclick = () => { choice.l = b.dataset.l; choice.special = null; updateChoice(); });
$$("[data-special]").forEach((b) => b.onclick = () => { choice = { h: null, l: null, special: b.dataset.special }; updateChoice(); });
function choiceLabel() {
  if (choice.special) return choice.special;
  if (!choice.h || !choice.l) return null;
  return choice.h === "free" ? `free-${choice.l}` : `${choice.h}-${choice.l}`;
}
function updateChoice() {
  $$("#heavyOpts .opt").forEach((o) => o.classList.toggle("sel", o.dataset.h === choice.h));
  $$("#lightOpts .opt").forEach((o) => o.classList.toggle("sel", o.dataset.l === choice.l));
  $$("[data-special]").forEach((o) => o.classList.toggle("sel", o.dataset.special === choice.special));
  const l = choiceLabel();
  $("#choicePreview").textContent = l ? labelText(l) : "—";
  $("#confirmChoice").disabled = !l;
}
$("#confirmChoice").onclick = () => {
  const l = choiceLabel(); if (!l) return;
  closeChoose();
  editMode ? submitEdit(l) : submitHuman("yes", l);
};
async function submitEdit(label) {
  const detected = { negative: "no", review: "unclear" }[label] || "yes";
  const s = await post(`/api/scan/${compareScan.scan_id}/edit-human`,
    { detected, label, other_text: $("#otherText").value.trim() });
  toast(s.human_edited ? `Reading changed to ${labelText(s.human_label)} — first answer kept` : "Reading restored to your first answer");
  showCompare(s);
}
$("#editReading").onclick = () => openChoose(true);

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

async function submitHuman(detected, label = "") {
  if (!current) return;
  const body = {
    detected, label, operator: opInput.value.trim(), other_text: $("#otherText").value.trim(),
    seconds: Math.round((Date.now() - shownAt) / 1000),
  };
  const s = await api(`/api/scan/${current.scan_id}/human`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  current = null;
  trail.push(s.scan_id);
  queue = queue.filter((q) => q.scan_id !== s.scan_id);
  renderQueue();
  if (s.status === "retake") {                 // unusable image: no comparison, go to the next scan
    toast(`${s.sample_id}: marked for photo retake`);
    show("stateEmpty");
    refreshQueue();
    return;
  }
  showCompare(s);
}

/* ---------------- compare (left = human, right = computer) ---------------- */
let compareScan = null;
function showCompare(s) {
  compareScan = s; current = null;
  show("stateCompare");
  $("#cmpScanId").textContent = s.scan_id;
  $("#cmpSheetLine").textContent = sheetLine(s);
  setPrev($("#prevBtn2"), s.scan_id);
  $("#sheetBtn2").classList.toggle("hidden", !s.sheet_id);
  const retake = s.status === "retake";
  $("#retakeCard").classList.toggle("hidden", !retake);
  $("#verdictCard").classList.toggle("hidden", retake);
  $("#editReading").classList.toggle("hidden", retake);
  $("#saveVerdict").textContent = s.status === "done" ? "Save changes" : "Save and go to next scan";
  $("#cmpSample").textContent = s.sample_id;

  setResult($("#humanResult"), s.human_label, s.human_other_text);
  $("#humanMeta").innerHTML = `
    <dt>Interpreter</dt><dd>${esc(s.operator || "—")}</dd>
    <dt>Answer</dt><dd>${{ yes: "Positive", no: "Negative", unclear: "Unclear", retake: "Photo retake needed" }[s.human_detected] || "—"}</dd>
    <dt>Time</dt><dd>${esc(s.human_at)}</dd>
    ${s.human_edited ? `<dt>Edited</dt><dd class="edited">after the reveal — first answer: ${esc(s.human_first_text)}</dd>` : ""}`;
  $("#humanImg").src = `/images/${s.image_file}`;

  setResult($("#aiResult"), s.ai_label);
  const conf = parseFloat(s.ai_confidence) || 0;
  $("#confFill").style.width = "0";
  requestAnimationFrame(() => setTimeout(() => $("#confFill").style.width = Math.round(conf * 100) + "%", 30));
  $("#confText").textContent = `Confidence ${pct(conf)}`;
  const top = Object.entries(s.ai_top3 || {}).map(([k, v]) => `${esc(labelText(k))} ${pct(v)}`).join(" · ");
  $("#aiMeta").innerHTML = `
    <dt>Engine</dt><dd>${s.ai_source === "model" ? `model ${esc(s.ai_model_version || "")}` : "interpretation rules"}</dd>
    ${top ? `<dt>Top options</dt><dd>${top}</dd>` : ""}
    <dt>Rules say</dt><dd>${esc(labelText(s.ai_rule_label))}</dd>
    <dt>Saved</dt><dd>${esc(s.scanned_at)}</dd>`;
  $("#aiReasons").innerHTML = (s.ai_reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
  $("#aiImg").src = s.annotated;

  const mb = $("#matchBadge");
  if (s.status === "retake") { mb.className = "match-badge partial"; mb.textContent = "📷 Photo retake requested — not compared"; }
  else if (s.auto_match === "yes") { mb.className = "match-badge yes"; mb.textContent = "✓ Full match"; }
  else if (s.ai_label === "review" || s.human_label === "review") { mb.className = "match-badge partial"; mb.textContent = "⚠ One side sent it for review"; }
  else { mb.className = "match-badge no"; mb.textContent = "✗ Mismatch — second reading recommended"; }

  const sel = $("#finalLabel");
  sel.innerHTML = Object.keys(LABELS).map((k) => `<option value="${k}">${esc(LABELS[k])}</option>`).join("");
  sel.value = s.final_label || s.human_label;
  $("#notes").value = s.notes || "";
  verdictSel = s.verdict || (s.auto_match === "yes" ? "correct" : null);
  markVerdict();
}
function markVerdict() {
  $$(".pill").forEach((p) => p.classList.toggle("sel", p.dataset.verdict === verdictSel));
  $("#saveVerdict").disabled = !verdictSel;
}
$$(".pill").forEach((p) => p.onclick = () => {
  verdictSel = p.dataset.verdict;
  if (verdictSel === "correct" && compareScan) $("#finalLabel").value = compareScan.ai_label;
  markVerdict();
});
$("#humanImg").onclick = $("#aiImg").onclick = (e) => {
  $("#lightboxImg").src = e.target.src; $("#lightbox").classList.remove("hidden");
};
$("#lightbox").onclick = () => $("#lightbox").classList.add("hidden");
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#lightbox").classList.add("hidden"); });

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
$("#saveVerdict").onclick = async () => {
  await api(`/api/scan/${compareScan.scan_id}/verdict`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ verdict: verdictSel, final_label: $("#finalLabel").value, notes: $("#notes").value }),
  });
  toast(compareScan.status === "done" ? "Changes saved ✓" : "Saved to the records file ✓");
  if (!trail.includes(compareScan.scan_id)) trail.push(compareScan.scan_id);
  compareScan = null; current = null;
  show("stateEmpty");
  refreshQueue();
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
  if (!current && res.length && $("#stateCompare").classList.contains("hidden")) openScan(res[0].scan_id);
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
    ["Total scans", s.total, `${s.pending} pending · ${s.retake || 0} retake needed`],
    ["Agreement human ↔ computer", pct(s.match_rate), `of ${s.answered} interpreted · target 90%`],
    ["Computer correct (judged)", pct(s.correct_rate), "as marked by the interpreter"],
    ["Average reading time", s.avg_seconds ? `${s.avg_seconds} s` : "–", "from image shown to answer"],
  ].map(([l, v, sub]) => `<div class="kpi"><div class="k-l">${l}</div><div class="k-v">${v}</div><div class="k-s">${sub}</div></div>`).join("");
  renderHistory();
}
function renderHistory() {
  const q = $("#search").value.trim().toLowerCase(), f = $("#filter").value;
  const rows = historyRows.filter((r) =>
    (!q || [r.sample_id, r.scan_id, r.operator, r.sheet_id].join(" ").toLowerCase().includes(q)) &&
    (!f || (f === "match" && r.auto_match === "yes") || (f === "mismatch" && r.auto_match === "no") || (f === "pending" && r.status === "pending") || (f === "retake" && r.status === "retake")));
  const vt = { correct: "Correct", incorrect: "Incorrect", unsure: "Unsure" };
  $("#historyBody").innerHTML = rows.map((r) => `
    <tr data-id="${esc(r.scan_id)}" style="cursor:pointer">
      <td>${esc(r.scan_id)}</td><td>${r.sheet_id ? `${esc(r.sheet_id)} · <b>${esc(r.sheet_position)}</b>` : "—"}</td><td><b>${esc(r.sample_id)}</b></td><td>${esc(r.scanned_at)}</td><td>${esc(r.operator || "—")}</td>
      <td>${r.status === "retake" ? '<span class="badge retake">Retake needed</span>' : r.human_label ? `<bdi>${esc(labelText(r.human_label))}</bdi>${r.human_edited ? ' <span class="edited" title="Changed after the reveal">✎</span>' : ""}` : '<span class="badge wait">Pending</span>'}</td>
      <td>${r.ai_label ? `<bdi>${esc(labelText(r.ai_label))}</bdi>` : '<span class="muted">Hidden</span>'}</td>
      <td>${r.ai_confidence ? pct(r.ai_confidence) : "—"}</td>
      <td>${r.auto_match ? `<span class="badge ${r.auto_match}">${r.auto_match === "yes" ? "Match" : "Mismatch"}</span>` : "—"}</td>
      <td>${esc(vt[r.verdict] || "—")}</td>
      <td>${esc(r.final_text || "—")}</td>
    </tr>`).join("") || `<tr><td colspan="11" class="muted">No data yet</td></tr>`;
  $$("#historyBody tr[data-id]").forEach((tr) => tr.onclick = () => {
    $$(".tab")[0].click(); openScan(tr.dataset.id);
  });
}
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
const post = (url, body) => api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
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

/* ---------------- input mode (scanner sends sheets of 9 or single gels) ---------------- */
$("#inputMode").onchange = async (e) => {
  await post("/api/settings", { input_mode: e.target.value });
  toast(e.target.value === "sheet" ? "New scans are treated as sheets of 9 samples" : "New scans are treated as single gels");
};

/* ---------------- whole sheet ---------------- */
let sheetOpen = null;
async function openSheet(id, highlight) {
  const sh = await api(`/api/sheet/${id}`);
  sheetOpen = sh;
  $("#sheetTitle").textContent = id;
  $("#sheetImg").src = `/sheets/${id}/preview.png?hl=${highlight || ""}&t=${Date.now()}`;
  const st = { pending: ["wait", "Pending"], answered: ["mid", "Read"], done: ["yes", "Done"], retake: ["retake", "Retake"] };
  $("#sheetGrid").style.gridTemplateColumns = `repeat(${Math.min(+sh.layout.split("x")[1], 5)}, 1fr)`;
  $("#sheetGrid").innerHTML = sh.samples.map((x) => {
    const [cls, txt] = st[x.status] || ["", x.status];
    return `<button class="cell ${x.position === highlight ? "here" : ""}" data-id="${esc(x.scan_id)}">
      <b>${x.position}</b><span class="badge ${cls}">${txt}</span>
      <small>${x.status === "pending" ? "&nbsp;" : esc(x.human_text)}</small></button>`;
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
$("#sheetBtn2").onclick = () => compareScan && openSheet(compareScan.sheet_id, +compareScan.sheet_position);
$("#resplitBtn").onclick = async () => {
  if (!sheetOpen) return;
  const r = await fetch(`/api/sheet/${sheetOpen.sheet_id}/resplit`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ layout: $("#layoutSel").value }) });
  const d = await r.json();
  if (!r.ok) { toast(d.error || "Re-cut failed"); return; }
  toast(`Sheet re-cut into ${d.samples.length} samples`);
  current = null;
  await refreshQueue();
  if (d.samples.length) openScan(d.samples[0].scan_id);
  openSheet(sheetOpen.sheet_id, 1);
};

/* ---------------- undo retake ---------------- */
$("#reopenBtn").onclick = async () => {
  const r = await fetch(`/api/scan/${compareScan.scan_id}/reopen`, { method: "POST" });
  const d = await r.json();
  if (!r.ok) { toast(d.error || "Could not undo"); return; }
  toast(`${d.sample_id} is back in the queue`);
  compareScan = null;
  await refreshQueue();
  openScan(d.scan_id);
};

/* ---------------- init ---------------- */
(async () => {
  LABELS = await api("/api/labels");
  const st = await api("/api/settings");
  $("#inputMode").value = st.input_mode;
  await refreshQueue();
  setInterval(refreshQueue, 2500);
})();
