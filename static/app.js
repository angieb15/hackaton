/* Second Look – interpretation station front-end (no external libraries) */
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
let LABELS = {};
let queue = [];
let current = null;        // scan on screen
let mode = "first";        // first | second | expert | edit | result
let shownAt = 0;           // for measuring reading time
const trail = [];          // scans finished in this session, for "← Previous scan"
const sheetLine = (s) => s.sheet_id ? `Set ${s.sheet_id} · sample ${s.sheet_position} · ` : "";
const HEAVY = { G: "IgG", A: "IgA", M: "IgM" }, LIGHT = { K: "κ", L: "λ" };
// status -> [badge class, short text]
const STATUS = {
  pending: ["wait", "Open"], answered: ["mid", "To approve"], second: ["sec", "2nd reader"],
  expert: ["sec", "Expert"], done: ["yes", "Final"], retake: ["retake", "Repeat"],
};
const LOW_CONF = 0.9;      // below this the model's answer is flagged "low confidence"

/* ---------------- helpers ---------------- */
async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return r.json();
}
const post = (url, body) => api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
async function send(url, body) {          // POST that returns {ok, data} and shows server messages
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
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
const opInput = $("#operator");
opInput.value = localStorage.getItem("sl_operator") || "";
opInput.addEventListener("input", () => { localStorage.setItem("sl_operator", opInput.value.trim()); opInput.classList.remove("need"); updateLock(); });
function requireOperator() {
  if (opInput.value.trim()) return true;
  opInput.classList.add("need"); opInput.focus(); toast("Please enter the reader's name first");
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
    const q = await api(`/api/queue?me=${encodeURIComponent(opInput.value.trim())}`);
    const known = new Set(queue.map((x) => x.scan_id));
    const fresh = q.pending.filter((x) => !known.has(x.scan_id));
    queue = q.pending;
    renderQueue();
    $("#statEngine").textContent = q.model ? `model ${q.model_version}` : "rules";
    $("#tabDot").classList.toggle("hidden", !q.candidate_waiting);
    if (!current) {
      const next = queue.find((x) => x.status === "pending") || queue.find((x) => !x.mine);
      next ? openScan(next.scan_id) : show("stateEmpty");      // new scan opens by itself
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
  const tag = (s) => s.status === "pending" ? "" : `<span class="badge sec">${STATUS[s.status][1]}</span>`;
  const item = (s) => `
    <li data-id="${esc(s.scan_id)}" class="${current && current.scan_id === s.scan_id ? "active" : ""} ${s.mine ? "mine" : ""}"
        title="${s.mine ? "You already read this scan — another person has to do the second reading" : ""}">
      <div class="q-id">${s.sheet_id ? `<span class="q-pos">${esc(s.sheet_position)}</span>Sample ${esc(s.sheet_position)}` : esc(s.sample_id)} ${tag(s)}</div>
      <div class="q-t">${esc(s.scan_id)} · ${esc(s.scanned_at.slice(11, 16))}</div>
    </li>`;
  $("#queueList").innerHTML = groups.map((g) => g.key
    ? `<li class="q-group"><div class="q-sheet" data-sheet="${esc(g.key)}" title="View the whole sheet">▦ ${esc(g.key)}<span>${g.items.length} left</span></div><ol>${g.items.map(item).join("")}</ol></li>`
    : g.items.map(item).join("")).join("");
  $$("#queueList li[data-id]").forEach((li) => li.addEventListener("click", () => openScan(li.dataset.id)));
  $$("#queueList .q-sheet").forEach((h) => h.addEventListener("click", () => openSheet(h.dataset.sheet)));
}
async function refreshStats() {
  const s = await api("/api/stats");
  $("#statMatch").textContent = pct(s.match_rate);
}

/* ---------------- open a scan ---------------- */
async function openScan(id) {
  const s = await api(`/api/scan/${id}`);
  current = s;
  $("#sheetLine").textContent = sheetLine(s);
  $("#sheetBtn").classList.toggle("hidden", !s.sheet_id);
  setPrev($("#prevBtn"), s.scan_id);
  $("#scanId").textContent = s.scan_id;
  $("#sampleId").textContent = s.sample_id;
  $("#scanTime").textContent = `Scanned ${s.scanned_at}`;
  show("stateRead");
  if (loadImage.src !== `/images/${s.image_file}`) loadImage(`/images/${s.image_file}`);
  renderStrip(s);
  renderQueue();
  if (s.status === "pending") startForm("first");
  else if (s.status === "second" || s.status === "expert") startForm(s.status);
  else showResult(s);
}

async function renderStrip(s) {
  const el = $("#strip");
  if (!s.sheet_id) { el.classList.add("hidden"); return; }
  const sh = await api(`/api/sheet/${s.sheet_id}`);
  if (!current || current.sheet_id !== s.sheet_id) return;
  el.classList.remove("hidden");
  el.innerHTML = sh.samples.map((x) => {
    const [cls, txt] = STATUS[x.status] || ["", x.status];
    return `<button class="st-${cls}" data-id="${esc(x.scan_id)}" aria-current="${x.scan_id === current.scan_id}"
      title="Sample ${x.position}: ${txt}"><b>${x.position}</b><i>${txt}</i></button>`;
  }).join("");
  $$("#strip button").forEach((b) => b.onclick = () => openScan(b.dataset.id));
}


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
  $("#bandToggle").parentElement.classList.toggle("hidden", !b);
  if (b && $("#bandToggle").checked && !$("#annotToggle").checked) {
    band.style.left = b.x0 * 100 + "%"; band.style.width = (b.x1 - b.x0) * 100 + "%";
    band.style.top = b.y0 * 100 + "%"; band.style.height = (b.y1 - b.y0) * 100 + "%";
    band.classList.toggle("hidden", false);
  } else band.classList.toggle("hidden", true);
}
$("#bandToggle").onchange = () => setReveal(current);
$("#annotToggle").onchange = (e) => {
  if (!current || !current.annotated) return;
  $("#aiImg").src = e.target.checked ? current.annotated : `/images/${current.image_file}`;
  setReveal(current);
};
$("#humanImg").onclick = $("#aiImg").onclick = (e) => {
  $("#lightboxImg").src = e.target.src; $("#lightbox").classList.toggle("hidden", false);
};
$("#lightbox").onclick = () => $("#lightbox").classList.toggle("hidden", true);

/* ---------------- reading (first reader, second reader, expert, correction) ---------------- */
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
    second: "<b>Second reading.</b> Read the gel on your own: the first reading and the model are hidden. It must be a different person from the first reader.",
    expert: "<b>Expert reading.</b> The second reader also found this borderline. Your decision is the result.",
    edit: "<b>Correcting your reading.</b> Your first answer stays recorded, and a corrected reading goes to a second reader.",
  }[m];
  banner.innerHTML = txt || "";
  banner.classList.toggle("hidden", !txt);
  $("#retakeV").classList.toggle("hidden", m === "edit");
  $("#cancelWrap").classList.toggle("hidden", m !== "edit");
  $("#lockBtn").textContent = { first: "Confirm and show the computer's result", second: "Save second reading",
                                expert: "Save expert decision", edit: "Save corrected reading" }[m];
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
  if (abs.length > 1) tips.push("More than one antibody goes to a second reader — the model gives a single type.");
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
  if (!opInput.value.trim() && mode !== "edit") return "Enter the reader's name at the top.";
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
  const url = { first: "human", second: "second", expert: "second", edit: "edit-human" }[mode];
  const s = await send(`/api/scan/${current.scan_id}/${url}`, answerBody());
  if (!s) return;
  if (mode !== "edit") trail.push(s.scan_id);
  queue = queue.filter((q) => q.scan_id !== s.scan_id);
  renderQueue();
  if (s.status === "retake") { toast(`${s.sample_id}: repeat test`); return goNext(); }
  if (s.status === "expert") { toast("Borderline again — sent to an expert"); return goNext(); }
  current = s;
  showResult(s);
  renderStrip(s);
  if (mode === "second" || mode === "expert") toast("Saved — this is the final result");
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
  $("#cmpSample").textContent = s.sample_id;
  setPrev($("#prevBtn2"), s.scan_id);
  hide("#sheetBtn2", !s.sheet_id);

  // images: left = the scan as read, right = the same scan with the model's band marked
  $("#humanImg").src = `/images/${s.image_file}`;
  $("#annotToggle").checked = false;
  $("#aiImg").src = `/images/${s.image_file}`;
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

  // title
  let title;
  const reasons0 = (s.route || "").split(" | ").filter(Boolean);
  if (st === "retake") title = "Repeat test";
  else if (st === "done") title = `Final result: ${s.final_result || s.final_text}`;
  else if (reasons0.length) title = "A second reader is needed";
  else title = "Approve the result?";
  $("#resTitle").textContent = title;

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
    const second = Object.entries(s.ai_top3 || {}).find(([k]) => k !== s.ai_label);
    $("#modelConf").innerHTML = conf < LOW_CONF
      ? `<span class="low">Low confidence, ${pct(conf)}.</span>${second ? ` Second option: ${esc(labelText(second[0]))} (${pct(second[1])})` : ""}`
      : `Confidence ${pct(conf)}`;
  }

  // why a second reader is needed
  const reasons = (s.route || "").split(" | ").filter(Boolean);
  $("#routeTip").innerHTML = st === "answered" && reasons.length
    ? `<b>Needs a second reader:</b> ${reasons.map(esc).join(" · ")}` : st === "retake"
    ? "The sample or photo is not usable. It is not compared with the model and not used for training." : "";
  hide("#routeTip", !$("#routeTip").innerHTML);

  // who decided what (after the result is final)
  const rows = [];
  if (st === "done" || s.second_operator) {
    rows.push(["First reader", `${esc(s.operator)} — ${esc(s.human_result)}`]);
    if (hasModel) rows.push(["Model", esc(modelText(s.ai_label))]);
    if (s.second_operator) rows.push(["Second reader", `${esc(s.second_operator)} — ${esc(s.second_result)}`]);
    if (s.expert_operator) rows.push(["Expert", `${esc(s.expert_operator)} — ${esc(s.expert_result)}`]);
  }
  $("#finalTrail").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  hide("#finalTrail", !rows.length);

  // actions: one primary button per screen
  const canApprove = st === "answered" && !reasons.length;
  hide("#resApprove", !canApprove);
  hide("#resSecond", !(st === "answered" && reasons.length));
  hide("#resSecondAlt", !canApprove);
  hide("#reopenBtn", !(st === "retake" && !s.second_operator));
  hide("#nextBtn", st === "answered" || (st === "retake" && !s.second_operator));
  hide("#editBtn", !(["answered", "done"].includes(st) && !s.second_operator));

  // model details
  hide("#whyModel", !hasModel);
  if (hasModel) {
    const top = Object.entries(s.ai_top3 || {}).map(([k, v]) => `${esc(labelText(k))} ${pct(v)}`).join(" · ");
    $("#aiMeta").innerHTML = `
      <dt>Engine</dt><dd>${s.ai_source === "model" ? `model ${esc(s.ai_model_version || "")}` : "interpretation rules"}</dd>
      ${top ? `<dt>Top options</dt><dd>${top}</dd>` : ""}
      <dt>Rules say</dt><dd>${esc(labelText(s.ai_rule_label))}</dd>`;
    $("#aiReasons").innerHTML = (s.ai_reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
  }
}

$("#resApprove").onclick = async () => {
  const s = await send(`/api/scan/${current.scan_id}/approve`);
  if (s) { toast("Result approved and saved ✓"); goNext(); }
};
const toSecond = async () => {
  const s = await send(`/api/scan/${current.scan_id}/to-second`);
  if (s) { toast("Sent to a second reader — another person will read it blind"); goNext(); }
};
$("#resSecond").onclick = toSecond;
$("#resSecondAlt").onclick = toSecond;
$("#editBtn").onclick = () => {
  const s = current;
  const v = { no: "neg", yes: "pos", unclear: "unc" }[s.human_detected] || null;
  const list = (s.antibodies || []).map(([h, l]) => [h, l]);
  startForm("edit", { v, list, h: null, l: null, rare: s.human_rare === "yes", why: s.human_reason || null, issue: null });
};
$("#reopenBtn").onclick = async () => {
  const d = await send(`/api/scan/${current.scan_id}/reopen`);
  if (!d) return;
  toast(`${d.sample_id} is back in the queue`);
  await refreshQueue();
  openScan(d.scan_id);
};
$("#nextBtn").onclick = () => goNext();
function goNext() {
  current = null;
  setReveal(null);
  refreshQueue();
}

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
    ["Total scans", s.total, `${s.pending} not read · ${s.second || 0} at second reader · ${s.retake || 0} repeat`],
    ["Agreement reader ↔ model", pct(s.match_rate), `of ${s.answered} read · target 90%`],
    ["Model matched the final result", pct(s.correct_rate), "after approval / second reading"],
    ["Average reading time", s.avg_seconds ? `${s.avg_seconds} s` : "–", "from image shown to answer"],
  ].map(([l, v, sub]) => `<div class="kpi"><div class="k-l">${l}</div><div class="k-v">${v}</div><div class="k-s">${sub}</div></div>`).join("");
  renderHistory();
}
function renderHistory() {
  const q = $("#search").value.trim().toLowerCase(), f = $("#filter").value;
  const rows = historyRows.filter((r) =>
    (!q || [r.sample_id, r.scan_id, r.operator, r.second_operator, r.sheet_id].join(" ").toLowerCase().includes(q)) &&
    (!f || (f === "match" && r.auto_match === "yes") || (f === "mismatch" && r.auto_match === "no") ||
     (f === "pending" && r.status === "pending") || (f === "retake" && r.status === "retake") ||
     (f === "second" && ["second", "expert"].includes(r.status))));
  const hiddenTxt = '<span class="muted">Hidden until final</span>';
  $("#historyBody").innerHTML = rows.map((r) => {
    const blind = ["second", "expert"].includes(r.status);
    const [cls, txt] = STATUS[r.status] || ["", r.status];
    const first = r.status === "pending" ? "—" : blind ? hiddenTxt
      : `${esc(r.operator)}<div><bdi>${esc(r.human_result)}</bdi>${r.human_edited ? ' <span class="edited" title="Corrected after seeing the model">✎</span>' : ""}</div>`;
    const model = r.status === "pending" ? "—" : blind ? hiddenTxt : r.status === "retake" ? '<span class="muted">Not shown</span>'
      : `<bdi>${esc(modelText(r.ai_label))}</bdi> <span class="muted">${pct(r.ai_confidence)}</span>`;
    const second = r.second_operator ? `${esc(r.second_operator)}<div><bdi>${esc(r.second_result)}</bdi></div>` +
      (r.expert_operator ? `<div class="muted small">Expert ${esc(r.expert_operator)}: ${esc(r.expert_result)}</div>` : "") : "—";
    return `<tr data-id="${esc(r.scan_id)}" style="cursor:pointer">
      <td>${r.sheet_id ? `${esc(r.sheet_id)} · <b>${esc(r.sheet_position)}</b>` : `<b>${esc(r.sample_id)}</b>`}<div class="muted small">${esc(r.scan_id)}</div></td>
      <td>${esc(r.scanned_at)}</td><td>${first}</td><td>${model}</td><td>${second}</td>
      <td>${["done", "retake"].includes(r.status) ? `<b><bdi>${esc(r.final_text)}</bdi></b>` : "—"}</td>
      <td><span class="badge ${cls}">${txt}</span></td>
    </tr>`;
  }).join("") || `<tr><td colspan="7" class="muted">No data yet</td></tr>`;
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
  const st = STATUS;
  $("#sheetGrid").style.gridTemplateColumns = `repeat(${Math.min(+sh.layout.split("x")[1], 5)}, 1fr)`;
  $("#sheetGrid").innerHTML = sh.samples.map((x) => {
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


/* ---------------- init ---------------- */
(async () => {
  LABELS = await api("/api/labels");
  const st = await api("/api/settings");
  $("#inputMode").value = st.input_mode;
  await refreshQueue();
  setInterval(refreshQueue, 2500);
})();
