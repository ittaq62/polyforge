// Polyforge - web UI
import { Viewer } from "/static/viewer.js";

const $ = (id) => document.getElementById(id);
const el = (tag, attrs = {}, ...children) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children) if (c != null) e.append(c);
  return e;
};

async function api(path, opts = {}) {
  const init = { method: opts.method || "GET", headers: {} };
  if (opts.body instanceof FormData) init.body = opts.body;
  else if (opts.body !== undefined) { init.body = JSON.stringify(opts.body); init.headers["Content-Type"] = "application/json"; }
  const r = await fetch(path, init);
  let data = null;
  try { data = await r.json(); } catch { /* empty */ }
  if (!r.ok) throw new Error((data && data.detail) || `Erreur ${r.status}`);
  return data;
}

let toastTimer = null;
function toast(msg, kind = "") {
  const t = $("toast");
  t.textContent = msg;
  t.className = "toast " + kind;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add("hidden"), kind === "err" ? 9000 : 5000);
}

const STATUS_LABEL = { concept: "Images", modeling: "3D en cours", ready: "Prêt", error: "Erreur" };
const EXAMPLES = [
  "Un coffre au trésor en bois et fer forgé rempli de pièces d'or",
  "Un chevalier en armure de plaques avec une cape rouge",
  "Une épée elfique en argent avec des gravures bleues lumineuses",
  "Un petit robot explorateur rouillé à chenilles",
  "Une potion magique violette dans une fiole en verre",
  "Un champignon géant de forêt enchantée",
  "Une voiture de course rétro des années 60, bleue",
  "Un dragon cracheur de feu aux écailles vertes",
];

const state = {
  presets: null,
  style: "auto",
  quality: "standard",
  smooth: "auto",       // surface smoothing for new models: auto (from the kind of object) or a fixed level
  assets: [],
  selected: null,       // full asset object
  selectedVariant: null,
  view: "viewer",       // viewer | variants
  tracked: new Map(),   // job id -> {kind, assetId}
  overlayJob: null,
  loadedModelUrl: null,
  imageFile: null,
  libSearch: "",
};

const viewer = new Viewer($("viewer"));
viewer.onStats = (s) => { $("viewerStats").textContent = s; };
viewer.onAnimations = (names, current = 0, skinned = false) => {
  const bar = $("animBar"), sel = $("animSelect");
  sel.innerHTML = "";
  const labels = Object.fromEntries((state.presets.animations || []).map((x) => [x.id, x.label]));
  names.forEach((n, i) => sel.append(el("option", { value: i, text: labels[n] ? `${labels[n]} (${n})` : n })));
  sel.value = String(current);
  sel.classList.toggle("hidden", names.length === 0);
  $("animPlay").classList.toggle("hidden", names.length === 0);
  bar.classList.toggle("hidden", names.length === 0 && !skinned);
};
$("animSkel").addEventListener("click", () => { $("animSkel").classList.toggle("on", viewer.toggleSkeleton()); });
$("animSelect").addEventListener("change", (e) => viewer.playAnimation(+e.target.value));
$("animPlay").addEventListener("click", () => { $("animPlay").innerHTML = viewer.togglePause() ? "&#9654;" : "&#10073;&#10073;"; });

// ================================================================ presets / controls
function buildSegmented(container, current, onPick) {
  container.innerHTML = "";
  for (const [key, q] of Object.entries(state.presets.quality)) {
    const b = el("button", { type: "button", "data-q": key, class: key === current ? "active" : "" }, q.label, el("small", { text: q.eta }));
    b.addEventListener("click", () => onPick(key));
    container.append(b);
  }
}
function setQuality(q) {
  state.quality = q;
  for (const id of ["qualitySeg", "qualitySegImg", "qualitySegVar", "qualitySegKit"]) {
    for (const b of $(id).querySelectorAll("button")) b.classList.toggle("active", b.dataset.q === q);
  }
}

// null = let the studio choose from the kind of object
const smoothParam = () => (state.smooth && state.smooth !== "auto" ? state.smooth : null);

async function loadPresets() {
  state.presets = await api("/api/presets");
  state.quality = state.presets.default_quality;
  const chips = $("styleChips");
  for (const [key, label] of Object.entries(state.presets.styles)) {
    const c = el("button", { type: "button", class: "chip" + (key === state.style ? " active" : ""), text: label });
    c.addEventListener("click", () => {
      state.style = key;
      chips.querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
      c.classList.add("active");
    });
    chips.append(c);
  }
  for (const id of ["qualitySeg", "qualitySegImg", "qualitySegVar", "qualitySegKit"]) buildSegmented($(id), state.quality, setQuality);
  const levels = state.presets.smooth || {};
  for (const sel of document.querySelectorAll(".smooth-select")) {
    sel.append(el("option", { value: "auto", text: "Auto (selon l'objet)" }));
    for (const [key, label] of Object.entries(levels)) sel.append(el("option", { value: key, text: label }));
    sel.value = state.smooth;
    sel.addEventListener("change", () => {
      state.smooth = sel.value;
      document.querySelectorAll(".smooth-select").forEach((x) => { x.value = state.smooth; });
    });
  }
  for (const [key, label] of Object.entries(levels)) $("smoothLevel").append(el("option", { value: key, text: label }));
  $("smoothLevel").value = "medium";
  const ks = $("kitStyle");
  for (const [key, label] of Object.entries(state.presets.styles)) ks.append(el("option", { value: key, text: label }));
  const target = $("exportTarget");
  for (const [key, label] of Object.entries(state.presets.exports)) target.append(el("option", { value: key, text: label }));
  const lastTarget = localStorage.getItem("polyforge.exportTarget");
  if (lastTarget && state.presets.exports[lastTarget]) target.value = lastTarget;
  const syncTarget = () => $("printSizeField").classList.toggle("hidden", target.value !== "print");
  target.addEventListener("change", () => { localStorage.setItem("polyforge.exportTarget", target.value); syncTarget(); });
  syncTarget();
  $("btnExport").addEventListener("click", () => doExport(target.value));
  const anims = $("animChecks");
  anims.innerHTML = "";
  for (const a of state.presets.animations || []) {
    anims.append(el("label", {}, el("input", { type: "checkbox", value: a.id, checked: a.default ? true : null }), a.label));
  }
  if (!(state.presets.animations || []).length) anims.append(el("span", { class: "muted", text: "Bibliothèque d'animations non installée." }));
  const ex = $("examples");
  for (const t of EXAMPLES) {
    const b = el("button", { type: "button", text: t });
    b.addEventListener("click", () => { $("prompt").value = t; $("prompt").focus(); });
    ex.append(b);
  }
}

// tabs
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  $("pane-text").classList.toggle("hidden", t.dataset.tab !== "text");
  $("pane-image").classList.toggle("hidden", t.dataset.tab !== "image");
  $("pane-kit").classList.toggle("hidden", t.dataset.tab !== "kit");
}));

// ================================================================ jobs
function track(job, kind) {
  state.tracked.set(job.id, { kind, assetId: job.asset_id });
  state.overlayJob = job.id;
  showOverlay(job);
}

function showOverlay(job) {
  $("jobOverlay").classList.remove("hidden");
  $("jobTitle").textContent = job.title || "Génération";
  updateOverlay(job);
}

function fmtTime(s) {
  s = Math.round(s || 0);
  return s >= 60 ? `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s` : `${s} s`;
}

function updateOverlay(job) {
  const pct = Math.round((job.progress || 0) * 100);
  $("jobBar").style.width = pct + "%";
  $("jobPct").textContent = pct + " %";
  let stage = job.stage || "";
  if (job.status === "queued") stage = `En file d'attente (position ${job.queue_position || "?"})`;
  $("jobStage").textContent = stage;
  $("jobTime").textContent = job.started ? fmtTime(job.elapsed) : "";
  if (job.logs) {
    const pre = $("jobLogs");
    const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 10;
    pre.textContent = job.logs.join("\n");
    if (atBottom) pre.scrollTop = pre.scrollHeight;
  }
}

$("jobLogsBtn").addEventListener("click", () => $("jobLogs").classList.toggle("hidden"));
$("jobCancel").addEventListener("click", async () => {
  if (!state.overlayJob) return;
  try { await api(`/api/jobs/${state.overlayJob}/cancel`, { method: "POST" }); toast("Annulation demandée"); }
  catch (e) { toast(e.message, "err"); }
});

async function onJobFinished(job, info) {
  state.tracked.delete(job.id);
  if (state.overlayJob === job.id) {
    state.overlayJob = null;
    $("jobOverlay").classList.add("hidden");
  }
  await refreshLibrary();
  if (job.status === "error") { toast("Échec : " + (job.error || "erreur inconnue"), "err"); }
  if (job.status === "cancelled") { toast("Tâche annulée"); }
  const aid = job.asset_id || info.assetId;
  if (job.status !== "done") { if (aid && state.selected?.id === aid) await selectAsset(aid, { keepView: true }); return; }
  if (info.kind === "concept") {
    await selectAsset(aid, { view: "variants" });
  } else if (["model", "create", "image_to_3d", "retexture", "rig", "kit", "kit_layout", "smooth"].includes(info.kind)) {
    await selectAsset(aid, { view: "viewer", forceReload: true });
    toast(info.kind === "rig" ? "Personnage rigué et animé !" : info.kind === "kit" ? "Kit de décor prêt !"
      : info.kind === "kit_layout" ? "Nouvelle disposition prête" : info.kind === "smooth" ? "Surface lissée !"
      : "Modèle 3D prêt !", "ok");
  } else if (info.kind === "export") {
    if (state.selected?.id === aid) await selectAsset(aid, { keepView: true });
    const files = job.result?.export?.files || [];
    toast(`Export terminé (${files.length} fichier${files.length > 1 ? "s" : ""})`, "ok");
  } else if (info.kind === "lod") {
    if (state.selected?.id === aid) await selectAsset(aid, { keepView: true });
    toast("Version optimisée prête", "ok");
  }
}

let lastJobSig = "";
async function poll() {
  try {
    const st = await api("/api/status");
    const w = st.worker || {};
    const pill = $("gpuPill");
    const busy = st.jobs.some((j) => j.status === "running" && j.lane === "gpu");
    const map = { ready: "prêt", busy: "en calcul", starting: "chargement", stopped: "en veille", error: "erreur" };
    pill.textContent = "GPU : " + (busy ? "en calcul" : (map[w.state] || w.state));
    pill.className = "pill " + (busy ? "busy" : w.state === "error" ? "error" : w.state === "ready" || w.state === "stopped" ? "ready" : "busy");
    const queued = st.jobs.filter((j) => j.status === "queued").length;
    $("queueInfo").textContent = queued ? `${queued} en attente` : "";
    const ENGINE_NAMES = { trellis: "TRELLIS.2", texturing: "texturage", klein: "FLUX.2 klein", birefnet: "BiRefNet", blender: "Blender" };
    const missing = Object.entries(st.engines).filter(([, ok]) => !ok).map(([k]) => ENGINE_NAMES[k] || k);
    if (missing.length) {
      $("queueInfo").textContent = "Pas encore installé : " + missing.join(", ");
      $("queueInfo").title = "Lance Installer.bat (ou attends la fin du téléchargement) pour activer ces moteurs.";
    }
    // pick up jobs started elsewhere (CLI, MCP) to refresh the library when they end
    const sig = st.jobs.map((j) => j.id + j.status).join(",");
    if (sig !== lastJobSig) {
      if (lastJobSig) refreshLibrary();
      lastJobSig = sig;
    }
  } catch { $("gpuPill").textContent = "Serveur injoignable"; $("gpuPill").className = "pill error"; }

  for (const [id, info] of [...state.tracked]) {
    try {
      const job = await api(`/api/jobs/${id}?logs=${id === state.overlayJob ? 1 : 0}`);
      if (job.asset_id && !info.assetId) {
        info.assetId = job.asset_id;
        refreshLibrary();
      }
      if (id === state.overlayJob) updateOverlay(job);
      if (["done", "error", "cancelled"].includes(job.status)) await onJobFinished(job, info);
    } catch { state.tracked.delete(id); }
  }
  setTimeout(poll, 900);
}

// ================================================================ create
$("btnConcept").addEventListener("click", async () => {
  const prompt = $("prompt").value.trim();
  if (!prompt) { toast("Décris d'abord ce que tu veux créer", "err"); $("prompt").focus(); return; }
  try {
    const job = await api("/api/concept", { method: "POST", body: {
      prompt, style: state.style, variants: +$("variants").value, pose: $("pose").value,
      seed: $("seed").value ? +$("seed").value : null, enhance: $("enhance").checked,
      overrides: $("sizeM").value ? { size_m: +$("sizeM").value } : null,
    } });
    track(job, "concept");
  } catch (e) { toast(e.message, "err"); }
});

$("btnDirect").addEventListener("click", async () => {
  const prompt = $("prompt").value.trim();
  if (!prompt) { toast("Décris d'abord ce que tu veux créer", "err"); return; }
  try {
    const job = await api("/api/create", { method: "POST", body: {
      prompt, style: state.style, quality: state.quality, variants: Math.min(4, +$("variants").value),
      pose: $("pose").value, seed: $("seed").value ? +$("seed").value : null, enhance: $("enhance").checked,
      size_m: $("sizeM").value ? +$("sizeM").value : null, smooth: smoothParam(),
    } });
    track(job, "create");
  } catch (e) { toast(e.message, "err"); }
});

// scene kit tab
$("btnKit").addEventListener("click", async () => {
  const prompt = $("kitPrompt").value.trim();
  if (!prompt) { toast("Décris d'abord la scène", "err"); $("kitPrompt").focus(); return; }
  try {
    const job = await api("/api/kit", { method: "POST", body: {
      prompt, style: $("kitStyle").value, quality: state.quality, count: +$("kitCount").value, smooth: smoothParam() } });
    track(job, "kit");
  } catch (e) { toast(e.message, "err"); }
});

// image tab
const drop = $("drop");
function setImageFile(f) {
  if (!f) return;
  state.imageFile = f;
  const img = $("dropPreview");
  img.src = URL.createObjectURL(f);
  img.hidden = false;
  $("dropText").hidden = true;
  $("btnImage").disabled = false;
  if (!$("imgName").value) $("imgName").value = f.name.replace(/\.[^.]+$/, "").slice(0, 60);
}
$("file").addEventListener("change", (e) => setImageFile(e.target.files[0]));
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("drag"); setImageFile(e.dataTransfer.files[0]); });
$("btnImage").addEventListener("click", async () => {
  if (!state.imageFile) return;
  const fd = new FormData();
  fd.append("file", state.imageFile);
  fd.append("name", $("imgName").value || "Image importée");
  fd.append("prompt", $("imgPrompt").value || "");
  fd.append("cleanup", $("imgCleanup").checked);
  fd.append("quality", state.quality);
  fd.append("size_m", $("imgSize").value || "1");
  fd.append("humanoid", $("imgHumanoid").checked);
  if (smoothParam()) fd.append("smooth", smoothParam());
  try { track(await api("/api/upload-image", { method: "POST", body: fd }), "image_to_3d"); }
  catch (e) { toast(e.message, "err"); }
});

// ================================================================ variants view
function showView(v) {
  state.view = v;
  $("variantsView").classList.toggle("hidden", v !== "variants");
  $("viewerWrap").classList.toggle("hidden", v !== "viewer");
}

function renderVariants(a) {
  const grid = $("variantsGrid");
  grid.innerHTML = "";
  $("variantsTitle").textContent = `Choisis une image de référence - ${a.name}`;
  $("imagePrompt").value = a.image_prompt || "";
  const used = a.model?.source_image;
  a.variants.forEach((v, i) => {
    const card = el("div", { class: "variant" + (state.selectedVariant === i ? " selected" : "") + (used === v.file ? " used" : "") },
      el("img", { src: v.url, alt: `Variante ${i + 1}`, loading: "lazy" }),
      el("span", { class: "badge", text: used === v.file ? `#${i + 1} · utilisée` : `#${i + 1}` }));
    card.addEventListener("click", () => { state.selectedVariant = i; renderVariants(a); });
    card.addEventListener("dblclick", () => { state.selectedVariant = i; buildModel(); });
    grid.append(card);
  });
  $("btnBuild").disabled = state.selectedVariant == null;
}

async function buildModel() {
  const a = state.selected;
  if (!a || state.selectedVariant == null) return;
  try {
    const job = await api("/api/model", { method: "POST", body: { asset_id: a.id, variant: state.selectedVariant, quality: state.quality,
      size_m: $("sizeM").value ? +$("sizeM").value : null, smooth: smoothParam() } });
    track(job, "model");
    showView("viewer");
  } catch (e) { toast(e.message, "err"); }
}
$("btnBuild").addEventListener("click", buildModel);
$("btnMoreVariants").addEventListener("click", async () => {
  const a = state.selected; if (!a) return;
  try { track(await api("/api/concept", { method: "POST", body: { asset_id: a.id, variants: 4, image_prompt: $("imagePrompt").value } }), "concept"); }
  catch (e) { toast(e.message, "err"); }
});
$("btnRegenPrompt").addEventListener("click", () => $("btnMoreVariants").click());

// ================================================================ library
async function refreshLibrary() {
  try { state.assets = await api("/api/assets"); } catch { return; }
  renderLibrary();
}

function renderLibrary() {
  const grid = $("libGrid");
  grid.innerHTML = "";
  const q = state.libSearch.toLowerCase();
  const items = state.assets.filter((a) => !q || (a.name + " " + (a.prompt || "")).toLowerCase().includes(q));
  $("libCount").textContent = `(${state.assets.length})`;
  if (!items.length) { grid.append(el("div", { class: "lib-empty", text: state.assets.length ? "Aucun résultat." : "Tes créations apparaîtront ici." })); return; }
  for (const a of items) {
    const item = el("div", { class: "lib-item" + (state.selected?.id === a.id ? " selected" : ""), title: a.prompt || a.name },
      a.thumbnail_url ? el("img", { src: a.thumbnail_url, alt: "", loading: "lazy" }) : el("img", { alt: "" }),
      el("div", { class: "lib-name", text: a.name }),
      a.status !== "ready" ? el("span", { class: "lib-badge " + a.status, text: STATUS_LABEL[a.status] || a.status }) : null);
    item.addEventListener("click", () => selectAsset(a.id));
    grid.append(item);
  }
}
$("libSearch").addEventListener("input", (e) => { state.libSearch = e.target.value; renderLibrary(); });
$("libToggle").addEventListener("click", () => $("library").classList.toggle("collapsed"));

// ================================================================ details
async function selectAsset(id, opts = {}) {
  let a;
  try { a = await api(`/api/assets/${id}`); } catch (e) { toast(e.message, "err"); return; }
  const changed = state.selected?.id !== id;
  state.selected = a;
  if (changed) state.selectedVariant = a.chosen_variant ?? (a.variants.length ? 0 : null);
  renderLibrary();
  renderDetails(a);
  $("emptyState").classList.add("hidden");
  let view = opts.view || (opts.keepView ? state.view : (a.model ? "viewer" : "variants"));
  if (view === "viewer" && !a.model) view = a.variants.length ? "variants" : "viewer";
  showView(view);
  if (view === "variants") renderVariants(a);
  if (a.model) {
    const url = a.model.url;
    if (opts.forceReload || state.loadedModelUrl !== url) {
      try { await viewer.load(url); state.loadedModelUrl = url; }
      catch (e) { toast("Impossible d'afficher le modèle : " + e.message, "err"); }
    }
  } else { viewer.clear(); state.loadedModelUrl = null; }
  // a job running for this asset? show it
  for (const [jid, info] of state.tracked) if (info.assetId === id) { state.overlayJob = jid; $("jobOverlay").classList.remove("hidden"); }
}

function renderDetails(a) {
  $("detailsEmpty").classList.add("hidden");
  $("detailsBody").classList.remove("hidden");
  $("assetName").value = a.name;
  const meta = $("assetMeta");
  meta.innerHTML = "";
  const tags = [[STATUS_LABEL[a.status] || a.status, a.status === "ready" ? "ok" : a.status === "error" ? "err" : "warn"]];
  if (a.style && a.style !== "auto") tags.push([state.presets.styles[a.style] || a.style]);
  if (a.model) {
    tags.push([state.presets.quality[a.model.quality]?.label || a.model.quality]);
    if (a.model.triangles) tags.push([`${a.model.triangles.toLocaleString("fr-FR")} tri.`]);
    if (a.model.texture) tags.push([`textures ${a.model.texture}px`]);
    if (a.model.seconds) tags.push([fmtTime(a.model.seconds)]);
  }
  if (a.rig) tags.push(["Rigué", "ok"]);
  if (a.analysis?.category) tags.push([a.analysis.category]);
  for (const [t, k] of tags) meta.append(el("span", { class: "tag " + (k || ""), text: t }));
  renderPrompt(a.prompt || "");
  const hasModel = !!a.model;
  const isKit = a.kind === "kit";
  $("cardExport").classList.toggle("hidden", !hasModel);
  for (const id of ["cardSmooth", "cardLod", "cardRetex", "cardRig"]) $(id).classList.toggle("hidden", !hasModel || isKit);
  if (hasModel && !isKit) {
    const levels = state.presets.smooth || {};
    const cur = a.model.smooth || "none";
    $("smoothInfo").textContent = a.model.retextured
      ? "Ce modèle a été retexturé : le lissage se fait sur la texture d'origine (régénère le 3D pour lisser)."
      : `Lissage actuel : ${(levels[cur] || cur).toLowerCase()}. Compte de 1 à 5 min selon la qualité.`
        + ((a.lods || []).length ? " Les versions optimisées seront à refaire." : "");
    $("btnSmooth").disabled = !!a.model.retextured;
  }
  $("cardKit").classList.toggle("hidden", !isKit);
  if (isKit) renderKitItems(a);
  $("btnRegen").disabled = !a.variants.length;
  $("btnRegen").textContent = hasModel ? "Régénérer le 3D" : "Générer le 3D";
  // export sources: main model + LODs
  const src = $("exportSource");
  src.innerHTML = "";
  if (a.model) src.append(el("option", { value: a.model.file, text: a.rig ? "Modèle rigué + animations" : "Modèle principal" }));
  if (a.model?.static_file) src.append(el("option", { value: a.model.static_file, text: "Modèle sans squelette" }));
  for (const l of a.lods || []) src.append(el("option", { value: l.file, text: `Optimisé ${l.faces_target.toLocaleString("fr-FR")} faces` }));
  // exports list: the latest one in full, the older ones folded away
  const list = $("exportList");
  list.innerHTML = "";
  const exportItem = (e) => {
    const item = el("div", { class: "export-item" }, el("b", { text: (state.presets.exports[e.target] || e.target) + (e.source && a.model && e.source !== a.model.file ? " (optimisé)" : "") }));
    const links = e.files.map((f, i) => el("a", { href: e.urls[i], download: f.split("/").pop(), text: f.split("/").pop() }));
    if (links.length <= 2) item.append(...links);
    else item.append(links[0], el("details", { class: "files-more" }, el("summary", { text: `+ ${links.length - 1} autres fichiers (textures...)` }), ...links.slice(1)));
    for (const n of e.notes || []) item.append(el("div", { class: "note", text: n }));
    return item;
  };
  const exps = (a.exports || []).slice().reverse();
  if (exps.length) list.append(exportItem(exps[0]));
  if (exps.length > 1) {
    const older = el("details", { class: "advanced inner older-exports" }, el("summary", { text: `Exports précédents (${exps.length - 1})` }));
    for (const e of exps.slice(1)) older.append(exportItem(e));
    list.append(older);
  }
  // lods
  const lods = $("lodList");
  lods.innerHTML = "";
  for (const l of a.lods || []) {
    const view = el("button", { class: "ghost small", text: "Voir" });
    view.addEventListener("click", async () => { await viewer.load(`/library/${a.id}/${l.file}?v=${Date.now()}`); state.loadedModelUrl = null; });
    lods.append(el("div", { class: "lod-item" }, el("span", { text: `${(l.triangles || l.faces_target).toLocaleString("fr-FR")} triangles · ${l.texture}px` }), view));
  }
  const humanoid = a.analysis?.humanoid;
  $("rigInfo").textContent = humanoid
    ? "Squelette humanoïde automatique + animations prêtes pour Unity, Unreal, Godot et Three.js."
    : "Le rig automatique est prévu pour les personnages humanoïdes (deux bras, deux jambes). Tu peux quand même essayer.";
  $("btnRig").textContent = a.rig ? "Re-riguer et animer" : "Riguer et animer";
  const rs = $("rigState");
  rs.innerHTML = "";
  rs.classList.toggle("hidden", !a.rig);
  if (a.rig) {
    rs.append(el("div", { text: `Rigué : ${a.rig.bones} os, ${(a.rig.animations || []).length} animation(s), pose ${a.rig.pose === "T" ? "T" : "A"}.` }));
    for (const w of a.rig.warnings || []) rs.append(el("div", { class: "warn", text: w }));
    const ids = new Set(a.rig.animation_ids || []);
    document.querySelectorAll("#animChecks input").forEach((i) => { i.checked = ids.has(i.value); });
  } else if (state.rigDefaultsFor !== a.id) {
    setAnimChecks((x) => x.default);
  }
  state.rigDefaultsFor = a.id;
}

function renderPrompt(text) {
  const p = $("assetPrompt"), more = $("promptMore");
  p.textContent = text;
  p.classList.add("clamp");
  more.textContent = "Voir tout le prompt";
  // only offer "see all" when the text is really cut
  requestAnimationFrame(() => more.classList.toggle("hidden", p.scrollHeight <= p.clientHeight + 2));
}
$("promptMore").addEventListener("click", () => {
  const p = $("assetPrompt");
  const open = p.classList.toggle("clamp");
  $("promptMore").textContent = open ? "Voir tout le prompt" : "Réduire";
});

function renderKitItems(a) {
  const box = $("kitItems");
  box.innerHTML = "";
  const items = a.kit?.items || [];
  for (const it of items) {
    const card = el("div", { class: "kit-item", title: it.name },
      el("img", { src: `/library/${it.asset_id}/thumb.png?v=${encodeURIComponent(a.updated || "")}`, alt: "", loading: "lazy" }),
      el("div", { text: (it.count > 1 ? `${it.count} × ` : "") + it.name }));
    card.addEventListener("click", () => selectAsset(it.asset_id));
    box.append(card);
  }
  const planned = a.kit?.plan?.items?.length || 0;
  if (planned > items.length && a.status === "ready") {
    box.append(el("div", { class: "kit-item" }, el("div", { class: "err", text: `${planned - items.length} objet(s) en échec` })));
  }
  $("btnLayout").disabled = !items.length;
}
$("btnLayout").addEventListener("click", async () => {
  const a = state.selected; if (!a) return;
  try { track(await api(`/api/assets/${a.id}/layout`, { method: "POST" }), "kit_layout"); }
  catch (e) { toast(e.message, "err"); }
});

$("assetName").addEventListener("change", async (e) => {
  const a = state.selected; if (!a) return;
  try { await api(`/api/assets/${a.id}`, { method: "PATCH", body: { name: e.target.value.trim() || a.name } }); refreshLibrary(); }
  catch (err) { toast(err.message, "err"); }
});

async function doExport(target) {
  const a = state.selected; if (!a?.model) return;
  const options = { texture_max: +$("texMax").value || 0, source: $("exportSource").value || null };
  if (target === "print") options.size_mm = +$("printSize").value || 100;
  try { track(await api(`/api/assets/${a.id}/export`, { method: "POST", body: { target, options } }), "export"); }
  catch (e) { toast(e.message, "err"); }
}

$("btnLod").addEventListener("click", async () => {
  const a = state.selected; if (!a?.model) return;
  try { track(await api(`/api/assets/${a.id}/lod`, { method: "POST", body: { faces: +$("lodFaces").value, texture: +$("lodTex").value } }), "lod"); }
  catch (e) { toast(e.message, "err"); }
});

$("btnSmooth").addEventListener("click", async () => {
  const a = state.selected; if (!a?.model) return;
  try { track(await api(`/api/assets/${a.id}/smooth`, { method: "POST", body: { level: $("smoothLevel").value } }), "smooth"); }
  catch (e) { toast(e.message, "err"); }
});

$("btnRetex").addEventListener("click", async () => {
  const a = state.selected; if (!a?.model) return;
  const prompt = $("retexPrompt").value.trim();
  if (!prompt) { toast("Décris la nouvelle texture", "err"); return; }
  try { track(await api(`/api/assets/${a.id}/retexture`, { method: "POST", body: { prompt } }), "retexture"); }
  catch (e) { toast(e.message, "err"); }
});

function setAnimChecks(pred) {
  const byId = Object.fromEntries((state.presets.animations || []).map((x) => [x.id, x]));
  document.querySelectorAll("#animChecks input").forEach((i) => { i.checked = !!(byId[i.value] && pred(byId[i.value])); });
}
$("animAll").addEventListener("click", () => setAnimChecks(() => true));
$("animNone").addEventListener("click", () => setAnimChecks(() => false));
$("animDefault").addEventListener("click", () => setAnimChecks((x) => x.default));

$("btnRig").addEventListener("click", async () => {
  const a = state.selected; if (!a?.model) return;
  const animations = [...document.querySelectorAll("#animChecks input:checked")].map((i) => i.value);
  try { track(await api(`/api/assets/${a.id}/rig`, { method: "POST", body: { animations } }), "rig"); }
  catch (e) { toast(e.message, "err"); }
});

$("btnRegen").addEventListener("click", async () => {
  const a = state.selected; if (!a) return;
  try {
    const job = await api("/api/model", { method: "POST", body: { asset_id: a.id, variant: a.chosen_variant ?? 0, quality: state.quality,
      smooth: smoothParam() } });
    track(job, "model");
  } catch (e) { toast(e.message, "err"); }
});
$("btnVariantsOf").addEventListener("click", () => {
  const a = state.selected; if (!a) return;
  if (state.view === "variants") { if (a.model) showView("viewer"); return; }
  showView("variants"); renderVariants(a);
});
$("btnFolder").addEventListener("click", async () => {
  const a = state.selected; if (!a) return;
  try { await api(`/api/assets/${a.id}/open-folder`, { method: "POST" }); } catch (e) { toast(e.message, "err"); }
});
$("btnDelete").addEventListener("click", async () => {
  const a = state.selected; if (!a) return;
  if (!confirm(`Mettre « ${a.name} » à la corbeille ?\n(Le dossier est déplacé dans library/_corbeille, il reste récupérable.)`)) return;
  try {
    await api(`/api/assets/${a.id}`, { method: "DELETE" });
    state.selected = null;
    viewer.clear(); state.loadedModelUrl = null;
    $("detailsBody").classList.add("hidden"); $("detailsEmpty").classList.remove("hidden");
    showView("viewer"); $("emptyState").classList.remove("hidden");
    await refreshLibrary();
    toast("Déplacé dans la corbeille");
  } catch (e) { toast(e.message, "err"); }
});

$("unloadBtn").addEventListener("click", async () => {
  try { await api("/api/unload", { method: "POST" }); toast("Mémoire GPU libérée (les modèles se rechargeront à la prochaine génération)"); }
  catch (e) { toast(e.message, "err"); }
});

// ================================================================ viewer toolbar
document.querySelectorAll("#renderModes button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("#renderModes button").forEach((x) => x.classList.toggle("active", x === b));
  viewer.setMode(b.dataset.mode);
}));
$("btnRotate").addEventListener("click", (e) => e.currentTarget.classList.toggle("active", viewer.toggleRotate()));
$("btnGrid").addEventListener("click", (e) => e.currentTarget.classList.toggle("active", viewer.toggleGrid()));
$("btnLight").addEventListener("click", () => toast("Éclairage : " + viewer.cycleLight()));
$("btnBg").addEventListener("click", () => viewer.cycleBackground());
$("btnShot").addEventListener("click", () => viewer.screenshot(state.selected?.name || "capture"));
$("btnFull").addEventListener("click", () => {
  const w = $("viewerWrap");
  if (document.fullscreenElement) document.exitFullscreen(); else w.requestFullscreen?.();
});

// keyboard: Ctrl+Enter to generate
$("prompt").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("btnConcept").click(); });

// ================================================================ start
(async () => {
  try { await loadPresets(); } catch (e) { toast("Serveur injoignable : " + e.message, "err"); }
  await refreshLibrary();
  // re-attach to jobs that are already running (page reload)
  try {
    const jobs = await api("/api/jobs");
    for (const j of jobs) if (["queued", "running"].includes(j.status)) { state.tracked.set(j.id, { kind: j.kind, assetId: j.asset_id }); state.overlayJob = j.id; showOverlay(j); }
  } catch { /* ignore */ }
  poll();
})();
