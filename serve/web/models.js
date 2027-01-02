// serve/web/models.js - the Models page: the models set up on this machine (the run configs the setup wrote, GET
// /api/models), the running one marked; switching to another (POST /api/models/switch: Mantiq starts again with it) and
// each one's engine settings, edited in its card (POST /api/models/settings - a dry run first for the command they make);
// and deleting one (POST /api/models/delete: off the list, and with its downloaded files if asked; the running one after a
// switch to another).
import {html, useEffect, useRef} from "./preact.js";
import {api, ctxfmt, esc, fmt, isPhone, modelName, modelShort, relTime} from "./lib.js";
import {S, confirmDialog, emit, toast} from "./state.js";
import {newChat} from "./chats.js";
import {setSide, showView} from "./sidebar.js";
import {GLM_KV_BYTES, activeAdd, ctxHint, ctxStopsIn, loadCtxInfo} from "./server.js";
import {CtxSlider, Icon, LoadBar, Menu, MenuItem, MenuLabel, MenuSep, ModelLogo, Seg, Switch, trapTab} from "./ui.js";

// the page's own state (beside S: nothing else reads it but the model menu's count)
export const MS = {data: null, err: null, details: {}, edit: null, draft: null, tab: 0, preview: null,
                   check: "", saving: false, restart: null, del: null, gone: null, loadBusy: null,
                   loadHere: false, loadCancelled: false,   // (this tab started a Load; its Cancel stopped it)
                   addLocal: null, picking: false, addHidden: false,
                   mtpFor: null, mtpJob: null, mtpPicking: false, mtpPath: null, mtpErr: null, mtpApplying: false,
                   visionFor: null, visionJob: null, visionPicking: false, visionPath: null, visionErr: null,
                   visionApplying: false,
                   dflashJob: null, dflashPicking: false, dflashPath: null, dflashErr: null, dflashApplying: false,
                   draftMenu: null, draftKindStep: false};

// This tab's own load state against the server's word: a Load whose answer was lost, or a switch this
// tab watched come back, must not leave its "Loading..."/disabled-Switch standing once the server says
// the model is loaded and nothing is loading.  A switch is settled only by its target running (on the
// old server the running model is still the previous one, so this cannot fire early); a settings
// restart keeps watchRestart's own down/loading observation (there the running file is the same before
// and after).
function reconcileLoaded() {
  const md = MS.data;
  if (!md || !md.loaded || (md.load && md.load.state === "loading")) return;
  if (MS.loadBusy) { MS.loadBusy = null; MS.loadHere = false; }
  const r = MS.restart;
  if (r && r.why === "switch" && md.running === r.file) {
    MS.restart = null;
    if (S.load && S.load.stage === "switch") S.load = null;
  }
}

export async function loadModels() {
  if (!MS.data) {                          // (last time's list at once, refreshed below: the page never waits
    try {                                  // on another full read of every model's files)
      const cached = JSON.parse(localStorage.getItem("mntq.models-cache") || "null");
      if (cached && Array.isArray(cached.models)) { MS.data = cached; emit(); }
    } catch (e) { /* (no storage, or a stale shape: the fetch below fills it) */ }
  }
  try {
    MS.data = await api("api/models");
    MS.err = null;
    reconcileLoaded();
    try { localStorage.setItem("mntq.models-cache", JSON.stringify(MS.data)); } catch (e) { /* private mode */ }
    saidDeleted(MS.data.deleted);
  } catch (e) {
    if (!MS.data) MS.err = e.message;      // (a cached list stays shown when the refresh cannot be reached)
  }
  emit();
  return MS.data;
}

// the model that was running, deleted by the server after the switch (said once a start, not on every visit)
function saidDeleted(x) {
  if (!x || !x.time) return;
  try {
    if (sessionStorage.getItem("mntq.deleted") === String(x.time)) return;
    sessionStorage.setItem("mntq.deleted", String(x.time));
  } catch (e) { /* (no storage: said again on the next visit) */ }
  if (x.error) toast("error", `${x.file} was not deleted`, x.error, 12000);
  else MS.gone = {name: x.model ? `${modelName(x.model)} ${x.quant || ""}`.trim() : x.deleted, files: x.files, freed: x.freed,
                  folder: null, users: x.drafter_users || []};
}

const MONO = "ui-monospace, 'SF Mono', Menlo, Consolas, monospace";
const titleOf = (m) => m.model_label || `${modelName(m.model)} ${m.quant}`.trim();   // (the model as users see it,
                                                     // from its GGUF: "SignOfFour Coder · Q4_K_M"; else the engine's name)
const DRAFTS = {mtp: "MTP", "mtp-in": "MTP-In", dflash2: "DFlash", dspark: "DSpark", none: "Off"};
const size = (b) => (b >= 1e8 ? `${fmt(b / 1e9, b < 1e10 ? 1 : 0)} GB` : null);
const setUpOn = (w) => {
  const d = w ? new Date(String(w).replace(" ", "T")) : null;
  return d && !Number.isNaN(d.getTime()) ? `set up ${d.toLocaleDateString([], {month: "short", day: "numeric"})}` : null;
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
// a GPU as the Monitor names it: "RTX 5060 Ti", not "NVIDIA GeForce RTX 5060 Ti"
const shortGpu = (n) => (n || "").replace(/^NVIDIA /, "").replace(/^GeForce /, "").replace(/^AMD /, "").replace(/^Radeon /, "");
// DeepSeek's --tp choices: 1, 2, the calibration's 4, 8 and 16 up to the GPUs picked, all of them as one group, and the
// config's own (serve/models.py takes 1 up to the GPUs picked, 2 on one GPU)
const tpChoices = (n, ...own) => [...new Set([1, 2, ...[4, 8, 16].filter((t) => t <= n), Math.max(1, n), ...own.map(Number)])]
  .filter((t) => t >= 1).sort((a, b) => a - b);

// ------------------------------------------------------------------ Mantiq starting again (a switch, or new settings)
async function watchRestart(r) {
  MS.restart = r;
  // the bar's fallback until the new server answers with its own load stages (its health says "loading"
  // through the load now, so the switch shows the engine's stages, not just seconds)
  const started = Date.now() / 1000;
  const fallback = () => ({state: "loading", stage: "switch",
    label: r.cancelled ? "Switch cancelled — stopping the load…"
      : r.why === "switch" ? `Switching to ${r.name}…` : r.why === "delete-last" ? `Deleting ${r.name} and stopping…`
      : `Restarting ${r.name}…`,
    done: null, total: null, unit: null, detail: null, pct: null, started});
  S.load = fallback();
  emit();
  let down = false, sawLoad = false, failedPolls = 0;
  for (let i = 0; i < 450; i++) {                      // (15 minutes: a big model's first load can take a while)
    await new Promise((ok) => setTimeout(ok, 2000));
    let h = null;
    try {
      const res = await fetch("health", {cache: "no-store"});
      h = res.ok ? await res.json() : null;
    } catch (e) { h = null; }
    if (!h) { down = true; failedPolls = 0; if (!S.load || S.load.stage === "switch") S.load = fallback(); emit(); continue; }
    if (h.load) { S.load = h.load; sawLoad = true; }
    if (h.status === "loading" || h.status === "reloading" || h.status === "updating") { sawLoad = true; failedPolls = 0; }
    emit();
    // Back: the server is ok again after the restart was seen going away/loading (a failed first attempt is
    // not back: its retry is still to come - a loading/down answer resets the failed count below).  The
    // models list is the server's own word that the target is loaded and running: it settles a stale
    // "failed"/"loading" snapshot standing on a model that is in fact up (which otherwise leaves this
    // tab's Loading... pill and disabled Switch buttons standing for good), and a failure that holds
    // across five ok answers (10 s) with nothing loading and nothing down: reload to the server's truth.
    let back = false;
    if (h.status === "ok" && (down || sawLoad)) {
      if (!(h.load && h.load.state === "failed")) back = true;
      else {
        failedPolls += 1;
        try {
          const md = await api("api/models");
          if (r.why === "delete-last" ? !md.running : (md.loaded && md.running === r.file)) back = true;
        } catch (e) { /* (the models list unreachable: the failed count below decides) */ }
        if (!back && failedPolls >= 5) back = true;
      }
    }
    if (back) {
      S.load = null;
      // A switch must always come back to Mantiq's dashboard.  If a raw llama-server (an old direct lane
      // start, or a leftover process) owns this port instead, its /health has no Mantiq version/context and
      // its UI has no Mantiq route: never navigate to it (its own 404 page); tell the user what owns it.
      const foreign = r.why === "switch" && h && h.version === undefined && h.max_context === undefined;
      if (foreign) {
        MS.restart = null;
        emit();
        toast("error", "Another server is answering on this port",
          "llama-server is serving this port instead of Mantiq. Stop it and start Mantiq again (START-MNTQ.bat).",
          15000);
        return;
      }
      toast("success", r.cancelled ? "Switch cancelled"
        : r.why === "switch" ? `${r.name} is running` : r.why === "delete-last" ? `${r.name} is deleted`
        : "Mantiq is back", r.cancelled ? "No model is loaded now (the previous one stays unloaded). Reloading the page…"
        : "Reloading the page…", 3000);
      setTimeout(() => { location.reload(); }, 900);
      return;
    }
  }
  MS.restart = null;
  S.load = {...fallback(), state: "failed", label: "Mantiq is not back yet"};
  emit();
  toast("error", "Mantiq is not back yet", "The terminal it runs in shows why. This page reconnects when it is.", 30000);
}

// The load bar's Cancel (the global bar, the cards'): stop an add (its setup process ends), or abandon a
// switch/restart.  A restart not yet begun (the old server still up, finishing the answer in flight) keeps
// the model running as it was; one already loading in the new server stops there with no model loaded (the
// previous model already unloaded for the switch and is not loaded again; watchRestart reloads the page
// when the dashboard is back).
export async function cancelBar() {
  if (activeAdd(S.add)) {
    try {
      const out = await api("api/models/add-local/cancel", {method: "POST", body: {}});
      S.add = out.add;
      MS.addLocal = out.add;
      if (out.cancelled) toast("info", "Adding cancelled", `${out.add ? out.add.file : "The model"} was not added.`, 8000);
    } catch (e) {
      toast("error", "The add was not cancelled", e.message, 8000);
    }
    emit();
    return;
  }
  if (MS.loadHere) {                       // (this tab's Load: stop the engine being started, no model loaded)
    try {
      const out = await api("api/models/load/cancel", {method: "POST", body: {}});
      if (out.cancelled) {
        MS.loadCancelled = true;
        MS.loadHere = false;
        S.load = null;             // (no bar left behind: the model shows as Unloaded, like the others)
        toast("info", "Loading cancelled", "No model is loaded. The Load button starts it again.", 8000);
      } else {
        toast("info", "Nothing to cancel", "The model has already loaded (or stopped).", 8000);
      }
    } catch (e) {
      toast("error", "The load was not cancelled", e.message, 8000);
    }
    emit();
    return;
  }
  const r = MS.restart;
  if (!r) return;
  let out = null;
  try {
    out = await api("api/models/switch/cancel", {method: "POST", body: {}});
  } catch (e) {
    // (the server may already be ending to restart with the previous model - its exit closes this request
    // before the answer lands: watchRestart follows it back either way, so follow it as a cancel)
    r.cancelled = true;
    S.load = {state: "loading", stage: "switch",
      label: "Cancelling the switch — stopping the load…",
      done: null, total: null, unit: null, detail: null, pct: null, started: Date.now() / 1000};
    emit();
    toast("info", "Cancelling…", "The load stops; no model is loaded afterwards. This page follows it back.",
      8000);
    return;
  }
  if (!out.cancelled) {
    // (exiting: the old server is already stopping to switch - a few seconds from the confirm, while the
    // engine ends; running: the new model has already loaded, so there is nothing left to cancel)
    toast("info", out.phase === "exiting" ? "Already stopping to switch"
        : out.phase === "loaded" ? "Already loaded" : "Nothing to cancel",
      out.phase === "exiting"
        ? "Mantiq is already stopping to load the new model. Click Cancel again while that model loads, "
          + "and it stops there with no model loaded."
        : out.phase === "loaded"
          ? `${r.name} has already loaded. To go back, switch to ${r.fromName || "the previous model"} in Models.`
          : "This load is not a switch this server can undo (its terminal log says why).", 10000);
    return;
  }
  if (out.phase === "pending") {
    MS.restart = null;
    S.load = null;
    emit();
    toast("success", r.why === "settings" ? "Restart cancelled" : r.why === "delete-last" ? "Deletion stopped" : "Switch cancelled",
      r.why === "settings" ? `${r.name} keeps running as it was. The saved settings apply from its next start.`
        : r.why === "delete-last" ? `${r.name} keeps running and stays in the list.`
        : `${r.fromName || "The current model"} keeps running.`, 8000);
    loadModels();
    return;
  }
  r.cancelled = true;                      // (loading in the new server: it ends with no model, not reloading the previous)
  S.load = {state: "loading", stage: "switch",
    label: "Cancelling the switch — stopping the load…",
    done: null, total: null, unit: null, detail: null, pct: null, started: Date.now() / 1000};
  emit();
}

async function switchTo(m) {
  const run = (MS.data.models || []).find((x) => x.running);
  const restarts = MS.data.restarts;
  const same = run && run.file === m.file;   // (its own card while unloaded: Switch to this starts it again)
  const ok = await confirmDialog(`Switch to ${titleOf(m)}?`,
    (restarts
      ? (same
        ? `<p><b>${esc(titleOf(m))}</b> is the model set up to run, unloaded now: Mantiq starts again with it and loads it from ` +
          `<code>${esc(m.file)}</code>. That takes a few minutes.</p><ul>`
        : `<p>Mantiq stops <b>${esc(run ? titleOf(run) : "the model running now")}</b> and loads <b>${esc(titleOf(m))}</b> from ` +
          `<code>${esc(m.file)}</code>. That takes a few minutes.</p><ul>`) +
        `<li>Your chats stay here. The chat settings start at ${esc(titleOf(m))}'s own standard parameters and thinking ` +
        "level: a model's are not another's.</li>" +
        `<li>Apps using the API get a “try again” until it is back, then the model name <code>${esc(m.model)}</code>.</li>` +
        (S.busy ? "<li>The answer being written finishes first.</li>" : "") + "</ul>"
      : `<p><b>${esc(titleOf(m))}</b> becomes the model Mantiq starts next. This server was not started by mntq.sh or ` +
        "START-MNTQ.bat, so it cannot start again by itself: stop it and start Mantiq again.</p>"),
    restarts ? "Switch model" : "Start it next");
  if (!ok) return;
  try {
    const out = await api("api/models/switch", {method: "POST", body: {file: m.file}});
    if (!out.restarts) {
      toast("success", "Saved as the next model", `${titleOf(m)} starts the next time Mantiq starts (./mntq.sh or START-MNTQ.bat).`, 8000);
      loadModels();
      return;
    }
  } catch (e) {
    toast("error", "The model did not change", e.message, 8000);
    return;
  }
  watchRestart({why: "switch", file: m.file, name: titleOf(m), fromName: run ? titleOf(run) : null});
}

// Unload: the engine ends and the GPU has its memory back (POST /models/unload); Load starts it again (/models/load, a
// few minutes).  Any request to the API loads it too.
async function loadOrUnload(op) {
  MS.loadBusy = op === "load" ? "load" : null;
  if (op === "load") { MS.loadHere = true; MS.loadCancelled = false; }
  emit();
  try {
    await api(`models/${op}`, {method: "POST", body: {}});
  } catch (e) {
    if (!MS.loadCancelled)    // (a cancelled load's error is the cancel itself ending it - already said)
      toast("error", op === "load" ? "The model did not load" : "The model did not unload", e.message, 8000);
  }
  MS.loadBusy = null;
  MS.loadHere = false;
  MS.loadCancelled = false;
  await loadModels();
}

// ------------------------------------------------------------------ the engine settings (one card's, as a draft)
function openEditor(m) {
  if (MS.edit === m.file) { closeEditor(); return; }
  MS.edit = m.file;
  MS.draft = JSON.parse(JSON.stringify(m.settings));
  MS.tab = 0;
  MS.preview = m.command;
  MS.check = "";
  if (m.running) loadCtxInfo();                     // (the running engine's own measurement: the Context size's line)
  emit();
}
function closeEditor() {
  MS.edit = MS.draft = MS.preview = null;
  MS.check = "";
  emit();
}

// the draft as the server takes it: "" -> the default (null), a number typed -> a number
const NUMS = ["context", "parallel", "reserve_mib", "expert_cache", "prefill", "kv_resident", "tp", "prefill_chunk", "cpu_threads"];
const DECS = ["reserve_gb", "cache_gb", "dspark_conf", "manual_vram_target_gb", "manual_ram_target_gb"];   // (a decimal: 0.7, 1.5)
function toSend(d) {
  const out = {...d};
  for (const k of [...NUMS, ...DECS]) {
    if (!(k in out)) continue;
    const v = out[k];
    out[k] = v === "" || v == null ? null : (DECS.includes(k) ? decimal : whole)(v) ? Number(v) : v;
  }
  out.env = Object.fromEntries((d.envRows || Object.entries(d.env || {})).filter(([k]) => String(k).trim()));
  delete out.envRows;
  return out;
}

let checkTimer = null;
function setDraft(patch) {
  Object.assign(MS.draft, patch);
  emit();
  clearTimeout(checkTimer);
  const file = MS.edit;
  checkTimer = setTimeout(async () => {               // the server checks them and says the command they make
    try {
      const out = await api("api/models/settings", {method: "POST", body: {file, settings: toSend(MS.draft), dry_run: true}});
      if (MS.edit !== file) return;
      MS.preview = out.command;
      MS.check = "";
    } catch (e) {
      if (MS.edit !== file) return;
      MS.check = e.message;
    }
    emit();
  }, 300);
}

async function saveSettings(m) {
  if (MS.saving) return;
  // the running model's, where Mantiq starts again by itself: the reload is said and confirmed first, as a switch is
  if (m.running && MS.data.restarts) {
    const ok = await confirmDialog(`Restart ${titleOf(m)} with these engine settings?`,
      `<p>Mantiq saves them into <code>${esc(m.file)}</code> and loads the model again with them. That takes a few minutes.</p>` +
      "<ul><li>Your chats stay here; the next answer reads the chat again.</li>" +
      "<li>Apps using the API get a “try again” until it is back.</li>" +
      (S.busy ? "<li>The answer being written finishes first.</li>" : "") + "</ul>", "Save and restart");
    if (!ok) return;
  }
  MS.saving = true;
  emit();
  try {
    const out = await api("api/models/settings", {method: "POST", body: {file: m.file, settings: toSend(MS.draft)}});
    closeEditor();
    if (out.restarts) { watchRestart({why: "settings", file: m.file, name: titleOf(m), fromName: titleOf(m)}); return; }
    toast("success", "Engine settings saved", m.running
      ? `Saved into ${m.file}. They apply from Mantiq's next start (./mntq.sh or START-MNTQ.bat starts it again by itself).`
      : `Saved into ${m.file}. ${titleOf(m)} starts with them when you switch to it.`, 8000);
    loadModels();
  } catch (e) {
    MS.check = e.message;
    toast("error", "Not saved", e.message, 8000);
  } finally {
    MS.saving = false;
    emit();
  }
}

const whole = (v) => v === "" || v == null || /^\s*\d+\s*$/.test(String(v));
const decimal = (v) => v === "" || v == null || /^\s*(\d+\.?\d*|\.\d+)\s*$/.test(String(v));

function Row({label, flag, hint, changed, children, below, warn}) {
  return html`<div class="mdl-field">
    <div class="mdl-field__top">
      <span class="mdl-field__text"><span class="mdl-field__name"><span>${label}</span>${flag ? html`<code>${flag}</code>` : null}
        ${changed ? html`<i class="mdl-dot" role="img" aria-label="changed" title="Changed, not saved yet"></i>` : null}</span>
        ${hint ? html`<span class="mdl-field__hint">${hint}</span>` : null}</span>
      ${children ? html`<span class="mdl-field__ctl">${children}</span>` : null}
    </div>
    ${below}
    ${warn ? html`<div class="mdl-warn">${warn}</div>` : null}
  </div>`;
}
const Num = ({label, value, ph, unit, on}) => html`<span class="mdl-num">
  <input class=${`input input--num${whole(value) ? "" : " is-bad"}`} inputmode="numeric" aria-label=${label} value=${value ?? ""}
    placeholder=${ph} onInput=${(e) => on(e.target.value)}/>${unit ? html`<span>${unit}</span>` : null}</span>`;
const Dec = ({label, value, ph, unit, on}) => html`<span class="mdl-num">
  <input class=${`input input--num${decimal(value) ? "" : " is-bad"}`} inputmode="decimal" aria-label=${label} value=${value ?? ""}
    placeholder=${ph} onInput=${(e) => on(e.target.value.replace(",", "."))}/>${unit ? html`<span>${unit}</span>` : null}</span>`;
// a drafter's confidence floor (DeepSeek's and MiniMax's --dspark-conf), shown while it drafts
const draftConf = (d, ch, dflt) => (d.draft === "dspark" ? html`<${Row} label="Draft confidence" flag="--dspark-conf" changed=${ch("dspark_conf")}
  hint=${`A draft is checked only while the drafter's confidence in it is at least this, from 0 to 1. Lower checks more drafts. Empty: the engine's ${dflt}.`}
  warn=${decimal(d.dspark_conf) && !(+d.dspark_conf > 1) ? null : "A number from 0 to 1, or empty."}>
  <${Dec} label="Draft confidence" value=${d.dspark_conf} ph=${String(dflt)} on=${(v) => setDraft({dspark_conf: v})}/><//>` : null);
function Stepper({label, value, min, max, on}) {
  const v = Number(value) || min;
  return html`<span class="mdl-step" role="group" aria-label=${label}>
    <button type="button" aria-label="Fewer" disabled=${v <= min} onClick=${() => on(v - 1)}><${Icon} name="minus" sm/></button>
    <b aria-live="polite">${v}</b>
    <button type="button" aria-label="More" disabled=${v >= max} onClick=${() => on(v + 1)}><${Icon} name="plus" sm/></button></span>`;
}
// a choice of "auto" and a number of one's own (the expert cache, the prompt chunk)
function AutoOr({label, k, d, dflt, unit, subLabel}) {
  const set = d[k] != null && d[k] !== "";
  return {ctl: html`<${Seg} label=${label} value=${set ? "set" : "auto"} options=${[{id: "auto", label: "Auto"}, {id: "set", label: "Set"}]}
      onChange=${(v) => setDraft({[k]: v === "auto" ? null : String(dflt)})}/>`,
    below: set ? html`<div class="mdl-sub"><span>${subLabel}</span><${Num} label=${subLabel} value=${d[k]} ph=${String(dflt)} unit=${unit}
      on=${(v) => setDraft({[k]: v})}/></div>` : null};
}

// the Context size: Settings > Model's slider (ui.js' CtxSlider) over this model's own range (up to the context it was
// trained for: GET /api/models' context_range), with the same line under it (server.js' ctxHint). `cost`: the cache's
// bytes per token as the draft sets it (ctxHint's win / whole / ram / vram); `keys`: the settings that change it - while
// none does, the running model's line is the engine's own measurement, as in Settings
function contextRow(m, d, ch, cost, keys = [], extra = null) {
  const s = m.settings, r = m.context_range || {min: 4096, max: 262144, tested: 262144};
  const n = Number(d.context), now = Number(s.context), stops = ctxStopsIn(r, now, n);
  const warn = [n !== now && n > r.tested ? `Beyond ${ctxfmt(r.tested)} is untested on this engine.` : null, extra].filter(Boolean).join(" ");
  return html`<${Row} label="Context size" flag="--max-context" changed=${ch("context")} warn=${warn || null}
    below=${html`<${CtxSlider} id=${`mdl-ctx-${m.file}`} label="" value=${n} now=${now} stops=${stops}
      hint=${ctxHint(n, {live: m.running && !ch(...keys), now, ...cost})} onChange=${(v) => setDraft({context: v})}/>`}/>`;
}

function fieldsOf(m, d) {
  const s = m.settings, ch = (...ks) => ks.some((k) => !same(d[k], s[k])), glm = m.family === "glm";
  const per = Math.max(1, Number(d.parallel) || 1);   // (several answers at once: a cache each)
  const context = contextRow(m, d, ch, !glm ? {} : d.kv_streaming
    ? {win: Number(d.kv_resident) || 32768, whole: true, ram: GLM_KV_BYTES * per} : {vram: GLM_KV_BYTES * per},
    ["kv_streaming", "kv_resident", "parallel"]);
  const images = html`<${Row} label="Images" flag=${glm ? "vision" : "--vision"} changed=${ch("images")}
    hint=${m.choices.images ? "Reads images in chats. Off leaves its memory to the experts."
      : glm && m.backend === "hip" ? "The setup does not build GLM's image encoder for AMD GPUs (HIP) yet: this model reads text only."
      : glm ? "This model was set up without its image encoder: the setup adds it." : "This pack has no vision tower."}>
    <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`;
  const visionDevice = html`<${Row} label="Vision device" flag="vision.gpu" changed=${ch("vision_gpu")}
    hint="GPU: the image encoder runs on the first GPU - the engine lends it expert memory while a picture is read. CPU: no VRAM lent, slower encoding. Applies from the model's next start with images on.">
    <${Seg} label="Vision device" value=${d.vision_gpu ? "gpu" : "cpu"} options=${[{id: "gpu", label: "GPU"}, {id: "cpu", label: "CPU"}]}
      onChange=${(v) => setDraft({vision_gpu: v === "gpu"})}/><//>`;
  const gpus = html`<${Row} label="GPUs" flag="gpu" changed=${ch("gpus")} hint="The engine splits the model across the GPUs picked. At least one."
    below=${html`<div class="mdl-gpus">${(MS.data.gpus || []).map((g) => {
      const on = d.gpus.includes(g.index);
      return html`<button type="button" role="checkbox" aria-checked=${String(on)} class="mdl-gpu"
        onClick=${() => { if (on && d.gpus.length === 1) return; setDraft({gpus: on ? d.gpus.filter((x) => x !== g.index) : [...d.gpus, g.index].sort((a, b) => a - b)}); }}>
        <span class="mdl-gpu__box">${on ? html`<${Icon} name="check" sm/>` : null}</span>
        <span><b>GPU ${g.index}</b><span>${[shortGpu(g.name), g.vram_gb ? `${fmt(g.vram_gb)} GB` : null].filter(Boolean).join(" · ") || "on this PC"}</span></span></button>`;
    })}</div>`}/>`;
  const reserve = html`<${Row} label="VRAM kept free" flag=${glm ? "--vram-reserve-mib" : "--reserve-mib"} changed=${ch("reserve_mib")}
    hint=${glm ? "For the driver, the desktop and other programs. Empty: 700 MiB." : "Per GPU, for the driver, the desktop and other programs. Empty: the engine's own."}
    warn=${whole(d.reserve_mib) ? null : "A whole number of MiB, or empty for the default."}>
    <${Num} label="VRAM kept free" value=${d.reserve_mib} ph=${glm ? "500" : "default"} unit="MiB / GPU" on=${(v) => setDraft({reserve_mib: v})}/><//>`;
  if (m.family === "minimax") return mm3Fields(m, d, s, ch, images, gpus);
  if (m.family === "qwen") return qwenFields(m, d, s, ch, gpus);
  if (glm) {
    const ec = AutoOr({label: "Expert cache", k: "expert_cache", d, dflt: 1200, unit: "experts", subLabel: "Experts in the first GPU's pool"});
    const pf = AutoOr({label: "Prompt chunk", k: "prefill", d, dflt: 8192, unit: "tokens", subLabel: "Tokens a prompt is read in at a time"});
    const dflash = m.choices.draft.includes("dflash2");
    const ggml = ["metal", "cpu", "vulkan"].includes(m.backend);
    return [
      {label: "Model", rows: [context,
        html`<${Row} label="Answers at once" flag="--parallel" changed=${ch("parallel")}
          hint="Up to 8. Each extra conversation keeps its own context in VRAM, which the expert cache gives up.">
          <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`,
        html`<${Row} label="Drafting" flag="--dflash" changed=${ch("draft")}
          hint=${ggml ? "MTP is built into the model; it drafts a few tokens at a time for the model to check. Off keeps the NextN block out of the model (its memory left to the expert pool)."
            : dflash ? "MTP is built into the model. DFlash2 is a separate drafter, often faster for one answer at a time."
            : "MTP is built into the model. DFlash2 needs its drafter: the setup's --draft dflash2 downloads it (0.7 GB)."}
          warn=${d.draft === "dflash2" && d.parallel > 1 ? `DFlash2 drafts for one answer at a time: with ${d.parallel} at once the engine drafts with MTP.` : null}>
          <${Seg} label="Drafting" value=${d.draft}
            options=${[{id: "mtp", label: "MTP"}, ...(dflash ? [{id: "dflash2", label: "DFlash2"}] : []), ...(ggml ? [{id: "none", label: "Off"}] : [])]}
            onChange=${(v) => setDraft({draft: v})}/><//>`,
        images, visionDevice]},
      {label: "GPUs and memory", rows: [gpus, reserve,
        html`<${Row} label="Expert cache" flag="--expert-cache" changed=${ch("expert_cache")}
          hint="Auto takes the VRAM left free, less the reserve. A number caps the first GPU's pool at that many experts."
          below=${ec.below} warn=${whole(d.expert_cache) ? null : "A whole number, or Auto."}>${ec.ctl}<//>`]},
      {label: "Prompts and cache", rows: [
        html`<${Row} label="Prompt chunk" flag="--prefill" changed=${ch("prefill")}
          hint="Auto takes the largest chunk the expert pool can lend, up to 8,192 tokens."
          below=${pf.below} warn=${whole(d.prefill) ? null : "A whole number, or Auto."}>${pf.ctl}<//>`,
        html`<${Row} label="KV streaming" flag="--kv-streaming" changed=${ch("kv_streaming", "kv_resident")}
          hint="The attention cache lives in RAM, 12 KB a token, with a window of it in VRAM. Off: all of it in VRAM."
          below=${d.kv_streaming ? html`<div class="mdl-sub"><span>Positions each layer keeps in VRAM (--kv-resident)</span>
            <${Num} label="Positions each layer keeps in VRAM" value=${d.kv_resident} ph="32768" unit="tokens" on=${(v) => setDraft({kv_resident: v})}/></div>` : null}
          warn=${whole(d.kv_resident) ? null : "A whole number, or empty for 32,768."}>
          <${Switch} label="KV streaming" on=${d.kv_streaming} onChange=${(v) => setDraft({kv_streaming: v})}/><//>`]},
    ];
  }
  const dspark = m.choices.draft.includes("dspark");
  return [
    {label: "Model", rows: [context,
      html`<${Row} label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint="Up to 8. Each extra conversation keeps its own context's caches in VRAM, which the experts give up. An answer written alone still drafts; several at once are decoded together."
        warn=${d.parallel > 1 && d.context * d.parallel > 1048576 ? `${d.parallel} conversations of ${ctxfmt(d.context)} each: a smaller context leaves the experts more VRAM.` : null}>
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`,
      html`<${Row} label="Drafting" flag="--dspark" changed=${ch("draft")}
        hint=${dspark ? "DSpark drafts a few tokens at a time for the model to check. The speed calibration picks the faster on this PC."
          : "This pack has no DSpark drafter."}>
        <${Seg} label="Drafting" value=${d.draft} options=${[...(dspark ? [{id: "dspark", label: "DSpark"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`,
      images]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="Tensor parallel" flag="--tp" changed=${ch("tp")}
        hint="How many GPUs share each layer: equal GPUs, in groups of this size. On one GPU, 1. The calibration (--calibrate) picks the faster on this PC."
        warn=${Number(d.tp) === 2 && d.gpus.length < 2 ? "With one GPU picked, 2 runs its layers alone and reads prompts slower: use 1."
          : Number(d.tp) > Math.max(2, d.gpus.length) ? `A group of ${d.tp} needs at least ${d.tp} GPUs picked.` : null}>
        <${Seg} label="Tensor parallel" value=${Number(d.tp)} options=${tpChoices(d.gpus.length, s.tp, d.tp).map((n) => ({id: n, label: String(n)}))}
          onChange=${(v) => setDraft({tp: v})}/><//>`,
      reserve,
      html`<${Row} label="Experts VRAM does not hold" flag="--mmap-experts" changed=${ch("mmap")}
        hint="Auto copies them into RAM when it holds them, else reads them from the SSD in place.">
        <${Seg} label="Experts VRAM does not hold" value=${d.mmap} options=${[{id: "auto", label: "Auto"}, {id: "on", label: "From the files"}, {id: "off", label: "In RAM"}]}
          onChange=${(v) => setDraft({mmap: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} label="Prompt chunk" flag="--prefill-chunk" changed=${ch("prefill_chunk")} hint="Empty: the engine picks."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")} hint="Set by the calibration (--calibrate) on this PC. Empty: the engine picks."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`,
      html`<${Row} label="Prompt lookup" flag="--suffix-draft" changed=${ch("prompt_lookup")}
        hint="Where the answer repeats earlier text (code edits, quotes), the words that followed it there are checked as drafts: the same answer, often much faster. Off: --suffix-draft 0.">
        <${Switch} label="Prompt lookup" on=${d.prompt_lookup} onChange=${(v) => setDraft({prompt_lookup: v})}/><//>`,
      draftConf(d, ch, 0.5)].filter(Boolean)},
  ];
}

// MiniMax's (mntq-mm3: it stops at a flag it does not know, so only its own are offered).  Its KV cache's pinned RAM a
// context token, by format (mntq.py's MM3_KV_BYTES)
const MM3_KV = [{id: "bf16", label: "BF16", bytes: 122880}, {id: "int8", label: "INT8", bytes: 63360},
                {id: "fp8", label: "FP8", bytes: 63360}, {id: "fp4", label: "FP4", bytes: 34560}];
function mm3Fields(m, d, s, ch, images, gpus) {
  const dspark = m.choices.draft.includes("dspark"), win = Number(d.kv_resident) || 32768;
  const kv = MM3_KV.find((f) => f.id === d.kv_cache);
  const kvb = kv ? kv.bytes : 63360;                 // (a format of the config's own the page does not list: INT8's size)
  const tps = [...new Set([0, 1, 2, 4].filter((t) => t <= Math.max(1, d.gpus.length)).concat([Number(s.tp), Number(d.tp)]))].sort((a, b) => a - b);
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, d.parallel > 1 ? {vram: d.parallel * kvb} : d.kv_streaming ? {win, ram: kvb} : {vram: kvb},
        ["kv_cache", "kv_streaming", "kv_resident", "parallel"],
        d.parallel > 1 ? `${d.parallel} answers at once: each keeps a whole cache of this size in VRAM. The engine shortens a context that does not fit.` : null),
      html`<${Row} label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint="Up to 8. Each extra conversation keeps its own context's cache in VRAM, which the experts give up. With more than one the answers are decoded together: no KV streaming and no DSpark."
        warn=${d.parallel > 1 && d.context * d.parallel > 1048576 ? `${d.parallel} conversations of ${ctxfmt(d.context)} each: a smaller context leaves the experts more VRAM.` : null}>
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`,
      html`<${Row} label="Drafting" flag="--dspark" changed=${ch("draft")}
        hint=${dspark ? "DSpark drafts a few tokens at a time for the model to check: the same answer. The speed calibration picks the faster on this PC."
          : "This pack has no DSpark drafter."}
        warn=${d.draft === "dspark" && d.parallel > 1 ? `DSpark drafts for one answer at a time: with ${d.parallel} at once the engine decodes without it.` : null}>
        <${Seg} label="Drafting" value=${d.draft} options=${[...(dspark ? [{id: "dspark", label: "DSpark"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`,
      images]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="Tensor parallel" flag="--tp" changed=${ch("tp")}
        hint="Off splits the layers across the GPUs. 1, 2 or 4: each layer's work shared by a group of that many GPUs; the setup picks 4 or 2 when the GPUs make whole groups."
        warn=${Number(d.tp) > d.gpus.length ? `A group of ${d.tp} needs at least ${d.tp} GPUs picked.` : null}>
        <${Seg} label="Tensor parallel" value=${Number(d.tp)} options=${tps.map((n) => ({id: n, label: n ? String(n) : "Off"}))}
          onChange=${(v) => setDraft({tp: v})}/><//>`,
      html`<${Row} label="VRAM kept free" flag="--reserve-gb" changed=${ch("reserve_gb")}
        hint="Per GPU, beyond the engine's plan: for the driver, the desktop and other programs. Empty: 1 GB, 0.3 GB with tensor parallel."
        warn=${decimal(d.reserve_gb) ? null : "A number of GB, or empty for the default."}>
        <${Dec} label="VRAM kept free" value=${d.reserve_gb} ph="default" unit="GB / GPU" on=${(v) => setDraft({reserve_gb: v})}/><//>`,
      Number(d.tp) > 0 ? html`<${Row} label="Expert cache" flag="--cache-gb" changed=${ch("cache_gb")}
        hint="With tensor parallel: each GPU's expert cache, at least this. Where memory is tight the engine makes it larger. Empty: 1.5 GB."
        warn=${decimal(d.cache_gb) ? null : "A number of GB, or empty for the default."}>
        <${Dec} label="Expert cache" value=${d.cache_gb} ph="1.5" unit="GB / GPU" on=${(v) => setDraft({cache_gb: v})}/><//>` : null].filter(Boolean)},
    {label: "Prompts and cache", rows: [
      html`<${Row} label="KV cache" flag="--kv-cache" changed=${ch("kv_cache")}
        hint="The attention cache's format: BF16 is the model's own, INT8 the engine's default, FP8 and FP4 smaller.">
        <${Seg} label="KV cache" value=${d.kv_cache} options=${(kv ? MM3_KV : [...MM3_KV, {id: d.kv_cache, label: d.kv_cache}]).map((f) => ({id: f.id, label: f.label}))}
          onChange=${(v) => setDraft({kv_cache: v})}/><//>`,
      html`<${Row} label="KV streaming" flag="--kv-streaming" changed=${ch("kv_streaming", "kv_resident")}
        hint=${d.parallel > 1 ? "Off while several answers are written at once (each conversation's whole cache is in VRAM); the choice below returns with one."
          : "The attention cache lives in pinned RAM, with each layer's newest positions in VRAM. Off: all of it in VRAM."}
        below=${d.kv_streaming ? html`<div class="mdl-sub"><span>Positions each layer keeps in VRAM (--kv-resident)</span>
          <${Num} label="Positions each layer keeps in VRAM" value=${d.kv_resident} ph="32768" unit="tokens" on=${(v) => setDraft({kv_resident: v})}/></div>` : null}
        warn=${whole(d.kv_resident) ? null : "A whole number, or empty for 32,768."}>
        <${Switch} label="KV streaming" on=${d.kv_streaming} onChange=${(v) => setDraft({kv_streaming: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")} hint="The CPU lane's threads, which compute the experts VRAM does not hold. Empty: the engine picks."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`,
      html`<${Row} label="Prompt chunk" flag="--chunk" changed=${ch("prefill_chunk")}
        hint="The prompt tokens one pass reads at most. Empty: the size this PC's prompt calibration picked."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      draftConf(d, ch, 0.7)].filter(Boolean)},
  ];
}

// CYBER-FROST's (the `mntq` engine's Qwen path; pictures through mntq-vision and the base model's mmproj).  Its KV cache's VRAM a context token, by format: 12 attention
// layers' K and V plus the sparse attention's pooled keys (mntq.py's QWEN_KV_BYTES for FP16)
const QWEN_KV = [{id: "fp16", label: "FP16", bytes: 26112}, {id: "int8", label: "INT8", bytes: 14208},
                 {id: "k8v4", label: "K8 V4", bytes: 11328}, {id: "q4_0", label: "Q4_0", bytes: 8448}];
function qwenFields(m, d, s, ch, gpus) {
  const mtpIn = m.choices.draft.includes("mtp-in");               // (the model file's own NextN block)
  const mtp = m.choices.draft.includes("mtp");                    // (an external MTP GGUF, built into the pack)
  const mtpAny = mtpIn || mtp;                                    // (settings show one MTP: the built source, whichever it is)
  const mtpKind = ["mtp-in", "mtp"].includes(d.draft) ? d.draft
    : (m.mtp_source || {}).active === "external" ? "mtp" : "mtp-in";
  const dflash = m.choices.draft.includes("dflash2");            // (the CUDA / HIP engine's DFlash2 pack drafter, --draft dflash2)
  const ggml = ["metal", "cpu", "vulkan"].includes(m.backend);   // (the ggml builds draft with the GGUF's own NextN block)
  const kv = QWEN_KV.find((f) => f.id === d.kv) || QWEN_KV[0];
  const ec = AutoOr({label: "Expert cache", k: "expert_cache", d, dflt: 8000, unit: "experts", subLabel: "Experts in the GPU's pool"});
  const pf = AutoOr({label: "Prompt chunk", k: "prefill", d, dflt: 4096, unit: "tokens", subLabel: "Tokens a prompt is read in at a time"});
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, {vram: kv.bytes}, ["kv"]),
      html`<${Row} label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint=${ggml ? "One answer at a time on this build."
          : "Up to 4 conversations decode together, each with its own context state (the drafters pause while parallel). 1 is the single-sequence path, unchanged. Each extra conversation's context comes out of the same VRAM."}>
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${4} on=${(v) => setDraft({parallel: v})}/><//>`,
      html`<${Row} label="Images" flag="vision" changed=${ch("images")}
        hint=${m.choices.images ? "Reads images in chats: the image encoder starts when a picture arrives, no VRAM kept for it. Off reads text only."
          : "This model was set up without its image encoder: the setup adds it."}>
        <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`,
      html`<${Row} label="Vision device" flag="vision.gpu" changed=${ch("vision_gpu")}
        hint="GPU: the image encoder runs on the first GPU - the engine lends it expert memory while a picture is read. CPU: no VRAM lent, slower encoding. Applies from the model's next start with images on.">
        <${Seg} label="Vision device" value=${d.vision_gpu ? "gpu" : "cpu"} options=${[{id: "gpu", label: "GPU"}, {id: "cpu", label: "CPU"}]}
          onChange=${(v) => setDraft({vision_gpu: v === "gpu"})}/><//>`,
      html`<${Row} label="Drafting" flag=${d.draft === "dflash2" ? "--draft" : (ggml ? "MNTQ_GLM_MTP_DECODE" : "--mtp-max-t")} changed=${ch("draft", "mtp_drafts", "dflash_drafts", "dflash_kind", "draft_conf")}
        hint="Off drafts nothing. MTP is the model's draft block (its own NextN block, or an external MTP file chosen with the Draft button - switching between them rebuilds it there); DFlash is a separate block-diffusion drafter - a .pack or a .gguf - drafting several tokens a round for the model to check (the same answers)."
        below=${["mtp-in", "mtp"].includes(d.draft) ? html`<div class="mdl-sub"><span>Drafts a round${ggml ? " (MNTQ_GLM_MTP_DRAFT)" : ""}</span>
          <${Stepper} label="Drafts a round" value=${d.mtp_drafts} min=${1} max=${8}
            on=${(v) => setDraft({mtp_drafts: v})}/><//>`
          : d.draft === "dflash2" ? html`<div class="mdl-sub"><span>Drafts a round (--spec)</span>
          <${Stepper} label="Drafts a round" value=${d.dflash_drafts} min=${1} max=${7}
            on=${(v) => setDraft({dflash_drafts: v})}/><//>` : null}>
        <${Seg} label="Drafting" value=${["mtp-in", "mtp"].includes(d.draft) ? "mtp" : d.draft}
          options=${[{id: "none", label: "Off"}, ...(mtpAny ? [{id: "mtp", label: "MTP"}] : []),
            ...(dflash ? [{id: "dflash2", label: "DFlash"}] : [])]}
          onChange=${(v) => setDraft({draft: v === "mtp" ? mtpKind : v})}/><//>`,
      html`<${Row} label="⚡ Fast Mode" flag="--tree-verify" changed=${ch("fast_mode")}
          hint=${m.choices.fast_mode
            ? "One switch for the fastest lossless setup: the DFlash2 pack drafter alone, the full draft block, FP16 KV and tree verification (--tree-verify --tree-nodes 6 --tree-width 2) - the target checks a whole tree of drafts in one pass. Greedy chats only (temperature locks to 0); sampled chats keep the linear path."
            : "Fast Mode needs a DFlash2 .pack drafter for this model (the setup's packs folder)."}
          warn=${d.fast_mode && d.parallel > 1 ? "Tree verification runs on the single-sequence path: with several answers at once the engine drafts linearly." : null}>
          <${Switch} label="⚡ Fast Mode" on=${!!d.fast_mode} disabled=${!m.choices.fast_mode && !d.fast_mode}
            onChange=${(v) => setDraft({fast_mode: v})}/><//>`,
      html`<${Row} label="Prompt lookup" flag="--suffix-draft" changed=${ch("prompt_lookup")}
        hint="Where the answer repeats earlier text (code edits, quotes), the words that followed it there are checked as drafts: the same answer, often much faster. Off: --suffix-draft 0.">
        <${Switch} label="Prompt lookup" on=${d.prompt_lookup} onChange=${(v) => setDraft({prompt_lookup: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="VRAM kept free" flag="--vram-reserve-mib" changed=${ch("reserve_mib")}
        hint="For the driver, the desktop and other programs. Empty: 700 MiB."
        warn=${whole(d.reserve_mib) ? null : "A whole number of MiB, or empty for the default."}>
        <${Num} label="VRAM kept free" value=${d.reserve_mib} ph="500" unit="MiB" on=${(v) => setDraft({reserve_mib: v})}/><//>`,
      html`<${Row} label="Expert cache" flag="--expert-cache" changed=${ch("expert_cache")}
        hint="Auto takes the VRAM left free, less the reserve. A number caps the GPU's pool at that many experts."
        below=${ec.below} warn=${whole(d.expert_cache) ? null : "A whole number, or Auto."}>${ec.ctl}<//>`,
      html`<${Row} label="Experts in RAM" flag="MNTQ_EXPERT_RAM_GB" changed=${ch("ram_gb")}
        hint="The experts the GPU does not hold stay in RAM, the most-used first, as far as the free RAM goes; the rest are read from the SSD. A number caps that RAM."
        warn=${whole(d.ram_gb) ? null : "A whole number of GB, or empty for all the engine can take."}>
        <${Num} label="Experts in RAM" value=${d.ram_gb} ph="auto" unit="GB" on=${(v) => setDraft({ram_gb: v})}/><//>`]},
    {label: "Prompts and cache", rows: [
      html`<${Row} label="Prompt chunk" flag="--prefill" changed=${ch("prefill")}
        hint="Auto takes the largest chunk the expert pool can lend. 0 reads the prompt token by token (no batched prompt path)."
        below=${pf.below} warn=${whole(d.prefill) ? null : "A whole number, or Auto."}>${pf.ctl}<//>`,
      html`<${Row} label="KV cache" flag="--kv" changed=${ch("kv")}
        hint="The attention cache's format: INT8 the setup's (the model card's own), FP16 exact, K8 V4 and Q4_0 smaller - more VRAM for experts at long contexts.">
        <${Seg} label="KV cache" value=${kv.id} options=${QWEN_KV.map((f) => ({id: f.id, label: f.label}))}
          onChange=${(v) => setDraft({kv: v})}/><//>`]},
  ];
}

// the command as "--flag value" pairs, one a line; the pairs the saved command does not have are the changes
function pairs(args) {
  const out = [];
  for (let i = 0; i < args.length; i += 1) {
    const a = String(args[i]), v = args[i + 1];
    if (v != null && a.startsWith("--") && !String(v).startsWith("--")) { out.push([a, String(v)]); i += 1; } else out.push([a, null]);
  }
  return out;
}
function Command({c, saved}) {
  if (!c) return null;
  const was = new Set(pairs(saved ? saved.args : []).map((p) => p.join(" ")));
  const envWas = (saved && saved.env) || {};       // (a variable is new when the saved command has it otherwise)
  const segs = [];
  for (const [k, v] of Object.entries(c.env || {})) segs.push({t: `${k}=${v} \\\n`, cls: saved && envWas[k] !== v ? "is-new" : "c-env"});
  segs.push({t: c.exe, cls: "c-exe"});
  for (const [a, v] of pairs(c.args)) {
    const isNew = saved && !was.has([a, v].join(" "));
    segs.push({t: " \\\n  ", cls: ""}, {t: a, cls: isNew ? "is-new" : "c-flag"});
    if (v != null) segs.push({t: ` ${v}`, cls: isNew ? "is-new" : ""});
  }
  return html`<pre class="mdl-cmd">${segs.map((x) => html`<span class=${x.cls}>${x.t}</span>`)}</pre>`;
}

function Editor({m}) {
  const d = MS.draft, s = m.settings;
  const ref = useRef(null);
  useEffect(() => { const el = ref.current; if (el && el.scrollIntoView) el.scrollIntoView({block: "nearest", behavior: "smooth"}); }, []);
  if (!d) return null;
  const rows = d.envRows || Object.entries(d.env || {});
  const setEnv = (r) => setDraft({envRows: r});
  const tabs = [...fieldsOf(m, d), {label: "Advanced", adv: true}];
  const tab = Math.min(MS.tab, tabs.length - 1);
  const sent = toSend(d);
  const keys = Object.keys(s);
  const changed = keys.filter((k) => !same(sent[k], s[k]));
  const envChanged = !same(sent.env, s.env);
  const bad = Object.entries(d).some(([k, v]) => (NUMS.includes(k) && !whole(v)) || (DECS.includes(k) && !decimal(v)));
  const canSave = changed.length > 0 && !bad && !MS.check && !MS.saving && !MS.restart;
  const restarts = m.running && MS.data.restarts;
  const tabDot = (t) => (t.adv ? envChanged : t.rows.some((r) => r && r.props && r.props.changed));
  const tabWarn = (t) => !t.adv && t.rows.some((r) => r && r.props && r.props.warn);
  const keysOf = (e) => {
    if (!["ArrowRight", "ArrowLeft"].includes(e.key)) return;
    e.preventDefault();
    MS.tab = (tab + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    emit();
    setTimeout(() => { const b = e.currentTarget && e.currentTarget.querySelector('[aria-selected="true"]'); if (b) b.focus(); }, 0);
  };
  const id = `mdl-${m.file.replace(/[^a-z0-9]/gi, "-")}`;
  return html`<div class="mdl-edit" ref=${ref} role="region" aria-label=${`Engine settings for ${titleOf(m)}`}>
    <div class="mdl-edit__head"><h3>Engine settings</h3><code>${m.file}</code></div>
    <div class="mdl-tabs" role="tablist" aria-label="Engine settings" onKeyDown=${keysOf}>
      ${tabs.map((t, i) => html`<button type="button" role="tab" id=${`${id}-t${i}`} aria-controls=${`${id}-p`} aria-selected=${String(i === tab)}
        tabIndex=${i === tab ? 0 : -1} onClick=${() => { MS.tab = i; emit(); }}>${t.label}
        ${tabWarn(t) ? html`<i class="mdl-dot mdl-dot--warn" role="img" aria-label="needs a look"></i>`
          : tabDot(t) ? html`<i class="mdl-dot" role="img" aria-label="changed"></i>` : null}</button>`)}
    </div>
    <div class="mdl-panel" role="tabpanel" id=${`${id}-p`} aria-labelledby=${`${id}-t${tab}`}>
      ${tabs[tab].adv ? html`
        <${Row} label="Environment" flag="env" changed=${envChanged} hint=${html`Variables the engine starts with, as the setup's <code>--env KEY=VALUE</code> writes them.`}
          below=${html`<div class="mdl-env">${rows.map(([k, v], i) => html`<div class="mdl-env__row" key=${i}>
              <input class="input mdl-mono" aria-label="Variable name" placeholder="NAME" value=${k}
                onInput=${(e) => setEnv(rows.map((r, j) => (j === i ? [e.target.value.trim(), r[1]] : r)))}/>
              <span aria-hidden="true">=</span>
              <input class="input mdl-mono" aria-label=${`Value of ${k || "the variable"}`} placeholder="value" value=${v}
                onInput=${(e) => setEnv(rows.map((r, j) => (j === i ? [r[0], e.target.value] : r)))}/>
              <button type="button" class="icon-btn icon-btn--sm" aria-label=${`Remove ${k || "this variable"}`}
                onClick=${() => setEnv(rows.filter((_, j) => j !== i))}><${Icon} name="close" sm/></button></div>`)}
            <button type="button" class="btn btn--ghost btn--sm mdl-link" onClick=${() => setEnv([...rows, ["", ""]])}><${Icon} name="plus" sm/>Add a variable</button></div>`}/>
        <div class="mdl-field mdl-field--last"><span class="mdl-field__text"><span class="mdl-field__name"><span>The engine's command</span></span>
          <span class="mdl-field__hint">What Mantiq runs from this config, changes in purple. A setup run again keeps these settings.</span></span>
          <${Command} c=${MS.preview} saved=${m.command}/></div>`
      : tabs[tab].rows}
    </div>
    ${MS.check ? html`<div class="mdl-warn mdl-warn--err" role="alert">${MS.check}</div>` : null}
    ${changed.length ? html`<p class="mdl-note">${restarts
      ? `Mantiq starts again with these settings after the answer being written; the model loads again (a few minutes). The settings before stay in ${m.file}.prev.`
      : m.running ? `Saved into ${m.file}; they apply from Mantiq's next start (this server was not started by mntq.sh or START-MNTQ.bat).`
      : `Saved into ${m.file}; ${titleOf(m)} starts with them when you switch to it.`}</p>` : null}
    <div class="mdl-edit__foot">
      <span class=${`mdl-count${changed.length ? " is-on" : ""}`}>${changed.length ? `${changed.length} change${changed.length === 1 ? "" : "s"}` : "No changes"}</span>
      <button type="button" class="btn btn--ghost btn--sm mdl-link" onClick=${() => { MS.draft = JSON.parse(JSON.stringify(m.setup)); setDraft({}); }}
        disabled=${same(toSend(d), toSend(m.setup))}><${Icon} name="undo" sm/>Reset to the setup's values</button>
      <span class="mdl-grow"></span>
      <button type="button" class="btn btn--secondary" onClick=${closeEditor}>Cancel</button>
      <button type="button" class="btn btn--primary" disabled=${!canSave} onClick=${() => saveSettings(m)}>
        ${MS.saving ? "Saving…" : restarts ? "Save and restart" : "Save"}</button>
    </div>
  </div>`;
}

// ------------------------------------------------------------------ deleting a model (POST /api/models/delete)
// MS.del: the dialog ({m, plan: what its files are (a dry run), files: the box ticked, busy, err, from: the
// button}); MS.gone: what was deleted, said at the top of the page. The running model is stopped and unloaded
// in place by the server - no other model is loaded instead.
const bytes = (b) => (b >= 1e9 ? `${fmt(b / 1e9, b < 1e10 ? 1 : 0)} GB` : b >= 1e6 ? `${fmt(b / 1e6)} MB`
  : b >= 1e3 ? `${fmt(b / 1e3)} KB` : `${fmt(b || 0)} bytes`);
const nameOf = (file) => { const x = MS.data && MS.data.models.find((m) => m.file === file); return x ? titleOf(x) : file; };
const and = (xs) => (xs.length > 1 ? `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}` : xs[0] || "");

async function askDelete(m) {
  const d = {m, plan: null, files: false, busy: false, err: null, from: document.activeElement};
  MS.del = d;
  emit();
  try {
    d.plan = await api("api/models/delete", {method: "POST", body: {file: m.file, files: true, dry_run: true}});
  } catch (e) {
    d.plan = {ok: false, why: e.message, items: []};
  }
  if (MS.del === d) emit();
}

function closeDelete() {
  const d = MS.del;
  if (!d || d.busy) return;
  MS.del = null;
  emit();
  if (d.from && d.from.focus && document.contains(d.from)) d.from.focus();
}

async function deleteModel() {
  const d = MS.del;
  if (!d || d.busy || !d.plan) return;
  d.busy = true;
  d.err = null;
  emit();
  try {
    const out = await api("api/models/delete", {method: "POST", body: {file: d.m.file, files: d.files}});
    MS.gone = {name: titleOf(d.m), files: d.files, freed: out.freed, folder: d.m.folder,
               users: (out.drafter_users || []).map(nameOf)};
    MS.del = null;
    if (MS.edit === d.m.file) closeEditor();
    delete MS.details[d.m.file];
    await loadModels();
    const h = document.querySelector(".mdl__page h1");
    if (h) { h.tabIndex = -1; h.focus(); }         // (its card is gone: the keyboard goes to the page's top)
  } catch (e) {
    d.busy = false;
    d.err = `It was not deleted: ${e.message}`;
    emit();
  }
}

// its files, said: "Its 3 GGUF files, the pack Mantiq built from them, its image encoder and its DFlash2 drafter (0.7 GB)."
function filesSaid(p) {
  const parts = [];
  if (p.gguf) parts.push(p.gguf === 1 ? "its GGUF file" : `its ${p.gguf} GGUF files`);
  if (p.pack) parts.push(p.gguf ? "the pack Mantiq built from them" : "the pack Mantiq built");
  if (p.vision) parts.push("its image encoder");
  if (p.drafter != null) parts.push(`its DFlash2 drafter (${bytes(p.drafter)})`);
  const s = and(parts);
  return s ? `${s[0].toUpperCase()}${s.slice(1)}.` : "";
}

function DeleteDialog() {
  const box = useRef(null);
  useEffect(() => {   // (it destroys something: the keyboard starts on Cancel, so a stray Enter does not confirm it)
    setTimeout(() => { const b = box.current && box.current.querySelector(".dialog__actions .btn--secondary"); if (b) b.focus(); }, 0);
  }, []);
  const d = MS.del;
  if (!d) return null;
  const m = d.m, p = d.plan;
  const can = !!(p && p.ok && p.items.length);
  const files = can && d.files;
  const users = (p && p.drafter_users || []).map(nameOf);
  const keys = (e) => {
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape") { e.stopPropagation(); closeDelete(); }
  };
  return html`<div class="dialog-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) closeDelete(); }}>
    <div ref=${box} class="dialog mdl-del" role="dialog" aria-modal="true" aria-labelledby="mdl-del-title" onKeyDown=${keys}>
      <div class="dialog__head"><h2 id="mdl-del-title">Delete ${titleOf(m)}?</h2>
        <button type="button" class="icon-btn dialog__close" aria-label="Close" onClick=${closeDelete}><${Icon} name="close"/></button></div>
      <div class="dialog__body">
        <p>Mantiq takes it off this list: its config <code>${m.file}</code>${m.script ? html` and its start script <code>${m.script}</code>` : null}. Your chats stay.</p>
        ${m.running ? html`<p class="mdl-del__note" role="status">It is running now. Mantiq stops and unloads it
          (its GPU and RAM come back), then deletes it. No other model is loaded.</p>` : null}
        ${!p ? html`<p class="mdl-del__note" role="status">Looking at its files…</p>`
          : can ? html`<button type="button" role="checkbox" aria-checked=${String(files)} class=${`mdl-del__box${files ? " is-on" : ""}`}
              disabled=${d.busy} onClick=${() => { d.files = !d.files; emit(); }}>
              <span class="mdl-del__check" aria-hidden="true">${files ? html`<${Icon} name="check" sm/>` : null}</span>
              <span class="mdl-del__text">
                <span class="mdl-del__top"><b>Also delete its downloaded files</b><b class="mdl-del__size">${bytes(p.bytes)}</b></span>
                <code>${p.folder}</code>
                <span>${filesSaid(p)}${users.length ? "" : " No other model uses them."}</span></span></button>`
          : html`<p class="mdl-del__note">${p.ok ? "Its files are not on this PC any more." : `Its files stay: ${p.why}.`}</p>`}
        ${can ? (p.kept || []).map((k) => html`<p class="mdl-del__note">${k}</p>`) : null}
        ${can && users.length ? html`<p class="mdl-del__note">${and(users)} ${users.length > 1 ? "draft" : "drafts"} with the same DFlash2
          drafter: with its files deleted, ${users.length > 1 ? "they draft" : "it drafts"} with MTP until the setup downloads it again.</p>` : null}
        ${files ? html`<div class="mdl-warn">This cannot be undone. To use this model again, the setup ${p.gguf
          ? `downloads its ${bytes(p.bytes)} again` : "builds its pack again"}.</div>` : null}
        ${d.err ? html`<div class="mdl-warn mdl-warn--err" role="alert">${d.err}</div>` : null}
      </div>
      <div class="dialog__actions">
        <button type="button" class="btn btn--secondary" disabled=${d.busy} onClick=${closeDelete}>Cancel</button>
        <button type="button" class="btn btn--danger" disabled=${d.busy || !p} onClick=${deleteModel}>
          ${d.busy ? (m.running ? "Stopping…" : "Deleting…")
            : `${m.running ? "Stop, unload and delete " : "Delete "}${files ? `it and ${bytes(p.bytes)}` : "it from the list"}`}</button>
      </div>
    </div></div>`;
}

// ------------------------------------------------------------ adding a model of your own (POST /api/models/add-local)
// The server shows this PC's own file dialog (a .gguf); the page confirms, then the setup's own flow runs beside the
// server (POST adds it, GET /api/models/add-local/status follows it): the pack, the MTP drafter, the config.  MS.addLocal:
// the add running (or the last one); MS.picking: this PC's dialog is up, wait for it.
// a.setup: this machine was never set up, so the add runs the setup's own steps first (the Python packages, llama.cpp's
// source, the engine build - mntq.py's add_model_setup).  Those take 10-30 minutes, so they are shown in a window of
// their own, over the page (AddSetup) - the card under the button is about the model's pack.  MS.addHidden: that window
// was hidden; the setup itself goes on, and the card stays.
const adding = (a) => !!a && (a.state === "starting" || a.state === "working");
const setupAdd = (a) => !!a && !!a.setup;
const addWindow = (a) => setupAdd(a) && !MS.addHidden && (adding(a) || a.state === "error");
let addTimer = null;

function hideAdd(hidden = true) {
  MS.addHidden = hidden;
  emit();
}

async function addLocalModel() {
  MS.picking = true;
  emit();
  let path = null;
  try {
    path = (await api("api/models/add-local", {method: "POST", body: {}})).path;
  } catch (e) {
    toast("error", "The file dialog did not open", e.message, 10000);
  }
  MS.picking = false;
  emit();
  if (!path) return;
  const name = path.split(/[\\/]/).pop();
  const ok = await confirmDialog("Add this model?",
    `<p>Mantiq adds <b>${esc(name)}</b> from <code>${esc(path)}</code>: it builds its pack and MTP drafter (a few ` +
    "minutes) and writes its config, then it appears in the list.</p>", "Add it");
  if (!ok) return;
  try {
    MS.addLocal = (await api("api/models/add-local", {method: "POST", body: {path}})).add;
    S.add = MS.addLocal;
    MS.addHidden = false;
  } catch (e) {
    toast("error", "The model was not added", e.message, 12000);
  }
  emit();
  watchAddLocal();
}

function resumeAdd() {
  // a long setup or pack goes on while this page is closed: the server still has it, so it is picked up again here
  api("api/models/add-local/status").then((out) => {
    if (adding(out.add)) {
      MS.addLocal = out.add;
      S.add = out.add;
      emit();
      watchAddLocal();
    }
  }).catch(() => { /* the server is busy or restarting */ });
}

function watchAddLocal() {
  if (addTimer || !adding(MS.addLocal)) return;
  addTimer = setTimeout(async () => {
    addTimer = null;
    try {
      const was = MS.addLocal, out = await api("api/models/add-local/status");
      MS.addLocal = out.add;
      S.add = out.add;
      if (was && out.add && was.state !== out.add.state && out.add.state === "success") {
        toast("success", "Model added", `${out.add.file} is in the list.`, 8000);
        await loadModels();
        emit();
        return;
      }
      if (out.add && out.add.state === "error") toast("error", "The model was not added", out.add.error || "", 12000);
    } catch (e) { /* the server is busy or restarting: asked again */ }
    emit();
    watchAddLocal();
  }, 2000);
}

// The MTP drafter's share, when the converter has named it (done / total of its experts; 0: not known yet, so
// no bar - the pulse on the pill is the progress).  The label says what the bar is, so it never reads as the
// whole add's share.
function AddBar(a, label) {
  if (!a.total) return html`<div class="bar mdl-add__bar is-indeterminate" role="progressbar" aria-label=${label}><span></span></div>
    <span class="mdl-dl__txt">${label}: working…</span>`;
  const pct = Math.min(100, Math.round(100 * a.done / a.total));
  return html`<div class="bar mdl-add__bar" role="progressbar" aria-valuenow=${pct} aria-valuemin="0" aria-valuemax="100"
    aria-label=${label}><span style=${`width:${pct}%`}></span></div>
    <span class="mdl-dl__txt">${label}: ${a.done} of ${a.total} experts (${pct}%)</span>`;
}

function AddLocal() {
  const a = MS.addLocal, busy = adding(a);
  if (!a || addWindow(a) || (!busy && a.state !== "error")) return null;
  return html`<section class="card mdl-add" aria-label="Adding a model of your own">
    <div class="mdl-add__head"><b>Adding ${a.file}</b>
      <span class="mdl-add__pills">
        ${setupAdd(a) && busy ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${() => hideAdd(false)}>Show the setup</button>` : null}
        ${busy ? html`<span class="pill pill--info" role="status"><i class="status__dot is-pulse"></i>Working…</span>`
          : html`<span class="pill pill--warn">Stopped</span>`}</span></div>
    ${setupAdd(a) ? html`<span>This machine is not set up yet: Mantiq runs its own setup first (10–30 minutes, once),
      then the model's pack.</span>`
      : html`<span><b>This happens once.</b> Mantiq builds the model's pack and its MTP drafter (a few minutes) and
        writes its config and start script; adding the model again later skips all of it. This goes on if the page
        closes.</span>`}
    ${busy ? html`<${LoadBar} l=${activeAdd(a)} cls="loadbar--inline" onCancel=${cancelBar}/>` : null}
    <span class="mdl-dl__txt" role=${busy ? "status" : "alert"}>${a.state === "error" ? `It stopped: ${a.error}`
      : a.message || "The setup is starting…"}</span>
  </section>`;
}

// The setup a fresh machine's first "Add Local Model" runs (mntq.py's add_model_setup): a window of its own over the
// page, because it is long - and it says so: once, 10-30 minutes.  Closing it does not stop the setup.
function AddSetup() {
  const box = useRef(null);
  const a = MS.addLocal, busy = adding(a);
  if (!addWindow(a)) return null;
  const hide = () => hideAdd();
  const keys = (e) => {
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape") { e.stopPropagation(); hide(); }
  };
  const lines = (a.log || []).slice(-10);
  return html`<div class="dialog-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget && !busy) hide(); }}>
    <div ref=${box} class="dialog mdl-setup" role="dialog" aria-modal="true" aria-labelledby="mdl-setup-title" onKeyDown=${keys}>
      <div class="dialog__head"><h2 id="mdl-setup-title">Setting up Mantiq</h2>
        <button type="button" class="icon-btn dialog__close" aria-label=${busy ? "Hide" : "Close"}
          onClick=${hide}><${Icon} name="close"/></button></div>
      <div class="dialog__body">
        <div class="callout callout--info"><${Icon} name="info" sm/><span>
          <b>This happens once.</b> This machine is not set up yet, so <code>${a.file}</code> is added after Mantiq's own
          setup: the Python packages, llama.cpp's source and the engine it compiles. It takes <b>10–30 minutes</b>,
          depending on the download and this PC's speed. A model added later skips all of it.</span></div>
        <span class="mdl-setup__now" role=${busy ? "status" : "alert"}>${a.state === "error" ? `It stopped: ${a.error}`
          : a.message || "The setup is starting…"}</span>
        ${busy ? html`<${LoadBar} l=${activeAdd(a)} cls="loadbar--inline" onCancel=${cancelBar}/>` : null}
        <pre class="mdl-setup__log">${lines.join("\n") || "…"}</pre>
        <span class="mdl-setup__note">It goes on if this page is closed - open Mantiq's page again to follow it.</span>
      </div>
      <div class="dialog__actions">
        <button type="button" class="btn btn--secondary" onClick=${hide}>${busy ? "Hide" : "Close"}</button></div>
    </div></div>`;
}

// ------------------------------------------------------------ the external MTP picker (a card's Draft chip)
// The server shows this PC's file dialog for the .gguf, the page confirms, then POST /api/models/mtp builds
// the drafter in the background (the running model stops first and loads again after; watched by
// /api/models/mtp/status, like an add).  MS.mtpFor: the card whose picker is open; MS.mtpJob: the build.
function openMtp(m) {
  MS.mtpFor = m.file;
  MS.mtpPath = null;
  MS.mtpErr = null;
  MS.dflashPath = null;
  MS.dflashErr = null;
  emit();
  if (adding(MS.mtpJob)) watchMtp();
  if (adding(MS.dflashJob)) watchDflash();
}
function closeMtp() {
  MS.mtpFor = null;
  emit();
}
async function pickMtp(m) {
  MS.mtpPicking = true;
  MS.mtpErr = null;
  emit();
  try {
    MS.mtpPath = (await api("api/models/mtp", {method: "POST", body: {file: m.file}})).path || null;
  } catch (e) {
    MS.mtpErr = `The file dialog did not open: ${e.message}`;
  }
  MS.mtpPicking = false;
  emit();
}
async function applyMtp(m, revert) {
  if (MS.mtpApplying || adding(MS.mtpJob)) return;
  MS.mtpApplying = true;
  MS.mtpErr = null;
  emit();
  try {
    MS.mtpJob = (await api("api/models/mtp", {method: "POST",
      body: revert ? {file: m.file, revert: true} : {file: m.file, path: MS.mtpPath}})).mtp;
  } catch (e) {
    if (e.status === 409) {   // (a build is already running - a double click, another window: follow it, don't fail)
      try { MS.mtpJob = (await api("api/models/mtp/status")).mtp; } catch (ignored) { /* the next poll got it */ }
      if (!adding(MS.mtpJob)) MS.mtpErr = e.message;
    } else {
      MS.mtpErr = e.message;
    }
  }
  MS.mtpApplying = false;
  emit();
  watchMtp();
}
let mtpTimer = null;
function watchMtp() {
  if (mtpTimer || !adding(MS.mtpJob)) return;
  mtpTimer = setTimeout(async () => {
    mtpTimer = null;
    try {
      const was = MS.mtpJob, out = await api("api/models/mtp/status");
      MS.mtpJob = out.mtp;
      if (was && out.mtp && was.state !== out.mtp.state && out.mtp.state === "success") {
        toast("success", "MTP drafter ready",
          out.mtp.revert ? `${out.mtp.name} (the model's own NextN block) drafts again.`
                         : `${out.mtp.name} is now the active MTP drafter for this model.`, 8000);
        MS.mtpFor = null;
        MS.mtpPath = null;
        await loadModels();          // (the model's card's Draft chip shows the new drafter without a reload)
        emit();
        return;
      }
      if (out.mtp && out.mtp.state === "error") {
        MS.mtpErr = out.mtp.error || "The MTP drafter was not built";
        toast("error", "The MTP drafter was not changed", MS.mtpErr, 12000);
      }
    } catch (e) { /* the server is busy or restarting: asked again */ }
    emit();
    watchMtp();
  }, 1000);
}
function resumeMtp() {
  api("api/models/mtp/status").then((out) => {
    if (adding(out.mtp)) {
      MS.mtpJob = out.mtp;
      emit();
      watchMtp();
    }
  }).catch(() => { /* the server is busy or restarting */ });
}
// A small turning mark for a build in progress (the refresh arrow, spun by CSS): the button and the dialog both
// use it, so a click reads as "working" the moment it happens - before the server's first status answer.
const Spin = () => html`<span class="mdl-mtp__spin" aria-hidden="true"><${Icon} name="refresh" sm/></span>`;

// The build's stage in the user's words (the server's job.stage: starting, stopping, building, applying,
// restarting, done).  The converter's own lines are shown under it as they arrive.
function mtpStageText(job) {
  const base = (() => {
    switch (job && job.stage) {
      case "stopping": return "Stopping model…";
      case "building": return "Building MTP drafter…";
      case "applying": return "Putting the drafter in place…";
      case "restarting": return "Restarting model…";
      case "done": return "Done.";
      default: return "Starting…";
    }
  })();
  const secs = job && job.started ? Math.max(0, Math.round(Date.now() / 1000 - job.started)) : 0;
  return secs >= 3 && job.stage !== "done" ? `${base} (${secs}s)` : base;
}
// ------------------------------------------------ the DFlash2 drafter (the SAME Draft dialog as MTP, lower half)
// The native Qwen (CUDA / HIP) engine can draft with DFlash2 instead of MTP: --draft dflash2 names a DF2P pack
// (.pack; a DFlash2 GGUF via --dflash is the legacy choice), which runs ALONE (no MTP is loaded beside it).  It is picked from the same Draft dialog as MTP (MS.mtpFor is
// the card it is open for), so its state is separate.  The server shows this PC's file dialog, then POST
// /api/models/dflash points the model at it (the running model stops first and loads again after; watched by
// /api/models/dflash/status, like MTP).
async function pickDflash(m) {
  MS.dflashPicking = true;
  MS.dflashErr = null;
  emit();
  try {
    MS.dflashPath = (await api("api/models/dflash", {method: "POST", body: {file: m.file}})).path || null;
  } catch (e) {
    MS.dflashErr = `The file dialog did not open: ${e.message}`;
  }
  MS.dflashPicking = false;
  emit();
}
async function applyDflash(m, off) {
  if (MS.dflashApplying || adding(MS.dflashJob)) return;
  MS.dflashApplying = true;
  MS.dflashErr = null;
  // (name the pending drafter on the card at once - before the server's first answer and any progress:
  // the card's Draft chip reads the active job, so this optimistic entry renames it immediately; the
  // POST's own snapshot replaces it, and a refused POST clears it below)
  const picked = off ? null : MS.dflashPath;
  MS.dflashJob = {file: m.file, path: picked,
                  name: picked ? String(picked).split(/[\\/]/).pop() : null, off: !!off,
                  state: "working", stage: "starting", started: Date.now() / 1000, log: []};
  emit();
  try {
    MS.dflashJob = (await api("api/models/dflash", {method: "POST",
      body: off ? {file: m.file, off: true} : {file: m.file, path: MS.dflashPath}})).dflash;
  } catch (e) {
    if (e.status === 409) {   // (a change is already running - a double click, another window: follow it, don't fail)
      try { MS.dflashJob = (await api("api/models/dflash/status")).dflash; } catch (ignored) { /* the next poll got it */ }
      if (!adding(MS.dflashJob)) MS.dflashErr = e.message;
    } else {
      MS.dflashJob = null;    // (nothing was started: the card's name goes back to the saved drafter)
      MS.dflashErr = e.message;
    }
  }
  MS.dflashApplying = false;
  emit();
  watchDflash();
}
let dflashTimer = null;
function watchDflash() {
  if (dflashTimer || !adding(MS.dflashJob)) return;
  dflashTimer = setTimeout(async () => {
    dflashTimer = null;
    try {
      const was = MS.dflashJob, out = await api("api/models/dflash/status");
      MS.dflashJob = out.dflash;
      if (was && out.dflash && was.state !== out.dflash.state && out.dflash.state === "success") {
        toast("success", "DFlash2 drafter ready",
          out.dflash.off ? "The DFlash2 drafter found beside the model drafts again."
                         : `${out.dflash.name} is now the DFlash2 drafter for this model (MTP is off).`, 8000);
        MS.dflashPath = null;
        await loadModels();          // (the model's card's Draft chip shows the change without a reload)
        emit();
        return;
      }
      if (out.dflash && out.dflash.state === "error") {
        MS.dflashErr = out.dflash.error || "The DFlash2 drafter was not changed";
        toast("error", "The DFlash2 drafter was not changed", MS.dflashErr, 12000);
      }
    } catch (e) { /* the server is busy or restarting: asked again */ }
    emit();
    watchDflash();
  }, 1000);
}
function resumeDflash() {
  api("api/models/dflash/status").then((out) => {
    if (adding(out.dflash)) {
      MS.dflashJob = out.dflash;
      emit();
      watchDflash();
    }
  }).catch(() => { /* the server is busy or restarting */ });
}
// The change's stage in the user's words (the server's job.stage: starting, stopping, applying, restarting, done).
function dflashStageText(job) {
  const base = (() => {
    switch (job && job.stage) {
      case "stopping": return "Stopping model…";
      case "applying": return job.off ? "Using the file beside the model…" : "Pointing the model at the drafter…";
      case "restarting": return "Restarting model…";
      case "done": return "Done.";
      default: return "Starting…";
    }
  })();
  const secs = job && job.started ? Math.max(0, Math.round(Date.now() / 1000 - job.started)) : 0;
  return secs >= 3 && job.stage !== "done" ? `${base} (${secs}s)` : base;
}
// The running external-MTP build as a card on this page (the dialog closed/hidden, or another window):
// stage + elapsed, the experts bar, the converter's last lines, and the reload's load bar - the build
// goes on either way (watchMtp polls it), so its progress must be visible somewhere, not only in the dialog.
function MtpJobCard() {
  const job = MS.mtpJob;
  if (!adding(job) || MS.mtpFor === job.file) return null;   // (its dialog shows it)
  const lines = (job.log || []).slice(-6);
  return html`<section class="card mdl-add" aria-label="Building the MTP drafter">
    <div class="mdl-add__head"><b>Building the MTP drafter${job.name ? html` from <code>${esc(job.name)}</code>` : ""}</b>
      <span class="mdl-add__pills"><span class="pill pill--info" role="status"><i class="status__dot is-pulse"></i>${mtpStageText(job)}</span>
      <button type="button" class="btn btn--ghost btn--sm" onClick=${() => openMtp({file: job.file})}>Show</button></span></div>
    ${!(job.stage === "restarting" && job.load) ? AddBar(job, "MTP drafter") : null}
    ${job.stage === "restarting" && job.load ? html`<${LoadBar} l=${job.load} cls="loadbar--inline"/>` : null}
    ${lines.length ? html`<pre class="mdl-setup__log mdl-mtp__log">${lines.join("\n")}</pre>` : null}
  </section>`;
}
function MtpDialog() {
  const box = useRef(null);
  const m = (MS.data && MS.data.models || []).find((x) => x.file === MS.mtpFor);
  if (!m) return null;
  const mtps = m.mtp_source || {}, job = MS.mtpJob;
  const dfs = m.dflash_source || {}, djob = MS.dflashJob;
  const activeJob = adding(job) && job.file === m.file ? job : null;   // (a finished job of another model is not shown)
  const dActiveJob = adding(djob) && djob.file === m.file ? djob : null;
  const busy = MS.mtpApplying || !!activeJob;
  const dBusy = MS.dflashApplying || !!dActiveJob;
  const keys = (e) => {
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape") { e.stopPropagation(); closeMtp(); }
  };
  const active = mtps.active === "external" ? `External: ${mtps.label}`
    : mtps.active === "infile" ? "In-file (the model file's own NextN block)" : "None built";
  const lines = (activeJob && activeJob.log || []).slice(-10);
  const dActive = dfs.active ? `Chosen: ${dfs.label}`
    : dfs.label ? `The file beside the model: ${dfs.label}` : "None";
  const dLines = (dActiveJob && dActiveJob.log || []).slice(-10);
  return html`<div class="dialog-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) closeMtp(); }}>
    <div ref=${box} class="dialog mdl-mtp" role="dialog" aria-modal="true" aria-labelledby="mdl-mtp-title" onKeyDown=${keys}>
      <div class="dialog__head"><h2 id="mdl-mtp-title">Drafting</h2>
        <button type="button" class="icon-btn dialog__close" aria-label=${(busy || dBusy) ? "Hide" : "Close"}
          onClick=${closeMtp}><${Icon} name="close"/></button></div>
      <div class="dialog__body">
        <p><b>${titleOf(m)}</b> drafts with MTP-In (the model file's own NextN block), MTP (an external file, below),
          DFlash (.pack or .gguf, below), or not at all - the same four choices as Settings &gt; Drafting.</p>
        <p class="mdl-dl__txt" role="status">Active now: <b>${active}</b></p>
        ${busy ? html`<div class="mdl-mtp__status" role="status" aria-live="polite"><${Spin}/><span>${mtpStageText(activeJob)}</span></div>
          ${activeJob && !(activeJob.stage === "restarting" && activeJob.load) ? AddBar(activeJob, "MTP drafter") : null}
          ${activeJob && activeJob.stage === "restarting" && activeJob.load ? html`<${LoadBar} l=${activeJob.load} cls="loadbar--inline"/>` : null}
          ${lines.length ? html`<pre class="mdl-setup__log mdl-mtp__log">${lines.join("\n")}</pre>` : null}` : null}
        ${MS.mtpPath ? html`<p class="mdl-dl__txt">Chosen: <code>${esc(MS.mtpPath)}</code></p>` : null}
        <p class="mdl-dl__txt">An external file must be a standalone NextN (MTP) GGUF for this model: same
          architecture, embedding length and expert count, drafting terms checked before anything is built.
          Applying stops the model if it is running, builds the drafter (about a minute), and loads it again;
          the choice is kept when the model is added again.</p>
        ${MS.mtpErr ? html`<div class="mdl-warn mdl-warn--err" role="alert">${esc(MS.mtpErr)}</div>` : null}
        ${dfs.can_change ? html`<hr/>
        <p><b>DFlash2</b> (--draft dflash2): a block-diffusion drafter pack made for this model. It runs <b>alone</b> -
          MTP is off while it drafts, and its memory goes to the expert pool. The file is a DF2P pack (.pack; a
          DFlash2 GGUF also works); applying stops the model if it is running and loads it again.</p>
        <p class="mdl-dl__txt" role="status">Active now: <b>${dActive}</b></p>
        <p class="mdl-dl__txt">On heavily quantized models (Q1), late taps <code>19,23,27,31,35</code> draft steadier than a file's own late tap at layer 36 - add <code>--dflash-tap-override "19,23,27,31,35"</code> to the engine args (Engine settings). A load warning names any early (&lt;10) taps a file carries.</p>
        ${dBusy ? html`<div class="mdl-mtp__status" role="status" aria-live="polite"><${Spin}/><span>${dflashStageText(dActiveJob)}</span></div>
          ${dActiveJob && !(dActiveJob.stage === "restarting" && dActiveJob.load) ? AddBar(dActiveJob, "DFlash2 drafter") : null}
          ${dActiveJob && dActiveJob.stage === "restarting" && dActiveJob.load ? html`<${LoadBar} l=${dActiveJob.load} cls="loadbar--inline"/>` : null}
          ${dLines.length ? html`<pre class="mdl-setup__log mdl-mtp__log">${dLines.join("\n")}</pre>` : null}` : null}
        ${MS.dflashPath ? html`<p class="mdl-dl__txt">Chosen: <code>${esc(MS.dflashPath)}</code></p>` : null}
        ${MS.dflashErr ? html`<div class="mdl-warn mdl-warn--err" role="alert">${esc(MS.dflashErr)}</div>` : null}
        <div class="dialog__actions">
          ${dfs.active ? html`<button type="button" class="btn btn--secondary" disabled=${dBusy || MS.dflashPicking || MS.dflashApplying}
            onClick=${() => applyDflash(m, true)}>${dBusy ? html`<${Spin}/>Applying…` : "Use the file beside the model"}</button>` : null}
          <button type="button" class="btn btn--secondary" disabled=${dBusy || MS.dflashPicking || MS.dflashApplying}
            onClick=${() => pickDflash(m)}>${MS.dflashPicking ? "Choosing…" : "Choose DFlash file…"}</button>
          ${MS.dflashPath ? html`<button type="button" class="btn btn--primary" disabled=${dBusy || MS.dflashPicking || MS.dflashApplying}
            onClick=${() => applyDflash(m, false)}>${dBusy ? html`<${Spin}/>Applying…` : "Apply DFlash2"}</button>` : null}
        </div>` : null}
      </div>
      <div class="dialog__actions">
        <button type="button" class="btn btn--secondary" disabled=${busy || MS.mtpPicking || MS.mtpApplying} onClick=${closeMtp}>${busy ? "Hide" : "Close"}</button>
        ${mtps.active === "external" && mtps.infile ? html`<button type="button" class="btn btn--secondary" disabled=${busy || MS.mtpPicking || MS.mtpApplying}
          onClick=${() => applyMtp(m, true)}>${busy ? html`<${Spin}/>Building…` : "Revert to in-file"}</button>` : null}
        <button type="button" class="btn btn--secondary" disabled=${busy || MS.mtpPicking || MS.mtpApplying}
          onClick=${() => pickMtp(m)}>${MS.mtpPicking ? "Choosing…" : "Choose external MTP file…"}</button>
        ${MS.mtpPath ? html`<button type="button" class="btn btn--primary" disabled=${busy || MS.mtpPicking || MS.mtpApplying}
          onClick=${() => applyMtp(m, false)}>${busy ? html`<${Spin}/>Building…` : "Apply"}</button>` : null}
      </div>
    </div></div>`;
}

// ------------------------------------------------------------ the image-encoder picker (a card's Images chip)
// GLM and Qwen native packs read pictures through mntq-vision and an mmproj file: the server shows this PC's file
// dialog for the .gguf, the page confirms, then POST /api/models/vision points the model at it (the running model
// stops first and loads again after; watched by /api/models/vision/status, like an add).  MS.visionFor: the card
// whose picker is open; MS.visionJob: the change.
function openVision(m) {
  MS.visionFor = m.file;
  MS.visionPath = null;
  MS.visionErr = null;
  emit();
  if (adding(MS.visionJob)) watchVision();
}
function closeVision() {
  MS.visionFor = null;
  emit();
}
async function pickVision(m) {
  MS.visionPicking = true;
  MS.visionErr = null;
  emit();
  try {
    MS.visionPath = (await api("api/models/vision", {method: "POST", body: {file: m.file}})).path || null;
  } catch (e) {
    MS.visionErr = `The file dialog did not open: ${e.message}`;
  }
  MS.visionPicking = false;
  emit();
}
async function applyVision(m, off) {
  if (MS.visionApplying || adding(MS.visionJob)) return;
  MS.visionApplying = true;
  MS.visionErr = null;
  emit();
  try {
    MS.visionJob = (await api("api/models/vision", {method: "POST",
      body: off ? {file: m.file, off: true} : {file: m.file, path: MS.visionPath}})).vision;
  } catch (e) {
    if (e.status === 409) {   // (a change is already running - a double click, another window: follow it, don't fail)
      try { MS.visionJob = (await api("api/models/vision/status")).vision; } catch (ignored) { /* the next poll got it */ }
      if (!adding(MS.visionJob)) MS.visionErr = e.message;
    } else {
      MS.visionErr = e.message;
    }
  }
  MS.visionApplying = false;
  emit();
  watchVision();
}
let visionTimer = null;
function watchVision() {
  if (visionTimer || !adding(MS.visionJob)) return;
  visionTimer = setTimeout(async () => {
    visionTimer = null;
    try {
      const was = MS.visionJob, out = await api("api/models/vision/status");
      MS.visionJob = out.vision;
      if (was && out.vision && was.state !== out.vision.state && out.vision.state === "success") {
        toast("success", "Image encoder ready",
          out.vision.off ? "Pictures are off: the model reads text only."
                         : `${out.vision.name} is now the image encoder for this model.`, 8000);
        MS.visionFor = null;
        MS.visionPath = null;
        await loadModels();          // (the model's card's Images chip shows the change without a reload)
        emit();
        return;
      }
      if (out.vision && out.vision.state === "error") {
        MS.visionErr = out.vision.error || "The image encoder was not changed";
        toast("error", "The image encoder was not changed", MS.visionErr, 12000);
      }
    } catch (e) { /* the server is busy or restarting: asked again */ }
    emit();
    watchVision();
  }, 1000);
}
function resumeVision() {
  api("api/models/vision/status").then((out) => {
    if (adding(out.vision)) {
      MS.visionJob = out.vision;
      emit();
      watchVision();
    }
  }).catch(() => { /* the server is busy or restarting */ });
}

// The change's stage in the user's words (the server's job.stage: starting, stopping, applying, restarting, done).
function visionStageText(job) {
  switch (job && job.stage) {
    case "building": return "Building the image encoder (several minutes, once)…";
    case "stopping": return "Stopping model…";
    case "applying": return job.off ? "Taking the image encoder off…" : "Pointing the model at the encoder…";
    case "restarting": return "Restarting model…";
    case "done": return "Done.";
    default: return "Starting…";
  }
}
function VisionDialog() {
  const box = useRef(null);
  const m = (MS.data && MS.data.models || []).find((x) => x.file === MS.visionFor);
  if (!m) return null;
  const vs = m.vision_source || {}, job = MS.visionJob;
  const activeJob = adding(job) && job.file === m.file ? job : null;   // (a finished job of another model is not shown)
  const busy = MS.visionApplying || !!activeJob;
  const keys = (e) => {
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape") { e.stopPropagation(); closeVision(); }
  };
  const active = vs.active === "encoder" ? `mmproj: ${vs.label}` : "None (text only)";
  const lines = (activeJob && activeJob.log || []).slice(-10);
  return html`<div class="dialog-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) closeVision(); }}>
    <div ref=${box} class="dialog mdl-vision" role="dialog" aria-modal="true" aria-labelledby="mdl-vision-title" onKeyDown=${keys}>
      <div class="dialog__head"><h2 id="mdl-vision-title">Images</h2>
        <button type="button" class="icon-btn dialog__close" aria-label=${busy ? "Hide" : "Close"}
          onClick=${closeVision}><${Icon} name="close"/></button></div>
      <div class="dialog__body">
        <p><b>${titleOf(m)}</b> reads pictures through its image encoder.</p>
        <p class="mdl-dl__txt" role="status">Active now: <b>${active}</b></p>
        ${busy ? html`<div class="mdl-mtp__status" role="status" aria-live="polite"><${Spin}/><span>${visionStageText(activeJob)}</span></div>
          ${activeJob ? AddBar(activeJob, "image encoder") : null}
          ${lines.length ? html`<pre class="mdl-setup__log mdl-mtp__log">${lines.join("\n")}</pre>` : null}` : null}
        ${MS.visionPath ? html`<p class="mdl-dl__txt">Chosen: <code>${esc(MS.visionPath)}</code></p>` : null}
        ${!vs.encoder ? html`<div class="mdl-warn">This copy has no image encoder built yet. Choosing the model's
          mmproj file and applying will build it first (<code>build-vision</code>: llama.cpp's mtmd, several minutes,
          once; the model keeps answering while it builds).</div>` : null}
        <p class="mdl-dl__txt">The file must be the model's mmproj - llama.cpp's vision projector (its header carries the
          clip.* keys). Applying stops the model if it is running, points it at the encoder, and loads it again.</p>
        ${MS.visionErr ? html`<div class="mdl-warn mdl-warn--err" role="alert">${esc(MS.visionErr)}</div>` : null}
      </div>
      <div class="dialog__actions">
        <button type="button" class="btn btn--secondary" disabled=${busy || MS.visionPicking || MS.visionApplying} onClick=${closeVision}>${busy ? "Hide" : "Close"}</button>
        ${vs.active === "encoder" ? html`<button type="button" class="btn btn--secondary" disabled=${busy || MS.visionPicking || MS.visionApplying}
          onClick=${() => applyVision(m, true)}>${busy ? html`<${Spin}/>Working…` : "Take the encoder off"}</button>` : null}
        <button type="button" class="btn btn--secondary" disabled=${busy || MS.visionPicking || MS.visionApplying}
          onClick=${() => pickVision(m)}>${MS.visionPicking ? "Choosing…" : "Choose mmproj file…"}</button>
        ${MS.visionPath ? html`<button type="button" class="btn btn--primary" disabled=${busy || MS.visionPicking || MS.visionApplying}
          onClick=${() => applyVision(m, false)}>${busy ? html`<${Spin}/>Working…` : "Apply"}</button>` : null}
      </div>
    </div></div>`;
}

// The card front's Draft chip dropdown: exactly four items - Off / MTP-In / MTP / DFlash. Off and MTP-In
// apply as settings at once; MTP opens the file picker (choose an external MTP .gguf, then it rebuilds);
// DFlash opens the file picker (choose a .pack or a .gguf, then it applies). The Draft dialog's pickers
// are the same flows, kept for the running build/revert jobs it shows.
async function applyDraftChip(m, patch) {
  MS.draftMenu = null; MS.draftKindStep = false; emit();
  if (m.running && MS.data.restarts) {
    const ok = await confirmDialog(`Restart ${titleOf(m)} with this drafting?`,
      `<p>Mantiq saves the drafting into <code>${esc(m.file)}</code> and loads the model again with it. That takes a few minutes.</p>` +
      `<ul><li>Your chats stay here; the next answer reads the chat again.</li>` +
      `<li>Apps using the API get a “try again” until it is back.</li></ul>`, "Change and restart");
    if (!ok) return;
  }
  const settings = toSend({...JSON.parse(JSON.stringify(m.settings)), ...patch});
  try {
    const out = await api("api/models/settings", {method: "POST", body: {file: m.file, settings}});
    if (out.restarts) { watchRestart({why: "settings", file: m.file, name: titleOf(m), fromName: titleOf(m)}); return; }
    toast("success", "Drafting changed", m.running
      ? `Saved into ${m.file}. It applies from Mantiq's next start.`
      : `Saved into ${m.file}. ${titleOf(m)} starts with it when you switch to it.`, 8000);
    loadModels();
  } catch (e) {
    toast("error", "Drafting not changed", e.message, 12000);
  }
  emit();
}

// ⚡ Fast Mode: one toggle for the whole lossless speed recipe (DFlash2 pack solo + --spec 8 +
// --tree-verify, FP16 KV).  Saved as the model's `fast_mode` setting (models.apply writes the flags);
// on a running model it restarts like a drafting change.  Greedy-only in the engine: the chat
// temperature locks to 0 while it is on (settings.js), sampled requests keep the linear path.
async function applyFastChip(m) {
  const on = !m.settings.fast_mode;
  if (m.running && MS.data.restarts) {
    const ok = await confirmDialog(`${on ? "Turn ⚡ Fast Mode on" : "Turn ⚡ Fast Mode off"} for ${titleOf(m)}?`,
      on
        ? `<p>Mantiq saves Fast Mode into <code>${esc(m.file)}</code> and loads the model again with it: DFlash2 drafting with <b>tree verification</b> (<code>--tree-verify</code>), the full draft block and FP16 KV. That takes a few minutes.</p>` +
          `<ul><li>The same answers, faster - verification decides every token. Sampled chats keep the normal path.</li>` +
          `<li>Chat temperature locks to 0 while Fast Mode is on (tree verification is greedy-only).</li></ul>`
        : `<p>Mantiq saves the Fast Mode change into <code>${esc(m.file)}</code> and loads the model again without tree verification.</p>`,
      on ? "Turn on and restart" : "Turn off and restart");
    if (!ok) return;
  }
  const settings = toSend({...JSON.parse(JSON.stringify(m.settings)), fast_mode: on});
  try {
    const out = await api("api/models/settings", {method: "POST", body: {file: m.file, settings}});
    if (out.restarts) { watchRestart({why: "settings", file: m.file, name: titleOf(m), fromName: titleOf(m)}); return; }
    toast("success", "Fast Mode changed", m.running
      ? `Saved into ${m.file}. It applies from Mantiq's next start.`
      : `Saved into ${m.file}. ${titleOf(m)} starts with it when you switch to it.`, 8000);
    loadModels();
  } catch (e) {
    toast("error", "Fast Mode not changed", e.message, 12000);
  }
  emit();
}

// MTP from the front dropdown: pick the external .gguf, then build it (the Draft dialog's flow, without
// opening the dialog). Cancelling the picker changes nothing.
async function pickMtpChip(m) {
  MS.draftMenu = null; MS.draftKindStep = false; emit();
  MS.mtpPath = null;
  await pickMtp(m);
  if (MS.mtpErr) { toast("error", "MTP file not chosen", MS.mtpErr, 12000); return; }
  if (MS.mtpPath) { await applyMtp(m, false); if (MS.mtpErr) toast("error", "MTP not changed", MS.mtpErr, 12000); }
}
// DFlash from the front dropdown: pick the drafter file (.pack DF2P or legacy .gguf), then apply it.
async function pickDflashChip(m) {
  MS.draftMenu = null; MS.draftKindStep = false; emit();
  MS.dflashPath = null;
  await pickDflash(m);
  if (MS.dflashErr) { toast("error", "DFlash file not chosen", MS.dflashErr, 12000); return; }
  if (MS.dflashPath) { await applyDflash(m, false); if (MS.dflashErr) toast("error", "DFlash not changed", MS.dflashErr, 12000); }
}

// ------------------------------------------------------------------ a model's card
function Card({m}) {
  const draftBtn = useRef(null);
  const s = m.settings, open = !!MS.details[m.file], editing = MS.edit === m.file, r = MS.restart;
  const switchingTo = r && r.why === "switch" && r.file === m.file;
  const restarting = m.running && r && r.why === "settings";
  // (the server's word over this tab's: the switch target running with nothing loading is Running,
  // whatever stale restart this tab still carries - reconcileLoaded clears it on a Models refresh,
  // this keeps the pill right between refreshes; the card being switched away is the other one)
  const serverLoaded = !!(MS.data && MS.data.loaded && !(MS.data.load && MS.data.load.state === "loading"));
  const targetLoaded = !!(switchingTo && m.running && serverLoaded);
  const stopping = m.running && r && r.why === "switch" && !switchingTo;
  const loading = switchingTo && !targetLoaded;
  const loadBusy = MS.loadBusy && !(serverLoaded && m.running);
  // (the running config with nothing loaded shows as a normal model: no Load/Unload button, Switch to this;
  // the model a switch is leaving likewise turns normal at once - no Stopping pill while it stops)
  const idleUnloaded = m.running && MS.data && !MS.data.loaded && !loadBusy && !r;
  const live = m.running && !idleUnloaded && !stopping;
  const mtps = m.mtp_source || {};
  const draftGgml = ["metal", "cpu", "vulkan"].includes(m.backend);   // (the ggml builds have no DFlash)
  const fastAvail = m.family === "qwen" && !draftGgml && !!(m.choices && m.choices.fast_mode);   // (a DF2P pack is on this PC)
  const vs = m.vision_source || {};
  const dfs = m.dflash_source || {};
  // (a drafter change running for THIS card: the chip already names the drafter being set - the
  // saved config only catches up at the change's applying stage, and the card must not keep showing
  // the old drafter while the new one is being applied/loaded.  DFlash takes precedence: it runs
  // alone, replacing whatever MTP was drafting)
  const dflashJob = adding(MS.dflashJob) && MS.dflashJob.file === m.file ? MS.dflashJob : null;
  const mtpJob = adding(MS.mtpJob) && MS.mtpJob.file === m.file ? MS.mtpJob : null;
  const draftValue = dflashJob
    ? (dflashJob.off ? "DFlash · beside model (applying…)"
                     : `DFlash · ${dflashJob.name || "chosen file"} (applying…)`)
    : mtpJob
    ? (mtpJob.revert ? "MTP-In (building…)" : `MTP · ${mtpJob.name || "external file"} (building…)`)
    : s.draft === "dflash2" ? (dfs.label ? `DFlash · ${dfs.label}` : "DFlash")
    : s.draft === "mtp" ? (mtps.active === "external" ? `MTP · ${mtps.label}` : "MTP")
    : s.draft === "mtp-in" ? "MTP-In" : DRAFTS[s.draft] || s.draft;
  const imagesValue = s.images ? (vs.active === "encoder" ? `on · ${vs.label}` : "on") : "off";
  const chips = [["Context", ctxfmt(s.context)], ["Draft", draftValue], ["GPUs", s.gpus.join(", ") || "–"],
                 ["Images", imagesValue], ...(s.parallel > 1 ? [["At once", String(s.parallel)]] : [])];
  const about = [m.backend === "hip" ? "HIP" : "CUDA", size(m.size), setUpOn(m.written)].filter(Boolean).join(" · ");
  const facts = [["Config", m.path, true], ["Start script", m.script ? `./${m.script}` : "–", !!m.script], ["Model folder", m.folder || "–", true],
                 ["Port", m.port ? String(m.port) : "7711"], ["API model name", m.model, true]];
  return html`<section class=${`card mdl-card${live ? " is-running" : ""}${loading ? " is-loading" : ""}`} aria-label=${titleOf(m)}>
    <div class="mdl-card__head">
      <${ModelLogo} model=${m.model} size=${44}/>
      <span class="mdl-card__name"><span><b>${modelShort(m)}</b><span class="mdl-badge">${m.family === "qwen" ? String(m.quant).toUpperCase() : m.quant}</span></span>
        <span class="mdl-card__about">${about}</span></span>
      ${live ? html`<span class=${`pill pill--${stopping ? "warn" : restarting || loadBusy ? "info" : MS.data.loaded ? "accent" : "warn"}`} role="status">
          <i class=${`status__dot${stopping || restarting || loadBusy ? " is-pulse" : ""}`}></i>${stopping ? "Stopping…" : restarting ? "Restarting…"
            : loadBusy ? "Loading…" : MS.data.loaded ? "Running" : "Unloaded"}</span>`
        : loading ? html`<span class="pill pill--info" role="status"><i class="status__dot is-pulse"></i>Loading…</span>`
        : !m.ok ? html`<span class="pill pill--warn" title=${m.missing || ""}>${m.missing && m.missing.startsWith("its model files") ? "Files missing" : "Incomplete"}</span>`
        : html`<button type="button" class="btn btn--secondary btn--sm" disabled=${!!r} onClick=${() => switchTo(m)}><${Icon} name="swap" sm/>Switch to this</button>`}
    </div>
    <div class="mdl-chips">${chips.map(([k, v]) => k === "Draft" && m.family === "qwen"
      ? html`<span><button type="button" ref=${draftBtn} class="mdl-chip mdl-chip--btn" title="Drafting: Off, MTP-In, MTP or DFlash"
          aria-haspopup="menu" aria-expanded=${String(MS.draftMenu === m.file)}
          onClick=${() => { MS.draftKindStep = false; MS.draftMenu = MS.draftMenu === m.file ? null : m.file; emit(); }}><span>${k}</span><b>${v} ▾</b></button>
        <${Menu} open=${MS.draftMenu === m.file} label="Drafting" align="left" anchor=${draftBtn}
          onClose=${() => { MS.draftMenu = null; MS.draftKindStep = false; emit(); }}>
          <${MenuItem} label="Off" sub="no drafts" checked=${s.draft === "none"}
            onClick=${() => applyDraftChip(m, {draft: "none"})}/>
          ${m.choices.draft.includes("mtp-in") || mtps.infile ? html`<${MenuItem} label="MTP-In" sub="the model file's own NextN block"
            checked=${s.draft === "mtp-in"}
            onClick=${async () => { MS.draftMenu = null; emit();
              if (mtps.active === "external") await applyMtp(m, true);   // rebuild from the in-file block
              else await applyDraftChip(m, {draft: "mtp-in"}); }}/>` : null}
          <${MenuItem} label="MTP" sub=${mtps.active === "external" ? (mtps.label || "external file") : "choose a .gguf, then rebuild"}
            checked=${s.draft === "mtp"} onClick=${() => pickMtpChip(m)}/>
          ${draftGgml ? null : html`<${MenuItem} label="DFlash" sub=${s.draft === "dflash2" ? ((s.dflash_kind === "gguf" ? ".gguf" : ".pack") + " drafter") : "choose a .pack or .gguf"}
            checked=${s.draft === "dflash2" || !!dflashJob} onClick=${() => pickDflashChip(m)}/>`}
        <//></span>`
      : k === "Images" && vs.can_change
      ? html`<button type="button" class="mdl-chip mdl-chip--btn" title="Choose an image encoder (mmproj)"
          aria-haspopup="dialog" onClick=${() => openVision(m)}><span>${k}</span><b>${v}</b></button>`
      : html`<span class="mdl-chip"><span>${k}</span><b>${v}</b></span>`)}
      ${m.family === "qwen" ? html`<button type="button" class=${`mdl-chip mdl-chip--btn mdl-chip--fast${s.fast_mode ? " is-on" : ""}`}
          disabled=${!fastAvail} aria-pressed=${String(!!s.fast_mode)}
          title=${fastAvail ? (s.fast_mode ? "⚡ Fast Mode on: DFlash2 tree verification - click to turn off" : "⚡ Fast Mode: DFlash2 + tree verification, the fastest lossless setup (greedy, temperature 0)")
                             : "⚡ Fast Mode needs a DFlash2 .pack drafter for this model"}
          onClick=${() => applyFastChip(m)}><span>⚡ Fast</span><b>${s.fast_mode ? "on" : "off"}</b></button>` : null}</div>
    ${dflashJob ? html`<div class="mdl-mtp__status" role="status"><${Spin}/><span>${dflashStageText(dflashJob)}</span>
        <button type="button" class="btn btn--ghost btn--sm" onClick=${() => openMtp(m)}>Show</button></div>
      ${!(dflashJob.stage === "restarting" && dflashJob.load) ? AddBar(dflashJob, "DFlash2 drafter") : null}
      ${dflashJob.stage === "restarting" && dflashJob.load ? html`<${LoadBar} l=${dflashJob.load} cls="loadbar--inline"/>` : null}` : null}
    ${mtpJob ? html`<div class="mdl-mtp__status" role="status"><${Spin}/><span>${mtpStageText(mtpJob)}</span>
        <button type="button" class="btn btn--ghost btn--sm" onClick=${() => openMtp(m)}>Show</button></div>
      ${!(mtpJob.stage === "restarting" && mtpJob.load) ? AddBar(mtpJob, "MTP drafter") : null}
      ${mtpJob.stage === "restarting" && mtpJob.load ? html`<${LoadBar} l=${mtpJob.load} cls="loadbar--inline"/>` : null}` : null}
    ${S.load && S.load.state !== "done" && !dflashJob && !mtpJob && (loading || (m.running && !(r && r.why === "switch")))
      ? html`<${LoadBar} l=${S.load} cls="loadbar--inline" onCancel=${(r || MS.loadHere) ? cancelBar : null}/>` : null}
    ${m.missing && !m.running ? html`<div class="mdl-warn">It can't start: ${m.missing}. Run the setup again to repair it (<code>./mntq.sh --setup</code>).</div>` : null}
    <div class="mdl-card__foot">
      <span class="mdl-card__file"><code>${m.file}</code><span>·</span><span>${live ? "running now" : m.used ? `last used ${relTime(m.used * 1000)}` : ""}</span></span>
      <span class="mdl-card__acts">
        ${live ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${() => showView("monitor")}><${Icon} name="activity" sm/>Monitor</button>` : null}
        ${live && MS.data.can_unload && !r ? html`<button type="button" class="btn btn--ghost btn--sm" disabled=${!!loadBusy}
          onClick=${() => loadOrUnload(MS.data.loaded ? "unload" : "load")}><${Icon} name=${MS.data.loaded ? "stop" : "refresh"} sm/>${MS.data.loaded ? "Unload" : "Load"}</button>` : null}
        <button type="button" class=${`btn btn--ghost btn--sm${editing ? " is-on" : ""}`} aria-expanded=${String(editing)} disabled=${!m.ok}
          onClick=${() => openEditor(m)}><${Icon} name="sliders" sm/>Engine settings</button>
        <button type="button" class="btn btn--ghost btn--sm" aria-expanded=${String(open)} onClick=${() => { MS.details[m.file] = !open; emit(); }}>
          Details<${Icon} name="chevron" sm cls=${`chev${open ? "" : " is-closed"}`}/></button>
        ${m.running && !MS.data.restarts ? null : html`<button type="button" class="btn btn--ghost btn--sm" aria-haspopup="dialog"
          aria-label=${`Delete ${titleOf(m)}`} disabled=${!!r} onClick=${() => askDelete(m)}><${Icon} name="trash" sm/>Delete</button>`}
      </span>
    </div>
    ${open ? html`<dl class="mdl-facts">${facts.map(([k, v, mono]) => html`<dt>${k}</dt><dd style=${mono ? `font-family:${MONO}` : ""}>${v}</dd>`)}</dl>` : null}
    ${editing ? html`<${Editor} m=${m} key=${m.file}/>` : null}
  </section>`;
}

// ------------------------------------------------------------------ the page
export function ModelsPage() {
  useEffect(() => { loadModels(); resumeAdd(); resumeMtp(); resumeVision(); resumeDflash(); }, []);
  const phone = isPhone(), D = MS.data, r = MS.restart;
  return html`<main class="mon mdl">
    ${phone ? html`<header class="chat-head chat-head--float">
        <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
        <span class="model-btn model-btn--phone">Models</span>
        <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></header>`
      : !S.sideOpen ? html`<header class="chat-head"><div class="chat-head__left">
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label="New chat" title="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></div></header>` : null}
    <div class="mon__scroll"><div class="mon__page mdl__page">
      <div class="mon__head">
        <div><h1>Models</h1><p>The models set up on this machine. Mantiq runs one at a time.</p></div>
        <div class="mon__acts"><button type="button" class=${`btn btn--secondary btn--sm${MS.picking ? " is-on" : ""}`} disabled=${MS.picking || adding(MS.addLocal)}
            onClick=${addLocalModel}><${Icon} name="folder-plus" sm/>${MS.picking ? "Choosing…" : "Add Local Model"}</button></div>
      </div>
      <${AddLocal}/>
      <${MtpJobCard}/>
      ${r ? html`<div class="callout callout--info" role="status"><${Icon} name="info" sm/><span>
          <b>${r.why === "switch" ? `Switching to ${r.name}.` : r.why === "delete-last" ? `Deleting ${r.name} and stopping.`
            : `Restarting ${r.name} with the new engine settings.`}</b>
          ${" "}${r.why === "delete-last" ? "Mantiq finishes the answer it is writing, takes the model off the list, and opens again with nothing set up. This page reloads when it is back." : "Mantiq finishes the answer it is writing, then loads the model (a few minutes). This page reloads when it is back."}</span></div>` : null}
      ${MS.gone ? html`<div class="callout callout--ok" role="status"><${Icon} name="check" sm/><span>
          <b>${MS.gone.name} is deleted.</b>${" "}${MS.gone.files ? `${bytes(MS.gone.freed)} freed on the disk.`
            : MS.gone.folder ? `Its files stay in ${MS.gone.folder}.` : ""}${MS.gone.users.length
            ? ` ${and(MS.gone.users)} ${MS.gone.users.length > 1 ? "draft" : "drafts"} with MTP now.` : ""}</span>
          <button type="button" class="icon-btn icon-btn--sm" aria-label="Dismiss" onClick=${() => { MS.gone = null; emit(); }}><${Icon} name="close" sm/></button></div>` : null}
      ${MS.err && !D ? html`<div class="card mon__wait">${MS.err}</div>`
        : !D ? html`<div class="card mon__wait">Reading the models…</div>`
        : D.models.map((m) => html`<${Card} m=${m} key=${m.file}/>`)}
      ${D && D.models.length ? html`<p class="mdl-foot"><${Icon} name="info" sm/><span>${D.restarts
        ? "Switching, or saving the running model's engine settings, starts Mantiq again through its start script, as a port change does. Each model keeps its own chat settings."
        : "This server was not started by mntq.sh or START-MNTQ.bat, so it cannot start again by itself: a switch or new settings apply from Mantiq's next start."}</span></p>` : null}
    </div></div>
    ${MS.del ? html`<${DeleteDialog} key=${MS.del.m.file}/>` : null}
    ${MS.mtpFor ? html`<${MtpDialog} key=${MS.mtpFor}/>` : null}
    ${MS.visionFor ? html`<${VisionDialog} key=${MS.visionFor}/>` : null}
    <${AddSetup}/>
  </main>`;
}
