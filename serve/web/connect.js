// serve/web/connect.js - the Connect page: point an external coding agent (OpenCode, Pi, Hermes) at this server.
// GET /api/connect/status says what is saved where; POST /api/connect/apply writes the provider (merged,
// backed up); POST /api/connect/check audits the saved config and probes the server with one tool call.
// All the logic lives in mantiq_core/connect.py; this page only presents it.
import {html, useEffect} from "./preact.js";
import {SPRITE, api, ctxfmt, fmt} from "./lib.js";
import {S, copyText, emit, toast} from "./state.js";
import {newChat} from "./chats.js";
import {setSide} from "./sidebar.js";
import {Icon} from "./ui.js";
import {isPhone} from "./lib.js";

// the page's own state (beside S: nothing else reads it)
const CN = {data: null, err: null, busy: "", checks: {}, show: {}};

export async function loadConnect() {
  try {
    CN.data = await api("api/connect/status");
    CN.err = null;
  } catch (e) {
    CN.err = e.message;
  }
  emit();
  return CN.data;
}

const TITLES = {opencode: "OpenCode", pi: "Pi", hermes: "Hermes"};
const STATE_BADGE = {
  "connected": ["ok", "Connected"],
  "needs-update": ["warn", "Needs update"],
  "not-configured": ["muted", "Not configured"],
};

async function apply(harness) {
  CN.busy = harness;
  emit();
  try {
    const r = await api("api/connect/apply", {method: "POST", body: {harness}});
    toast("success", `${TITLES[harness]} connected`, `${r.path}` +
      (r.backup_path ? `\nBackup of the previous file: ${r.backup_path.split(/[\\/]/).pop()}` : ""));
    await loadConnect();
  } catch (e) {
    toast("error", "Could not write the config", e.message, 9000);
  } finally {
    CN.busy = "";
    emit();
  }
}

async function check(harness) {
  CN.busy = harness;
  CN.checks[harness] = null;
  emit();
  try {
    CN.checks[harness] = await api("api/connect/check", {method: "POST", body: {harness}});
  } catch (e) {
    CN.checks[harness] = {ok: false, elapsed_ms: 0,
      steps: [{name: "Tool call", ok: false, detail: e.message}]};
  } finally {
    CN.busy = "";
    emit();
  }
}

const Steps = ({h}) => {
  const r = CN.checks[h];
  if (!r) return null;
  return html`<div class="cn-steps" aria-label=${`Connection check for ${TITLES[h]}`}>
    ${r.steps.map((s, i) => html`<div class="cn-step" key=${i}>
      <span class=${`badge badge--${s.ok ? "ok" : "danger"}`}><i class="badge__dot"></i>${s.ok ? "[OK]" : "[FAIL]"}</span>
      <b>${s.name}</b><span class="cn-step__detail">${s.detail}</span></div>`)}
    <div class="cn-step__meta">${fmt(r.elapsed_ms)} ms</div>
  </div>`;
};

// the harness's own logo in the square the model cards use for a model's logo (sprite.svg: i-opencode, i-pi, i-hermes)
const HarnessLogo = ({h}) => html`<span class="model-logo" aria-hidden="true">
  <svg viewBox=${h === "pi" ? "0 0 800 800" : h === "hermes" ? "0 0 1024 1024" : "0 0 24 24"} width="44" height="44"><use href=${`${SPRITE}#i-${h}`}/></svg></span>`;

function Card({h}) {
  const c = CN.data.harnesses[h];
  const [tone, label] = STATE_BADGE[c.state] || STATE_BADGE["not-configured"];
  const t = c.target, busy = CN.busy === h, snippet = JSON.stringify(c.snippet, null, 2);
  const chips = [["Model", t.model], ["Context", ctxfmt(t.context)],
                 ["Input limit", ctxfmt(t.input_limit)], ["Output cap", ctxfmt(t.output_cap)]];
  return html`<section class="card mdl-card" aria-label=${TITLES[h]}>
    <div class="mdl-card__head">
      <${HarnessLogo} h=${h}/>
      <span class="mdl-card__name"><span><b>${TITLES[h]}</b></span>
        <span class="mdl-card__about">${c.detail}</span></span>
      <span class=${`badge badge--${tone}`} role="status"><i class="badge__dot"></i>${label}</span>
    </div>
    <div class="mdl-chips">${chips.map(([k, v]) => html`<span class="mdl-chip"><span>${k}</span><b>${v}</b></span>`)}
      <span class="mdl-chip"><span>Server</span><b>${t.base_url}</b></span></div>
    <div class="mdl-card__foot">
      <span class="mdl-card__file"><code>${c.path}</code></span>
      <span class="mdl-card__acts">
        <button type="button" class="btn btn--primary btn--sm" disabled=${busy} onClick=${() => apply(h)}>
          <${Icon} name="link" sm/>${c.state === "connected" ? "Update Config" : "Connect"}</button>
        <button type="button" class="btn btn--secondary btn--sm" disabled=${busy} onClick=${() => check(h)}>
          <${Icon} name="activity" sm/>${busy ? "Testing…" : "Test Connection"}</button>
        <button type="button" class="btn btn--ghost btn--sm" aria-expanded=${String(!!CN.show[h])}
          onClick=${() => { CN.show[h] = !CN.show[h]; emit(); }}>
          <${Icon} name="code" sm/>${CN.show[h] ? "Hide JSON" : "View / Copy JSON"}</button>
      </span>
    </div>
    <${Steps} h=${h}/>
    ${CN.show[h] ? html`<span>
      <pre class="mdl-cmd">${snippet}</pre>
      <div class="mdl-card__acts"><button type="button" class="btn btn--ghost btn--sm"
        onClick=${() => copyText(snippet, true).then(() => toast("success", "Copied", "The provider JSON is on your clipboard."))}>
        <${Icon} name="copy" sm/>Copy JSON</button></div></span>` : null}
  </section>`;
}

export function ConnectPage() {
  useEffect(() => { loadConnect(); }, []);
  const phone = isPhone(), D = CN.data;
  return html`<main class="mon mdl cn">
    ${phone ? html`<header class="chat-head chat-head--float">
        <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
        <span class="model-btn model-btn--phone">Connect</span>
        <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></header>`
      : !S.sideOpen ? html`<header class="chat-head"><div class="chat-head__left">
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label="New chat" title="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></div></header>` : null}
    <div class="mon__scroll"><div class="mon__page mdl__page">
      <div class="mon__head">
        <div><h1>Connect</h1><p>Point a coding agent — OpenCode, Pi or Hermes — at this server. Connect writes its
          provider into the agent's own config (merged, with a backup); Test Connection proves the saved
          config reaches this server and comes back with a tool call.</p></div>
      </div>
      ${CN.err && !D ? html`<div class="card mon__wait">${CN.err}</div>`
        : !D ? html`<div class="card mon__wait">Reading the connection state…</div>`
        : Object.keys(D.harnesses).map((h) => html`<${Card} h=${h} key=${h}/>`) }
      <p class="mdl-foot"><${Icon} name="info" sm/><span>On this machine the config is written for you. From
        another device, use View / Copy JSON and paste the entry into the harness's config there — the
        server address in it is this machine's, so it must be reachable from that device.</span></p>
    </div></div>
  </main>`;
}
