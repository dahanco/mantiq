// serve/web/chat-view.js - the chat: its header (the model menu, the context meter, the chat's ⋯ menu), the messages
// (an answer is painted in place while it streams), the message box with its thinking speedometer, and a new chat's
// greeting: the model that answers it and ideas to start from.
import {Component, html, useEffect, useLayoutEffect, useRef, useState} from "./preact.js";
import {SPRITE, api, coarse, ctxfmt, esc, fmt, hasModel, headers, isPhone, modelName, modelShort, timeStr, tokfmt} from "./lib.js";
import {LEVELS, P, PRESET_NAMES, S, copyText, emit, presetOf, savePrefs, setWebSearch, thinkPill, thinkTitles, toast} from "./state.js";
import {mcpOn, speculationView} from "./server.js";
import {addFiles, cancelEdit, chatView, ctxMeter, editMessage, escapeThinking, focusInput, newChat, painters,
        regenerate, removeAttachment, scrollDown, send, setThinking, stopAnswer, thinkingOf,
        updateCtxMeter} from "./chats.js";
import {markdown, onCodeClick, patchHtml, streamingMarkdown} from "./md.js";
import {ChatMenuItems, openSettings, setSide, showView, status, usd} from "./sidebar.js";
import {MS, loadModels} from "./models.js";
import {CODING_IDEAS} from "./turbo-core.js";
import {Gauge, Icon, Menu, MenuItem, MenuSep, ModelLogo, useDismiss} from "./ui.js";

// ------------------------------------------------------------------ the header
function MeterRing({c}) {
  const pct = Math.max(c.pct, 1.5);
  return html`<svg class="meter__ring" viewBox="0 0 20 20" aria-hidden="true"><circle class="meter__track" cx="10" cy="10" r="8"/>
    <circle class="meter__fill" cx="10" cy="10" r="8" pathLength="100" stroke-dasharray=${`${pct.toFixed(1)} 100`}/></svg>`;
}
function Meter() {
  const c = ctxMeter();
  if (!c) return null;
  return html`<span class=${`meter${c.level ? ` meter--${c.level}` : ""}`} title=${c.title} role="img" aria-label=${c.title}>
    <${MeterRing} c=${c}/>${c.approx ? "≈" : ""}${tokfmt(c.tokens)} / ${ctxfmt(c.max)}</span>`;
}

// the model's face, how it is - Ready or Writing - its speed, the drafts the last answer kept, and the context meter,
// beside its name in the header (a click: the Monitor).  The speed and the context are part of this block, not separate
// ones: here they stay for the whole conversation, while a model card (which also shows them) fades out once the chat starts
function ModelStatus() {
  const st = status(false);
  const m = S.metrics, live = (m && m.live) || {};
  const writing = live.state === "generating" && live.tok_s;             // the rate it writes at now, while it is writing
  const last = m && (m.requests || [])[0];
  const v = writing ? live.tok_s : last && last.decode_tok_s;            // otherwise the last answer's rate
  const tok = v == null ? "–" : fmt(v, v < 10 ? 1 : 0);
  const name = hasModel(S.health) ? (S.health.model_label || modelName(S.health.model)) : "No model running";
  // the drafts a drafter offered that the model kept: the finished answer's own, once it ends, and whenever any drafter
  // is drafting for it - the MTP drafter and/or the prompt lookup.  A config with both switched off, or a request that
  // asked for none, shows nothing here.
  const spec = m ? speculationView(m) : null;
  const drafts = !writing && spec && spec.state === "kept" && spec.accepted != null ? spec : null;
  return html`<button type="button" class="hdr-status" onClick=${() => showView("monitor")}
    title=${`${name} - ${st.text}${v == null ? "" : ` · ${tok} tok/s`}. Open the Monitor`}>
    <${ModelLogo} model=${S.health.model} size=${22}/>
    <span class=${`status status--${st.tone}`}><i class="status__dot"></i>${st.text}</span>
    ${m ? html`<span class=${`hdr-status__speed${writing ? " is-live" : ""}`} role="img"
      aria-label=${v == null ? "No speed yet" : `${tok} tokens per second`}
      title=${writing ? "The speed it writes at now" : v == null ? "No answer yet in this session" : "The last answer's speed"}>
      <b>${tok}</b><small>tok/s</small></span>` : null}
    ${drafts ? html`<span class="hdr-status__drafts" role="img"
      aria-label=${`${fmt(drafts.pct, 0)}% of the drafts accepted (${fmt(drafts.accepted)} of ${fmt(drafts.offered)})`}
      title=${`The drafts the model kept of those it offered in the last answer: ${fmt(drafts.pct, 0)}% (${fmt(drafts.accepted)} of ${fmt(drafts.offered)})`}>
      <b>${fmt(drafts.pct, 0)}%</b><small>draft accept</small></span>` : null}
    <${Meter}/></button>`;
}

function ModelMenu({open, close, anchor}) {
  const h = S.health, preset = presetOf(P), c = ctxMeter();
  useEffect(() => { if (open && !MS.data) loadModels(); }, [open]);   // (the Models row says how many are set up)
  const go = (s) => () => { close(); openSettings(s); };
  return html`<${Menu} open=${open} onClose=${close} anchor=${anchor} label="Model" align="left" cls="model-menu" width=${340}>
    <div class="model-menu__card"><${ModelLogo} model=${h.model} size=${36}/>
      <span><b>${modelShort(h)}</b><span>${h.model_label || h.model} · on this machine${h.version ? ` · v${h.version}` : ""}</span></span></div>
    <${MenuSep}/>
    ${c && isPhone() ? html`<div class="model-menu__meter"><${MeterRing} c=${c}/><span>${c.why}: ${c.approx ? "≈" : ""}${fmt(c.tokens)} of ${fmt(c.max)} tokens</span></div>` : null}
    <button type="button" role="menuitem" class="menu__item" onClick=${go("model")}><span class="menu__label">Context size</span>
      <span class="menu__sub">${h.max_context ? ctxfmt(h.max_context) : "–"}</span><${Icon} name="chevron" sm cls="chev is-closed"/></button>
    <button type="button" role="menuitem" class="menu__item" onClick=${go("chat")}><span class="menu__label">Sampling</span>
      <span class="menu__sub">${preset ? PRESET_NAMES[preset] : "Custom"}</span><${Icon} name="chevron" sm cls="chev is-closed"/></button>
    <${MenuSep}/>
    <button type="button" role="menuitem" class="menu__item" onClick=${() => { close(); showView("models"); }}>
      <span class="menu__label">Models</span><span class="menu__sub">${MS.data ? `${MS.data.models.length} set up` : "Switch, settings"}</span>
      <${Icon} name="chevron" sm cls="chev is-closed"/></button>
  <//>`;
}

// (empty: a new chat - its model card says which model answers, so no model button or context meter up here)
function Header({empty}) {
  const [model, setModel] = useState(false), [opts, setOpts] = useState(false);
  const mBtn = useRef(null), oBtn = useRef(null);
  const name = modelShort(S.health);   // (the short form here: "SignOfFour Coder"; the menu's line below it has the files too)
  if (isPhone()) {
    return html`<header class="chat-head chat-head--float">
      <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
      ${empty ? html`<span></span>` : html`<button type="button" ref=${mBtn} class="model-btn model-btn--phone" aria-haspopup="menu" aria-expanded=${String(model)}
        onClick=${() => setModel(!model)}><span class="model-btn__name">${name}</span><${Icon} name="chevron" sm/></button>`}
      <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button>
      ${empty ? null : html`<${ModelMenu} open=${model} close=${() => setModel(false)} anchor=${mBtn}/>`}
    </header>`;
  }
  return html`<header class="chat-head">
    <div class="chat-head__left">
      ${S.sideOpen ? null : html`
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label="New chat" title="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button>`}
      ${empty ? null : html`<span class="anchor">
        <button type="button" ref=${mBtn} class=${`model-btn${model ? " is-open" : ""}`} aria-haspopup="menu" aria-expanded=${String(model)}
          title=${S.health.model} onClick=${() => setModel(!model)}><span class="model-btn__name">${name}</span><${Icon} name="chevron" sm/></button>
        <${ModelMenu} open=${model} close=${() => setModel(false)} anchor=${mBtn}/>
      </span>`}
      ${empty ? null : html`<${ModelStatus}/>`}
    </div>
    <div class="chat-head__right">
      <span class="anchor">
        <button type="button" ref=${oBtn} class="icon-btn" aria-label="Chat options" title="Chat options" aria-haspopup="menu"
          aria-expanded=${String(opts)} onClick=${() => setOpts(!opts)}><${Icon} name="ellipsis"/></button>
        <${Menu} open=${opts} onClose=${() => setOpts(false)} anchor=${oBtn} label="Chat options" width=${250}>
          <${ChatMenuItems} c=${S.current} close=${() => { setOpts(false); if (oBtn.current) oBtn.current.focus(); }}/>
        <//>
      </span>
    </div>
  </header>`;
}

// ------------------------------------------------------------------ messages
function UserMsg({m, i}) {
  const [copied, setCopied] = useState(false);
  const copy = () => { copyText(m.text, true); setCopied(true); setTimeout(() => setCopied(false), 1500); };
  return html`<div class="you" data-id=${m.id}>
    ${(m.files || []).length || (m.images || []).length ? html`<div class="you__files">
      ${(m.files || []).map((f) => html`<span class="chip"><${Icon} name="attach" sm/>${f.name}</span>`)}
      ${(m.images || []).map((im) => im.url ? html`<img src=${im.url} alt=${im.name || "picture"}/>`
                                            : html`<span class="chip"><${Icon} name="image" sm/>${im.name || "picture"}</span>`)}</div>` : null}
    ${m.text ? html`<div class="you__bubble" dir="auto">${m.text}</div>` : null}
    <div class="you__actions"><span class="you__time">${m.time ? timeStr(m.time) : ""}</span>
      <button type="button" class="icon-btn icon-btn--sm" aria-label="Edit and send again" title="Edit" onClick=${() => editMessage(i)}><${Icon} name="edit" sm/></button>
      <button type="button" class="icon-btn icon-btn--sm" aria-label="Copy" title="Copy" onClick=${copy}><${Icon} name=${copied ? "check" : "copy"} sm/></button>
    </div></div>`;
}

// One MCP tool call in the answer: a compact block (name, state, a one-line preview) that opens to the arguments and the
// result as the model read it.  Its body is built only while open: a result can be 20,000 characters.
const TOOL_STATE = {writing: ["badge--info", "Writing"], running: ["badge--accent", "Running"], done: ["", "Done"],
                    error: ["badge--danger", "Error"], skipped: ["badge--warn", "Not run"]};
const ico = (name) => `<svg class="st-icon st-icon--sm" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
function toolHtml(t, k) {
  const [cls, label] = TOOL_STATE[t.state] || ["", t.state];
  const args = t.arguments == null ? "" : JSON.stringify(t.arguments, null, 2);
  const preview = t.result != null ? t.result : args.replace(/\s+/g, " ");
  let body = "";
  if (t.open) {
    body = `<div class="tool__label">Arguments</div><pre class="tool__pre">${esc(args || "(being written)")}</pre>`;
    if (t.result != null) {
      body += `<div class="tool__label">${t.ok ? "Result" : "Error"}${t.chars ? ` · ${fmt(t.chars)} characters` : ""}` +
              `${t.truncated ? ", cut for the model" : ""}</div><pre class="tool__pre">${esc(t.result)}</pre>`;
    }
  }
  return `<details class="tool" data-tool="${k}" data-state="${esc(t.state)}"${t.open ? " open" : ""}>` +
    `<summary>${ico("tool")}<span class="tool__name" title="${esc(t.name || "")}">${esc(t.tool || t.name || "tool")}</span>` +
    (t.server ? `<span class="tool__server">${esc(t.server)}</span>` : "") +
    `<span class="tool__preview">${esc(preview.slice(0, 200))}</span>` +
    `<span class="badge ${cls}">${esc(label)}</span>${t.ms != null && t.state !== "skipped" ? `<span class="tool__ms">${fmt(t.ms / 1000, 1)} s</span>` : ""}` +
    `${ico("chevron")}</summary><div class="tool__body">${body}</div></details>`;
}
// the answer's text with the tool blocks where the model called them
function answerHtml(m, streaming) {
  if (!m.tools || !m.tools.length) return streaming ? streamingMarkdown(m) : markdown(m.text || "");
  let out = "", pos = 0;
  m.tools.forEach((t, k) => {
    const at = Math.min(Math.max(t.at || 0, pos), m.text.length);
    if (at > pos) out += markdown(m.text.slice(pos, at));
    pos = at;
    out += toolHtml(t, k);
  });
  return out + markdown(m.text.slice(pos));
}

// An answer: painted in place (it repaints up to every frame while it streams), not re-rendered by the page
class Answer extends Component {
  constructor() {
    super();
    this.sig = "";
    this.paint = () => this.update(this.props, true);
    this.onToggle = () => {
      const d = this.det;
      if (d._auto) { d._auto = false; return; }          // our own open/close, not the reader's
      d.dataset.touched = "1";
      const body = d.querySelector(".think__body");
      if (d.open && body.dataset.pending) { body.textContent = this.props.m.reasoning; delete body.dataset.pending; }
    };
    // the answer's numbers (tokens, speed, the prompt read): behind the info button, a tap or a click shows them
    this.info = (open) => {
      const pop = this.pop, btn = this.infoBtn;
      if (!pop || open === !pop.hidden) return;
      pop.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
      btn.classList.toggle("is-on", open);
      const thread = this.base && this.base.closest(".thread");
      if (thread) thread.classList.toggle("has-pop", open);   // (room under the last answer for it, while open)
      if (open) {
        // (the last answer's would open under the message box: the chat scrolls it into sight above the box)
        const sc = chatView.el, dock = document.querySelector(".chat__dock");
        const over = sc && dock ? pop.getBoundingClientRect().bottom + 12 - dock.getBoundingClientRect().top : 0;
        if (over > 0) sc.scrollBy({top: over, behavior: "smooth"});
        this.away = (e) => { if (!pop.contains(e.target) && !btn.contains(e.target)) this.info(false); };
        this.esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); this.info(false); btn.focus(); } };
        // the reveal guard's listener goes on after this same tap ends; without a stored handle a close that beats
        // that timer would re-add it and leak the listener for the page's life
        clearTimeout(this.awayTimer);
        this.awayTimer = setTimeout(() => document.addEventListener("pointerdown", this.away, true), 0);
        document.addEventListener("keydown", this.esc, true);
      } else {
        clearTimeout(this.awayTimer);
        this.awayTimer = null;
        document.removeEventListener("pointerdown", this.away, true);
        document.removeEventListener("keydown", this.esc, true);
      }
    };
    this.copy = () => {
      copyText(this.props.m.text, true);
      const use = this.base.querySelector("[data-a=copy] use");
      use.setAttribute("href", `${SPRITE}#i-check`);
      setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
    };
  }
  componentDidMount() { painters.set(this.props.m, this.paint); this.update(this.props, true); }
  componentWillUnmount() { this.info(false); if (painters.get(this.props.m) === this.paint) painters.delete(this.props.m); }
  shouldComponentUpdate(np) {
    if (np.m !== this.props.m) return true;
    this.update(np, false);
    return false;
  }
  componentDidUpdate(pp) {
    if (pp.m === this.props.m) return;
    if (painters.get(pp.m) === this.paint) painters.delete(pp.m);
    painters.set(this.props.m, this.paint);
    this.update(this.props, true);
  }
  update({m, last}, force) {
    if (!this.base) return;
    const streaming = !!S.busy && S.busy.msg === m;
    const sig = [m.text.length, (m.reasoning || "").length, (m.tools || []).map((t) => `${t.state}${t.open ? 1 : 0}${t.result != null ? 1 : 0}`).join(),
                 m.error, m.meta, m.stopped, m.escapingThinking, streaming, last, !!S.busy, P.show].join("|");
    if (!force && sig === this.sig) return;
    this.sig = sig;
    const det = this.det;
    if (m.reasoning) {
      det.hidden = false;
      const thinkingNow = streaming && !m.text;
      det.querySelector(".think__title").textContent = thinkingNow ? "Thinking…" :
        m.thinkSecs != null ? `Thought for ${fmt(m.thinkSecs, 1)} s` : "Thoughts";
      det.classList.toggle("is-live", thinkingNow);
      // "Skip thinking": only while the thinking streams (before any answer text); the click must not fold the
      // block (it sits in the summary, whose activation toggles it), so its handler prevents the default
      this.escBtn.hidden = !(thinkingNow && m.reasoning);
      this.escBtn.disabled = !!m.escapingThinking;
      this.escBtn.querySelector(".think-escape__label").textContent =
        m.escapingThinking ? "Skipping…" : "Skip thinking";
      const body = det.querySelector(".think__body");
      if (det.open || thinkingNow) {
        // (live: the box's own scroll follows the newest thoughts down, as the chat does - unless the reader scrolled it up)
        const atEnd = body.scrollHeight - body.scrollTop - body.clientHeight < 24;
        body.textContent = m.reasoning;
        if (thinkingNow && atEnd) body.scrollTop = body.scrollHeight;
      } else body.dataset.pending = "1";
      // open while it streams (if wanted), closed once the answer starts - unless the reader toggled it themselves
      if (thinkingNow && P.show && !det.dataset.touched && !det.open) { det._auto = true; det.open = true; }
      if (!thinkingNow && det.open && !det.dataset.touched) { det._auto = true; det.open = false; }
    } else {
      det.hidden = true;
    }
    const body = this.body;
    if (m.error) {
      body.innerHTML = `<div class="msg-error"></div>`;
      body.firstChild.textContent = m.error;
    } else if (!m.text && streaming && !(m.tools && m.tools.length)) {
      body.innerHTML = m.reasoning ? "" : `<p class="answer__wait"><span class="dot-pulse"></span></p>`;
    } else {
      patchHtml(body, answerHtml(m, streaming));
    }
    body.classList.toggle("is-streaming", streaming && !!m.text);
    const acts = this.acts;
    // (a stop stays in sight; the numbers go behind the info button, a line each)
    acts.querySelector(".answer__meta").textContent = !streaming && m.stopped ? "Stopped" : "";
    const lines = streaming ? [] : (m.meta || "").split(" · ").filter(Boolean).map((t) => t[0].toUpperCase() + t.slice(1));
    this.infoBtn.hidden = !lines.length;
    if (!lines.length) this.info(false);
    if (this.pop.dataset.text !== lines.join("\n")) {
      this.pop.dataset.text = lines.join("\n");
      this.pop.replaceChildren(...lines.map((t) => { const d = document.createElement("div"); d.textContent = t; return d; }));
    }
    acts.querySelector("[data-a=copy]").hidden = streaming || !m.text;
    acts.querySelector("[data-a=regen]").hidden = streaming || !!S.busy || !last;   // the last answer only, when nothing runs
    acts.hidden = streaming;
  }
  render() {
    return html`<article class="answer" data-id=${this.props.m.id}>
      <details class="think" hidden ref=${(e) => { this.det = e; }} onToggle=${this.onToggle}>
        <summary><span class="think__title"></span><${Icon} name="chevron" sm cls="chev"/>
          <button type="button" class="think-escape" hidden ref=${(e) => { this.escBtn = e; }}
            aria-label="Skip the thinking and answer now" title="Skip thinking (Esc) - close the thinking and answer now"
            onClick=${(e) => { e.preventDefault(); e.stopPropagation(); escapeThinking(); }}>
            <${Icon} name="skip" sm/><span class="think-escape__label">Skip thinking</span></button></summary>
        <div class="think__body" dir="auto"></div></details>
      <div class="answer__body prose" ref=${(e) => { this.body = e; }}></div>
      <div class="answer__actions" ref=${(e) => { this.acts = e; }}>
        <button type="button" class="icon-btn icon-btn--sm" data-a="copy" aria-label="Copy the answer" title="Copy" onClick=${this.copy}><${Icon} name="copy" sm/></button>
        <button type="button" class="icon-btn icon-btn--sm" data-a="regen" aria-label="Write this answer again" title="Regenerate" onClick=${regenerate}><${Icon} name="refresh" sm/></button>
        <span class="anchor">
          <button type="button" class="icon-btn icon-btn--sm" data-a="info" ref=${(e) => { this.infoBtn = e; }} hidden aria-label="About this answer"
            title="Tokens and speed" aria-haspopup="dialog" aria-expanded="false" onClick=${() => this.info(this.pop.hidden)}><${Icon} name="info" sm/></button>
          <div class="answer__pop" role="dialog" aria-label="About this answer" hidden ref=${(e) => { this.pop = e; }}></div></span>
        <span class="answer__meta"></span></div>
    </article>`;
  }
}

function Thread() {
  const ms = S.current.messages;
  // a tool block: its open state lives in the message (the answer is rebuilt while it streams), so the click sets it
  const click = (e) => {
    onCodeClick(e);
    const sum = e.target.closest(".tool > summary");
    if (!sum) return;
    e.preventDefault();
    const id = sum.closest(".answer").dataset.id, m = ms.find((x) => x.id === id);
    const t = m && m.tools && m.tools[+sum.parentElement.dataset.tool];
    if (!t) return;
    t.open = !t.open;
    const f = painters.get(m);
    if (f) f();
  };
  return html`<div class="thread" onClick=${click}>
    ${ms.map((m, i) => m.role === "user" ? html`<${UserMsg} key=${m.id} m=${m} i=${i}/>`
                                          : html`<${Answer} key=${m.id} m=${m} last=${i === ms.length - 1} busy=${!!S.busy}/>`)}
  </div>`;
}

// ------------------------------------------------------------------ the message box
let measureCtx = null;
function textWidth(t, el) {
  measureCtx = measureCtx || document.createElement("canvas").getContext("2d");
  const cs = getComputedStyle(el);
  measureCtx.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  return measureCtx.measureText(t).width;
}

// the thinking level: a thick bar hovering over the chat by the message box (above it; below it on a new chat's centred
// one), one segment a level - the model's own: GLM's Off, Low, High and Max - and a pill on the one set (that one
// only: a fill up to it read as every level before it chosen too).  A tap, a click or a drag along it sets another (one
// slider: the arrow keys, Home and End too).  On a phone it spans the message box.
function ThinkingBar({bar, below}) {
  const level = thinkingOf(), pill = thinkPill(level), n = pill.n, li = pill.i;
  const titles = thinkTitles();
  const track = useRef(null), dragging = useRef(false);
  const set = (i) => { const l = LEVELS[Math.min(n - 1, Math.max(0, i))]; if (l.id !== thinkingOf()) setThinking(l.id); };
  const from = (x) => { const r = track.current.getBoundingClientRect(); return Math.floor(((x - r.left) / r.width) * n); };
  const down = (e) => { dragging.current = true; e.currentTarget.setPointerCapture(e.pointerId); set(from(e.clientX)); };
  const move = (e) => { if (dragging.current) set(from(e.clientX)); };
  const up = () => { dragging.current = false; };
  const keys = (e) => {
    const to = {ArrowRight: li + 1, ArrowUp: li + 1, ArrowLeft: li - 1, ArrowDown: li - 1, Home: 0, End: n - 1}[e.key];
    if (to == null) return;
    e.preventDefault();
    set(to);
  };
  const cls = `think-bar${isPhone() ? "" : " think-bar--pop"}${below && !isPhone() ? " think-bar--below" : ""}${n > 5 ? " think-bar--many" : ""}`;
  return html`<div ref=${bar} class=${cls} style=${`--n:${n}`}>
    <div ref=${track} class="think-bar__track" role="slider" tabIndex="0" aria-label="Thinking level, for this chat" aria-valuemin="0"
      aria-valuemax=${n - 1} aria-valuenow=${li} aria-valuetext=${`${LEVELS[li].name}: ${LEVELS[li].desc}`}
      style=${`--at:${pill.at}%;--w:${pill.width}%`}
      onPointerDown=${down} onPointerMove=${move} onPointerUp=${up} onPointerCancel=${up} onKeyDown=${keys}>
      <span class="think-bar__fill"></span>
      ${LEVELS.map((l, i) => html`<span class=${`think-bar__seg${i === li ? " is-sel" : ""}`}
        title=${titles[l.id]}>${l.name}</span>`)}
    </div>
  </div>`;
}
function ThinkingPopover({open, close, anchor, below}) {
  const ref = useRef(null);
  useDismiss(open, close, ref, anchor);
  useEffect(() => { if (open && ref.current) { const b = ref.current.querySelector('[role="slider"]'); if (b) b.focus({preventScroll: true}); } }, [open]);
  return open ? html`<${ThinkingBar} bar=${ref} below=${below}/>` : null;
}

function PlusMenu({open, close, anchor, pickFiles}) {
  const servers = (S.mcp.servers || []).length;
  return html`<${Menu} open=${open} onClose=${close} anchor=${anchor} label="Add" align="left" width=${270} cls="plus-menu">
    <${MenuItem} icon="attach" label="Select file" onClick=${() => { close(); pickFiles(); }}/>
    ${servers ? html`<${MenuSep}/>
      <button type="button" role="menuitemcheckbox" aria-checked=${String(P.mcp !== false)} class="menu__item"
        onClick=${() => savePrefs({mcp: P.mcp === false})}>
        <${Icon} name="tool" sm/><span class="menu__label">MCP tools<span class="menu__hint">${S.mcp.tools ? `${fmt(S.mcp.tools)} tools the model may call` : "no server connected yet"}</span></span>
        <span class="switch switch--sm" aria-hidden="true" data-on=${String(P.mcp !== false)}><span class="switch__knob"></span></span></button>` : null}
  <//>`;
}

// Voice input: record with MediaRecorder, decode/resample to 16 kHz mono in the browser, encode WAV
// (16-bit PCM) here - the server only converts what it must and hands the file to whisper-cli (CPU-only).
async function blobToWav16(blob) {
  const buf = await blob.arrayBuffer();
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx({sampleRate: 16000});
  let audio;
  try { audio = await ctx.decodeAudioData(buf.slice(0)); }
  finally { if (ctx.close) ctx.close(); }
  const data = audio.getChannelData(0);
  const out = new ArrayBuffer(44 + data.length * 2), v = new DataView(out);
  const wstr = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  wstr(0, "RIFF"); v.setUint32(4, 36 + data.length * 2, true); wstr(8, "WAVE"); wstr(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, 16000, true); v.setUint32(28, 32000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  wstr(36, "data"); v.setUint32(40, data.length * 2, true);
  for (let i = 0; i < data.length; i++) {
    const s = Math.max(-1, Math.min(1, data[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return new Blob([out], {type: "audio/wav"});
}
const fmtMicTime = (s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;

function Composer({center}) {
  const ta = useRef(null), box = useRef(null), file = useRef(null), plusBtn = useRef(null), thinkBtn = useRef(null);
  const micRef = useRef(null);
  const [tall, setTall] = useState(false), [plus, setPlus] = useState(false), [think, setThink] = useState(false);
  const [mic, setMic] = useState(null), [micSecs, setMicSecs] = useState(0);   // recording | busy | downloading
  const [micPrompt, setMicPrompt] = useState(false), [micPct, setMicPct] = useState(0);   // the model-missing popover
  const popWrap = useRef(null);
  useEffect(() => {
    if (!micPrompt) return;
    const outside = (e) => { if (popWrap.current && !popWrap.current.contains(e.target)) setMicPrompt(false); };
    const esc = (e) => { if (e.key === "Escape") setMicPrompt(false); };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("pointerdown", outside); document.removeEventListener("keydown", esc); };
  }, [micPrompt]);
  useEffect(() => () => {   // (leaving the chat mid-recording: stop the mic, don't leave it live)
    const r = micRef.current;
    if (r) { try { r.mr.stop(); } catch (e) { /* already stopped */ } r.stream.getTracks().forEach((t) => t.stop()); clearInterval(r.timer); }
  }, []);
  const downloadWhisper = async () => {
    setMic("downloading");
    setMicPct(0);
    try {
      await api("api/stt/download", {method: "POST", body: {model: "large-v3-turbo-q5_0"}});
      for (let i = 0; i < 600; i++) {
        await new Promise((ok) => setTimeout(ok, 1500));
        const st = await (await fetch("api/stt/status", {headers: headers()})).json();
        const dl = st.download || {};
        if (dl.total) setMicPct(Math.min(100, Math.round(100 * dl.done / dl.total)));
        if (dl.state === "success") {
          S.stt = st; emit();
          setMicPrompt(false);
          toast("success", "Whisper Large-v3-Turbo downloaded", "The mic button records now.", 8000);
          return;
        }
        if (dl.state === "error") throw new Error(dl.error || "download failed");
      }
      throw new Error("download is taking very long; check Models page status later");
    } catch (e) {
      toast("error", "Speech model download failed", e.message, 10000);
    } finally { setMic(null); }
  };
  const toggleMic = async () => {
    if (mic === "recording") { if (micRef.current) micRef.current.mr.stop(); return; }
    if (mic === "downloading") { setMicPrompt(!micPrompt); return; }   // (toggle the popover; the download runs on)
    if (mic === "busy") return;
    if (micPrompt) { setMicPrompt(false); return; }
    let st;
    try {
      const r = await fetch("api/stt/status", {headers: headers()});
      st = await r.json();
      if (!r.ok) throw new Error((st.error && st.error.message) || `HTTP ${r.status}`);
    } catch (e) { toast("error", "Speech-to-text status unavailable", e.message, 8000); return; }
    S.stt = st; emit();
    if (!st.cli) { toast("error", "Speech-to-text is not built", "whisper-cli is missing: run tools/build-whisper.ps1.", 10000); return; }
    if (!st.ready) { setMicPrompt(true); return; }   // (no recording, no download yet: the prompt below offers it)
    startRecording();
  };
  const startRecording = async () => {
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({audio: true}); }
    catch (e) { toast("error", "Microphone unavailable", `This browser/device has no usable microphone (${e.message}).`, 8000); return; }
    const chunks = [];
    const mr = new MediaRecorder(stream);
    const rec = {mr, stream, chunks, timer: null};
    micRef.current = rec;
    mr.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
    mr.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      clearInterval(rec.timer);
      if (micRef.current === rec) micRef.current = null;
      setMic("busy");
      try {
        const wav = await blobToWav16(new Blob(chunks, {type: mr.mimeType || "audio/webm"}));
        const fd = new FormData();
        fd.append("file", wav, "voice.wav");
        fd.append("model", "whisper-large-v3-turbo-q5_0");
        const res = await fetch("v1/audio/transcriptions", {method: "POST", headers: headers(), body: fd});
        const j = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error((j.error && j.error.message) || `HTTP ${res.status}`);
        const text = (j.text || "").trim();
        if (text) { S.draft = S.draft ? S.draft.replace(/\s*$/, " ") + text : text; emit(); focusInput(); }
        else toast("info", "No speech heard", "Whisper transcribed nothing from that recording.", 6000);
      } catch (e) {
        toast("error", "Voice input failed", e.message, 10000);
      } finally { setMic(null); }
    };
    mr.start();
    setMic("recording");
    setMicSecs(0);
    rec.timer = setInterval(() => setMicSecs((s) => s + 1), 1000);
  };
  const compactW = useRef(0);
  const text = S.draft;
  const mine = S.busy && S.busy.chat === S.current;
  const ready = hasModel(S.health);
  const canSend = ready && (text.trim() || S.attachments.length) && !S.busy && !S.reload;
  useLayoutEffect(() => {
    const t = ta.current;
    if (!t) return;
    if (!tall) compactW.current = t.clientWidth - 8;
    const need = S.attachments.length > 0 || text.includes("\n") || (!!text && textWidth(text, t) > compactW.current);
    if (need !== tall) { setTall(need); return; }
    t.style.height = "auto";
    t.style.height = `${Math.min(t.scrollHeight, Math.round(innerHeight * 0.4))}px`;
  }, [text, S.attachments.length, tall]);   // (not on every repaint: the chat below must not jump while it streams)
  const keydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && !coarse()) { e.preventDefault(); send(); }
  };
  const paste = (e) => {
    if (!S.health.images) return;
    const files = [...((e.clipboardData || {}).files || [])].filter((f) => f.type.startsWith("image/"));
    if (files.length) { e.preventDefault(); addFiles(files); }
  };
  const level = thinkingOf(), lv = LEVELS.find((l) => l.id === level) || LEVELS[2];
  return html`<div class="composer-wrap">
    ${S.editIndex != null ? html`<div class="edit-bar"><${Icon} name="edit" sm/><span>Editing a message: sending it replaces the answers after it.</span>
      <button type="button" class="btn btn--secondary btn--sm" onClick=${() => cancelEdit()}>Cancel</button></div>` : null}
    <form ref=${box} class=${`composer${tall ? " is-tall" : ""}`} onSubmit=${(e) => { e.preventDefault(); send(); }}>
      ${S.attachments.length ? html`<div class="composer__files">${S.attachments.map((a, i) => html`
        <span class="chip chip--file">${a.kind === "image" && a.url ? html`<img src=${a.url} alt=""/>` : html`<${Icon} name=${a.kind === "file" ? "attach" : "image"} sm/>`}
          <span class="chip__name">${a.name}</span>
          <button type="button" class="chip__x" aria-label=${`Remove ${a.name}`} onClick=${() => removeAttachment(i)}><${Icon} name="close" sm/></button></span>`)}</div>` : null}
      <span class="anchor composer__plus">
        <button type="button" ref=${plusBtn} class="icon-btn icon-btn--round" aria-label="Add files, images and tools" title="Add files, images and tools"
          aria-haspopup="menu" aria-expanded=${String(plus)} onClick=${() => setPlus(!plus)}><${Icon} name="plus"/></button>
        <${PlusMenu} open=${plus} close=${() => setPlus(false)} anchor=${plusBtn} pickFiles=${() => file.current.click()}/>
      </span>
      <input type="file" ref=${file} multiple hidden onChange=${(e) => { addFiles(e.target.files); e.target.value = ""; focusInput(); }}/>
      <textarea id="composer-input" ref=${ta} class="composer__input" rows="1" dir="auto"
        placeholder=${ready ? "Ask anything" : "No model running - start one in Models"} aria-label=${ready ? "Ask anything" : "No model running - start one in Models"}
        value=${text} onInput=${(e) => { S.draft = e.target.value; emit(); updateCtxMeter(); }} onKeyDown=${keydown} onPaste=${paste}></textarea>
      <div class="composer__tools">
        <span class="anchor">
          <button type="button" ref=${thinkBtn} class=${`think-chip${think ? " is-open" : ""}`} aria-haspopup="dialog" aria-expanded=${String(think)}
            aria-label=${`Thinking: ${lv.name}. Change it`} title="How long the model thinks" onClick=${() => setThink(!think)}>
            <${Gauge} level=${level}/><span>${lv.name}</span></button>
        </span>
        <button type="button" class=${`icon-btn icon-btn--round web-search-btn${S.webSearch ? " is-on" : ""}`}
          aria-label=${S.webSearch ? "Web search on: answers may use the web. Turn it off" : "Web search off. Turn it on to search the web for each answer"}
          aria-pressed=${String(!!S.webSearch)}
          title=${S.webSearch ? "Web search is on: the latest message is searched first (top results, with sources)"
                               : "Web search: search the web for each answer (off by default)"}
          onClick=${() => setWebSearch(!S.webSearch)}><${Icon} name="globe"/></button>
        <span class="anchor mic-anchor" ref=${popWrap}>
          <button type="button" class=${`icon-btn icon-btn--round mic-btn${mic === "recording" ? " is-recording" : ""}`}
            aria-label=${mic === "recording" ? "Stop recording" : "Voice input"} aria-haspopup=${mic === "downloading" ? "dialog" : null}
            aria-expanded=${micPrompt ? "true" : null}
            title=${mic === "recording" ? "Stop recording" : S.stt && S.stt.ready ? "Voice input (record, it types what you say)"
              : "Voice input (click to download Whisper Large-v3-Turbo, 574 MB)"}
            disabled=${mic === "busy"} onClick=${toggleMic}>
            ${mic === "downloading" && !micPrompt ? html`<svg class="mic-ring" viewBox="0 0 36 36" aria-hidden="true">
              <circle class="mic-ring__track" cx="18" cy="18" r="15.9"/>
              <circle class="mic-ring__fill" cx="18" cy="18" r="15.9" pathLength="100" stroke-dasharray=${`${micPct} 100`}/></svg>` : null}
            ${mic === "busy" || mic === "downloading" && micPrompt ? html`<${Icon} name="refresh" sm cls="loadbar__spin"/>` : html`<${Icon} name="mic"/>`}</button>
          ${micPrompt ? html`<div class="mic-pop" role="dialog" aria-label="Speech-to-text model">
            <div class="mic-pop__head">Voice Model Required</div>
            ${mic === "downloading"
              ? html`<div class="mic-pop__dl">
                  <div class="bar" role="progressbar" aria-valuenow=${micPct} aria-valuemin="0" aria-valuemax="100"
                    aria-label=${`Downloading Whisper Large-v3-Turbo: ${micPct}%`}><span style=${`width:${micPct}%`}></span></div>
                  <span class="mic-pop__dl-t" role="status">Downloading Whisper Large-v3-Turbo · ${micPct}%</span></div>`
              : html`<button type="button" class="menu__item mic-pop__item" onClick=${downloadWhisper}>
                  <${Icon} name="download" sm/><span class="menu__label">Whisper Large-v3-Turbo<span class="menu__hint">574 MB · once, on this PC</span></span></button>`}
            <span class="mic-pop__caret" aria-hidden="true"></span>
          </div>` : null}
        </span>
        ${mic === "recording" ? html`<span class="mic-timer" role="status">${fmtMicTime(micSecs)}</span>` : null}
        ${mine ? html`<button type="button" class="send send--stop" aria-label="Stop the answer (Esc)" title="Stop (Esc)" onClick=${stopAnswer}>
                   <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor"/></svg></button>`
               : html`<button type="submit" class="send" aria-label="Send" title="Send (Enter)" disabled=${!canSend}><${Icon} name="arrow-up"/></button>`}
      </div>
      <${ThinkingPopover} open=${think} close=${() => setThink(false)} anchor=${thinkBtn} below=${center}/>
    </form>
    ${center ? null : html`<p class="composer-note">${note()}</p>`}
  </div>`;
}
function note() {
  if (S.hint) return S.hint;
  if (!hasModel(S.health)) return "No model is running. Open Models to start one.";
  if (S.busy && S.busy.chat !== S.current) return "An answer is being written in another chat.";
  if (S.webSearch) return "Web search is on: your latest message is sent to a search provider for each answer. " +
                          (S.health.mcp_tools && mcpOn() ? "MCP tools you turned on may also reach the web." : "Nothing else leaves this machine.");
  return S.health.mcp_tools && mcpOn() ? "Runs on this machine. Nothing leaves it, unless an MCP tool you turned on reaches the web."
                                       : "Runs on this machine. Nothing leaves it.";
}

// ------------------------------------------------------------------ a new chat: the model, the box, ideas
// the model that answers here: ready or busy, its context, images, what it saved - and the Models page, to switch to another
function ModelCard({phone}) {
  const h = S.health || {}, m = S.metrics, st = status(true);
  const loaded = hasModel(h);
  const ready = loaded && S.conn === "ok" && st.text === "Idle";
  const sv = loaded && m && m.savings;
  const name = loaded ? (h.model_label || modelName(h.model) || "The model") : "No model running";
  const state = loaded ? (ready ? "Ready" : st.text) : "Not loaded";
  const pill = html`<span class=${`pill pill--${loaded ? (ready ? "ok" : st.tone) : "warn"}`}><i class="status__dot"></i>${state}</span>`;
  if (phone) {   // (the whole card a button: the name, then its state and the facts on one line, short)
    // (what it saved, else the context size: a narrow line has room for one)
    let facts = [sv && sv.priced ? `${usd(sv.usd)} saved` : null].filter(Boolean);
    if (!facts.length && loaded && h.max_context) facts = [`${ctxfmt(h.max_context)} context`];
    return html`<button type="button" class="model-card model-card--phone" onClick=${() => showView("models")}
        aria-label=${`${name}, ${state}${facts.length ? `, ${facts.join(", ")}` : ""}. ${loaded ? "Switch model" : "Start a model"}`}>
      <${ModelLogo} model=${h.model} size=${40}/>
      <span class="model-card__text"><span class="model-card__name"><b>${name}</b></span>
        <span class="model-card__line num"><span class="model-card__state" data-tone=${ready ? "ok" : loaded ? st.tone : "warn"}><i></i>${state}</span>${
          facts.length ? ` · ${facts.join(" · ")}` : ""}</span></span>
      <${Icon} name="chevron-right" sm/></button>`;
  }
  const facts = loaded ? [h.max_context ? ["Context", ctxfmt(h.max_context)] : null,
                          h.model ? ["Images", h.images ? "on" : "off"] : null,
                          sv && sv.priced ? ["Saved", usd(sv.usd)] : null].filter(Boolean) : [];
  return html`<section class="model-card" aria-label="The model">
    <${ModelLogo} model=${h.model} size=${44}/>
    <div class="model-card__text">
      <div class="model-card__name" role="status"><b title=${h.model || ""}>${name}</b>${pill}</div>
      ${facts.length ? html`<div class="model-card__facts num">${facts.map(([k, v]) => html`<span>${k}<b>${v}</b></span>`)}</div>` : null}
    </div>
    <button type="button" class="btn btn--secondary btn--sm" onClick=${() => showView("models")}><${Icon} name="swap" sm/>${loaded ? "Switch model" : "Start a model"}</button>
  </section>`;
}

// ideas to start from
const IDEAS = [
  {icon: "box", label: "A three.js scene in one HTML file",
   q: "Write a single-file HTML page with a three.js scene: a slowly rotating, softly lit crystal on a dark background, with orbit controls."},
  {icon: "code", label: "Explain and improve some code",
   q: "Explain step by step what this code does, then suggest two improvements:\n\n```\n\n```"},
  {icon: "tool", label: "Plan and write a small tool",
   q: "Plan a small Python command-line tool that renames photos by the date they were taken. List the steps, then write it."},
  {icon: "thinking", label: "Explain a topic clearly",
   q: "Summarize the key ideas of mixture-of-experts language models for a curious engineer, in five short paragraphs."},
];
const useIdea = (q) => { S.draft = q; emit(); updateCtxMeter(); focusInput(); };

// a new chat: what are we building, the model that answers it, the box, and ideas to start from
function Greeting({phone}) {
  return html`<div class=${`greeting${phone ? " greeting--phone" : ""}`}>
    <h1>What are we building today?</h1>
    <${ModelCard} phone=${phone}/>
    ${phone ? null : html`<${Composer} center/>`}
    <div class="ideas" role="list" aria-label="Ideas to start with">
      ${(S.turbo && S.turbo.on ? CODING_IDEAS : IDEAS).map((it) => html`<div role="listitem"><button type="button" class="idea" onClick=${() => useIdea(it.q)}>
        <${Icon} name=${it.icon}/><span>${it.label}</span></button></div>`)}
    </div>
  </div>`;
}

// ------------------------------------------------------------------ the page
export function ChatPage() {
  const scroller = useRef(null);
  const [jump, setJump] = useState(false), [drop, setDrop] = useState(false);
  const empty = !S.current.messages.length && S.editIndex == null;
  const phone = isPhone();
  useEffect(() => {
    const s = scroller.current;
    chatView.el = s;
    // (the arrow: whenever the chat does not follow and the end is out of sight)
    chatView.onJump = () => setJump(!!s && S.current.messages.length > 0
      && s.scrollHeight - s.scrollTop - s.clientHeight > (chatView.follow && !chatView.held ? 120 : 8));
    return () => { if (chatView.el === s) chatView.el = null; };
  });
  useEffect(() => { scrollDown(true); }, [S.current]);
  // the chat follows a streaming answer down until its reader takes over - a wheel or a swipe up, or a finger (or the
  // mouse button) held on it - and again once they are back at the end or press the arrow.  (Only the reader's own
  // input stops it: a smooth scroll's first small steps used to count as "still at the end" and pulled it back down.)
  useEffect(() => {
    const s = scroller.current, gap = () => s.scrollHeight - s.scrollTop - s.clientHeight;
    const jump = () => { if (chatView.onJump) chatView.onJump(); };
    let downAt = 0, downTop = 0;
    const hold = () => { chatView.held = true; downAt = performance.now(); downTop = s.scrollTop; jump(); };
    const release = () => {
      if (!chatView.held) return;
      chatView.held = false;
      const tap = performance.now() - downAt < 350 && Math.abs(s.scrollTop - downTop) < 4;   // (a tap on a button)
      if (gap() < 8 || (tap && chatView.follow)) scrollDown(true);
      else { chatView.follow = false; jump(); }
    };
    const wheel = (e) => { if (e.deltaY < 0) { chatView.follow = false; jump(); } };
    const opts = {passive: true}, ends = ["touchend", "touchcancel", "mouseup"];
    s.addEventListener("wheel", wheel, opts);
    s.addEventListener("touchstart", hold, opts);
    s.addEventListener("mousedown", hold, opts);
    for (const t of ends) addEventListener(t, release, opts);
    return () => {
      s.removeEventListener("wheel", wheel, opts);
      s.removeEventListener("touchstart", hold, opts);
      s.removeEventListener("mousedown", hold, opts);
      for (const t of ends) removeEventListener(t, release, opts);
      chatView.held = false;
    };
  }, []);
  const onScroll = () => {
    const s = scroller.current, gap = s.scrollHeight - s.scrollTop - s.clientHeight;
    if (s.scrollTop < chatView.lastTop - 2 && gap >= 8) chatView.follow = false;             // moved up: keys, scrollbar
    else if (s.scrollTop > chatView.lastTop && gap < 8 && !chatView.held) chatView.follow = true;   // back down at the end
    chatView.lastTop = s.scrollTop;
    chatView.onJump();
  };
  const files = (e) => [...((e.dataTransfer || {}).types || [])].includes("Files");
  return html`<main class=${`chat${empty ? " chat--empty" : ""}`}
    onDragOver=${(e) => { if (!files(e)) return; e.preventDefault(); setDrop(true); }}
    onDragLeave=${(e) => { if (e.target === e.currentTarget || !e.currentTarget.contains(e.relatedTarget)) setDrop(false); }}
    onDrop=${(e) => { setDrop(false); if (!e.dataTransfer || !e.dataTransfer.files.length) return; e.preventDefault(); addFiles(e.dataTransfer.files); focusInput(); }}>
    <${Header} empty=${empty}/>
    <div class="chat__scroll" ref=${scroller} onScroll=${onScroll}>
      ${empty ? html`<${Greeting} phone=${phone}/>` : html`<${Thread}/>`}
    </div>
    ${jump && !empty ? html`<button type="button" class="jump" onClick=${() => scrollDown(true)} aria-label="Scroll to the latest">
      <${Icon} name="arrow-down" sm/></button>` : null}
    ${empty && !phone ? html`<p class="composer-note composer-note--foot">${note()}</p>` : html`<div class="chat__dock"><${Composer}/></div>`}
    ${drop ? html`<div class="drop" aria-hidden="true"><${Icon} name="attach" lg/><span>Drop files${S.health.images ? " or images" : ""} to attach them</span></div>` : null}
  </main>`;
}
