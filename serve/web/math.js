// serve/web/math.js - the maths a model writes ($...$, $$...$$, \(...\), \[...\]) as HTML.  The dashboard
// vendors KaTeX (web/katex.min.js, MIT: web/LICENSE.katex.txt; its fonts ride the server's /fonts/ route), and
// renderTex uses it when loaded - full TeX typesetting.  texToHtml is the small built-in subset under it (the
// common symbols, fractions, roots, \boxed, super/subscripts, a simple matrix/cases, over escaped text):
// the fallback when KaTeX is unavailable, and what a still-streaming, unclosed $$ renders with, since KaTeX
// paints partial TeX in its error colour.  Anything unrecognised drops to its argument, never raw.
const escT = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const SYM = {
  cdot: "·", times: "×", div: "÷", pm: "±", mp: "∓", le: "≤", leq: "≤", ge: "≥", geq: "≥", ne: "≠", neq: "≠",
  approx: "≈", equiv: "≡", sim: "∼", simeq: "≃", propto: "∝", infty: "∞", partial: "∂", nabla: "∇",
  forall: "∀", exists: "∃", in: "∈", notin: "∉", subset: "⊂", subseteq: "⊆", supset: "⊃", cup: "∪", cap: "∩",
  setminus: "∖", emptyset: "∅", angle: "∠", perp: "⊥", parallel: "∥", therefore: "∴", because: "∵",
  ell: "ℓ", hbar: "ħ", Re: "ℜ", Im: "ℑ", prime: "′", mid: "∣", nmid: "∤", to: "→", rightarrow: "→",
  leftarrow: "←", Rightarrow: "⇒", Leftarrow: "⇐", leftrightarrow: "↔", uparrow: "↑", downarrow: "↓",
  ldots: "…", dots: "…", cdots: "⋯", vdots: "⋮", ddots: "⋱", langle: "⟨", rangle: "⟩", lfloor: "⌊",
  rfloor: "⌋", lceil: "⌈", rceil: "⌉", ast: "∗", star: "⋆", circ: "∘", bullet: "•", dagger: "†",
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", varepsilon: "ε", zeta: "ζ", eta: "η",
  theta: "θ", vartheta: "ϑ", iota: "ι", kappa: "κ", lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", omicron: "ο",
  pi: "π", rho: "ρ", sigma: "σ", varsigma: "ς", tau: "τ", upsilon: "υ", phi: "φ", varphi: "φ", chi: "χ",
  psi: "ψ", omega: "ω", Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Xi: "Ξ", Pi: "Π", Sigma: "Σ",
  Upsilon: "Υ", Phi: "Φ", Psi: "Ψ", Omega: "Ω",
};
const BIGOP = {sum: "∑", prod: "∏", int: "∫", oint: "∮", bigcup: "⋃", bigcap: "⋂"};
const FUNCS = new Set(("sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln lg exp lim min max "
  + "sup inf det tr rank gcd lcm arg deg mod").split(" "));
const DBL = {C: "ℂ", H: "ℍ", N: "ℕ", P: "ℙ", Q: "ℚ", R: "ℝ", Z: "ℤ"};
function texToHtml(tex) {
  const s = String(tex), st = {i: 0};
  const out = seq(null);
  return out.replace(/^ +| +$/g, "");
  function peek() { return s[st.i] || ""; }
  function skipSpaces() { while (/\s/.test(peek())) st.i++; }
  function seq(endCh) {
    let html = "";
    const push = (h) => { html += h; };
    while (st.i < s.length) {
      const c = s[st.i];
      if (endCh && c === endCh) break;
      if (/\s/.test(c)) {                       // a run of whitespace: one space, never leading
        skipSpaces();
        if (html && !/ $/.test(html) && st.i < s.length && !(endCh && peek() === endCh)) push(" ");
        continue;
      }
      if (c === "{") { st.i++; push(seq("}")); if (peek() === "}") st.i++; continue; }
      if (c === "}") break;
      if (c === "^" || c === "_") { st.i++; const a = oneArg(); push(`<${c === "^" ? "sup" : "sub"}>${a.html}</${c === "^" ? "sup" : "sub"}>`); continue; }
      if (c === "\\") { push(command()); continue; }
      st.i++;
      push(c === "-" ? "−" : c === "*" ? "×" : c === "'" ? "′" : c === "&" ? "&amp;" : escT(c));
    }
    return html;
  }
  // one argument: a {group}, one command (with its own arguments), or a single character
  function oneArg() {
    skipSpaces();
    const start = st.i;
    if (peek() === "{") {
      st.i++;
      const innerStart = st.i, html = seq("}");
      const raw = s.slice(innerStart, st.i);
      if (peek() === "}") st.i++;
      return {html, raw};
    }
    if (peek() === "\\") return {html: command(), raw: s.slice(start, st.i)};
    const c = peek();
    if (c) st.i++;
    return {html: escT(c === "-" ? "−" : c), raw: c};
  }
  function fracHtml(num, den) {
    return `<span class="mfrac"><span class="mnum">${num.html}</span><span class="mden">${den.html}</span></span>`;
  }
  function tfracHtml(num, den) {
    const simple = (r) => /^[A-Za-z0-9.]+$/.test(r.trim());
    return simple(num.raw) && simple(den.raw)
      ? `${num.html}⁄${den.html}`
      : `(${num.html})⁄(${den.html})`;
  }
  function envHtml(name, inner) {
    const wrap = {pmatrix: ["(", ")"], bmatrix: ["[", "]"], Bmatrix: ["{", "}"], vmatrix: ["|", "|"],
                  Vmatrix: ["‖", "‖"], cases: ["{", ""]}[name] || ["", ""];
    const rows = inner.split(/\\\\/).map((row) =>
      row.split("&").map((cell) => `<span class="mcell">${texToHtml(cell.trim())}</span>`).join(""));
    return `${escT(wrap[0])}${rows.join("<br>")}${escT(wrap[1])}`;
  }
  function command() {
    st.i++;                                     // the backslash
    const c = peek();
    if (!/[A-Za-z]/.test(c)) {                 // an escaped character or a spacing command
      st.i++;
      return {",": " ", ";": " ", ":": " ", "%": "%", "$": "$", "&": "&amp;", "#": "#", "_": "_",
              "{": "{", "}": "}", "|": "‖", "\\": "<br>", " ": " ", "!": "", "/": ""}[c] ?? escT(c);
    }
    let name = "";
    while (/[A-Za-z]/.test(peek())) name += s[st.i++];
    if (name === "frac" || name === "dfrac") return fracHtml(oneArg(), oneArg());
    if (name === "tfrac") return tfracHtml(oneArg(), oneArg());
    if (name === "binom") { const n = oneArg(), k = oneArg(); return `(${fracHtml(n, k)})`; }
    if (name === "sqrt") {
      skipSpaces();
      let idx = "";
      if (peek() === "[") { st.i++; const from = st.i; while (st.i < s.length && peek() !== "]") st.i++;
        idx = `<sup class="mrootidx">${texToHtml(s.slice(from, st.i))}</sup>`; if (peek() === "]") st.i++; }
      return `√${idx}<span class="mroot">${oneArg().html}</span>`;
    }
    if (name === "boxed") return `<span class="mbox">${oneArg().html}</span>`;
    if (name === "overline") return `<span class="moverline">${oneArg().html}</span>`;
    if (name === "underline") return `<span class="mund">${oneArg().html}</span>`;
    if (name === "hat" || name === "widehat") return `${oneArg().html}&#770;`;
    if (name === "bar") return `${oneArg().html}&#772;`;
    if (name === "vec") return `${oneArg().html}&#8407;`;
    if (name === "tilde" || name === "widetilde") return `${oneArg().html}&#771;`;
    if (name === "dot") return `${oneArg().html}&#775;`;
    if (name === "ddot") return `${oneArg().html}&#776;`;
    if (name === "text" || name === "textrm" || name === "textsf" || name === "texttt" || name === "mbox" ||
        name === "textnormal" || name === "operatorname") return escT(oneArg().raw);
    if (name === "textbf") return `<strong>${oneArg().html}</strong>`;
    if (name === "textit" || name === "emph") return `<em>${oneArg().html}</em>`;
    if (name === "mathrm" || name === "mathit" || name === "mathsf" || name === "mathtt" || name === "mathcal")
      return oneArg().html;
    if (name === "mathbf" || name === "boldsymbol" || name === "bm") return `<strong>${oneArg().html}</strong>`;
    if (name === "mathbb") { const a = oneArg(); return DBL[a.raw.trim()] ?? a.html; }
    if (name === "textcolor" || name === "colorbox") { oneArg(); return oneArg().html; }
    if (name === "color") { oneArg(); return ""; }
    if (name === "href") { oneArg(); return oneArg().html; }
    if (name === "left" || name === "right" || /^(big|Big|bigg|Bigg)[lr]?$/.test(name)) return oneArg().html;
    if (name === "displaystyle" || name === "textstyle" || name === "scriptstyle" || name === "limits" ||
        name === "nolimits" || name === "hline" || name === "centering" || name === "displaystyle") return "";
    if (name === "cline") { oneArg(); return ""; }
    if (name === "quad") return "  ";
    if (name === "qquad") return "    ";
    if (name === "begin") {
      const env = oneArg().raw.trim();
      if (env === "array") oneArg();           // its column spec {ccc}: not shown
      const close = `\\end{${env}}`, at = s.indexOf(close, st.i);
      const inner = at >= 0 ? s.slice(st.i, at) : s.slice(st.i);
      st.i = at >= 0 ? at + close.length : s.length;
      return envHtml(env, inner);
    }
    if (name === "end") { oneArg(); return ""; }
    if (BIGOP[name]) return `<span class="mbig">${BIGOP[name]}</span>`;
    if (SYM[name]) return SYM[name];
    if (FUNCS.has(name)) return `<span class="mfn">${name}</span>`;
    // unrecognised: keep its braced argument's content, drop the name (never print the raw command)
    const save = st.i;
    skipSpaces();
    if (peek() === "{") return oneArg().html;
    st.i = save;
    return "";
  }
}
// KaTeX when the dashboard loaded it (web/index.html), else the subset above.  Only closed maths comes here
// (md.js routes a still-streaming $$ to texToHtml): KaTeX on a partial equation flashes its error colour.
function renderTex(tex, display = false) {
  const K = globalThis.katex;
  if (K && typeof K.renderToString === "function") {
    try {
      return K.renderToString(tex, {displayMode: !!display, throwOnError: false, strict: false, trust: false});
    } catch (e) { /* fall through to the subset */ }
  }
  return texToHtml(tex);
}
export {texToHtml, renderTex};
