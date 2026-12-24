// sel's cheat sheet, applied to text: the ASCII spellings and the symbols
// the lexer takes for them (src/lexer.cpp: word_ops, bracket_words,
// unicode_ops, unicode_words, greek_table). Both spellings are the same
// tokens, so a program means the same before and after.
//
//   pretty(text)              the whole text, in symbols
//   ascii(text)               the whole text, back in ASCII
//   afterInsert(text, caret)  one keystroke later: the replacement, if the
//                             keystroke just finished something
//
// Strings, comments and the REPL's own ":command" lines are left alone.

const GREEK = {
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", zeta: "ζ", eta: "η", theta: "θ",
  iota: "ι", kappa: "κ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", rho: "ρ", sigma: "σ", tau: "τ",
  upsilon: "υ", phi: "φ", chi: "χ", psi: "ψ", omega: "ω", Gamma: "Γ", Delta: "Δ", Theta: "Θ",
  Lambda: "Λ", Xi: "Ξ", Pi: "Π", Phi: "Φ", Psi: "Ψ", Omega: "Ω",
};
const GREEK_NAME = Object.fromEntries(Object.entries(GREEK).map(([n, c]) => [c, n]));
const GREEK_CHARS = Object.values(GREEK).join("");

// symbol -> ASCII, for ascii(): one token each, as the lexer reads them
const BACK = {
  "‖": "||", "λ": "\\", "≤": "<=", "≥": ">=", "≠": "!=", "→": "->", "∇": "'",
  "Σ": "+", "∑": "+", "∏": "*", "∫": "int", "∀": "all", "∃": "any",
  "𝔼": "E", "∞": "inf", "ℝ": "R", "ℤ": "Z", "𝔹": "B",
};
const GLUED = { sum: "∑", prod: "∏", int: "∫", all: "∀", any: "∃" };   // only before "["
const TYPES = { R: "ℝ", Z: "ℤ", B: "𝔹" };
const HEADS = new Set(["argmin", "argmax", "sum", "prod", "min", "max", "softmin", "softmax",
                       "int", "all", "any", "E"]);
const HEAD_OPS = new Set(["@", "_", "^", "%", "'", "∑", "Σ", "∏", "∇", "∫", "∀", "∃", "𝔼"]);
const OPENS_OPERAND = new Set(["st", "where", "via", "and", "or", "not", "argmin", "argmax"]);

const TOKEN = new RegExp(
  '("(?:[^"\\\\\\n]|\\\\.)*"?)' +                       // 1 string
  "|(--[^\\n]*)" +                                       // 2 comment
  `|([A-Za-z${GREEK_CHARS}][A-Za-z0-9_]*)` +             // 3 word
  "|(\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)" +              // 4 number
  "|([ \\t\\r]+)" +                                      // 5 space
  "|([\\s\\S])", "gu");                                  // 6 anything else, one code point

function tokens(line) {
  const out = [];
  TOKEN.lastIndex = 0;
  let m;
  while ((m = TOKEN.exec(line)) !== null) {
    const kind = m[1] !== undefined ? "str" : m[2] !== undefined ? "comment" : m[3] !== undefined ? "word"
               : m[4] !== undefined ? "num" : m[5] !== undefined ? "space" : "op";
    out.push({ kind, text: m[0], start: m.index, end: m.index + m[0].length });
  }
  return out;
}

const prev = (t, i) => { let j = i - 1; while (j >= 0 && t[j].kind === "space") j -= 1; return j; };
const next = (t, i) => { let j = i + 1; while (j < t.length && t[j].kind === "space") j += 1; return j; };
const is = (t, i, text) => i >= 0 && i < t.length && t[i].kind !== "str" && t[i].text === text;

// the "[" or "(" that the closer at i closes, or -1
function opener(t, i) {
  const close = t[i].text, open = close === "]" ? "[" : "(";
  let depth = 0;
  for (let j = i; j >= 0; j -= 1) {
    if (t[j].kind !== "op") continue;
    if (t[j].text === close) depth += 1;
    else if (t[j].text === open) { depth -= 1; if (depth === 0) return j; }
  }
  return -1;
}

// Does an operand start at token i? "+[" there is the sum over an index;
// after a finished operand it is plus, then a vector.
function startsOperand(t, i) {
  const p = prev(t, i);
  if (p < 0) return true;
  const k = t[p];
  if (k.kind === "num" || k.kind === "str") return false;
  if (k.kind === "word") return OPENS_OPERAND.has(k.text);
  if (k.text === ")") return false;
  if (k.text !== "]") return true;
  // after "]": an operand starts only if that bracket was a binder's head
  const o = opener(t, p);
  if (o < 0) return false;
  const h = o - 1;                       // a head is glued to its bracket
  if (h < 0) return false;
  if (t[h].kind === "word") return HEADS.has(t[h].text);
  if (HEAD_OPS.has(t[h].text)) return true;
  if (t[h].text === "+" || t[h].text === "*") return is(t, h - 1, "@") || startsOperand(t, h);
  if (t[h].text === "-") return is(t, h - 1, "%");
  return false;
}

// Is the word at i where a type goes: after ":" or "->", or inside a tuple
// of types that is?
function inType(t, i) {
  const after = (j) => is(t, j, ":") || is(t, j, "→") || (is(t, j, ">") && is(t, j - 1, "-"));
  const p = prev(t, i);
  if (p < 0) return false;
  if (after(p)) return true;
  if (!is(t, p, "(") && !is(t, p, ",")) return false;
  let depth = 0;
  for (let j = p; j >= 0; j -= 1) {
    if (t[j].kind !== "op") continue;
    if (t[j].text === ")") depth += 1;
    else if (t[j].text === "(") { if (depth === 0) return after(prev(t, j)); depth -= 1; }
  }
  return false;
}

// The replacements for one line, ASCII to symbols: [{start, end, with, word}]
function spans(line) {
  if (/^\s*:/.test(line)) return [];
  const t = tokens(line), out = [];
  const put = (a, b, w, word = false) => out.push({ start: t[a].start, end: t[b].end, with: w, word });
  for (let i = 0; i < t.length; i += 1) {
    const k = t[i];
    if (k.kind === "word") {
      const glued = is(t, i + 1, "[");
      if (glued && GLUED[k.text]) put(i, i, GLUED[k.text], true);
      else if (k.text === "E" && glued && expectation(t, i + 1)) put(i, i, "𝔼", true);
      else if (k.text === "inf") put(i, i, "∞", true);
      else if (TYPES[k.text] && inType(t, i)) put(i, i, TYPES[k.text], true);
      else {
        const m = /^([A-Za-z]+)((?:[0-9_][A-Za-z0-9_]*)?)$/.exec(k.text);
        if (m && Object.hasOwn(GREEK, m[1])) put(i, i, GREEK[m[1]] + m[2], true);
      }
      continue;
    }
    if (k.kind !== "op") continue;
    const a = k.text, b = i + 1 < t.length ? t[i + 1] : null, bt = b && b.kind === "op" ? b.text : "";
    if (a === "@") {
      // "@" alone is not finished: "@+" may follow
      if (!b) continue;
      if (bt === "+" && i + 2 >= t.length) continue;
      const max = bt === "+";                // the lexer reads "@+" as one operator
      const last = max ? i + 1 : i, after = t[last + 1];
      const gap = after && (after.kind === "word" || after.kind === "num") ? " " : "";
      put(i, last, (max ? "argmax" : "argmin") + gap);
      if (max) i += 1;
    } else if ((a === "+" || a === "*") && bt === "[" && startsOperand(t, i)) put(i, i, a === "+" ? "∑" : "∏");
    else if (a === "'" && bt === "[") put(i, i, "∇");
    else if (a === "|" && bt === "|") { put(i, i + 1, "‖"); i += 1; }
    else if (a === "-" && bt === ">") { put(i, i + 1, "→"); i += 1; }
    else if (a === "<" && bt === "=") { put(i, i + 1, "≤"); i += 1; }
    else if (a === ">" && bt === "=") { put(i, i + 1, "≥"); i += 1; }
    else if (a === "!" && bt === "=") { put(i, i + 1, "≠"); i += 1; }
    else if (a === "\\") put(i, i, "λ");
  }
  return out;
}

// "E[x ~ D] body": the bracket at i holds a draw
function expectation(t, i) {
  let depth = 0;
  for (let j = i; j < t.length; j += 1) {
    if (t[j].kind !== "op") continue;
    if (t[j].text === "[") depth += 1;
    else if (t[j].text === "]") { depth -= 1; if (depth === 0) return false; }
    else if (t[j].text === "~" && depth === 1) return true;
  }
  return false;
}

function apply(line, list) {
  let out = "", at = 0;
  for (const s of list) { out += line.slice(at, s.start) + s.with; at = s.end; }
  return out + line.slice(at);
}

export function pretty(text) {
  return text.split("\n").map((line) => apply(line, spans(line))).join("\n");
}

export function ascii(text) {
  return text.split("\n").map((line) => {
    if (/^\s*:/.test(line)) return line;
    const t = tokens(line);
    let out = "";
    for (let i = 0; i < t.length; i += 1) {
      const k = t[i];
      if (k.kind === "word") {
        const first = String.fromCodePoint(k.text.codePointAt(0));
        if (k.text === "argmin" || k.text === "argmax") {
          out += k.text === "argmin" ? "@" : "@+";
          // "argmin x" was "@x" or "@ x": either reads the same
        } else out += GREEK_NAME[first] ? GREEK_NAME[first] + k.text.slice(first.length) : k.text;
      } else if (k.kind === "op" && Object.hasOwn(BACK, k.text)) {
        const w = BACK[k.text], n = t[i + 1];
        // a word must not run into the name after it
        out += w + (/^[A-Za-z]/.test(w) && n && (n.kind === "word" || n.kind === "num") ? " " : "");
      } else out += k.text;
    }
    return out;
  }).join("\n");
}

// The text has just had something typed at `caret`. If that keystroke
// finished a spelling, return what to put in its place:
//   {start, end, with, caret}   replace text[start, end) and leave the caret there
// A word is finished by the character after it, never while it is still
// being typed ("pi" may be on its way to "pick"), and only what touches
// the caret is changed, so text typed earlier stays as its author left it.
export function afterInsert(text, caret) {
  const from = text.lastIndexOf("\n", caret - 1) + 1;
  const head = text.slice(from, caret);
  const list = spans(head).filter((s) => s.end >= head.length - 1 && !(s.word && s.end === head.length));
  if (list.length === 0) return null;
  const s = list[list.length - 1];
  // "@" followed by a letter gained a space: the letter is after it
  return { start: from + s.start, end: from + s.end, with: s.with,
           caret: caret + s.with.length - (s.end - s.start) };
}
