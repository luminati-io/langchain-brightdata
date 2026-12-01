// Claude judge for BrightDataWebFetch replies. It calls the `claude` CLI: with your own
// login on a developer's machine, with ANTHROPIC_API_KEY when EVAL_JUDGE_AUTH=api_key (CI).
// judge({url, format, reply, reference}) ->
//   {verdict: "pass"|"fail"|"cant_decide", reason, quote, quote_from, attempts, errors} or {verdict: "judge_error", ...}
// The quote is proof: our code checks it really is in the reply (or in the browser reference and NOT in the reply).
import { spawn } from 'node:child_process';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

export const MODEL = 'opus';
const MAX_ATTEMPTS = 3;
const MAX_WORDS = 30;
const SHOW_CHARS = 40000; // longer replies are shown as head + middle + tail
const SHOW_REF = 12000;
const MIN_QUOTE = 15;
const SAMPLES = 100; // places in the reference that are looked up in the whole reply
const MIN_REF_WORDS = 300; // a shorter reference is shown whole anyway

const SCHEMA = JSON.stringify({
  type: 'object',
  properties: {
    verdict: { type: 'string', enum: ['pass', 'fail', 'cant_decide'] },
    reason: { type: 'string', description: `One sentence, at most ${MAX_WORDS} words, naming the deciding evidence.` },
    quote: { type: 'string', description: 'Proof, copied character for character, 15 to 200 characters. Empty only for cant_decide.' },
    quote_from: { type: 'string', enum: ['reply', 'reference', 'none'] },
  },
  required: ['verdict', 'reason', 'quote', 'quote_from'],
  additionalProperties: false,
});

export const SYSTEM = `You check one reply from a tool that reads a web page.
You get: the URL, the format that was asked for (markdown, text or html), the full length of the reply, the reply, and usually a reference: the visible text of the same page, taken with a real browser.
Long replies and references are shown in parts. The cuts are made by the grader, not the tool. Never fail a reply because of those cuts.
When there is a reference you may also get a "Whole-page check": a program took ${SAMPLES} short pieces, evenly spaced through the WHOLE reference, and counted how many are in the WHOLE reply. It reads the parts you are not shown. A complete page usually scores above 80. Live pages (news, feeds, shops) can score lower with the content still there. A score under 20 means almost none of the page's text is in the reply: unless the reference is a wall or error, or the reply is clearly a newer version of the same live page, that fails rule 3.
The length of a reply never proves the main content is there: menus, links and footers can fill a long reply.
The reference is what a person sees. It can differ a little from the reply (menus, order, cookie banners, live content that changed). If the reference itself is a login wall, block page or error, it proves nothing: decide from the reply alone, or answer "cant_decide".

Answer "pass" only if ALL of these are true:
1. It is the real content of the page at that URL, not a different page.
2. It is not a block page, captcha, "access denied", error or "not found" page, cookie wall or login wall.
3. The main content of the page is there, not only menus, header and footer, and not cut off early.
4. It is in the format asked for:
   - html: HTML markup with tags.
   - markdown: readable text that may use markdown (# headings, [links](url), lists). Raw HTML tags are a fail.
   - text: readable text with no HTML tags. Light markdown-like symbols are fine.
Answer "fail" if one of them is clearly false.
Answer "cant_decide" only when the evidence truly does not settle it, for example there is no usable reference and the reply could be either the real page or a wall. Do not use it to avoid a clear call.

"reason": exactly ONE sentence, at most ${MAX_WORDS} words, that names the evidence that decided it. Never write a second sentence; a program rejects it.

"quote" is your proof and is checked by a program, so copy it character for character, ${MIN_QUOTE} to 200 characters, from one place, no "..." of your own:
- pass: a piece of the page's main content, copied from the reply. quote_from = "reply".
- fail because of what the reply IS (block page, wrong page, wrong format, login wall): the telling piece, copied from the reply. quote_from = "reply".
- fail because main content is MISSING: a main-content sentence copied from the reference that is not in the reply. quote_from = "reference".
- cant_decide: quote "" and quote_from "none".`;

function show(text, max) {
  if (text.length <= max) return text;
  const part = Math.floor(max / 3);
  const mid = Math.floor(text.length / 2 - part / 2);
  const cut = (n) => `\n\n[... grader cut ${n} characters here ...]\n\n`;
  return text.slice(0, part) + cut(mid - part) + text.slice(mid, mid + part) +
    cut(text.length - part - (mid + part)) + text.slice(-part);
}

const ENT = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' };
const decode = (s) => s.replace(/&(#x?[0-9a-f]+|[a-z]+);/gi, (m, e) => e[0] === '#' ? String.fromCodePoint((e[1].toLowerCase() === 'x' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10)) || 32) : (ENT[e.toLowerCase()] ?? m));
// Compare on letters and digits only. Real tags, script/style blocks, link targets and entities are removed first.
export const norm = (s) => decode(s.replace(/<(script|style)\b[\s\S]*?<\/\1>/gi, ' ').replace(/<\/?[a-zA-Z!][^<>]*>/g, ' ').replace(/\]\([^)]*\)/g, ' ')).toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '');
const words = (s) => decode(s.replace(/<\/?[a-zA-Z!][^<>]*>/g, ' ')).toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
// Share of the quote's 4-word runs that appear in the text. Catches a sentence that is there with link text mixed in.
// How many of SAMPLES evenly spaced 3-word runs of the reference are in the reply. The judge is shown
// only parts of a long page; this reads all of it. null when the reference is too short to sample.
export function wholePage(reference, reply) {
  const w = words(reference || '');
  if (w.length < MIN_REF_WORDS) return null;
  const rep = norm(reply);
  let found = 0;
  for (let i = 0; i < SAMPLES; i++) {
    const at = Math.floor((i + 0.5) * (w.length - 3) / SAMPLES);
    if (rep.includes(w.slice(at, at + 3).join(''))) found++;
  }
  return found;
}

function overlap(quote, textNorm) {
  const w = words(quote);
  if (w.length < 4) return textNorm.includes(w.join('')) ? 1 : 0;
  let hit = 0, n = 0;
  for (let i = 0; i + 4 <= w.length; i++) { n++; if (textNorm.includes(w.slice(i, i + 4).join(''))) hit++; }
  return hit / n;
}

export function validateReason(out) {
  const r = typeof out.reason === 'string' ? out.reason.trim() : '';
  if (!r) return 'reason is empty';
  if (/\n/.test(r)) return 'reason has a line break';
  const words = r.split(/\s+/).length;
  if (words > MAX_WORDS + 5) return `reason has ${words} words, max ${MAX_WORDS}`;
  if (!/[.!?]["')\]]?$/.test(r)) return 'reason does not end like a sentence';
  // A second sentence = end mark, space, capital letter. Quoted text ("Just a moment..."),
  // numbered titles ("4. More Control Flow") and ellipses are removed first so they don't count.
  const plain = r.replace(/"[^"]*"|“[^”]*”/g, 'Q').replace(/\b\d+(\.\d+)*\.\s/g, 'N ').replace(/\.{3}|…/g, ' ');
  if (/[.!?]["')\]]?\s+["'(]?[A-Z]/.test(plain)) return 'reason has more than one sentence';
  return null;
}

// Our own check of the output; the CLI schema alone is not trusted. Returns null when the answer is accepted.
export function validate(out, { reply = '', reference = null, format = null } = {}) {
  if (!out || typeof out !== 'object') return 'no structured output';
  if (!['pass', 'fail', 'cant_decide'].includes(out.verdict)) return `verdict must be pass, fail or cant_decide, got ${JSON.stringify(out.verdict)}`;
  const bad = validateReason(out);
  if (bad) return bad;
  if (out.verdict === 'cant_decide') return null;
  const q = typeof out.quote === 'string' ? out.quote.trim() : '';
  if (q.length < MIN_QUOTE) return `quote is too short (${q.length} characters, need ${MIN_QUOTE})`;
  if (q.length > 400) return 'quote is too long';
  const nq = norm(q), ws = (x) => x.replace(/\s+/g, ' ');
  const visible = out.verdict === 'pass' && format !== 'html' ? reply.replace(/<(script|style)\b[\s\S]*?<\/\1>/gi, ' ') : reply; // a pass cannot be proven from a script blob
  const rawInReply = ws(visible).includes(ws(q)); // exact copy, tags and all (needed for HTML quotes)
  if (nq.length < 8 && !rawInReply) return 'quote has almost no letters';
  const inReply = rawInReply || (nq.length >= 8 && norm(reply).includes(nq));
  if (out.verdict === 'pass' && out.quote_from !== 'reply') return 'a pass must quote the reply';
  if (out.quote_from === 'reply') return inReply ? null : 'the quote is not in the reply; copy it exactly';
  if (out.quote_from === 'reference') {
    if (!reference) return 'there is no reference to quote';
    if (nq.length < 8 || !norm(reference).includes(nq)) return 'the quote is not in the reference; copy it exactly';
    if (inReply || overlap(q, norm(reply)) > 0.3) return 'the quote IS (at least partly) in the reply, so it does not prove content is missing';
    return null;
  }
  return 'quote_from must be reply or reference';
}

export function callClaude(prompt, schema = SCHEMA, system = SYSTEM) {
  const env = { ...process.env };
  if (env.EVAL_JUDGE_AUTH !== 'api_key') delete env.ANTHROPIC_API_KEY; // a developer's machine: use the login
  for (const k of Object.keys(env)) if (k.startsWith('CLAUDECODE') || k.startsWith('CLAUDE_CODE_')) delete env[k];
  for (const k of Object.keys(env)) if (k.startsWith('BRIGHT')) delete env[k]; // the judge never needs the Bright Data key
  const cwd = mkdtempSync(join(tmpdir(), 'judge-')); // empty folder: no CLAUDE.md, no memory
  const args = ['-p', '--model', MODEL, '--tools', '', '--strict-mcp-config', '--no-session-persistence',
    '--setting-sources', '', '--output-format', 'json', '--json-schema', schema, '--system-prompt', system];
  return new Promise((resolve) => {
    const p = spawn('claude', args, { cwd, env, shell: false, stdio: ['pipe', 'pipe', 'pipe'] });
    let out = '', err = '';
    const timer = setTimeout(() => p.kill(), 180000);
    p.stdout.on('data', (d) => (out += d));
    p.stderr.on('data', (d) => (err += d));
    p.on('close', (code) => {
      clearTimeout(timer);
      try {
        const j = JSON.parse(out);
        resolve({ ok: !j.is_error, output: j.structured_output, raw: j, err: j.is_error ? j.result : null });
      } catch {
        resolve({ ok: false, output: null, err: `exit ${code}: ${(err || out).slice(0, 300)}` });
      }
    });
    p.stdin.end(prompt);
  });
}

export async function judge({ url, format, reply, reference = null }) {
  const ref = reference
    ? `\n\nReference (visible text from a real browser, ${reference.length} characters):\n<<<\n${show(reference, SHOW_REF)}\n>>>`
    : '\n\nReference: none available.';
  const found = reference ? wholePage(reference, reply) : null;
  const whole = found === null ? '' : `\n\nWhole-page check: ${found} of ${SAMPLES} pieces of the reference are in the reply.`;
  const base = `URL: ${url}\nFormat asked for: ${format}\nFull reply length: ${reply.length} characters\n\nReply:\n<<<\n${show(reply, SHOW_CHARS)}\n>>>${ref}${whole}`;
  const errors = [];
  for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
    const note = errors.length ? `\n\nYour last answer was rejected: ${errors.at(-1)}. Follow the output rules exactly.` : '';
    const res = await callClaude(base + note);
    const problem = res.ok ? validate(res.output, { reply, reference, format }) : `call failed: ${res.err}`;
    if (!problem) {
      const o = res.output;
      return { verdict: o.verdict, reason: o.reason.trim(), quote: o.quote, quote_from: o.quote_from, whole_page: found, attempts: attempt, errors };
    }
    errors.push(res.ok && res.output ? `${problem} (you sent quote ${JSON.stringify(String(res.output.quote).slice(0, 120))})` : problem);
  }
  return { verdict: 'judge_error', reason: null, whole_page: found, attempts: MAX_ATTEMPTS, errors }; // never counted as a pass
}
