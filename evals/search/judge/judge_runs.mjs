// Judges the search replies of one eval run. No Bright Data call is made here.
//   node judge_runs.mjs <items.json> <verdicts.json> [replies at the same time, default 1]
// items.json: [{id, query, expect: {engine, country, language, type, device, parse}, reply_path}]
//   (the older shape {id, input: {query, engine, country, language, search_type, parse_results}, reply_path} works too).
// verdicts.json: {id: {verdict, reason, stage, precheck, dimensions, model, calls, cost_usd}}, written after every reply.
// Keep it at 1 reply at a time unless the machine has memory to spare: every judge call is one `claude` process.
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { judge, MODEL } from './judge.mjs';
import { normalizeInput } from './precheck.mjs';

const [, , itemsPath, verdictsPath, atOnce = '1'] = process.argv;
if (!itemsPath || !verdictsPath) {
  console.error('usage: node judge_runs.mjs <items.json> <verdicts.json> [replies at the same time, default 1]');
  process.exit(2);
}
const items = JSON.parse(readFileSync(itemsPath, 'utf8'));
const sha = (s) => createHash('sha256').update(s || '').digest('hex').slice(0, 16);
const read = (p) => { try { return readFileSync(p, 'utf8'); } catch { return null; } };
async function pool(list, n, fn) { let i = 0; await Promise.all(Array.from({ length: n }, async () => { while (i < list.length) await fn(list[i++]); })); }

const asked = new Map(); // the same reply to the same request is judged once
const verdicts = {};
let done = 0, calls = 0;
await pool(items, Math.max(1, Number(atOnce) || 1), async (item) => {
  const reply = item.reply_path ? read(item.reply_path) : null;
  if (reply === null) {
    verdicts[item.id] = { verdict: 'cant_decide', reason: 'The reply file is missing.', stage: null, precheck: null, dimensions: {}, model: MODEL, calls: 0, cost_usd: 0 };
  } else {
    const key = [JSON.stringify(normalizeInput(item)), sha(reply)].join('|');
    if (!asked.has(key)) asked.set(key, judge({ ...item, reply }).then((v) => { calls += v.calls; return v; }));
    verdicts[item.id] = await asked.get(key);
  }
  writeFileSync(verdictsPath, JSON.stringify(verdicts, null, 1));
  if (++done % 5 === 0 || done === items.length) console.log(`judged ${done}/${items.length} (${calls} judge calls)`);
});
