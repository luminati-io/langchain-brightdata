// Judges the page replies of one eval run. No Bright Data call is made here.
//   node judge_runs.mjs <items.json> <verdicts.json> [calls at the same time]
// items.json: [{id, url, format, reply_path, reference_path}]. verdicts.json: {id: verdict}.
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { judge } from './judge.mjs';

const [, , itemsPath, verdictsPath, atOnce = '3'] = process.argv;
if (!itemsPath || !verdictsPath) {
  console.error('usage: node judge_runs.mjs <items.json> <verdicts.json> [calls at the same time]');
  process.exit(2);
}
const items = JSON.parse(readFileSync(itemsPath, 'utf8'));
const sha = (s) => createHash('sha256').update(s || '').digest('hex').slice(0, 16);
const read = (p) => { try { return readFileSync(p, 'utf8'); } catch { return null; } };
async function pool(list, n, fn) { let i = 0; await Promise.all(Array.from({ length: n }, async () => { while (i < list.length) await fn(list[i++]); })); }

const asked = new Map(); // the same reply with the same reference is judged once
const verdicts = {};
let done = 0;
await pool(items, Math.max(1, Number(atOnce) || 1), async (item) => {
  const reply = read(item.reply_path);
  const reference = item.reference_path ? read(item.reference_path) : null;
  if (reply === null) {
    verdicts[item.id] = { verdict: 'judge_error', reason: null, errors: ['the reply file is missing'] };
  } else {
    const key = [item.url, item.format, sha(reply), sha(reference)].join('|');
    if (!asked.has(key)) asked.set(key, judge({ url: item.url, format: item.format, reply, reference }));
    verdicts[item.id] = await asked.get(key);
  }
  if (++done % 10 === 0 || done === items.length) console.log(`judged ${done}/${items.length} (${asked.size} calls)`);
});
writeFileSync(verdictsPath, JSON.stringify(verdicts, null, 1));
