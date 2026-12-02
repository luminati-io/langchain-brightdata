// Opens each eval page once in a real browser and saves what a person sees (visible text).
// The content judge compares the tool's reply with it. No Bright Data call is made here.
//   node capture_reference.mjs <folder>
// Playwright comes from `npm ci` in this folder, or else from a global install.
import { createRequire } from 'node:module';
import { execSync } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
let chromium;
try { ({ chromium } = await import('playwright')); } catch {
  const require = createRequire(execSync('npm root -g').toString().trim() + '/');
  ({ chromium } = require('playwright'));
}
const cases = JSON.parse(readFileSync(new URL('./cases.json', import.meta.url), 'utf8'));
const out = resolve(process.argv[2] || 'reference');
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ headless: true });
const ctx = await browser.newContext({ locale: 'en-US', viewport: { width: 1280, height: 900 },
  userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36' });
const index = [];
for (const p of cases.pages) {
  let text = '', title = '', status = null, error = null;
  for (let attempt = 1; attempt <= 2 && !text; attempt++) { // a page that did not open is tried once more
    const page = await ctx.newPage();
    error = null;
    try {
      const resp = await page.goto(p.url, { waitUntil: 'domcontentloaded', timeout: 45000 });
      status = resp?.status() ?? null;
      await page.waitForLoadState('networkidle', { timeout: 10000 }).catch(() => {});
      title = await page.title();
      text = await page.evaluate(() => document.body.innerText);
    } catch (e) { error = String(e).split('\n')[0].slice(0, 200); }
    await page.close();
  }
  writeFileSync(join(out, `${p.id}.txt`), text);
  const row = { id: p.id, url: p.url, status, title, chars: text.length, must_contain_found: text.toLowerCase().includes(p.must_contain.toLowerCase()), error, taken: new Date().toISOString() };
  index.push(row);
  console.log(row.id.padEnd(9), String(status).padEnd(5), String(row.chars).padStart(7), 'found=' + row.must_contain_found, (title || error || '').slice(0, 70));
}
writeFileSync(join(out, '_index.json'), JSON.stringify(index, null, 1));
await browser.close();
