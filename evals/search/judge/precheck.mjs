// Code checks for one BrightDataSERP reply. No LLM, no network.
// precheck(input, reply) -> null when nothing is wrong, or ONE sentence that says why the reply fails.
// It is the gate in front of the judges: a reply that code can fail never reaches the LLM.
// input: {query, engine, country, language, type, device, parse}. The eval's item shape
// ({query, expect: {...}}) and the older one ({input: {search_type, parse_results}}) are accepted too.

// Search type -> how general.search_type starts, and the lists that hold the results. Same table as grade.py.
export const TYPE_LABELS = { web: 'text', isch: 'image', shop: 'shopping', nws: 'news', jobs: 'jobs' };
export const RESULT_LISTS = { web: ['organic'], isch: ['images'], shop: ['shopping'], nws: ['news', 'organic'], jobs: ['jobs'] };
export const KIND_NAMES = { web: 'normal web search', isch: 'image search', shop: 'shopping search', nws: 'news search', jobs: 'jobs search' };
// Engines whose reply follows the language asked. Bing ignores it (a known limit of the service), so its
// language label is not checked here; the locale judge still reports what it sees.
export const LANGUAGE_FOLLOWED = ['google'];
const STOP = new Set('a an and are at best by de do for from how i in is la le of on or que the to what who with'.split(' '));

export function normalizeInput(item) {
  const x = item?.input && typeof item.input === 'object' ? { ...item.input } : { ...(item?.expect || {}), ...item };
  const e = item?.expect || {};
  const type = x.type ?? x.search_type ?? e.type ?? null;
  const device = x.device !== undefined ? x.device : (x.device_type !== undefined ? x.device_type : e.device);
  const parse = x.parse ?? x.parse_results ?? e.parse;
  return {
    query: String(x.query ?? item?.query ?? ''),
    engine: String(x.engine ?? x.search_engine ?? e.engine ?? 'google').toLowerCase(),
    country: String(x.country ?? e.country ?? 'us').toLowerCase(),
    language: String(x.language ?? e.language ?? 'en'),
    type: type && type !== 'web' ? String(type) : null,
    device, // undefined = not known, the mobile flag is then not checked; null = desktop
    parse: parse === undefined ? true : !!parse,
    check_facts: x.check_facts, // true = always run the facts judge, false = never, undefined = when a direct answer is there
  };
}

export const lang = (l) => { const p = String(l || '').toLowerCase().split(/[-_]/)[0]; return p === 'iw' ? 'he' : p; };
export const words = (s) => String(s || '').toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
export const contentWords = (s) => { const w = words(s).filter((x) => !STOP.has(x) && (x.length > 1 || /\P{ASCII}/u.test(x))); return w.length ? w : words(s); };
const squash = (s) => words(s).join(' ');
const short = (s, n = 80) => { s = String(s ?? '').replace(/\s+/g, ' ').trim(); return s.length > n ? `${s.slice(0, n)}...` : s; };
export const hostOf = (u) => { try { return new URL(u).hostname.toLowerCase().replace(/^www\./, ''); } catch { return null; } };
// Links that point back into a search engine (Google wraps results in /goto?url=...) say nothing about the site.
export const isEngineLink = (u) => { const h = hostOf(u); return !!h && /(^|\.)(google\.[a-z.]+|bing\.com|duckduckgo\.com|search\.yahoo\.com|yandex\.[a-z]+|baidu\.com|vertexaisearch\.cloud\.google\.com|gstatic\.com)$/.test(h); };
const linkOf = (r) => [r?.link, r?.url, r?.href].find((v) => typeof v === 'string' && v) || '';
const titleOf = (r) => (typeof r?.title === 'string' ? r.title.trim() : '');
// "https://www.amtrak.com › home" -> "amtrak.com"; text that is not a site ("120+", a view count) -> null.
export function shownSite(display) {
  const d = String(display || '').trim().replace(/^https?:\/\//i, '').split(/[\s/›>]/)[0].toLowerCase().replace(/^www\./, '');
  return /^[a-z0-9-]+(\.[a-z0-9-]+)+$/.test(d) ? d : null;
}
// Bing glues words onto the shown site ("tripadvisor.deTranslate this result"), so a shown name that
// starts with the link's site is the same site.
const sameSite = (a, b) => a === b || a.endsWith(`.${b}`) || b.endsWith(`.${a}`) || a.startsWith(b);

// The list that holds the results of the type asked, or null.
export function mainList(json, type) {
  for (const name of RESULT_LISTS[type || 'web'] || RESULT_LISTS.web) {
    const list = Array.isArray(json?.[name]) ? json[name] : json?.[name]?.items; // Google jobs keeps its listings in jobs.items
    if (Array.isArray(list) && list.length) return { name, items: list.filter((r) => r && typeof r === 'object') };
  }
  return null;
}

const PLACEHOLDER = /lorem ipsum|dolor sit amet|^(title|result|sample|test|example|placeholder|untitled|todo|tbd|n\/a|null|undefined|string|foo|bar|xxx+)(\s*(title|result|text|here))?\s*#?\d*$/i;
const PLACEHOLDER_HOST = /^(example\.(com|org|net)|localhost|test\.com|domain\.com|.*\.(test|example|invalid|localhost))$/;

const HTML_END = 20000; // characters at the end of a page where </html> must be
const OLD_NEWS_YEARS = 2; // a news search whose every dated item is older than this is not news
// The year a result's date names, or null for "2 days ago", "14 hours ago" and other dates with no year.
export const yearOf = (d) => { const m = String(d || '').match(/\b(19|20)\d\d\b/); return m ? Number(m[0]) : null; };

function htmlProblem(input, reply) {
  const text = reply.trim();
  let json = null; try { json = JSON.parse(text); } catch { /* not JSON, as asked */ }
  if (json && typeof json === 'object') return 'Raw HTML was asked, but the reply is JSON.';
  if (!/<html[\s>]/i.test(text.slice(0, 5000))) return `Raw HTML was asked, but the reply is not an HTML page: it says "${short(text)}".`;
  // Real pages sometimes carry a style or script block after </html>, so the tag only has to be near the end.
  if (!/<\/html>/i.test(text.slice(-HTML_END))) return 'The HTML page is cut off: there is no </html> at its end.';
  const title = (text.match(/<title[^>]*>([\s\S]*?)<\/title>/i) || [])[1];
  const decoded = String(title || '').replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/&#39;|&#x27;/g, "'");
  const q = contentWords(input.query);
  if (q.length && !q.some((w) => squash(decoded).includes(w))) return `The page is not a results page for the query: its title is "${short(decoded)}".`;
  const own = input.engine === 'bing' ? /bing\.com/i : /google\./i;
  if (!own.test(text)) return `The page is not a ${input.engine} page: ${input.engine}'s address is nowhere in it.`;
  const pageLang = (text.slice(0, 3000).match(/<html\b[^>]*?\slang="([^"]+)"/i) || [])[1];
  if (pageLang && LANGUAGE_FOLLOWED.includes(input.engine) && lang(pageLang) !== lang(input.language)) return `The page language is "${pageLang}", but "${input.language}" was asked.`;
  return null;
}

export function precheck(item, reply, now = Date.now()) {
  const input = normalizeInput(item);
  if (typeof reply !== 'string' || !reply.trim()) return 'The reply is empty.';
  if (!input.parse) return htmlProblem(input, reply);

  const text = reply.trim();
  let json;
  try { json = JSON.parse(text); } catch {
    if (/^<(!doctype|html)/i.test(text) || /<html[\s>]/i.test(text.slice(0, 2000))) return 'Parsed JSON was asked, but the reply is an HTML page.';
    if (/^[{[]/.test(text)) return `The JSON reply is cut off or broken: it does not parse and ends with "${short(text.slice(-40), 40)}".`;
    return `Parsed JSON was asked, but the reply is a plain message, not results: "${short(text, 120)}".`;
  }
  if (!json || typeof json !== 'object' || Array.isArray(json)) return 'Parsed JSON was asked, but the reply is not a JSON object.';
  const g = json.general && typeof json.general === 'object' ? json.general : null;
  if (!g) return `The reply has no "general" section, so it is not a results page (its keys: ${short(Object.keys(json).join(', '), 60) || 'none'}).`;

  // What the reply says about itself, against what was asked.
  if (typeof g.search_engine === 'string' && g.search_engine.toLowerCase() !== input.engine) return `The reply is labelled as a "${g.search_engine}" page, but ${input.engine} was asked.`;
  const sent = hostOf(json.input?.original_url);
  if (sent && !sent.includes(input.engine)) return `The search was sent to ${sent}, but ${input.engine} was asked.`;
  if (typeof g.query === 'string' && squash(g.query) !== squash(input.query)) return `The reply is for the query "${short(g.query)}", not for "${short(input.query)}".`;
  const kind = input.type || 'web';
  const label = TYPE_LABELS[kind];
  const list = mainList(json, input.type);
  const seenType = typeof g.search_type === 'string' ? g.search_type.toLowerCase() : null;
  const otherType = Object.entries(TYPE_LABELS).some(([k, l]) => k !== 'web' && seenType?.startsWith(l));
  if (label && seenType !== null && (kind === 'web' ? otherType : !seenType.startsWith(label))) {
    return `A ${KIND_NAMES[kind]} was asked, but the reply is a "${g.search_type}" search, not a "${label}" one.`;
  }
  if (typeof g.mobile === 'boolean' && input.device !== undefined && g.mobile !== !!input.device) {
    return `The results are for ${g.mobile ? 'a mobile device' : 'a desktop'}, but ${input.device ? `the device "${input.device}"` : 'a desktop'} was asked.`;
  }
  if (typeof g.country_code === 'string' && g.country_code.trim().toLowerCase() !== input.country) return `The results are for country "${g.country_code}", but "${input.country}" was asked.`;
  if (typeof g.language === 'string' && LANGUAGE_FOLLOWED.includes(input.engine) && lang(g.language) !== lang(input.language)) return `The results are in language "${g.language}", but "${input.language}" was asked.`;

  // The results themselves.
  const names = RESULT_LISTS[kind] || RESULT_LISTS.web;
  if (!list) return `The reply holds no results of the type asked: there is no "${names[0]}" list, or it is empty.`;
  const { name, items } = list;
  const n = items.length;
  if (!n) return `The "${name}" list holds no results.`;
  const noTitle = items.filter((r) => !titleOf(r)).length;
  if (noTitle) return `${noTitle} of ${n} results in "${name}" have no title.`;
  const noLink = items.filter((r) => !/^https?:\/\/[^\s/]+\.[^\s/]+/i.test(linkOf(r))).length;
  if (noLink && name !== 'jobs') return `${noLink} of ${n} results in "${name}" have no link.`;
  const seen = new Map();
  for (const r of items) { const key = `${squash(titleOf(r))}|${linkOf(r)}`; seen.set(key, (seen.get(key) || 0) + 1); }
  const copies = n - seen.size;
  const most = [...seen.entries()].sort((a, b) => b[1] - a[1])[0];
  if (copies && (['organic', 'news'].includes(name) ? true : copies / n > 0.5)) return `The same result is repeated: "${short(most[0].split('|')[0], 60)}" is there ${most[1]} times (${copies} repeats in ${n} results).`;
  const asksForIt = PLACEHOLDER.test(input.query) || /lorem|example|placeholder|test/i.test(input.query);
  const fake = asksForIt ? [] : items.filter((r) => PLACEHOLDER.test(titleOf(r)) || PLACEHOLDER_HOST.test(hostOf(linkOf(r)) || ''));
  if (fake.length) return `${fake.length} of ${n} results are placeholder text, not real results: "${short(titleOf(fake[0]), 60)}" (${short(linkOf(fake[0]), 60)}).`;
  // The site a result shows (display_link, site_name) against the site its link goes to. Engine redirect links are skipped.
  const off = [];
  for (const r of items) {
    const link = linkOf(r), h = hostOf(link);
    if (!h || isEngineLink(link)) continue;
    const shown = shownSite(r.display_link) || shownSite(r.site_name);
    if (shown && !sameSite(shown, h)) off.push(`"${short(titleOf(r), 50)}" shows ${shown} but links to ${h}`);
  }
  if (off.length) return `${off.length} of ${n} results show one site and link to another: ${off[0]}.`;
  if (name === 'shopping') {
    const priced = items.filter((r) => /\d/.test(String(r.price ?? ''))).length;
    if (priced * 2 < n) return `${n - priced} of ${n} shopping results have no price.`;
  }
  if (kind === 'nws') {
    const dated = items.map((r) => String(r.date || '').trim()).filter(Boolean);
    const thisYear = new Date(now).getUTCFullYear();
    // "6 years ago" names a year too.
    const years = dated.map((d) => { const ago = d.match(/(\d+)\s+years?\s+ago/i); return ago ? thisYear - Number(ago[1]) : yearOf(d); });
    const limit = thisYear - OLD_NEWS_YEARS;
    if (dated.length >= 3 && years.every((y) => y !== null && y < limit)) {
      return `Every dated news result is from ${Math.min(...years)} to ${Math.max(...years)}: a news search returns recent items.`;
    }
  }
  return null;
}
