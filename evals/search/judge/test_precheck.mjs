// Offline tests of the code around the search judges: the precheck, the checks of what a judge sends
// back, the reading of the CLI's output, and how the verdicts are joined. No network and no judge call.
// Exit code 1 when a test is wrong.
//   node evals/search/judge/test_precheck.mjs
import { precheck } from './precheck.mjs';
import { validate, validateReason, asksTheQuestion, readStream, overall, plan, judge, settleLocale } from './judge.mjs';

const organic = (n = 6, change = (r) => r) => Array.from({ length: n }, (_, i) => change({
  title: `Cheap train tickets and times, page ${i + 1}`, link: `https://www.site${i + 1}.com/trains`, display_link: `https://www.site${i + 1}.com › trains`,
  description: `Book train tickets on site ${i + 1}.`, rank: i + 1 }, i));
const page = (general = {}, rest = {}) => JSON.stringify({
  general: { search_engine: 'google', query: 'train tickets', language: 'en', country_code: 'US', mobile: false, search_type: 'text', ...general },
  input: { original_url: 'https://www.google.com/search?q=train%20tickets&gl=us&hl=en&brd_json=1' }, organic: organic(), ...rest });
const asked = { query: 'train tickets', engine: 'google', country: 'us', language: 'en', type: null, device: null, parse: true };
const html = (title, body = 'results www.google.com') => `<!doctype html><html lang="en"><head><title>${title}</title></head><body>${body}</body></html>`;
const pc = (reply, input = {}) => precheck({ input: { ...asked, ...input } }, reply);

// [name, the reason must hold this text (null = the reply must pass), what precheck said]
const pre = [
  ['a good page', null, pc(page())],
  ['the eval item shape {query, expect}', null, precheck({ query: 'train tickets', expect: { engine: 'google', country: 'us', language: 'en', type: null, device: null, parse: true } }, page())],
  ['empty reply', 'empty', pc('')],
  ['only spaces', 'empty', pc('  \n')],
  ['a plain error message', 'plain message', pc('The search got no reply from Bright Data in 60 seconds.')],
  ['HTML when JSON was asked', 'HTML page', pc(html('train tickets - Google Search'))],
  ['JSON cut in the middle', 'cut off', pc(page().slice(0, 300))],
  ['JSON with no general section', '"general"', pc(JSON.stringify({ error: 'blocked' }))],
  ['engine label is bing', 'labelled as a "bing"', pc(page({ search_engine: 'bing' }))],
  ['search sent to bing', 'sent to', pc(page({}, { input: { original_url: 'https://www.bing.com/search?q=train+tickets' } }))],
  ['label of another query', 'for the query "weather forecast"', pc(page({ query: 'weather forecast' }))],
  ['query label differs only in case and spaces', null, pc(page({ query: ' Train  Tickets' }))],
  ['web page when news was asked', '"text" search', pc(page(), { type: 'nws' })],
  ['news page for a news search', null, pc(page({ search_type: 'news' }, { news: organic() }), { type: 'nws' })],
  ['image label is image_output', null, pc(page({ search_type: 'image_output' }, { images: organic(12) }), { type: 'isch' })],
  ['jobs asked, no jobs list', 'no results of the type asked', pc(page({ search_type: 'jobs' }, { organic: undefined }), { type: 'jobs' })],
  ['desktop page when mobile was asked', 'desktop', pc(page(), { device: 'mobile' })],
  ['mobile page when desktop was asked', 'mobile device', pc(page({ mobile: true }))],
  ['mobile page, device not known', null, pc(page({ mobile: true }), { device: undefined })],
  ['country DE when us was asked', 'country "DE"', pc(page({ country_code: 'DE' }))],
  ['language de when en was asked', 'language "de"', pc(page({ language: 'de' }))],
  ['language fr-US for fr', null, pc(page({ language: 'fr-US' }), { language: 'fr' })],
  ['language iw for he', null, pc(page({ language: 'iw', country_code: 'IL' }), { language: 'he', country: 'il' })],
  ['pt-BR asked, pt-BR given', null, pc(page({ language: 'pt-BR', country_code: 'BR' }), { language: 'pt-BR', country: 'br' })],
  ['Bing ignores the language: label not checked', null, pc(page({ search_engine: 'bing', language: 'de-DE', country_code: 'DE' }, { input: undefined }), { engine: 'bing', country: 'de' })],
  ['type fault is named before the country fault', '"text" search', pc(page({ country_code: 'WW' }), { type: 'shop' })],
  ['empty organic list', 'no results of the type asked', pc(page({}, { organic: [] }))],
  ['results with no titles', 'have no title', pc(page({}, { organic: organic(6, (r) => ({ ...r, title: '' })) }))],
  ['results with no links', 'have no link', pc(page({}, { organic: organic(6, (r) => ({ ...r, link: undefined })) }))],
  ['the same result ten times', 'repeated', pc(page({}, { organic: organic(10, (r) => ({ ...r, title: 'Amtrak tickets', link: 'https://www.amtrak.com/', display_link: 'amtrak.com' })) }))],
  ['placeholder titles', 'placeholder', pc(page({}, { organic: organic(6, (r, i) => ({ ...r, title: `Result ${i + 1}` })) }))],
  ['links to example.com', 'placeholder', pc(page({}, { organic: organic(6, (r, i) => ({ ...r, link: `https://example.com/${i}`, display_link: undefined })) }))],
  ['shown site and link disagree', 'links to', pc(page({}, { organic: organic(6, (r, i) => (i === 0 ? { ...r, display_link: 'https://www.amtrak.com › home' } : r)) }))],
  ['a Google redirect link is not a site', null, pc(page({}, { organic: organic(6, (r) => ({ ...r, link: 'https://www.google.com/goto?url=CAESabc' + r.rank })) }))],
  ['a view count in display_link is not a site', null, pc(page({}, { organic: organic(6, (r) => ({ ...r, display_link: '120+' })) }))],
  ['a good HTML page', null, pc(html('train tickets - Google Search'), { parse: false })],
  ['HTML cut off', 'cut off', pc(html('train tickets - Google Search').slice(0, -12), { parse: false })],
  ['a sign-in page', 'title is "Sign in', pc(html('Sign in - Google Accounts'), { parse: false })],
  ['JSON when HTML was asked', 'is JSON', pc(page(), { parse: false })],
  ['a text message when HTML was asked', 'not an HTML page', pc('Request timed out', { parse: false })],
  ['a Bing page when Google HTML was asked', 'not a google page', pc(html('train tickets - Search', 'results www.bing.com'), { parse: false })],
  ['a German page when en was asked', 'page language', pc(html('train tickets - Google Suche').replace('lang="en"', 'lang="de"'), { parse: false })],
];

const shown = ['Train Tickets, Schedules & Routes | Amtrak | amtrak.com | Book your Amtrak train and bus tickets today.', 'Federal returns are due Thursday, April 15, 2027.', '天気予報 - Yahoo!天気・災害'];
const good = { reasoning: 'The top results are ticket sellers. That matches the query.', verdict: 'pass', reason: 'The top results sell train tickets.', quote: 'Train Tickets, Schedules & Routes' };
const search = (query, urls = ['https://www.irs.gov/filing/individuals/when-to-file']) => ({ query, urls });
const facts = { ...good, quote: 'due Thursday, April 15, 2027', source_url: 'https://www.irs.gov/filing/individuals/when-to-file' };
const fctx = (searches) => ({ shown, query: 'tax return deadline', searches, sites: ['getirshelp', 'turbotax'] });
// [name, must it be rejected, what the check said]
const val = [
  ['a good relevance answer', false, validate('relevance', good, { shown })],
  ['quote not in the view', true, validate('relevance', { ...good, quote: 'A title nobody ever wrote here' }, { shown })],
  ['quote differs only in spaces and marks', false, validate('relevance', { ...good, quote: 'Train Tickets,  Schedules and Routes'.replace('and', '&') }, { shown })],
  ['a short Japanese quote', false, validate('relevance', { ...good, quote: '天気予報' }, { shown })],
  ['a short English quote', true, validate('relevance', { ...good, quote: 'Amtrak' }, { shown })],
  ['verdict before reasoning', true, validate('relevance', { verdict: 'pass', reasoning: good.reasoning, reason: good.reason, quote: good.quote }, { shown })],
  ['no reasoning', true, validate('relevance', { ...good, reasoning: '' }, { shown })],
  ['an unknown verdict', true, validate('relevance', { ...good, verdict: 'maybe' }, { shown })],
  ['not_checkable is for the facts judge only', true, validate('relevance', { ...good, verdict: 'not_checkable' }, { shown })],
  ['cant_decide needs no quote', false, validate('relevance', { ...good, verdict: 'cant_decide', quote: '' }, { shown })],
  ['two sentences in the reason', true, validateReason({ reason: 'It is fine. It really is.' })],
  ['an empty reason', true, validateReason({ reason: ' ' })],
  ['"U.S." inside one sentence', false, validateReason({ reason: 'The results are U.S. Tax Day pages from the IRS.' })],
  ['locale fail must name what does not fit', true, validate('locale', { ...good, verdict: 'fail', mismatch: 'none' }, { shown })],
  ['locale pass with a mismatch', true, validate('locale', { ...good, mismatch: 'country' }, { shown })],
  ['a good locale fail', false, validate('locale', { ...good, verdict: 'fail', mismatch: 'both' }, { shown })],
  ['facts: a good pass', false, validate('facts', facts, fctx([search('tax return deadline 2027')]))],
  ['facts: no search at all', true, validate('facts', facts, fctx([]))],
  ['facts: only a search for a site of the reply', true, validate('facts', facts, fctx([search('getirshelp tax return deadline')]))],
  ['facts: only a search with a web address', true, validate('facts', facts, fctx([search('irs.gov tax return deadline')]))],
  ['facts: only a search for a page title', true, validate('facts', facts, fctx([search('Irs Deadline For Taxes Guide: Stay Ahead In 2026')]))],
  ['facts: a site search and then the question', false, validate('facts', facts, fctx([search('turbotax tax tips'), search('tax return deadline')]))],
  ['facts: source is a Google redirect', true, validate('facts', { ...facts, source_url: 'https://www.google.com/goto?url=CAESabc' }, fctx([search('tax return deadline', ['https://www.google.com/goto?url=CAESabc'])]))],
  ['facts: source is a Bing redirect', true, validate('facts', { ...facts, source_url: 'https://www.bing.com/ck/a?u=a1' }, fctx([search('tax return deadline', ['https://www.bing.com/ck/a?u=a1'])]))],
  ['facts: source never came back from a search', true, validate('facts', { ...facts, source_url: 'https://www.irs.gov/made-up' }, fctx([search('tax return deadline')]))],
  ['facts: source differs only in www and the last slash', false, validate('facts', { ...facts, source_url: 'https://irs.gov/filing/individuals/when-to-file/' }, fctx([search('tax return deadline')]))],
  ['facts: no source for a fail', true, validate('facts', { ...facts, verdict: 'fail', source_url: '' }, fctx([search('tax return deadline')]))],
  ['facts: quote from a result, not the direct answer', true, validate('facts', { ...facts, quote: 'Book your Amtrak train and bus tickets' }, { ...fctx([search('tax return deadline')]), shown: [shown[1]] })],
  ['facts: cant_decide still needs a search', true, validate('facts', { ...facts, verdict: 'cant_decide', quote: '', source_url: '' }, fctx([]))],
  ['facts: not_checkable needs no search', false, validate('facts', { ...facts, verdict: 'not_checkable', quote: '', source_url: '' }, fctx([]))],
  ['a search with the question and a year', false, !asksTheQuestion('when is the tax return deadline 2027', 'tax return deadline')],
  ['a search with too many other words', true, !asksTheQuestion('Stock market today Dow Nasdaq rally to cap volatile month', 'stock market')],
  ['a search in Japanese for a Japanese query', false, !asksTheQuestion('東京 天気 今日', '東京 天気')],
];

const stream = [
  '{"type":"system","subtype":"init","model":"claude-opus-5-5"}',
  '{"type":"assistant","message":{"content":[{"type":"tool_use","id":"t1","name":"WebSearch","input":{"query":"tax return deadline"}}]}}',
  '{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"t1","content":"Links: [{\\"title\\":\\"When to file\\",\\"url\\":\\"https://www.irs.gov/when-to-file\\"}]"}]}}',
  '{"type":"assistant","message":{"content":[{"type":"tool_use","id":"t2","name":"StructuredOutput","input":{"reasoning":"r","verdict":"pass"}}]}}',
  'not json',
  '{"type":"result","is_error":false,"total_cost_usd":0.1,"structured_output":{"verdict":"pass","reasoning":"r"}}',
].join('\n');
const read = readStream(stream);
const dims = (o) => overall(null, o);
const fake = (answers) => { let i = 0; return async () => ({ ok: true, output: answers[Math.min(i++, answers.length - 1)], searches: [], cost: 0 }); };
const item = { input: asked, reply: page() };
const liar = await judge(item, { call: fake([{ ...good, quote: 'A title nobody ever wrote here' }]), pause: 0 });
const honest = await judge(item, { call: fake([{ ...good, mismatch: 'none', quote: 'Cheap train tickets and times, page 1' }]), pause: 0 });
const broken = await judge({ input: asked, reply: '' }, { call: () => { throw new Error('the judge must not be called'); } });
const down = await judge(item, { call: async () => ({ ok: false, output: null, searches: [], cost: 0, err: 'boom' }), pause: 0 });
// [name, is it right]
const other = [
  ['stream: the model is read', read.model === 'claude-opus-5-5'],
  ['stream: the search and its addresses are read', read.searches.length === 1 && read.searches[0].query === 'tax return deadline' && read.searches[0].urls[0] === 'https://www.irs.gov/when-to-file'],
  ['stream: the answer keeps the order the judge wrote', Object.keys(read.answer)[0] === 'reasoning'],
  ['overall: a precheck reason is a fail', overall('The reply is empty.', {}).verdict === 'fail' && overall('x', {}).stage === 'precheck'],
  ['overall: one fail fails it', dims({ relevance: { verdict: 'pass' }, locale: { verdict: 'fail', reason: 'German.' } }).stage === 'locale'],
  ['overall: all passed', dims({ relevance: { verdict: 'pass' }, locale: { verdict: 'pass' }, facts: { verdict: 'not_run' } }).verdict === 'pass'],
  ['overall: one cant_decide leaves it open', dims({ relevance: { verdict: 'pass' }, locale: { verdict: 'cant_decide', reason: 'No signal.' } }).verdict === 'cant_decide'],
  ['overall: a judge error is never a pass', dims({ relevance: { verdict: 'pass' }, locale: { verdict: 'judge_error' } }).verdict === 'cant_decide'],
  ['overall: a fail wins over a judge error', dims({ relevance: { verdict: 'judge_error' }, locale: { verdict: 'fail', reason: 'German.' } }).verdict === 'fail'],
  ['overall: nothing ran', dims({}).verdict === 'cant_decide'],
  ['plan: no direct answer, no facts judge', plan(item, item.reply).dims.join() === 'relevance,locale'],
  ['plan: an AI overview brings the facts judge', plan(item, page({}, { ai_overview: { texts: [{ type: 'paragraph', snippet: 'Trains from New York to Boston take about four hours.' }] } })).dims.includes('facts')],
  ['plan: check_facts false keeps it off', !plan({ input: { ...asked, check_facts: false } }, page({}, { ai_overview: { texts: [{ snippet: 'Trains from New York to Boston take about four hours.' }] } })).dims.includes('facts')],
  ['judge: a broken reply never reaches the LLM', broken.verdict === 'fail' && broken.stage === 'precheck' && broken.calls === 0],
  ['judge: three rejected answers are never a pass', liar.verdict === 'cant_decide' && liar.dimensions.relevance.verdict === 'judge_error' && liar.dimensions.relevance.calls === 3],
  ['judge: accepted answers give a pass', honest.verdict === 'pass' && honest.calls === 2 && honest.dimensions.facts.verdict === 'not_run'],
  ['judge: a failed call is never a pass', down.verdict === 'cant_decide' && down.dimensions.relevance.verdict === 'judge_error'],
];

// Rules added after the held-out measurement of 2026-12-01 (2 misses and 1 false alarm).
const shop = (price) => JSON.stringify({ general: { search_engine: 'google', query: 'train tickets', language: 'en', country_code: 'US', mobile: false, search_type: 'shopping' },
  shopping: Array.from({ length: 6 }, (_, i) => ({ title: `Train ticket holder ${i + 1}`, link: `https://www.shop${i + 1}.com/p`, ...(price(i) ? { price: price(i) } : {}) })) });
const news = (date) => JSON.stringify({ general: { search_engine: 'google', query: 'train tickets', language: 'en', country_code: 'US', mobile: false, search_type: 'news' },
  news: Array.from({ length: 6 }, (_, i) => ({ title: `Train tickets news ${i + 1}`, link: `https://www.paper${i + 1}.com/n`, date: date(i) })) });
const NOW = Date.UTC(2026, 11, 1);
const at = (reply, type) => precheck({ input: { ...asked, type } }, reply, NOW);
pre.push(
  ['shopping with prices passes', null, at(shop(() => '$49.95'), 'shop')],
  ['shopping where most results have a price passes', null, at(shop((i) => (i < 4 ? '$5' : '')), 'shop')],
  ['shopping with no prices fails', 'have no price', at(shop(() => ''), 'shop')],
  ['news with relative dates passes', null, at(news((i) => `${i + 1} hours ago`), 'nws')],
  ['news with one recent item among old ones passes', null, at(news((i) => (i ? 'Mar 14, 2019' : '2 days ago')), 'nws')],
  ['news from last year passes', null, at(news(() => 'Nov 3, 2025'), 'nws')],
  ['news where every item is years old fails', 'a news search returns recent items', at(news((i) => `Mar ${i + 1}, 2019`), 'nws')],
  ['news years old in mixed date formats fails', 'a news search returns recent items', at(news((i) => ['2019-03-14', '6 years ago', '14 March 2018'][i % 3]), 'nws')],
  ['news from "1 year ago" passes', null, at(news(() => '1 year ago'), 'nws')],
  ['old dates in a normal web search pass', null, precheck({ input: asked }, page({}, { organic: organic(6, (r) => ({ ...r, date: 'Mar 14, 2019' })) }), NOW)],
  ['an HTML page with a style block after </html> passes', null, pc(`${html('train tickets - Google Search')}<style>.a{color:red}</style>`, { parse: false })],
  ['an HTML page with no </html> fails', 'cut off', pc(html('train tickets - Google Search').replace('</body></html>', '<div>result 5'), { parse: false })],
);

// False alarms seen on real replies of the first live run (2026-12-01).
const jobsPage = (items) => JSON.stringify({ general: { search_engine: 'google', query: 'train tickets', language: 'en', country_code: 'US', mobile: false, search_type: 'jobs' }, jobs: { items } });
const imagesPage = (n, same) => JSON.stringify({ general: { search_engine: 'google', query: 'train tickets', language: 'en', country_code: 'US', mobile: false, search_type: 'image_output' },
  images: Array.from({ length: n }, (_, i) => ({ title: i < same ? 'iStock' : `Train ${i}`, link: i < same ? 'https://www.istock.com/trains' : `https://www.pics${i}.com/t` })) });
pre.push(
  ['jobs listed under jobs.items pass', null, at(jobsPage([{ title: 'Ticket clerk', link: 'https://www.jobs1.com/1' }, { title: 'Train driver', link: 'https://www.jobs2.com/2' }]), 'jobs')],
  ['jobs with an empty jobs.items fail', 'no results of the type asked', at(jobsPage([]), 'jobs')],
  ['a web search labelled "sport" passes', null, pc(page({ search_type: 'sport' }))],
  ['a web search labelled "news" fails', 'not a "text" one', pc(page({ search_type: 'news' }))],
  ['an image search with a few images of one page passes', null, at(imagesPage(40, 6), 'isch')],
  ['an image search that is mostly one image fails', 'repeated', at(imagesPage(40, 30), 'isch')],
);

// Seen on GitHub (2026-12-01): Bing cases failed only for the interface language, which Bing does not follow.
const loc = (mismatch) => ({ locale: { verdict: 'fail', mismatch, reason: 'The interface text is English.' } });
other.push(
  ['bing: a language-only locale fail does not fail the reply', settleLocale('bing', loc('language')).locale.verdict === 'pass'],
  ['bing: a country locale fail still fails', settleLocale('bing', loc('country')).locale.verdict === 'fail' && settleLocale('bing', loc('both')).locale.verdict === 'fail'],
  ['google: a language locale fail still fails', settleLocale('google', loc('language')).locale.verdict === 'fail'],
);

let bad = 0;
const say = (ok, name, got) => { if (!ok) bad++; console.log(ok ? 'ok  ' : 'BAD ', name, '->', got); };
for (const [name, want, got] of pre) say(want === null ? got === null : typeof got === 'string' && got.includes(want), name, got);
for (const [name, wantReject, got] of val) say((got !== null && got !== false) === wantReject, name, got);
for (const [name, ok] of other) say(ok, name, ok);
const total = pre.length + val.length + other.length;
console.log(`search judge tests: ${total - bad}/${total} right`);
process.exit(bad ? 1 : 0);
