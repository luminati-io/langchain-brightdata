// Offline tests of the judge's own checks: the quote it gives as proof, and its one-sentence
// reason. No network and no judge call. Exit code 1 when a test is wrong.
//   node evals/web_fetch/judge/test_validate.mjs
import { wholePage, validate, validateReason } from './judge.mjs';

const v = (o, ctx) => validate({ reason: 'It is fine.', ...o }, ctx);
const t = [
  ['entity: sentence IS in reply, must reject', true, v({ verdict: 'fail', quote: "Tom & Jerry's big adventure", quote_from: 'reference' }, { reply: '<p>Tom &amp; Jerry&#39;s big adventure</p>', reference: "Tom & Jerry's big adventure" })],
  ['link text mid-sentence, must reject', true, v({ verdict: 'fail', quote: 'Guido van Rossum began working on Python in the late 1980s', quote_from: 'reference' }, { reply: 'Guido van Rossum [edit](#e) began working on Python in the late 1980s', reference: 'Guido van Rossum began working on Python in the late 1980s' })],
  ['stray < before it, must reject', true, v({ verdict: 'fail', quote: 'the quick brown fox jumps over', quote_from: 'reference' }, { reply: 'if x < 0: the quick brown fox jumps over >>> done', reference: 'the quick brown fox jumps over' })],
  ['pass proven only from a script blob, must reject', true, v({ verdict: 'pass', quote: 'Albert Einstein said this thing', quote_from: 'reply' }, { reply: '<html><script>var d="Albert Einstein said this thing"</script><body>menu</body></html>' })],
  ['really missing sentence, must accept', false, v({ verdict: 'fail', quote: 'A sentence that is really missing here', quote_from: 'reference' }, { reply: 'only a menu and a footer', reference: 'A sentence that is really missing here' })],
  ['html tag quote for wrong format, must accept', false, v({ verdict: 'fail', quote: '<html lang="en-us" class="no-js">', quote_from: 'reply' }, { reply: '<!DOCTYPE html>\n<html lang="en-us" class="no-js">\n<body>x</body>' })],
  ['real pass quote, must accept', false, v({ verdict: 'pass', quote: 'This domain is for use in documentation', quote_from: 'reply' }, { reply: 'This domain is for use in documentation examples.' })],
  ['a pass that quotes the reference, must reject', true, v({ verdict: 'pass', quote: 'This domain is for use in documentation', quote_from: 'reference' }, { reply: 'This domain is for use in documentation examples.', reference: 'This domain is for use in documentation examples.' })],
  ['a quote that is in neither, must reject', true, v({ verdict: 'pass', quote: 'A sentence nobody ever wrote here', quote_from: 'reply' }, { reply: 'This domain is for use in documentation examples.' })],
  ['an unknown verdict, must reject', true, v({ verdict: 'maybe', quote: 'This domain is for use in documentation', quote_from: 'reply' }, { reply: 'This domain is for use in documentation examples.' })],
  ['cant_decide needs no quote, must accept', false, v({ verdict: 'cant_decide', quote: '', quote_from: 'none' }, { reply: 'x' })],
  ['two sentences in the reason, must reject', true, validateReason({ reason: 'It is fine. It really is.' })],
  ['an empty reason, must reject', true, validateReason({ reason: '  ' })],
  ['a quoted page title in the reason, must accept', false, validateReason({ reason: 'The reply is the "Just a moment..." block page, not the article.' })],
];
// The whole-page check: a long page, the same page with its body removed, and a short page.
const body = Array.from({ length: 900 }, (_, i) => `word${i}`).join(' ');
const page = `Menu Home About ${body} Footer Terms Privacy`;
const menus = 'Menu Home About '.repeat(400) + ' Footer Terms Privacy';
const same = (name, got, want) => t.push([name, false, got === want ? null : `got ${got}, want ${want}`]);
same('whole page there scores 100', wholePage(page, `# Title\n${page}`), 100);
same('body removed, menus left, scores under 5', wholePage(page, menus) < 5, true);
same('half the page scores about half', Math.abs(wholePage(page, page.slice(0, page.length / 2)) - 50) <= 3, true);
same('markup and link targets do not hide the text', wholePage(page, page.split(' ').map((w) => `<b>[${w}](http://a.b/c)</b>`).join(' ')), 100);
same('a short reference is not sampled', wholePage('only a few words here', 'only a few words here'), null);
let bad = 0;
for (const [name, wantReject, res] of t) { const ok = (res !== null) === wantReject; if (!ok) bad++; console.log(ok ? 'ok  ' : 'BAD ', name, '->', res); }
console.log(`judge check tests: ${t.length - bad}/${t.length} right`);
process.exit(bad ? 1 : 0);
