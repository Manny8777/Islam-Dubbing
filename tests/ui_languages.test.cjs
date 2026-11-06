const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const vm = require('node:vm');
const source = readFileSync(require('node:path').join(__dirname, '../web/app.js'), 'utf8');
function section(start, end) { return source.slice(source.indexOf(start), source.indexOf(end, source.indexOf(start))); }
function load() {
  const ctx = vm.createContext({});
  vm.runInContext(`const EXPRESSIVE = ['higgs','chatterbox','omnivoice','indextts','fish'];
    const state = {}; ${section('const DIRS =', 'function wireUrlForm(')}
    ${section('function sharedVoiceEngines(', '// Output has its own draft:')}
    ${section('function langTabsHtml(', 'const dubSelections =')}
    function isAudioSource(j) { return j.media_type === 'audio'; }`, ctx);
  ctx.setLanguageCatalog({
    'ar-fa': { source_name: 'Arabic', target_name: 'Persian', target: 'fa', target_rtl: true, voice_engines: ['higgs','omnivoice'] },
    'ar-fr': { source_name: 'Arabic', target_name: 'French', target: 'fr', target_rtl: false, voice_engines: ['higgs','chatterbox','omnivoice'] },
  });
  return ctx;
}
test('picker and engine filtering use the backend catalog, including French and Persian', () => {
  const ctx = load();
  assert.equal(ctx.LANG({ direction: 'ar-fa' }).tgt, 'Persian');
  assert.equal(ctx.LANG({ direction: 'ar-fa' }).td, 'rtl');
  assert.equal(ctx.LANG({ direction: 'ar-fr' }).td, 'ltr');
  assert.deepEqual(Array.from(ctx.sharedVoiceEngines(['ar-fr','ar-fa'])), ['higgs','omnivoice']);
  assert.deepEqual(Array.from(ctx.sharedVoiceEngines(['ar-fa'])), ['higgs','omnivoice']);
});
test('completed WAV languages remain selectable even without a publishable video', () => {
  const ctx = load();
  const html = ctx.langTabsHtml({ media_type: 'audio', languages: ['ar-fa','ar-fr'], direction: 'ar-fa',
    ready_languages: ['ar-fa'], publish_languages: [{ direction: 'ar-fa', ready: false }] }, false, true);
  assert.match(html, /data-dir="ar-fa"[^>]*aria-pressed="true"\s*>/);
  assert.match(html, /data-dir="ar-fr"[^>]*disabled/);
});

test('an open cancelled project discovers a new run and resumes progress updates', async () => {
  const delays = [], draws = [];
  const state = { jobId: 'clip', job: { task: { state: 'cancelled' } }, jobs: [] };
  const ctx = vm.createContext({ state, setTimeout: (_fn, delay) => delays.push(delay), clearTimeout() {},
    api: async () => ({ state: 'running', id: 'new-run' }), renderJob: () => draws.push('job'),
    renderProgress: () => draws.push('progress'), renderJobs() {}, encodeURIComponent });
  vm.runInContext(`let pollTimer; ${section('function schedulePoll()', 'function langTabsHtml(')}`, ctx);
  ctx.schedulePoll();
  assert.equal(delays.at(-1), 5000);
  await ctx.pollTask();
  assert.equal(state.job.task.id, 'new-run');
  assert.equal(delays.at(-1), 1000);
  assert.deepEqual(draws, ['job', 'progress']);
});
