const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');
const source = readFileSync(join(__dirname, '../web/app.js'), 'utf8');
function section(start, end) { return source.slice(source.indexOf(start), source.indexOf(end, source.indexOf(start))); }
function load(configured) {
  const state = { drawerTab: 'voices', draft: { boson_configured: configured,
    boson_api_key: '', voices: { S1: { engine: 'higgs', voice: 'clone' } } }, voices: [] };
  const ctx = vm.createContext({ state, esc: s => String(s ?? ''), fRange: () => '',
    fText: (key, title, hint, type) => `<input data-s="${key}" type="${type}">${title} ${hint}`,
    fSelect: () => '', fCheck: () => '', subscriptionConnections: () => '' });
  vm.runInContext(section('const EXPRESSIVE =', 'const RUN_KINDS =') +
    section('function drawerBody()', 'function renderDrawer()'), ctx);
  return { ctx, state };
}
test('Boson model appears after saving a key; Services offers a password field', () => {
  const { ctx, state } = load(false);
  assert.doesNotMatch(ctx.drawerBody(), /option value="boson"/);
  state.draft.boson_configured = true;
  assert.match(ctx.drawerBody(), /option value="boson"/);
  assert.match(ctx.drawerBody(), /Boson \(Cloud Higgs 3\)/);
  state.drawerTab = 'services';
  assert.match(ctx.drawerBody(), /data-s="boson_api_key" type="password"/);
  assert.match(ctx.drawerBody(), /Leave blank to keep it/);
});
test('saving a key refreshes the model choices immediately', async () => {
  const events = [];
  const state = { draft: {}, job: {} };
  const ctx = vm.createContext({ state, api: async () => ({ boson_configured: true, boson_api_key: '' }),
    act: fn => fn(), loadRunOptions: async force => events.push(['refresh', force]),
    toast() {}, renderJob: () => events.push(['render']) });
  vm.runInContext(section('async function saveSettings(', '// ------------------------------------------------------------------ boot'), ctx);
  await ctx.saveSettings(true);
  assert.deepEqual(events, [['refresh', true], ['render']]);
  assert.equal(state.draft.boson_api_key, '');
});
