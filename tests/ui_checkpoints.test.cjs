/* Run with: node --test tests/ui_checkpoints.test.cjs (no installed packages needed). */
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');

// Exercise the actual frontend decision functions without starting models or a browser.
const source = readFileSync(join(__dirname, '../web/app.js'), 'utf8');
function functionSection(start, end) {
  const from = source.indexOf(start), to = source.indexOf(end, from);
  assert.ok(from >= 0 && to > from, 'Frontend decision function must remain testable');
  return source.slice(from, to);
}
const context = vm.createContext({});
vm.runInContext(`const STEP_KEYS = ['transcribe', 'proofread', 'translate', 'voice'];
  ${functionSection('function stepInfo(j)', 'function defaultTab(j)')}
  ${functionSection('function reviewCheckpoint(j, tab)', 'let checkpointPending')}`, context);
const checkpoint = (job, tab) => context.reviewCheckpoint(job, tab);
const job = () => ({ units: [{ id: 1, ar: 'Original words', en: '', severity: 'ok' }], outputs: [], steps: {}, task: null });

test('empty, active, failed, and cancelled jobs have no misleading ready checkpoint', () => {
  assert.equal(checkpoint({ ...job(), units: [] }, 'source'), null);
  for (const state of ['running', 'queued', 'error', 'cancelled']) {
    assert.equal(checkpoint({ ...job(), task: { state } }, 'transcribe'), null);
  }
});

test('a reviewed transcript proceeds through proofreading and stops at translation', () => {
  const next = checkpoint(job(), 'transcribe');
  assert.equal(next.run, 'proofread');
  assert.equal(next.through, 'translate');
});

test('completed proofreading is kept when continuing to translation', () => {
  const next = checkpoint({ ...job(), steps: { proofread: { at: '2026-01-01T01:00:00' } } }, 'proofread');
  assert.equal(next.run, 'translate');
  assert.equal(next.through, 'translate');
});

test('an existing translation opens for review without being regenerated', () => {
  const j = job(); j.units[0].en = 'Edited translation';
  const next = checkpoint(j, 'transcribe');
  assert.equal(next.tab, 'translate');
  assert.equal(next.run, undefined);
  assert.equal(j.units[0].en, 'Edited translation');
});

test('creating a video after translation review keeps the reviewed words', () => {
  const j = job(); j.units[0].en = 'Edited translation';
  const next = checkpoint(j, 'translate');
  assert.equal(next.run, 'voice');
  assert.equal(next.through, undefined);
  assert.match(next.label, /Create finished video/);
});

test('WAV projects create finished audio and recognize it as a completed output', () => {
  const j = job(); j.media_type = 'audio'; j.units[0].en = 'Edited translation';
  assert.equal(checkpoint(j, 'translate').label, 'Create finished audio');
  j.outputs = [{ name: 'dub.wav' }, { name: 'subs_en.srt' }];
  assert.match(checkpoint(j, 'output').title, /^Audio ready/);
  assert.equal(checkpoint(j, 'translate').label, 'Update finished audio');
});

test('earlier changes require stale translations to be updated before voicing', () => {
  const j = job(); j.units[0].en = 'Old translation';
  j.steps = { transcribe: { at: '2026-01-02T01:00:00' }, proofread: { at: '2026-01-01T01:00:00' }, translate: { at: '2026-01-01T02:00:00' } };
  const next = checkpoint(j, 'translate');
  assert.equal(next.run, 'proofread');
  assert.equal(next.through, 'translate');
  assert.match(next.title, /needs updating/);
});

test('finished videos lead to review with warnings, and reviewed edits can update the video', () => {
  const j = job(); j.units[0].en = 'Translation'; j.units[0].severity = 'crit'; j.outputs = [{ name: 'dub.mp4' }];
  const next = checkpoint(j, 'output');
  assert.equal(next.tab, 'translate');
  assert.match(next.hint, /1 line needs attention/);
  assert.equal(next.run, undefined);
  assert.equal(checkpoint(j, 'translate').run, 'voice');
  assert.equal(checkpoint(j, 'translate').label, 'Update finished video');
});
