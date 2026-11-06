const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');
const source = readFileSync(join(__dirname, '../web/app.js'), 'utf8');
function section(start, end) {
  return source.slice(source.indexOf(start), source.indexOf(end, source.indexOf(start)));
}
function load() {
  const nodes = new Map();
  const context = vm.createContext({
    esc: s => String(s ?? '').replaceAll('"', '&quot;'),
    $: id => { if (!nodes.has(id)) nodes.set(id, { innerHTML: '' }); return nodes.get(id); },
    outputLanguagePickerHtml: () => '', bindAddedLanguages() {},
  });
  vm.runInContext(section('function isAudioSource(', 'const fmtT =') +
                  section('function renderAudioOutput(', 'function renderOutput()'), context);
  return { context, nodes };
}
test('WAV import gives the two roles separate required fields and posts them together', () => {
  const welcome = section('function showWelcome()', 'function wireDirPicks()');
  assert.match(welcome, /for="wavVocal">Vocal WAV<input[^>]+required/);
  assert.match(welcome, /for="wavBackground">Background WAV<input[^>]+required/);
  assert.match(welcome, /fd.append\("file", vocal\)/);
  assert.match(welcome, /fd.append\("background", background\)/);
});
test('audio output has playable mixed WAV and downloads instead of video controls', () => {
  const { context, nodes } = load();
  const outputs = ['dub.wav', 'dubbed_vocals.wav', 'dub.mp3', 'subs_en.srt', 'subs_ar.srt'].map(name => ({ name, url: '/files/' + name, path: name }));
  context.renderAudioOutput({ id: 'sample', media_type: 'audio', outputs });
  const html = nodes.get('#tabBody').innerHTML;
  assert.match(html, /<audio[^>]+src="\/files\/dub.wav"/);
  assert.doesNotMatch(html, /<video|caption-stage|Publish to DeenDub/);
  for (const file of outputs) assert.ok(html.includes(`download href="${file.url}"`));
  assert.equal(context.playableOutput(outputs).name, 'dub.wav');
  assert.equal(context.isAudioSource({ source: '/files/test/source.wav' }), true);
});
