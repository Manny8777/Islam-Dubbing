/* Run with node --test tests/ui_i18n.test.cjs. No packages or browser required. */
const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const source = readFileSync(join(__dirname, '../web/i18n.js'), 'utf8');

function load({ saved, browser = 'en-AU', blocked = false } = {}) {
  const storage = new Map(saved ? [['uiLanguage', saved]] : []);
  const context = vm.createContext({
    navigator: { language: browser },
    localStorage: { getItem: key => { if (blocked) throw Error('Blocked'); return storage.get(key); }, setItem: (key, value) => { if (blocked) throw Error('Blocked'); storage.set(key, value); } },
    document: { documentElement: {}, body: null, addEventListener() {}, getElementById() { return null; } },
    requestAnimationFrame() {}, window: {},
  });
  vm.runInContext(source, context);
  return { api: context.window.uiI18n, tr: context.window.uiT, root: context.document.documentElement, storage };
}

test('the browser language supplies the default and saved preference takes priority', () => {
  assert.equal(load({ browser: 'ar-SA' }).api.language, 'ar');
  assert.equal(load({ browser: 'ar-SA', saved: 'en' }).api.language, 'en');
  assert.equal(load({ browser: 'en-AU', saved: 'ar' }).api.language, 'ar');
  assert.equal(load({ browser: 'ar-SA', saved: 'invalid' }).api.language, 'ar');
});

test('language switching sets direction and persists without requiring storage access', () => {
  const { api, root, storage } = load();
  api.setLanguage('ar'); assert.equal(root.lang, 'ar'); assert.equal(root.dir, 'rtl'); assert.equal(storage.get('uiLanguage'), 'ar');
  api.setLanguage('en'); assert.equal(root.lang, 'en'); assert.equal(root.dir, 'ltr');
  assert.equal(load({ browser: 'ar', blocked: true }).api.language, 'ar');
  const blocked = load({ blocked: true }); blocked.api.setLanguage('ar'); assert.equal(blocked.root.dir, 'rtl');
});

test('static and dynamic controls have Arabic labels without changing identifiers', () => {
  const { tr, api } = load({ saved: 'ar' });
  assert.equal(tr('Settings'), 'الإعدادات');
  assert.equal(tr('Create English dub'), 'إنشاء نسخة بالإنجليزية');
  assert.equal(tr('Create 3 dubs'), 'إنشاء 3 نسخ مدبلجة');
  assert.equal(tr('Add more languages (2 added)'), 'إضافة لغات أخرى (2 إضافية)');
  assert.match(tr('Local models (Cohere)'), /Cohere/);
  assert.equal(tr('Gemma-4-26B-A4B-It-IQ4_XS'), 'Gemma-4-26B-A4B-It-IQ4_XS');
  assert.equal(tr('ar-en'), 'ar-en');
  api.setLanguage('en'); assert.equal(tr('Settings'), 'Settings');
});

test('review warning translation keeps language names, numbers, and suggested terms', () => {
  const { tr } = load({ saved: 'ar' });
  assert.match(tr('NEGATION LOST: Arabic has 2 negation(s), English has none'), /سقط النفي.*2/);
  assert.match(tr('English long for 4.1s (115 chars), will be sped up or run late'), /4\.1.*115/);
  assert.equal(tr('should be: prayer / salah'), 'الترجمة المطلوبة: prayer / salah');
  assert.match(tr('4 lines need attention. Check the flagged words before sharing.'), /^4.*مراجعة/);
});

test('native confirmations retain project names and distinguish destructive actions', () => {
  const { tr } = load({ saved: 'ar' });
  assert.equal(tr('Delete "Friday lesson" and all its files?'), 'هل تريد حذف «Friday lesson» وجميع ملفاته؟');
  assert.match(tr('Delete run #12 and its video? Other runs stay.'), /12.*ستبقى/);
  assert.match(tr('Merge line 2 with line 3?'), /2.*3/);
});
