"""Shared Arabic spelling policy for translated text and speech."""

ARABIC_TERMS_TASK = '''

Retained Arabic words, names and terms:
- Write Arabic words, names and untranslated Islamic terms in their original Arabic script with full harakat
  (fatha, damma, kasra, sukun, shadda and tanween where appropriate) in BOTH the displayed translation and speech
  text. Choose the vowels from the source and the surrounding meaning. Do not romanise them, use English
  phonetic spellings, or merely put a Latin transliteration in quotes or brackets as a pronunciation aid.
- This is especially important when the speaker cites, contrasts, defines or explains an Arabic word itself:
  grammatical particles such as لَوْ, لَوْلَا and لَمَّا must stay distinct, exactly as discussed. For example:
  We also have لَوْلَا and لَمَّا. We have already mentioned the meaning of لَوْ.
  Preserve other quoted Arabic vocabulary in the same way; these examples are not a replacement glossary.
- Words of the Quran that the speaker quotes or explains (a word or a phrase of a verse, e.g. «خَبِيرٌ بَصِيرٌ»,
  «يُنَزِّلُ الْغَيْثَ», «يَبْسُطُ») stay in Arabic script exactly as he says them, every time he says them: never
  replace them with a rendering ("Why did He say «خَبِيرٌ بَصِيرٌ»?", not "Why did He say All-Aware, All-Seeing?").
  Give their meaning only where he explains it ("خَبِيرٌ means the One who knows…").
- Keep the surrounding explanation in the requested target language. These retained Arabic items are an explicit
  exception to target-script-only or transliteration guidance. Do not translate the entire sentence into Arabic,
  add a transliteration or pronunciation gloss, or change an Arabic word into a similar-looking word.
- If a say/pronunciation field is provided, it must contain the ENTIRE translated sentence with the same vocalised
  Arabic items, never just a name or word list. Leave it empty when the displayed text already suffices.
- A quoted Arabic word is not automatically Quran recitation or dhikr. Do not mark grammar examples as protected
  recitation simply because they use Arabic script. Keep actual original-voice recitation markers unchanged.
- When reviewing or rewriting text, preserve the Arabic spelling and harakat; do not convert them back to Latin.
'''
