# Rules

The form of a particle is decided by the final letter of the syllable before it.

| Rule | Forms | Final letter of the syllable before → form |
|---|---|---|
| `genitive` | ཀྱི གྱི གི and ཀྱིས གྱིས གིས | ག ང → གི, གིས · ད བ ས → ཀྱི, ཀྱིས · ན མ ར ལ → གྱི, གྱིས |
| `quote` | ཅེས ཞེས | ག ད → ཅེས · ང ན མ ར ས → ཞེས |
| `inclusive` | ཀྱང ཡང | ག → ཀྱང · ང མ → ཡང |
| `ending` | གོ ངོ དོ ནོ བོ མོ རོ ལོ སོ | the form that repeats the letter (ག→གོ, ང→ངོ, ད→དོ, ན→ནོ, བ→བོ, མ→མོ, ར→རོ, ལ→ལོ, ས→སོ); only the last syllable before a shad |
| `question` | ནམ དམ སམ (also looks for འམ གམ ཏམ) | ན → ནམ · ད → དམ · ས → སམ |
| `ladon` | དུ ཏུ (and སུ after ས) | ག བ → ཏུ · ང ད ན ར ལ མ → དུ · ས → སུ |
| `connective` | ཏེ སྟེ (also looks for དེ) | ས ན ར ལ → ཏེ · ང ག བ → སྟེ |
| `converb` | ཅིང ཤིང | ས → ཤིང · ད ག བ → ཅིང (ན has no rule: ཅིང and ཞིང both occur) |

The tables hold the final letters where at least 95% of the corrected lines of the Tibetan spell-check corpus use
the form (for the rules that need Botok, counted over the syllables Botok tags as particles, at least 50 of them per
letter). Other letters, syllables after a vowel and one-letter syllables never decide a form. The free variants
ལ ར and an existing སུ (la-don), ཡི and འི (after a vowel) and the particles with one spelling (དང ལས ནི) have nothing to
enforce, so they are never changed.

Guarantees, each covered by a test:

- **Replacement only.** An existing particle is swapped for another form of itself. A particle is never inserted or
  deleted, and nothing else in the text changes.
- **Only standalone particles.** A syllable is touched only if Botok tags it as a particle that directly follows a
  word token, so a syllable inside a longer word (མོ in རྒྱལ་མོ་, ནམ in ནམ་མཁའ་, ཅེས in ཅེས་བྱ་བ་, དེ meaning "that", ཞིང meaning "field") is left alone.
- **One-letter syllables never decide.** ང་ ག་ མ་ ཨ་ have no suffix, so they are skipped.
- **Ambiguous particles are left alone** (ལ དུ ཏུ ར, and so on).
- **Protected words.** Anything overlapping the whitelist (ཤིན་ཏུ, ཀུན་ཏུ, རྟག་ཏུ, ཡོངས་སུ, རབ་ཏུ, མངོན་སུམ, ཕ་རོལ་ཏུ) is
  left alone.
- **A shad or space before the particle blocks the swap.**

## Protected spans

    from tibetan_particles import fix_with_report

    r = fix_with_report(text, protect=True)
    r.text, r.applied, r.skipped

With `protect=True`, swaps that fall inside a mantra or a quotation are skipped and listed in `skipped`, so a
caller can show them instead of applying them. A mantra is a clause between shads that is Sanskrit
transliteration: at least two syllables with a mark only Sanskrit uses, or one that opens with ཨོཾ. A quotation is text
between a matching pair of quotation marks (“…” ‘…’ «…» 「…」 『…』 "…" ༺…༻). Detection is deliberately
conservative, and quotation marked only with ཞེས / ཅེས and no bracket is not detected. With `protect=False`
(the default) the output equals `fix_particles`.

## ད་དྲག (invisible second suffix ད)

Some non-verb syllables (ཀུན ཤིན འོན དོན རྒྱལ རྩལ ཡུན ལན and the others in `DA_DRAG` in `rules.py`) carry an unwritten ད. After them the particle for the written final letter (ཀུན་གྱི) and the particle for ད (ཀུན་ཀྱི) are both accepted, so neither is rewritten into the other. A form that fits neither is still fixed. Verbs are not covered: their ད་དྲག is optional and inconsistent. Source: https://github.com/eroux/tibetan-spellchecker/blob/master/doc/second-suffix-da.md
