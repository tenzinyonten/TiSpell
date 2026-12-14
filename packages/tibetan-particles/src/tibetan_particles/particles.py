"""Particle post-processing. Replacement only.

A particle is swapped for the form the final letter of the syllable before it calls for. The rules
are in `rules.py`; this module applies them.

    genitive   ཀྱི གྱི གི and ཀྱིས གྱིས གིས    ག ང -> གི;  ད བ ས -> ཀྱི;  ན མ ར ལ -> གྱི
    quote      ཅེས ཞེས                         ག ད -> ཅེས;  ང ན མ ར ས -> ཞེས
    inclusive  ཀྱང ཡང                          ག -> ཀྱང;  ང མ -> ཡང
    ending     གོ ངོ དོ ནོ བོ མོ རོ ལོ སོ       the form that repeats the letter, last syllable before a shad
    question   ནམ དམ སམ (also looks for འམ གམ ཏམ)   ན -> ནམ;  ད -> དམ;  ས -> སམ
    ladon      དུ ཏུ (and སུ after ས)           ག བ -> ཏུ;  ང ད ན ར ལ མ -> དུ;  ས -> སུ
    connective ཏེ སྟེ (དེ)                      ས ན ར ལ -> ཏེ;  ང ག བ -> སྟེ
    converb    ཅིང ཤིང                          ས -> ཤིང;  ད ག བ -> ཅིང

Guarantees:
  * Replacement only: an existing particle is swapped, a particle is never inserted or deleted,
    and nothing else in the text changes.
  * Ambiguous particles (ལ དུ ཏུ ར, single letters) are left to the model.
  * A syllable of one letter ("ང་", "ག་", "མ་") has no suffix, so it never decides the form.
  * Anything overlapping SAFE_WHITELIST is left alone.

A particle is only touched when Botok tags it as a standalone particle (pos PART) that directly
follows a word token in the same chunk, so a syllable that belongs to a longer word (a name,
དུ་མ་, ཤིན་ཏུ་) is never mistaken for the particle. Botok is a dependency of this package.
`use_botok=False` runs a plain string rule instead, for the groups that allow it (genitive, quote,
inclusive).
"""
import json
import re
from collections import namedtuple
from pathlib import Path

from .protect import protected_spans
from .rules import (AGENTIVE, DEFAULT_GROUPS, GENITIVE, GENITIVE_FORM, GROUP_SPECS, GROUPS,  # noqa: F401
                    GROUPS_NEED_BOTOK, SAFE_WHITELIST)
from .segment import active_backend, tokenize

TSHEG = "་"

Edit = namedtuple("Edit", "start end found expected")
Report = namedtuple("Report", "text applied skipped")


def _load_ambiguous():
    """Syllables after which a particle form varies in real text: the second-suffix-ད list plus the
    syllables learned from BoCorpus (scripts/particles/learn_ambiguous.py). Missing file = empty."""
    try:
        d = json.loads((Path(__file__).parent / "data" / "ambiguous.json").read_text(encoding="utf-8"))
    except OSError:
        return {}, frozenset()
    return {k: frozenset(v) for k, v in d.items() if k != "second_suffix_da"}, frozenset(d.get("second_suffix_da", ()))


AMBIGUOUS, SECOND_SUFFIX_DA = _load_ambiguous()
IMPERATIVE_NEXT = frozenset({"ཤིག", "ཞིག", "ཅིག"})      # X་གྱིས་ཤིག: གྱིས is the imperative of བྱེད, not the agentive


def _family(group, found):
    return "agentive" if found in AGENTIVE else group


def _unsafe(text, group, found, prev_syllable, end):
    """True when a swap here would change something that is not a mistake: a syllable with a hidden
    second suffix ད or one whose particle varies in the corpus, the imperative གྱིས ཤིག, and ཡང་དག
    ("genuine"), where ཡང is not a particle."""
    if prev_syllable in SECOND_SUFFIX_DA or prev_syllable in AMBIGUOUS.get(_family(group, found), ()):
        return True
    nxt = re.match("་([^་།\\s]+)", text[end:])
    nxt = nxt.group(1) if nxt else ""
    if found in AGENTIVE and nxt in IMPERATIVE_NEXT:
        return True
    return found in ("ཡང", "ཀྱང") and nxt == "དག"


def _protected_spans(text):
    return [m.span() for w in SAFE_WHITELIST for m in re.finditer(re.escape(w), text)]


def _overlaps(start, end, spans):
    return any(start < e and s < end for s, e in spans)


def _resolve_groups(groups, use_botok):
    """The groups to run. No `groups` means every rule; with use_botok=False, the ones that can run
    without Botok."""
    if groups is None:
        names = DEFAULT_GROUPS
        return tuple(n for n in names if not GROUP_SPECS[n].needs_botok) if use_botok is False else names
    names = tuple(groups)
    unknown = [g for g in names if g not in GROUP_SPECS]
    if unknown:
        raise ValueError(f"unknown particle group(s) {unknown}; choose from {list(GROUPS)}")
    needs = [g for g in names if GROUP_SPECS[g].needs_botok]
    if needs and use_botok is False:
        raise ValueError(f"group(s) {needs} need Botok; use_botok=False cannot run them")
    return names


def _string_edits(text, group):
    protected = _protected_spans(text)
    out = []
    for variant in group.variants:
        for m in variant.regex.finditer(text):
            if _overlaps(m.start(), m.end(), protected):
                continue
            found, expected = m.group(3), variant.table[m.group(2)]
            if found not in variant.accepted(m.group(1), m.group(2)):
                out.append(Edit(m.start(3), m.end(3), found, expected))
    return out


def _botok_edits(text, toks, group):
    protected = _protected_spans(text)
    out = []
    for i in range(1, len(toks)):
        tok, prev = toks[i], toks[i - 1]
        base = tok.text.rstrip(TSHEG)
        if tok.chunk != "TEXT" or tok.pos != "PART":
            continue
        variant = next((v for v in group.variants if base in v.forms), None)
        if variant is None:
            continue
        if group.clause_final and i + 1 < len(toks) and toks[i + 1].chunk == "TEXT":
            continue
        # directly after a word token: no shad or space in between, previous is not itself a particle
        if prev.chunk != "TEXT" or prev.pos == "PART" or prev.end != tok.start or not prev.text.endswith(TSHEG):
            continue
        last = prev.text.rstrip(TSHEG).split(TSHEG)[-1]
        if len(last) < 2 or last[-1] not in variant.table:
            continue
        if _overlaps(prev.start, tok.end, protected):
            continue
        expected = variant.table[last[-1]]
        # ཤིང is also the noun "tree, wood" (བྱང་ཆུབ་ཤིང་, ཕྱག་ཤིང་), and Botok tags both as PART.
        # Rewriting an existing ཤིང is only safe right after a verb; otherwise leave it.
        if base == "ཤིང" and expected != base and prev.pos != "VERB":
            continue
        if base not in variant.accepted(last, last[-1]):
            out.append(Edit(tok.start, tok.start + len(base), base, expected))
    return out


def particle_edits(text, use_botok=None, groups=None):
    """The swaps `fix_particles` would make, as Edit(start, end, found, expected), in text order.

    use_botok: None or True = Botok (raises if it is not installed); False = plain string rule.
    groups: names from GROUPS to run; default is every rule."""
    names = _resolve_groups(groups, use_botok)
    toks = None
    if use_botok is not False:
        if active_backend() is None:
            raise RuntimeError("no Botok tokenizer is active; pip install tibetan-particles "
                               "(Botok is a dependency) and check TIBETAN_PARTICLES_TOKENIZER")
        toks = tokenize(text)
        if toks is None:
            raise RuntimeError("Botok could not segment this text")
    out = []
    for name in names:
        group = GROUP_SPECS[name]
        out += _botok_edits(text, toks, group) if toks is not None else _string_edits(text, group)
    return sorted(out, key=lambda e: e.start)


def fix_particles(text, use_botok=None, groups=None):
    """Replace wrong particle forms; see the module docstring."""
    for e in sorted(particle_edits(text, use_botok, groups), key=lambda e: -e.start):
        text = text[:e.start] + e.expected + text[e.end:]
    return text


def fix_with_report(text, use_botok=None, protect=False, groups=None):
    """Like fix_particles, but says what it did: Report(text, applied, skipped).

    applied: the Edit swaps made. Offsets are into the input `text`.
    skipped: swaps the rule wanted but did not make because they fall inside a protected
             span (mantra clause or bracket quote, see protect.py). Empty unless protect=True.
    With protect=False the returned text is identical to fix_particles(text)."""
    edits = particle_edits(text, use_botok, groups)
    spans = [(s.start, s.end) for s in protected_spans(text)] if protect and edits else []
    applied = [e for e in edits if not _overlaps(e.start, e.end, spans)]
    skipped = [e for e in edits if e not in applied]
    for e in sorted(applied, key=lambda e: -e.start):
        text = text[:e.start] + e.expected + text[e.end:]
    return Report(text, applied, skipped)


# Earlier names, kept so existing code keeps working.
genitive_edits = particle_edits
fix_genitive_particles = fix_particles
