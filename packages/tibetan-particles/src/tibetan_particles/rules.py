"""The particle rules, as data.

Every rule has the same shape: a particle takes the form its preceding syllable's final letter
calls for. A `Variant` lists the forms to look for and, for each final letter, the form it must
have. A `Group` is one family of particles made of one or more variants.

Only final letters where at least 95% of the 77,521 corrected lines of the spell-check corpus use
the form are in a table. Other letters, syllables after a vowel and one-letter syllables never
decide a form.
"""
import re
from dataclasses import dataclass
from typing import Dict, FrozenSet, Tuple

SAFE_WHITELIST = frozenset({"ཤིན་ཏུ", "ཀུན་ཏུ", "རྟག་ཏུ", "ཡོངས་སུ", "རབ་ཏུ", "མངོན་སུམ", "ཕ་རོལ་ཏུ"})


# Syllables with an invisible second suffix ད (ད་དྲག), so they take the particle for either the
# written final letter (ཀུན་གྱི) or ད (ཀུན་ཀྱི). Non-verbs only; verbs are too inconsistent.
# https://github.com/eroux/tibetan-spellchecker/blob/master/doc/second-suffix-da.md
DA_DRAG = frozenset("""ཀུན ཤིན འོན དཀྱིལ མགུར རྒྱལ ངན མཇལ དལ དོན གདོན པར པུར དབྱར བཙན རྩལ ཟན ཡུན ལན""".split())


@dataclass(frozen=True)
class Variant:
    forms: FrozenSet[str]          # forms of the particle this variant looks for
    table: Dict[str, str]          # final letter of the syllable before -> the form it calls for

    def accepted(self, syllable, letter):
        """The forms that are right after `syllable` (final letter `letter`). A ད་དྲག syllable also
        accepts the form for ད, so neither is rewritten into the other."""
        forms = {self.table[letter]}
        if syllable in DA_DRAG and "ད" in self.table:
            forms.add(self.table["ད"])
        return forms

    @property
    def regex(self):
        """Matches `<syllable><final letter>་<form>` where the form ends at a tsheg, shad or space.
        At least two characters before the tsheg, so a one-letter syllable never counts."""
        letters = "".join(self.table)
        forms = "|".join(sorted(self.forms))
        return re.compile(r"([^་།\s]+([" + letters + r"]))་(" + forms + r")(?=[་།\s]|$)")


@dataclass(frozen=True)
class Group:
    name: str
    variants: Tuple[Variant, ...]
    needs_botok: bool = False      # syllables that are also ordinary words: only touched when Botok tags a particle
    clause_final: bool = False     # only the last syllable before a shad (or the end of the text)


def _by_letters(*pairs):
    return {letter: form for letters, form in pairs for letter in letters}


_LADON = _by_letters(("གབ", "ཏུ"), ("ངདནརལམ", "དུ"), ("ས", "སུ"))

GENITIVE_FORM = _by_letters(("གང", "གི"), ("སདབ", "ཀྱི"), ("ནམརལ", "གྱི"))
GENITIVE = frozenset({"ཀྱི", "གྱི", "གི"})
AGENTIVE = frozenset({"ཀྱིས", "གྱིས", "གིས"})

GROUP_SPECS = {g.name: g for g in (
    Group("genitive", (
        Variant(GENITIVE, dict(GENITIVE_FORM)),                                       # ཀྱི གྱི གི
        Variant(AGENTIVE, {k: v + "ས" for k, v in GENITIVE_FORM.items()}),            # ཀྱིས གྱིས གིས
    )),
    Group("quote", (
        Variant(frozenset({"ཅེས", "ཞེས"}), _by_letters(("གད", "ཅེས"), ("ངནམརས", "ཞེས"))),
    )),
    Group("inclusive", (
        Variant(frozenset({"ཀྱང", "ཡང"}), _by_letters(("ག", "ཀྱང"), ("ངམ", "ཡང"))),
    )),
    Group("ending", (
        Variant(frozenset({"གོ", "ངོ", "དོ", "ནོ", "བོ", "མོ", "རོ", "ལོ", "སོ"}),
                _by_letters(("ག", "གོ"), ("ང", "ངོ"), ("ད", "དོ"), ("ན", "ནོ"), ("བ", "བོ"),
                            ("མ", "མོ"), ("ར", "རོ"), ("ལ", "ལོ"), ("ས", "སོ"))),
    ), needs_botok=True, clause_final=True),
    Group("question", (
        Variant(frozenset({"ནམ", "འམ", "གམ", "ཏམ"}), _by_letters(("ན", "ནམ"), ("ད", "དམ"), ("ས", "སམ"))),
    ), needs_botok=True),
    Group("ladon", (                                   # དུ ཏུ become སུ after ས; ལ ར སུ are never rewritten
        Variant(frozenset({"དུ", "ཏུ"}), _LADON),      # (སུ is also the word "who" and is tagged as an adposition)
    ), needs_botok=True),
    Group("connective", (
        Variant(frozenset({"ཏེ", "དེ", "སྟེ"}), _by_letters(("སནརལ", "ཏེ"), ("ངགབ", "སྟེ"))),
    ), needs_botok=True),
    Group("converb", (                                 # ཞིང is tagged as a conjunction, so it is never touched; ན has no rule (ཅིང and ཞིང both occur)
        Variant(frozenset({"ཅིང", "ཤིང", "ཞིང"}), _by_letters(("ས", "ཤིང"), ("དགབ", "ཅིང"))),
    ), needs_botok=True),
)}

GROUPS = tuple(GROUP_SPECS)                                   # names, in the order they run
GROUPS_NEED_BOTOK = frozenset(n for n, g in GROUP_SPECS.items() if g.needs_botok)
DEFAULT_GROUPS = GROUPS                                       # every rule
