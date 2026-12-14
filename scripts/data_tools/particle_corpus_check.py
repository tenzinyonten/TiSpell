"""Run the particle rules over a real corpus and report what they change.

    python scripts/data_tools/particle_corpus_check.py CSV [--column text] [--limit N] [--out FILE]

Lists every (found -> expected) edit by frequency, with example contexts, so a
person can read samples and spot rules that fire on correct text.
"""
import argparse, csv, random, sys, time
from collections import Counter, defaultdict

from tibetan_particles import active_backend, particle_edits

csv.field_size_limit(sys.maxsize)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--column", default="text")
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--examples", type=int, default=6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    rows = []
    with open(a.csv, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get(a.column):
                rows.append(r[a.column])
    random.Random(0).shuffle(rows)
    rows = rows[: a.limit]

    counts, examples, changed = Counter(), defaultdict(list), 0
    t0 = time.time()
    for text in rows:
        edits = particle_edits(text)
        if edits:
            changed += 1
        for e in edits:
            key = (e.found, e.expected)
            counts[key] += 1
            if len(examples[key]) < a.examples:
                examples[key].append(text[max(0, e.start - 12): e.end + 12])
    out = open(a.out, "w", encoding="utf-8") if a.out else sys.stdout
    p = lambda *x: print(*x, file=out)
    p(f"backend={active_backend()}  sentences={len(rows)}  changed={changed}  "
      f"edits={sum(counts.values())}  seconds={time.time()-t0:.0f}")
    for (found, expected), n in counts.most_common():
        p(f"\n{n:6d}  {found} -> {expected}")
        for ex in examples[(found, expected)]:
            p("        …" + ex + "…")


if __name__ == "__main__":
    main()
