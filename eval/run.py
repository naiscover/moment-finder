"""How often is the right moment near the top?   python eval/run.py eval/his_girl_friday.json
Each question lists the time spans that count as right. A result is right if it would drop you inside one,
or at most 10 seconds before it. For each file, the spans were written from the transcript and
stills before its questions were run. his_girl_friday.json was then used for tuning; his_girl_friday_final.json was not."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finder.search import open_video  # noqa: E402

EARLY = 10


def seconds(t):
    out = 0
    for part in str(t).split(":"):
        out = out * 60 + float(part)
    return out


def rank(results, spans):
    return next((i for i, r in enumerate(results, 1) if any(a - EARLY <= r["at"] <= b for a, b in spans)), None)


def main(path):
    test = json.loads(Path(path).read_text(encoding="utf-8"))
    v = open_video(test["video"])
    ways = {
        "keywords only": lambda q: v.said(q, by="words"), "meaning only": lambda q: v.said(q, by="meaning"), "said": lambda q: v.said(q), "seen": lambda q: v.seen(q),
        "everything": lambda q: v.search(q, k=20), "closely": lambda q: v.search(q, k=20, closely=True),
    }
    got = {w: [] for w in ways}
    for c in test["questions"]:
        spans = [tuple(map(seconds, s)) for s in c["at"]]
        row = {w: rank(f(c["q"]), spans) for w, f in ways.items()}
        for w, r in row.items():
            got[w].append((c["kind"], r))
        print(f'{c["kind"]:5} {c["q"][:58]:58} ' + "  ".join(f"{w.split()[0]}:{r or '-'}" for w, r in row.items()))
    kinds = sorted({c["kind"] for c in test["questions"]})
    print(f'\n{"":16}' + "".join(f"{k + ' (' + str(sum(c['kind'] == k for c in test['questions'])) + ')':>24}" for k in kinds) + f'{"all":>24}')
    for w, rs in got.items():
        cells = [[r for k2, r in rs if k is None or k2 == k] for k in [*kinds, None]]
        print(f"{w:16}" + "".join(f"{f'first {sum(r == 1 for r in c) / len(c):.0%}  top 5 {sum(bool(r) and r <= 5 for r in c) / len(c):.0%}':>24}" for c in cells))


if __name__ == "__main__":
    main(sys.argv[1])
