"""Turning timed words into searchable pieces, and scores into a tidy list of moments. No AI in here."""
import math
import re
from collections import Counter
from itertools import zip_longest


def to_lines(words, gap=0.8, longest=10.0):
    """Group timed words [(start, end, text)] into spoken lines, broken at sentence ends, pauses and 10 seconds."""
    lines, cur = [], []
    for w in words:
        if cur and (w[0] - cur[-1][1] > gap or w[1] - cur[0][0] > longest):
            lines.append(cur)
            cur = []
        cur.append(w)
        if re.search(r"[.?!][\"')]*$", w[2].strip()):
            lines.append(cur)
            cur = []
    if cur:
        lines.append(cur)
    return [{"start": round(c[0][0], 2), "end": round(c[-1][1], 2), "text": "".join(w[2] for w in c).strip()} for c in lines]


def to_windows(lines, seconds=20.0, words=70, pause=6.0):
    """Overlapping runs of lines, each long enough to make sense alone. A long silence always splits them."""
    out, i = [], 0
    while i < len(lines):
        j, n = i, 0
        while j < len(lines):
            n += len(lines[j]["text"].split())
            j += 1
            if j == len(lines) or lines[j - 1]["end"] - lines[i]["start"] >= seconds or n >= words or lines[j]["start"] - lines[j - 1]["end"] > pause:
                break
        if not out or j > out[-1]["last"] + 1:  # skip a tail the previous window already covers
            out.append({"start": lines[i]["start"], "end": lines[j - 1]["end"], "first": i, "last": j - 1, "text": " ".join(x["text"] for x in lines[i:j])})
        split = j < len(lines) and lines[j]["start"] - lines[j - 1]["end"] > pause
        i = j if split or j == len(lines) else i + max(1, (j - i) // 2)
    return out


TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOP = set("a an and are as at be but by for from had has have he her his i in is it its of on or she that the their them they this to was we were what when where who will with you your".split())


def tokens(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class Keywords:
    """BM25: plain word matching, which still beats meaning for names and exact quotes."""

    def __init__(self, texts, k=1.4, b=0.6):
        docs = [Counter(tokens(t)) for t in texts]
        size = [sum(d.values()) for d in docs]
        mean = (sum(size) / len(size) if size else 0) or 1
        df = Counter(t for d in docs for t in d)
        self.n, self.hits = len(docs), {}
        for i, d in enumerate(docs):
            for t, c in d.items():
                idf = math.log(1 + (self.n - df[t] + 0.5) / (df[t] + 0.5))
                self.hits.setdefault(t, []).append((i, idf * c * (k + 1) / (c + k * (1 - b + b * size[i] / mean))))

    def scores(self, query):
        out = [0.0] * self.n
        for t in set(tokens(query)):
            for i, s in self.hits.get(t, ()):
                out[i] += s
        return out


def spread(items, k, apart):
    """Keep the best items that are not on top of each other. items: dicts with score, start, end."""
    kept = []
    for it in sorted(items, key=lambda x: -x["score"]):
        if all(it["start"] > o["end"] + apart or it["end"] < o["start"] - apart for o in kept):
            kept.append(it)
            if len(kept) == k:
                break
    return kept


def take_turns(lead, other):
    """Alternate two ranked lists. Speech and picture scores can't be compared, so neither may crowd the other out.
    Where both point at the same moment, it is kept once and marked."""
    out = []
    for pair in zip_longest(lead, other):
        for m in filter(None, pair):
            twin = next((o for o in out if m["start"] <= o["end"] and m["end"] >= o["start"]), None)
            if not twin:
                out.append(dict(m))
            elif twin["why"] != m["why"]:
                twin["why"] = "both"
                twin.setdefault("line", m.get("line"))
    return out


def shortlist(ways):
    """Clip numbers to look at again: the best few by each score, never two neighbours. ways: [(scores, how many)]."""
    out = []
    for scores, count in ways:
        want = len(out) + count
        for i in sorted(range(len(scores)), key=lambda i: -scores[i]):
            if len(out) == want:
                break
            if all(abs(i - j) > 1 for j in out):
                out.append(i)
    return out
