"""Find moments by what was said, what was seen, or both."""
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from finder import DATA, ai
from finder.index import CLIP_FRAMES, CLIP_STEP, clip_size, frames
from finder.moments import Keywords, shortlist, spread, take_turns

CONTEXT = 1.0  # start a moment a little early, so the first word is not clipped
LONG, EVERY = CLIP_FRAMES // ai.CLIP_FPS, CLIP_STEP // ai.CLIP_FPS  # clip length and spacing, in seconds
SURE = 0.35  # a clip judged this good goes first; tuned on eval/actions.json and eval/his_girl_friday.json
STRONG = 0.15  # a picture match this good goes first; tuned on eval/his_girl_friday.json


def unusual(s):
    """How far each score stands out, since raw scores mean little on their own."""
    return (s - s.mean()) / (s.std() + 1e-9)


class Video:
    def __init__(self, vid):
        d = DATA / vid
        self.info = json.loads((d / "video.json").read_text(encoding="utf-8"))
        speech = json.loads((d / "speech.json").read_text(encoding="utf-8"))
        self.lines, self.windows = speech["lines"], speech["windows"]
        self.window_vecs, self.line_vecs, self.frame_vecs, self.clip_vecs = (np.load(d / f"{n}.npy") for n in ("windows", "lines", "frames", "clips"))
        self.keywords = Keywords([w["text"] for w in self.windows])

    def said(self, q, k=20, by="both"):
        """by: 'words' or 'meaning' use one method alone, to measure what each is worth."""
        if not self.windows:
            return []
        qv = ai.embed_question(q)
        words, meaning, line = np.array(self.keywords.scores(q)), self.window_vecs @ qv, self.line_vecs @ qv
        best = [w["first"] + int(np.argmax(line[w["first"]: w["last"] + 1])) for w in self.windows]  # the line to jump to
        score = words if by == "words" else meaning if by == "meaning" else unusual(meaning) + unusual(line[best]) + 2 * words / max(words.max(), 1e-9)
        out = [{"start": self.windows[i]["start"], "end": self.windows[i]["end"], "at": max(0.0, self.lines[best[i]]["start"] - CONTEXT), "line": best[i], "score": float(score[i]), "why": "said"}
               for i in np.argsort(-score)[: k * 3].tolist() if by != "words" or words[i] > 0]
        return spread(out, k, apart=0)

    def looks(self, q):
        """How well each clip fits, twice: the clip model is better at actions, the still-frame model at objects."""
        still = self.frame_vecs @ ai.embed_scene(q)
        best = np.array([still[i * EVERY: i * EVERY + LONG].max() for i in range(len(self.clip_vecs))])
        return unusual(self.clip_vecs @ ai.embed_action(q)), unusual(best), float(still.max())

    def moment(self, i, score):
        return {"start": float(i * EVERY), "end": float(i * EVERY + LONG), "at": max(0.0, i * EVERY - CONTEXT), "score": float(score), "why": "seen"}

    def seen(self, q, k=20):
        """Matching clips, best first. The first one also carries how strong the match is overall."""
        if not len(self.clip_vecs):
            return []
        moving, still, strength = self.looks(q)
        s = moving + 0.5 * still
        out = spread([self.moment(i, s[i]) for i in np.argsort(-s)[: k * 12].tolist()], k, apart=1)
        out[0]["strong"] = strength > STRONG
        return out

    def seen_closely(self, q, k=20):
        """The likeliest clips are watched again with the question in mind, then all three models vote. Takes seconds."""
        if not len(self.clip_vecs):
            return []
        moving, still, _ = self.looks(q)
        pick = shortlist([(moving + 0.5 * still, 24), (still, 8), (moving, 8)])
        with ThreadPoolExecutor(4) as reading:
            clips = list(reading.map(self.clip, pick))
        ok = [(i, c) for i, c in zip(pick, clips) if c is not None]
        if not ok:
            return []
        verdict = ai.judge_clips(q, [c for _, c in ok])
        out = spread([self.moment(i, moving[i] + 0.5 * still[i] + 3 * v) for (i, _), v in zip(ok, verdict)], k, apart=1)
        out[0]["strong"] = verdict.max() > SURE
        return out

    def clip(self, i):
        got = list(frames(self.info["path"], clip_size(self.info["shape"]), ai.CLIP_FPS, start=i * EVERY, count=CLIP_FRAMES))
        return np.concatenate(got) if got and sum(map(len, got)) == CLIP_FRAMES else None

    def search(self, q, mode="both", k=8, closely=False):
        q = " ".join(q.split())
        if not q:
            return []
        said = self.said(q) if mode != "seen" else []
        seen = (self.seen_closely if closely else self.seen)(q) if mode != "said" else []
        lead, other = (seen, said) if seen and seen[0]["strong"] else (said, seen)
        return [self.describe(m) for m in take_turns(lead, other)[:k]]

    def describe(self, m):
        i = m.get("line")
        near = [x for x in self.lines if x["end"] > m["at"] - 2 and x["start"] < m["at"] + 8] if i is None else self.lines[max(0, i - 1): i + 3]
        return {"at": round(m["at"], 2), "start": round(m["start"], 2), "end": round(m["end"], 2), "why": m["why"],
                "lines": [{**x, "hit": i is not None and x is self.lines[i]} for x in near]}


@lru_cache(maxsize=4)
def _open(vid, stamp):
    return Video(vid)


def open_video(vid):
    return _open(vid, (DATA / vid / "video.json").stat().st_mtime)  # picks up a re-indexed video


def all_videos():
    return sorted((json.loads(p.read_text(encoding="utf-8")) for p in DATA.glob("*/video.json")), key=lambda v: v["title"])
