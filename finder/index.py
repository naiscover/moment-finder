"""Make a video searchable:  python -m finder.index videos/film.mp4 --title "Film"
Each step is saved, so an interrupted run carries on where it stopped."""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from finder import DATA, ai
from finder.moments import to_lines, to_windows

CLIP_FRAMES, CLIP_STEP = 8, 4  # four seconds long, a new one every two seconds


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "video"


def save(path, value):
    """Write beside the target first, so a crash never leaves half a file that looks finished."""
    tmp = path.with_name("part-" + path.name)
    np.save(tmp, value) if path.suffix == ".npy" else tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height", "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    shape = next(((s["width"], s["height"]) for s in info["streams"] if s.get("width")), None)
    return float(info["format"]["duration"]), {s["codec_type"] for s in info["streams"]}, shape


def frames(path, size=(ai.SIDE, ai.SIDE), fps=1, batch=64, start=None, count=None):
    """Small frames in batches, without ever writing them to disk."""
    w, h = size
    seek, stop = ["-ss", str(start)] if start else [], ["-frames:v", str(count)] if count else []
    p = subprocess.Popen(["ffmpeg", "-v", "error", *seek, "-i", str(path), "-vf", f"fps={fps},scale={w}:{h}", *stop, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    one = w * h * 3
    while chunk := p.stdout.read(one * batch):
        n = len(chunk) // one
        if n:
            yield np.frombuffer(chunk[: n * one], np.uint8).reshape(n, h, w, 3).copy()
    if p.wait():
        raise RuntimeError("ffmpeg could not read the picture")


def clip_size(shape, area=320 * 240):
    """About 320 x 240, in the video's own shape, rounded to the 32-pixel blocks the clip models see."""
    w, h = shape
    k = (area / (w * h)) ** 0.5
    return max(64, round(w * k / 32) * 32), max(64, round(h * k / 16) * 16)


def clips(path, size, batch=8):
    """Overlapping clips: CLIP_FRAMES long, starting every CLIP_STEP frames."""
    kept, ready = np.zeros((0, size[1], size[0], 3), np.uint8), []
    for f in frames(path, size, ai.CLIP_FPS):
        kept = np.concatenate([kept, f])
        while len(kept) >= CLIP_FRAMES:
            ready.append(kept[:CLIP_FRAMES])
            kept = kept[CLIP_STEP:]
            if len(ready) == batch:
                yield ready
                ready = []
    if ready:
        yield ready


def build(path, title=None, say=print):
    path = Path(path).resolve()
    seconds, streams, shape = probe(path)
    out = DATA / slug(path.stem)
    out.mkdir(parents=True, exist_ok=True)
    took, clock = {}, time.perf_counter()

    def lap(name):
        nonlocal clock
        took[name] = round(time.perf_counter() - clock, 1)
        clock = time.perf_counter()
        say(f"  {name}: {took[name]}s")

    if not (out / "words.json").exists():
        shown = [0]

        def progress(done):
            if done - shown[0] >= 0.1:
                shown[0] = done
                say(f"  listening {done:.0%}")
        words, language = ai.transcribe(path, progress) if "audio" in streams else ([], None)
        save(out / "words.json", {"language": language, "words": words})
        lap("speech")
    heard = json.loads((out / "words.json").read_text(encoding="utf-8"))
    lines = to_lines(heard["words"])
    windows = to_windows(lines)
    save(out / "speech.json", {"lines": lines, "windows": windows})
    empty = np.zeros((0, 768), np.float32)
    save(out / "windows.npy", ai.embed_text([w["text"] for w in windows]) if windows else empty)
    save(out / "lines.npy", ai.embed_text([x["text"] for x in lines]) if lines else empty)
    lap("meaning")
    if not (out / "frames.npy").exists():
        save(out / "frames.npy", np.concatenate([ai.embed_frames(b) for b in frames(path)]) if "video" in streams else empty)
        lap("picture")
    if not (out / "clips.npy").exists():
        ai.free()
        save(out / "clips.npy", np.concatenate([ai.embed_clips(c) for c in clips(path, clip_size(shape))]) if shape and seconds > CLIP_FRAMES / ai.CLIP_FPS + 1 else np.zeros((0, 2048), np.float32))
        lap("watching")
    old = json.loads((out / "video.json").read_text(encoding="utf-8")) if (out / "video.json").exists() else {}
    save(out / "video.json", {"id": out.name, "title": title or old.get("title") or path.stem, "path": str(path), "seconds": seconds, "shape": shape, "language": heard["language"], "lines": len(lines), "took": {**old.get("took", {}), **took}})
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Make a video searchable.")
    a.add_argument("video")
    a.add_argument("--title")
    args = a.parse_args()
    print("Ready:", build(args.video, args.title))
