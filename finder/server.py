"""The search page:  python -m finder.server   then open http://127.0.0.1:8900
It only listens on this computer."""
import re
import subprocess
import threading
from contextlib import asynccontextmanager
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from finder import DATA, ROOT, ai
from finder.search import all_videos, open_video

one_at_a_time = threading.Lock()
IDLE = 120  # seconds without a search before the graphics card is handed back
resting = None


def rest():
    with one_at_a_time:
        ai.free_judge()


@asynccontextmanager
async def warm(_):
    """Load the models now, so the first search is as quick as the rest."""
    for v in all_videos()[:1]:
        open_video(v["id"]).search("hello")
    yield


app = FastAPI(title="Moment Finder", lifespan=warm)


def get(vid):
    if not re.fullmatch(r"[a-z0-9-]{1,120}", vid) or not (DATA / vid / "video.json").exists():
        raise HTTPException(404, "No such video")
    return open_video(vid)


@app.get("/api/videos")
def videos():
    return [{k: v[k] for k in ("id", "title", "seconds", "language", "lines")} for v in all_videos()]


@app.get("/api/videos/{vid}/search")
def search(vid: str, q: str = Query(min_length=1, max_length=200), mode: Literal["both", "said", "seen"] = "both", closely: bool = False):
    v = get(vid)
    if not closely:
        return v.search(q, mode)
    global resting
    with one_at_a_time:  # the graphics card only has room for one careful look
        if resting:
            resting.cancel()
        if not ai.room_to_judge():
            raise HTTPException(503, "Another program is using the graphics card")
        try:
            return v.search(q, mode, closely=True)
        finally:
            resting = threading.Timer(IDLE, rest)
            resting.daemon = True
            resting.start()


@app.get("/api/videos/{vid}/file")
def file(vid: str):
    return FileResponse(get(vid).info["path"])


@app.get("/api/videos/{vid}/still/{second}")
def still(vid: str, second: int):
    v = get(vid)
    if not 0 <= second <= v.info["seconds"]:
        raise HTTPException(404, "Outside the video")
    out = DATA / vid / "stills" / f"{second}.jpg"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(second), "-i", v.info["path"], "-frames:v", "1", "-vf", "scale=320:-2", str(out)], check=False)
        if not out.exists():
            raise HTTPException(404, "No picture there")
    return FileResponse(out, headers={"Cache-Control": "max-age=86400"})


app.mount("/", StaticFiles(directory=ROOT / "web", html=True))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8900)
