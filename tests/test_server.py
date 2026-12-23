import pytest
from fastapi.testclient import TestClient

from finder import DATA
from finder.server import app

client = TestClient(app)  # not used as a context manager, so no models load
FILM = "his-girl-friday"


@pytest.mark.parametrize("path", ["/api/videos/nope/search?q=x", "/api/videos/..%2F..%2Fvideos/file", "/api/videos/..%5Cx/file", "/api/videos/A.B/still/1"])
def test_unknown_and_sneaky_names_are_refused(path):
    assert client.get(path).status_code == 404


def test_bad_searches_are_refused():
    for q in ("", "q=", "q=" + "x" * 201, "q=x&mode=nope"):
        assert client.get(f"/api/videos/{FILM}/search?{q}").status_code == 422


@pytest.mark.skipif(not (DATA / FILM / "video.json").exists(), reason="the test film is not indexed here")
def test_film_seeks_and_stills():
    r = client.get(f"/api/videos/{FILM}/file", headers={"Range": "bytes=1000-1999"})
    assert r.status_code == 206 and len(r.content) == 1000
    assert client.get(f"/api/videos/{FILM}/still/60").headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/videos/{FILM}/still/999999").status_code == 404
    assert "path" not in client.get("/api/videos").json()[0]


@pytest.mark.skipif(not (DATA / FILM / "video.json").exists(), reason="the test film is not indexed here")
def test_a_busy_graphics_card_is_left_alone(monkeypatch):
    from finder import server
    monkeypatch.setattr(server.ai, "room_to_judge", lambda: False)
    assert client.get(f"/api/videos/{FILM}/search?q=hat&closely=true").status_code == 503
