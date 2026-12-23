from finder.moments import Keywords, spread, to_lines, to_windows


def words(text, start=0.0, each=0.4):
    return [(start + i * each, start + (i + 1) * each, " " + w) for i, w in enumerate(text.split())]


def test_lines_break_at_sentences_pauses_and_length():
    got = to_lines(words("Hello there. How are you") + words("fine thanks", start=10))
    assert [x["text"] for x in got] == ["Hello there.", "How are you", "fine thanks"]
    assert got[2]["start"] == 10
    assert all(x["end"] - x["start"] <= 10 for x in to_lines(words("word " * 200)))
    assert to_lines([]) == []


def test_windows_cover_every_line_and_overlap():
    lines = to_lines(words("One two three four five. " * 60))
    w = to_windows(lines)
    assert {i for x in w for i in range(x["first"], x["last"] + 1)} == set(range(len(lines)))
    assert all(b["first"] <= a["last"] for a, b in zip(w, w[1:]))
    assert all(x["end"] - x["start"] <= 25 for x in w)
    assert len({(x["first"], x["last"]) for x in w}) == len(w)


def test_silence_splits_windows():
    lines = to_lines(words("Before the quiet.") + words("After the quiet.", start=60))
    assert [x["text"] for x in to_windows(lines)] == ["Before the quiet.", "After the quiet."]
    assert to_windows([]) == []


def test_keywords_find_rare_words_and_ignore_filler():
    k = Keywords(["the governor called", "the desk is locked", "the the the the"])
    s = k.scores("who is the governor")
    assert s[0] > 0 and s[1] == s[2] == 0
    assert k.scores("the and of") == [0, 0, 0]
    assert Keywords([]).scores("x") == []


def test_spread_drops_near_duplicates():
    a = [{"start": 0, "end": 5, "score": 1}, {"start": 4, "end": 9, "score": 3}, {"start": 20, "end": 25, "score": 2}]
    assert [x["start"] for x in spread(a, 5, 0)] == [4, 20]
    assert len(spread(a, 1, 0)) == 1


def test_take_turns_alternates_and_merges_agreement():
    from finder.moments import take_turns
    m = lambda start, why, **x: {"start": start, "end": start + 5, "why": why, **x}  # noqa: E731
    got = take_turns([m(0, "seen"), m(100, "seen")], [m(50, "said", line=1), m(2, "said", line=2), m(200, "said", line=3)])
    assert [(x["start"], x["why"]) for x in got] == [(0, "both"), (50, "said"), (100, "seen"), (200, "said")]
    assert got[0]["line"] == 2
    assert take_turns([], []) == []


def test_clip_shapes_keep_the_picture_in_proportion():
    from finder.index import clip_size
    assert clip_size((640, 480)) == (320, 240)
    for shape in ((1920, 1080), (1080, 1920), (3840, 1600)):
        w, h = clip_size(shape)
        assert w % 32 == 0 and h % 16 == 0 and abs(w / h - shape[0] / shape[1]) < 0.2 and 60_000 < w * h < 95_000


def test_shortlist_takes_from_each_score_and_skips_neighbours():
    from finder.moments import shortlist
    assert shortlist([([9, 8, 1, 7, 0, 0], 2), ([0, 0, 0, 0, 0, 5], 1)]) == [0, 3, 5]
    assert shortlist([([1, 2], 10)]) == [1]
