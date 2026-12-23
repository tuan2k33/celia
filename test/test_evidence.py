import pytest

from celia.evidence import Chunk, Evidence


def chunk(i, length=30):
    return Chunk(f"c{i}", i * length, length)


def play(pattern, rules=("r",), longest=600):
    evidence = Evidence({"cam": list(rules)}, longest=longest)
    made = []
    for i, letter in enumerate(pattern):
        now = (i + 1) * 30
        evidence.state("cam", "r", now - 15, [(now - 16, True, True)] if letter == "Y" else [])
        evidence.state("cam", "r", now, [])
        evidence.chunk("cam", chunk(i))
        made += evidence.videos()
    return evidence, made


def names(video):
    return [int(c.path[1:]) for c in video.chunks]


@pytest.mark.parametrize("pattern, expected", [
    ("NYYYYYNNNNN", [list(range(0, 7))]),
    ("NYYYYNYYNNNN", [list(range(0, 9))]),
    ("YNNNYNN", [[0, 1], [3, 4, 5]]),
    ("YNNYNN", [[0, 1], [2, 3, 4]]),
    ("NNNN", []),
])
def test_runs_of_yes_with_one_no_on_each_side(pattern, expected):
    assert [names(v) for v in play(pattern)[1]] == expected


def test_endless_yes_is_cut_and_goes_on():
    _, made = play("N" + "Y" * 9 + "NNN", longest=120)
    assert [(v.part, names(v)) for v in made] == [(1, [0, 1, 2, 3]), (2, [4, 5, 6, 7]), (3, [8, 9, 10])]


def test_two_no_right_after_a_cut_leave_one_or_nothing():
    _, made = play("YYNNN", longest=60)
    assert [names(v) for v in made] == [[0, 1], [2]]
    _, made = play("YNNN", longest=60)
    assert [names(v) for v in made] == [[0, 1]]


def test_confirmed_late_marks_back_to_where_it_began():
    evidence = Evidence({"cam": ["r"]})
    for i in range(3):
        evidence.state("cam", "r", (i + 1) * 30, [(35, False, True)] if i else [])
        evidence.chunk("cam", chunk(i))
    assert [c.path for c in evidence.spent()] == []
    evidence.state("cam", "r", 100, [(35, True, True)])
    evidence.event("cam", "r", "e1", 35, 100)
    for i in range(3, 6):
        evidence.state("cam", "r", (i + 1) * 30, [])
        evidence.chunk("cam", chunk(i))
    video, = evidence.videos()
    assert names(video) == [0, 1, 2, 3, 4] and video.events == [("e1", 35)]


def test_never_confirmed_waits_only_so_long():
    evidence = Evidence({"cam": ["r"]}, undecided=60)
    for i in range(8):
        evidence.state("cam", "r", (i + 1) * 30, [(0, False, True)])
        evidence.chunk("cam", chunk(i))
    assert [int(c.path[1:]) for c in evidence.spent()] == [0, 1, 2, 3, 4]
    assert evidence.videos() == []


def test_two_rules_share_chunks():
    evidence = Evidence({"cam": ["a", "b"]})
    spent = []
    for i, (a, b) in enumerate(zip("NYNNNNN", "NNYNNNN")):
        for rule, letter in (("a", a), ("b", b)):
            now = i * 30 + 15
            evidence.state("cam", rule, now, [(now - 1, True, True)] if letter == "Y" else [])
            evidence.state("cam", rule, now + 15, [])
        evidence.chunk("cam", chunk(i))
        for video in evidence.videos():
            assert not {c.path for c in video.chunks} & {c.path for c in spent}
            evidence.done(video)
            assert names(video) == ([0, 1, 2] if video.rule == "a" else [1, 2, 3])
        spent += evidence.spent()
    assert [int(c.path[1:]) for c in spent] == [0, 1, 2, 3, 4, 5]


def test_a_chunk_is_kept_until_its_video_is_made():
    evidence, made = play("YNN")
    assert [int(c.path[1:]) for c in evidence.spent()] == []
    evidence.done(made[0])
    assert [int(c.path[1:]) for c in evidence.spent()] == [0, 1]


def test_a_missing_chunk_ends_the_video():
    evidence = Evidence({"cam": ["r"]})
    for i in (0, 1, 3, 4, 5):
        evidence.state("cam", "r", (i + 1) * 30 - 15, [((i + 1) * 30 - 16, True, True)] if i in (1, 3) else [])
        evidence.state("cam", "r", (i + 1) * 30, [])
        evidence.chunk("cam", chunk(i))
    assert [names(v) for v in evidence.videos()] == [[0, 1], [3, 4]]


def test_shutdown_in_the_middle_keeps_what_there_is():
    evidence, made = play("NY")
    assert made == []
    evidence.chunk("cam", chunk(2))
    evidence.close()
    assert [names(v) for v in evidence.videos()] == [[0, 1, 2]]


def test_a_rule_without_video_keeps_nothing():
    evidence = Evidence({"cam": []})
    evidence.chunk("cam", chunk(0))
    assert evidence.spent() == [chunk(0)]


def test_videos_are_what_the_pattern_says():
    import random, re
    pattern = re.compile(r"N?(?:Y+N)*Y+$|N?(?:Y+N)+")
    draw = random.Random(7)
    fixed = ["NYYYYYNNNNN", "NYYYYNYYNNNN", "YYYYN", "YYYNN", "NYYNNYYN", "Y", "N"]
    for text in fixed + ["".join(draw.choice("YNN" if n % 2 else "YYN") for _ in range(draw.randint(1, 30))) for n in range(3000)]:
        evidence = Evidence({"c": ["r"]}, longest=10**6)
        for i, letter in enumerate(text):
            if letter == "Y":
                evidence.event("c", "r", str(i), i * 5 + 2, i * 5 + 3)
            evidence.chunk("c", Chunk(str(i), i * 5, 5))
            evidence.state("c", "r", i * 5 + 5, [])
        evidence.close()
        videos = evidence.videos()
        assert ["".join(text[int(c.path)] for c in v.chunks) for v in videos] == [m.group() for m in pattern.finditer(text)], text
        assert sorted(id for v in videos for id, _ in v.events) == sorted(str(i) for i, letter in enumerate(text) if letter == "Y"), text
        for v in videos:
            evidence.done(v)
        evidence.spent()
        assert not evidence.chunks, text
