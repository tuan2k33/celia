import json, os, shutil, subprocess, time
from types import SimpleNamespace

import pytest

import celia.media
from celia.block import Block
from celia.config import load
from celia.media import Media, opened_at, trim
from conftest import ENV

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
STAY = [{"id": "w", "type": "dwell", "zone": "door", "seconds": 1}]


def video(path, seconds):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=320x240:rate=10:duration={seconds}", "-c:v", "libx264",
                    "-g", "10", "-pix_fmt", "yuv420p", str(path)], check=True)


def length(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                capture_output=True, text=True, check=True).stdout)


def setup(site, source, rules=STAY, **media):
    site.system(media={"chunk": 2, **media})
    site.add(source=source, rules=rules)
    config = load(site.root, ENV)
    made = Media(config, workers=2)
    block = Block(config, made, made)
    made.ready = block.evidence
    return made, block


def person(t, stay):
    return [(7, "person", 0.9, (0.2, 0.5, 0.3, 0.9))] if stay[0] <= t <= stay[1] else []


def written(site):
    return [json.loads(line) for line in (site.root / "output/events.jsonl").read_text().splitlines()]


def test_the_time_in_the_name_of_a_chunk():
    assert opened_at("sr0_00003_1798035424057_360382.mkv") == 1798035424.057
    assert opened_at("other.mkv") is None


def test_trim_keeps_the_newest_and_leaves_other_files(tmp_path):
    names = [f"01a2a286-c719-75f8-949b-9d862650a6c{i}.jpg" for i in range(3)]
    for i, name in enumerate(["notes.txt", *names]):
        (tmp_path / name).write_bytes(b"x" * 100)
        os.utime(tmp_path / name, (1000 + i, 1000 + i))
    trim(tmp_path, 200)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["notes.txt", *names[1:]])


def test_leftovers_of_an_earlier_run_go_at_start(site):
    folder = site.root / "output/media"
    (folder / ".raw").mkdir(parents=True)
    names = ["01a2a286-c719-75f8-949b-9d862650a6c0.part.mp4", "my.part.mp4", ".raw/sr0_00000_1_1.mkv"]
    for name in names:
        (folder / name).write_bytes(b"x")
    made, block = setup(site, "file:///v.mp4")
    made.close()
    block.close()
    assert not any((folder / name).exists() for name in names)


def test_without_ffmpeg_there_is_no_media(site, monkeypatch, caplog):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    made, block = setup(site, "rtsp://x/y")
    assert made.source_properties(0, block.cameras["cam-1"]) == {} and "ffmpeg is not installed" in caplog.text
    made.close()
    block.close()


def test_recording_needs_the_patched_library(site, monkeypatch):
    monkeypatch.setattr(celia.media, "patched", lambda: False)
    made, block = setup(site, "rtsp://x/y")
    with pytest.raises(SystemExit, match="setup.sh"):
        made.source_properties(0, block.cameras["cam-1"])
    made.close()
    block.close()


@needs_ffmpeg
def test_a_file_gets_a_snapshot_and_a_video_around_the_event(site):
    video(site.root / "v.mp4", 20)
    made, block = setup(site, (site.root / "v.mp4").as_uri())
    for n in range(200):
        block.feed("cam-1", n / 10, person(n / 10, (7, 9.5)))
    block.finish()
    made.close()
    block.close()
    first, second = written(site)
    assert first["type"] == "dwell" and first["media"].endswith(f"{first['id']}.jpg") and (site.root / first["media"]).stat().st_size
    assert second["type"] == "evidence" and second["rule"] == "w" and second["data"]["part"] == 1
    assert [e["id"] for e in second["data"]["events"]] == [first["id"]]
    assert length(site.root / second["media"]) == pytest.approx(second["data"]["seconds"], abs=0.2) and second["data"]["seconds"] == 8
    lines = [json.loads(x) for x in (site.root / second["data"]["boxes"]).read_text().splitlines()]
    assert lines[0]["t"] == pytest.approx(3, abs=0.11) and lines[-1]["t"] == pytest.approx(5.5, abs=0.11) and lines[0]["track_id"] == 7


@needs_ffmpeg
def test_a_stream_is_joined_from_its_chunks_which_then_go(site, monkeypatch):
    monkeypatch.setattr(celia.media, "patched", lambda: True)
    monkeypatch.setenv("NVDSSR_CHUNKS", "0")
    made, block = setup(site, "rtsp://x/y", [{"id": "g", "type": "line_count", "line": "gate"}], snapshot=False)
    assert made.source_properties(0, block.cameras["cam-1"])["smart-rec-file-prefix"] == "sr0"
    calls = []
    made.attach(SimpleNamespace(start_recording=lambda *a: calls.append(a), stop_recording=lambda source: calls.append(source)))
    start = time.time()
    for n in range(100):
        t = n / 10
        y = 0.3 if t < 4.5 else 0.7
        at = start + t
        made.frame("cam-1", t, at, [(1, "person", 0.9, (0.4, y - 0.2, 0.5, y))])
        if n == 45:
            made.event("cam-1", "g", "e1", at, at)
        made.state("cam-1", "g", at, [])
        if n and n % 20 == 0:
            name = f"sr0_{n // 20:05}_{int((start + t - 2) * 1000)}_1.mkv"
            video(made.raw / name, 2)
            made.saved("cam-1", SimpleNamespace(file_name=name, duration=2000))
    assert [c[0] for c in calls] == ["source0"] and calls[0][2] == 2
    made.close()
    block.close()
    evidence, = written(site)
    assert evidence["type"] == "evidence" and evidence["data"]["events"] == [{"id": "e1", "offset": pytest.approx(2.5, abs=0.01)}]
    assert length(site.root / evidence["media"]) == pytest.approx(6, abs=0.2)
    assert not list(made.raw.iterdir())
