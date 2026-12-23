from celia.health import SILENT, Health


def test_a_silent_camera_is_down_once_and_up_when_frames_return():
    health = Health(["a", "b", None], 0, "start")
    assert health.poll([1, 0, 0], 1, "one") == []
    assert health.poll([2, 0, 0], SILENT - 1, "later") == []
    assert health.poll([3, 0, 0], SILENT, "s") == [("b", "down", "start")]
    assert health.poll([3, 0, 0], 2 * SILENT, "t") == [("a", "down", "s")]
    assert health.poll([3, 0, 0], 3 * SILENT, "u") == []
    assert health.poll([4, 5, 0], 3 * SILENT + 1, "v") == [("a", "up", "s"), ("b", "up", "start")]
