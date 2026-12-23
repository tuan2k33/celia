"""Which live camera has stopped sending: `down` after SILENT seconds without a frame, also one that never sent one, `up` when frames return."""
SILENT = 30


class Health:
    """cameras: ids in pad order, None for one that is not watched. now: monotonic seconds, at: the wall clock of the same moment."""

    def __init__(self, cameras, now, at):
        self.cameras = cameras
        self.counts, self.seen, self.since, self.down = [0] * len(cameras), [now] * len(cameras), [at] * len(cameras), [False] * len(cameras)

    def poll(self, counts, now, at):
        """counts: frames so far per pad -> [(camera, "down" | "up", when the outage began)]"""
        changes = []
        for i, camera in enumerate(self.cameras):
            if camera is None:
                continue
            if counts[i] != self.counts[i]:
                if self.down[i]:
                    changes.append((camera, "up", self.since[i]))
                self.counts[i], self.seen[i], self.since[i], self.down[i] = counts[i], now, at, False
            elif not self.down[i] and now - self.seen[i] >= SILENT:
                self.down[i] = True
                changes.append((camera, "down", self.since[i]))
        return changes
