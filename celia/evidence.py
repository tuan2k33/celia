"""Which chunks of a camera's continuous recording make each rule's evidence video. Every rule has one yes or no per chunk: yes when what it
reports was going on in it. A video is a run of yes with one no on each side; a single no between two yes stays inside, two in a row end it and
the second leads into the next. Past `longest` seconds it is cut and goes on as the next part. While a rule has something open and undecided its
chunks wait, `undecided` seconds at most. Times are wall clock seconds; chunks are kept once per camera and listed by spent() when no rule
and no unfinished video needs them."""
from dataclasses import dataclass, field

JOIN = 1.0


@dataclass(frozen=True)
class Chunk:
    path: str
    start: float
    length: float

    @property
    def end(self):
        return self.start + self.length


@dataclass
class Video:
    camera: str
    rule: str
    part: int
    chunks: list
    events: list

    @property
    def start(self):
        return self.chunks[0].start

    @property
    def end(self):
        return self.chunks[-1].end


@dataclass
class Queue:
    camera: str
    rule: str
    yes: list = field(default_factory=list)
    pending: float | None = None
    events: list = field(default_factory=list)
    clock: float = 0
    waiting: list = field(default_factory=list)
    lead: Chunk | None = None
    video: list | None = None
    quiet: bool = False
    part: int = 1

    def mark(self, since, until):
        for span in [s for s in self.yes if s[0] <= until + JOIN and since <= s[1] + JOIN]:
            since, until = min(since, span[0]), max(until, span[1])
            self.yes.remove(span)
        self.yes.append((since, until))

    def held(self):
        return ([self.lead] if self.lead else []) + (self.video or []) + self.waiting


class Evidence:
    def __init__(self, rules, longest=600, undecided=600):
        """rules: {camera: [ids of the rules that want video]}"""
        self.queues = {camera: {rule: Queue(camera, rule) for rule in ids} for camera, ids in rules.items()}
        self.longest, self.undecided = longest, undecided
        self.chunks, self.making, self.made = set(), [], []

    def state(self, camera, rule, now, items):
        """what the rule has open at the frame of `now`: [(since, sure, holds)]; sure: it has passed the rule's own test"""
        queue = self.queues.get(camera, {}).get(rule)
        if not queue:
            return
        queue.clock = max(queue.clock, now)
        unsure = [since for since, sure, _ in items if not sure]
        queue.pending = min(unsure, default=None)
        for since, sure, holds in items:
            if sure and holds:
                queue.mark(since, now)
        self.decide(queue)

    def event(self, camera, rule, id, start, end):
        queue = self.queues.get(camera, {}).get(rule)
        if not queue:
            return
        queue.mark(start, end)
        queue.events.append((id, start))

    def chunk(self, camera, chunk):
        self.chunks.add(chunk)
        for queue in self.queues.get(camera, {}).values():
            queue.waiting.append(chunk)
            self.decide(queue)

    def decide(self, queue):
        while queue.waiting:
            chunk = queue.waiting[0]
            if queue.clock < chunk.end:
                return
            yes = any(since < chunk.end and until >= chunk.start for since, until in queue.yes)
            open_ = queue.pending is not None and queue.pending < chunk.end and queue.clock - chunk.end < self.undecided
            if open_ and not yes:
                return
            queue.waiting.pop(0)
            self.step(queue, chunk, yes)

    def step(self, queue, chunk, yes):
        previous = queue.video[-1] if queue.video else queue.lead
        if previous and chunk.start - previous.end > JOIN:
            self.end(queue)
            queue.lead = None
        if queue.video is None:
            if yes:
                queue.video, queue.part = [*([queue.lead] if queue.lead else []), chunk], 1
                queue.lead, queue.quiet = None, False
            else:
                queue.lead = chunk
        elif yes or not queue.quiet:
            queue.video.append(chunk)
            queue.quiet = not yes
        else:
            self.end(queue)
            queue.lead = chunk
        if queue.video and sum(c.length for c in queue.video) >= self.longest - JOIN:
            self.emit(queue)
            queue.video, queue.part = [], queue.part + 1
        queue.yes = [s for s in queue.yes if s[1] >= chunk.end - JOIN]

    def emit(self, queue):
        if not queue.video:
            return
        start, end = queue.video[0].start, queue.video[-1].end
        events = [(id, round(max(at - start, 0), 3)) for id, at in queue.events if at < end]
        queue.events = [(id, at) for id, at in queue.events if at >= end]
        video = Video(queue.camera, queue.rule, queue.part, list(queue.video), events)
        self.made.append(video)
        self.making.append(video)

    def end(self, queue):
        self.emit(queue)
        queue.video, queue.quiet = None, False

    def lost(self, camera):
        """the camera stopped sending: what is waiting is decided by what is known and every video ends"""
        for queue in self.queues.get(camera, {}).values():
            queue.pending = None
            queue.clock = max([queue.clock, *(c.end for c in queue.waiting)])
            self.decide(queue)
            self.end(queue)
            queue.lead, queue.yes, queue.events = None, [], []

    def close(self):
        for camera in self.queues:
            self.lost(camera)

    def videos(self):
        """-> the videos that are ready to be made, once each"""
        made, self.made = self.made, []
        return made

    def done(self, video):
        self.making.remove(video)

    def spent(self):
        """-> chunks nothing needs any more, once each"""
        held = {c for queues in self.queues.values() for q in queues.values() for c in q.held()}
        held |= {c for video in self.making for c in video.chunks}
        spent = self.chunks - held
        self.chunks -= spent
        return sorted(spent, key=lambda c: c.start)

    def oldest(self, camera):
        """-> the start of the oldest chunk still kept of a camera, None without one"""
        starts = [c.start for q in self.queues.get(camera, {}).values() for c in q.held()]
        return min(starts, default=None)
