import collections, json, logging, sqlite3, threading, time
from pathlib import Path

from .plugins import Rejected

log = logging.getLogger("celia")


class Outbox:
    """Events go to SQLite first; every output has its own thread that sends its oldest unsent event until it is taken (at least once).
    An event rejected `max_rejects` times is marked failed and delivery moves on.
    Past `max_mb` of database pages in use, sent events go first, then failed ones, then the oldest unsent ones, which lost() counts; freed
    pages are used again, so the file stays about that size. An event that cannot be written (the disk is full) is counted as lost too."""

    def __init__(self, path, outputs, keep=86400, retry_min=1, retry_max=60, max_rejects=5, max_mb=500):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.outputs, self.keep, self.retry_min, self.retry_max = outputs, keep, retry_min, max(retry_min, retry_max)
        self.max_rejects, self.max_bytes = max_rejects, int(max_mb * 1e6)
        self.losses, self.unsaid, self.warned, self.written = collections.Counter(), False, None, 0
        self.lock, self.stop, self.pruned = threading.Lock(), threading.Event(), 0
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.db.executescript("""PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;
            CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS delivery (output TEXT NOT NULL, seq INTEGER NOT NULL, sent REAL, failed REAL, PRIMARY KEY (output, seq));
            CREATE INDEX IF NOT EXISTS pending_delivery ON delivery (output, seq) WHERE sent IS NULL AND failed IS NULL;
            CREATE INDEX IF NOT EXISTS sent_delivery ON delivery (sent) WHERE sent IS NOT NULL;
            CREATE INDEX IF NOT EXISTS failed_delivery ON delivery (failed) WHERE failed IS NOT NULL;
            CREATE INDEX IF NOT EXISTS delivery_seq ON delivery (seq);""")
        self.page = self.db.execute("PRAGMA page_size").fetchone()[0]
        self.db.execute(f"PRAGMA wal_autocheckpoint={max(8, min(1000, self.max_bytes // 8 // self.page))}")
        self.db.execute(f"PRAGMA journal_size_limit={min(4_000_000, self.max_bytes // 4)}")
        self.trim()
        self.wake = {name: threading.Event() for name in outputs}
        self.threads = [threading.Thread(target=self.deliver, args=(name,), name=f"output-{name}", daemon=True) for name in outputs]
        for thread in self.threads:
            thread.start()

    def put(self, event, outputs):
        if not outputs:
            return
        body = event.json()
        try:
            with self.lock:
                with self.db:
                    seq = self.db.execute("INSERT INTO events (body) VALUES (?)", (body,)).lastrowid
                    self.db.executemany("INSERT INTO delivery (output, seq) VALUES (?, ?)", [(name, seq) for name in outputs])
                self.written += len(body) + 100 * len(outputs)
        except sqlite3.Error as e:
            with self.lock:
                self.losses.update(outputs)
                self.say(f"an event could not be written ({e})")
            return
        if self.written >= self.max_bytes / 20:
            self.trim()
        for name in outputs:
            if name in self.wake:
                self.wake[name].set()

    def used(self):
        """-> bytes of the database pages that hold something; freed pages do not count"""
        pages, free = (self.db.execute(f"PRAGMA {name}").fetchone()[0] for name in ("page_count", "freelist_count"))
        return (pages - free) * self.page

    def trim(self):
        with self.lock:
            self.written = 0
            try:
                if self.used() <= self.max_bytes:
                    return
                for where, order in (("sent IS NOT NULL", "sent"), ("failed IS NOT NULL", "failed"), (None, "seq")):
                    while self.used() > self.max_bytes * 0.9 and self.drop(where, order):
                        pass
                self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error as e:
                self.say(f"old events could not be removed ({e})")
                return
            if self.unsaid:
                self.say("the outbox is full")

    def drop(self, where, order):
        """Remove some of the oldest rows of one kind, without `where` whole events, never the newest; -> how many"""
        first, last = self.db.execute("SELECT MIN(seq), MAX(seq) FROM events").fetchone()
        if first is None:
            return 0
        some = int(max(1, min(1000, (self.used() - self.max_bytes * 0.9) / (self.used() / (last - first + 1)))))
        with self.db:
            if where:
                rows = self.db.execute(f"SELECT output, seq FROM delivery WHERE {where} ORDER BY {order} LIMIT ?", (some,)).fetchall()
            else:
                seqs = self.db.execute("SELECT seq FROM events WHERE seq < ? ORDER BY seq LIMIT ?", (last, some)).fetchall()
                rows = []
                for seq, in seqs:
                    for name, unsent in self.db.execute("SELECT output, sent IS NULL AND failed IS NULL FROM delivery WHERE seq = ?", (seq,)).fetchall():
                        rows.append((name, seq))
                        if unsent:
                            self.losses[name] += 1
                            self.unsaid = True
            self.db.executemany("DELETE FROM delivery WHERE output = ? AND seq = ?", rows)
            self.db.executemany("DELETE FROM events WHERE seq = ?1 AND NOT EXISTS (SELECT 1 FROM delivery WHERE seq = ?1)", [(seq,) for _, seq in rows])
        return len(rows)

    def say(self, why):
        """at most one line a minute; what has not been said yet stays for the next one"""
        now = time.monotonic()
        if self.warned is not None and now - self.warned < 60:
            return
        self.warned, self.unsaid = now, False
        log.error("outbox: %s; events lost so far: %s", why, ", ".join(f"{name} {n}" for name, n in sorted(self.losses.items())) or "none")

    def lost(self, output=None):
        """-> events, since the start, that an output will never get because there was no room for them"""
        with self.lock:
            return self.losses[output] if output else sum(self.losses.values())

    def count(self, where, output):
        with self.lock:
            return self.db.execute(f"SELECT COUNT(*) FROM delivery WHERE {where} AND (?1 IS NULL OR output = ?1)", (output,)).fetchone()[0]

    def pending(self, output=None):
        return self.count("sent IS NULL AND failed IS NULL", output)

    def failed(self, output=None):
        return self.count("failed IS NOT NULL", output)

    def mark(self, column, name, seq):
        with self.lock, self.db:
            self.db.execute(f"UPDATE delivery SET {column} = ? WHERE output = ? AND seq = ?", (time.time(), name, seq))

    def prune(self):
        with self.lock:
            if time.time() - self.pruned < min(self.keep, 60):
                return
            self.pruned = time.time()
            with self.db:
                old = self.db.execute("DELETE FROM delivery WHERE sent <= ?1 OR failed <= ?1 RETURNING seq", (self.pruned - self.keep,)).fetchall()
                self.db.executemany("DELETE FROM events WHERE seq = ?1 AND NOT EXISTS (SELECT 1 FROM delivery WHERE seq = ?1)", old)

    def deliver(self, name):
        wait, failing, rejected, tries = self.retry_min, False, None, 0
        while not self.stop.is_set():
            self.wake[name].clear()
            try:
                try:
                    self.prune()
                except sqlite3.Error:
                    pass
                with self.lock:
                    row = self.db.execute("SELECT seq, body FROM delivery JOIN events USING (seq) WHERE output = ? AND sent IS NULL AND failed IS NULL ORDER BY seq LIMIT 1", (name,)).fetchone()
                if not row:
                    self.wake[name].wait(60)
                    continue
                body = json.loads(row[1])
                try:
                    self.outputs[name].send(body)
                except Rejected as e:
                    tries = tries + 1 if rejected == row[0] else 1
                    rejected = row[0]
                    if tries < self.max_rejects:
                        raise
                    self.mark("failed", name, row[0])
                    log.error("output %s: event %s rejected %d times (%s), marked failed", name, body.get("id"), tries, e)
                    wait = self.retry_min
                    continue
                self.mark("sent", name, row[0])
                if failing:
                    log.warning("output %s: delivering again", name)
                wait, failing = self.retry_min, False
            except Exception as e:
                if not failing:
                    log.warning("output %s: %s %s, retrying", name, type(e).__name__, getattr(e, "code", ""))
                failing = True
                self.stop.wait(wait)
                wait = min(wait * 2, self.retry_max)

    def close(self, timeout=10):
        self.stop.set()
        for event in self.wake.values():
            event.set()
        end = time.monotonic() + timeout
        for thread in self.threads:
            thread.join(max(0, end - time.monotonic()))
        if not any(thread.is_alive() for thread in self.threads):
            self.db.close()
