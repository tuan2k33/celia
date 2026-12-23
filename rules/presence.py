"""At least `min` and at most `max` objects in the zone (the whole frame without one) for `seconds`, over breaks of up to `gap` seconds.
One event when it is over, with its start, end and largest count (`when` can ask for one as soon as it has lasted `seconds`, or for both);
with `when: end`, after `max_seconds` it is reported and starts again, so that a live stream is not silent for ever."""
from pydantic import Field, model_validator

from celia import rule
from celia.interval import Lasting, LastingParams


class Params(LastingParams):
    zone: str | None = None
    min: int | None = Field(None, ge=0)
    max: int | None = Field(None, ge=0)
    seconds: float = Field(5, ge=0)
    gap: float = Field(2, ge=0)

    @model_validator(mode="after")
    def bounds(self):
        if self.min is None:
            self.min = 1 if self.max is None else 0
        if self.max is not None and self.min > self.max:
            raise ValueError("min is above max")
        if self.max_seconds and self.max_seconds < self.seconds:
            raise ValueError("max_seconds is below seconds")
        return self


class Rule(Lasting):
    def look(self, tracks):
        here = self.within(tracks, self.params.zone)
        holds = self.params.min <= len(here) and (self.params.max is None or len(here) <= self.params.max)
        return holds, len(here), here, {"count": len(here)}
