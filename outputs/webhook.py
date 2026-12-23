"""POST each event as JSON to `url`; 2xx means delivered. A redirect is not followed and counts as a failure. 4xx but 408 and 429 rejects the event."""
import json, urllib.error, urllib.request

from pydantic import Field, field_validator

from celia import plugins


class Params(plugins.Params):
    url: str = Field(repr=False)
    timeout: float = Field(5, gt=0)

    @field_validator("url")
    @classmethod
    def http(cls, url):
        if not url.startswith(("http://", "https://")) or any(c.isspace() for c in url):
            raise ValueError("must be http:// or https://, without spaces")
        return url


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):
        return None


class Output:
    def __init__(self, params, root):
        self.params, self.opener = params, urllib.request.build_opener(NoRedirect)

    def send(self, event):
        request = urllib.request.Request(self.params.url, json.dumps(event).encode(), {"Content-Type": "application/json"}, method="POST")
        try:
            with self.opener.open(request, timeout=self.params.timeout):
                pass
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500 and e.code not in (408, 429):
                raise plugins.Rejected(f"HTTP {e.code}") from None
            raise
