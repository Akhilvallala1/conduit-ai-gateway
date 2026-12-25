"""A fake Anthropic API on localhost, so a keyed gateway can be tested for free.

    python .claude/skills/verify/fake_upstream.py --port 9100 --log /tmp/upstream.jsonl

It answers `POST /v1/messages` and `GET /v1/models`, the two calls that
`src/conduit/providers/anthropic.py` makes. Every body it receives is appended
to `--log`, so you can read exactly what a vendor would have seen.

Change its behaviour while it runs:

    curl -X POST localhost:9100/_mode/500

Modes: ok, 401, 429, 500, slow (waits 40 s, longer than the gateway's 30 s
timeout), drop (closes the socket with no reply), badjson, refusal (a 200 with no
text and `stop_reason: refusal`).

Standard library only. It binds to 127.0.0.1 and never calls out.
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODES = ("ok", "401", "429", "500", "slow", "drop", "badjson", "refusal")
SLOW_SECONDS = 40


class Handler(BaseHTTPRequestHandler):
    mode = "ok"
    log_path = Path("upstream.jsonl")

    def _json(self, status: int, body: object) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        self._json(200, {"data": []})

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("content-length", 0)))
        if self.path.startswith("/_mode/"):
            wanted = self.path.removeprefix("/_mode/")
            if wanted not in MODES:
                self._json(400, {"error": f"unknown mode, use one of {MODES}"})
                return
            Handler.mode = wanted
            self._json(200, {"mode": wanted})
            return

        body = json.loads(raw)
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"mode": Handler.mode, "body": body}) + "\n")

        if Handler.mode == "drop":
            self.close_connection = True
            return
        if Handler.mode == "slow":
            time.sleep(SLOW_SECONDS)
        if Handler.mode == "badjson":
            self.send_response(200)
            self.send_header("content-length", "8")
            self.end_headers()
            self.wfile.write(b"not json")
            return
        if Handler.mode in ("401", "429", "500"):
            self._json(int(Handler.mode), {"error": {"message": "FAKE-UPSTREAM-DETAIL"}})
            return
        last = body["messages"][-1]["content"]
        refused = Handler.mode == "refusal"
        text = {"type": "text", "text": f"[fake {body['model']}] {last}"}
        self._json(
            200,
            {
                "model": body["model"],
                "content": [] if refused else [text],
                "stop_reason": "refusal" if refused else "end_turn",
                "usage": {"input_tokens": len(str(body)) // 4, "output_tokens": 20},
            },
        )

    def log_message(self, *args: object) -> None:
        """Keep the console quiet. The JSONL file is the record."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--log", type=Path, default=Path("/tmp/upstream.jsonl"))
    args = parser.parse_args()
    Handler.log_path = args.log
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
