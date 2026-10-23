"""Shared test helpers."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.fixture
def server():
    class H(BaseHTTPRequestHandler):
        script, seen = [], []

        def do_POST(self):
            self._respond(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

        def do_GET(self):
            self._respond(None)

        def _respond(self, body):
            headers = {k.lower(): v for k, v in self.headers.items()}  # header names are case-insensitive
            type(self).seen.append({"path": self.path, "headers": headers, "body": body})
            entry = type(self).script.pop(0)  # (status, payload) or (status, payload, extra_headers)
            status, payload = entry[0], entry[1]
            extra = entry[2] if len(entry) > 2 else {}
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in extra.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    srv.handler, srv.url = H, f"http://127.0.0.1:{srv.server_address[1]}"
    yield srv
    srv.shutdown()
