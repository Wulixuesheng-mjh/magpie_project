"""Loopback-only UI and model proxy. Run with Python 3.11+."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

from archive import extra_samples, load_tests
from models import HERE, GROUPS, PORTS, QUESTIONS, DEPLOYMENT, healthy, compare, parallel
from screening import scan, redact

STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css"), "/flow.svg": ("flow.svg", "image/svg+xml")}
SLOTS = threading.BoundedSemaphore(3)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, obj, status=200, mime="application/json"):
        raw = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(raw)

    def allowed(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        return host in (f"localhost:{port}", f"127.0.0.1:{port}") and self.headers.get(
            "Origin", "http://" + host) == "http://" + host

    def do_GET(self):
        if not self.allowed():
            return self.send({}, 403)
        if self.path in STATIC:
            name, mime = STATIC[self.path]
            return self.send((HERE / "web" / name).read_bytes(), mime=mime)
        if self.path == "/api/status":
            return self.send(parallel(PORTS, healthy))
        if self.path == "/api/tests":
            return self.send({"tests": self.server.tests, "questions": QUESTIONS, "deployment": DEPLOYMENT})
        if self.path == "/api/extra":
            try:
                return self.send(extra_samples())
            except Exception:
                return self.send({"error": "无法校验扩展样例文件"}, 500)
        self.send({}, 404)

    def do_POST(self):
        if not self.allowed() or self.headers.get_content_type() != "application/json":
            return self.send({}, 403)
        if self.path not in ("/api/compare", "/api/scan"):
            return self.send({}, 404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 160000:
                raise ValueError
            req = json.loads(self.rfile.read(size))
            text, task = req["text"], req["task"]
            if task not in GROUPS or not isinstance(text, str) or not 1 <= len(text) <= 20000 or not text.strip():
                raise ValueError
            text.encode("utf8")
        except (TypeError, KeyError, ValueError, RecursionError):
            return self.send({"error": "请输入 1 至 20,000 字的有效请求"}, 400)
        hits = scan(text)
        if self.path == "/api/scan":
            return self.send({"hits": hits})
        mode = req.get("mode")
        if hits and mode not in ("redact", "original"):
            return self.send({"hits": hits, "review": True})
        if not SLOTS.acquire(False):
            return self.send({"error": "请求较多，请稍后重试"}, 429)
        try:
            masked = bool(hits and mode == "redact")
            results = compare(task, redact(text, hits) if masked else text)
            self.send({"hits": hits, "masked": masked, "res": results})
        finally:
            SLOTS.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18792)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.tests = {task: load_tests(task) for task in GROUPS}
    print(f"Semantic Router  http://127.0.0.1:{server.server_port}", flush=True)
    server.serve_forever()
