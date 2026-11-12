"""Local server for the visualizer: static files with HTTP Range (so the browser can seek the GoPro video),
plus POST /save?name=<file> which writes the request body into viz/assets/ (used once, by export/export.html).

Run from the repo root:  python viz/serve.py   ->  http://127.0.0.1:8792/
"""
import os, re, sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(ROOT, 'assets')


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=ROOT, **k)

    def end_headers(self):
        self.send_header('Accept-Ranges', 'bytes'); self.send_header('Cache-Control', 'no-store'); super().end_headers()

    def do_GET(self):
        rng = self.headers.get('Range'); path = self.translate_path(self.path)
        if not rng or not os.path.isfile(path): return super().do_GET()
        size = os.path.getsize(path); m = re.match(r'bytes=(\d*)-(\d*)', rng)
        start = int(m.group(1)) if m.group(1) else size - int(m.group(2)); end = int(m.group(2)) if m.group(1) and m.group(2) else size - 1
        end = min(end, size - 1)
        self.send_response(206); self.send_header('Content-Type', self.guess_type(path))
        self.send_header('Content-Range', f'bytes {start}-{end}/{size}'); self.send_header('Content-Length', str(end - start + 1)); self.end_headers()
        with open(path, 'rb') as f:
            f.seek(start); left = end - start + 1
            while left > 0 and (chunk := f.read(min(1 << 20, left))):
                try: self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError): return
                left -= len(chunk)

    def do_POST(self):
        u = urlparse(self.path); name = os.path.basename(parse_qs(u.query).get('name', [''])[0])
        if u.path != '/save' or not re.fullmatch(r'[\w.-]+', name): self.send_error(400); return
        n = int(self.headers['Content-Length']); os.makedirs(ASSETS, exist_ok=True)
        with open(os.path.join(ASSETS, name), 'wb') as f:
            while n > 0: chunk = self.rfile.read(min(1 << 20, n)); f.write(chunk); n -= len(chunk)
        self.send_response(200); self.end_headers(); self.wfile.write(b'saved'); print('saved', name, file=sys.stderr)


if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1]) if len(sys.argv) > 1 else 8792), Handler).serve_forever()
