#!/usr/bin/env python3
"""Show the bot's running games in the browser. Start it next to matchmaker.py.

    python3 watch.py

It only reads the files in live/, so it costs the engine nothing and sends no
requests to Lichess. Evals are the ones WizardBot computed while playing.
"""
import argparse
import json
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEEP_FINISHED = 120  # seconds a finished game stays on screen
STALE = 20 * 60      # unfinished but silent this long: the bot is gone


def games(folder):
    found = []
    for path in sorted(folder.glob("*.json"), key=lambda p: p.name):
        try:
            game = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        age = time.time() - game["updated"]
        if age < (KEEP_FINISHED if game["status"] else STALE):
            found.append(game)
    return found


class Handler(BaseHTTPRequestHandler):
    folder = HERE / "live"

    def do_GET(self):
        if self.path == "/games":
            body = json.dumps({"now": time.time(), "games": games(self.folder)})
            kind = "application/json"
        else:
            body, kind = (HERE / "watch.html").read_text(), "text/html; charset=utf-8"
        try:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body.encode())
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser or the tunnel went away mid-reply

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--dir", type=Path, default=HERE / "live")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    Handler.folder = args.dir

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"watch at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
