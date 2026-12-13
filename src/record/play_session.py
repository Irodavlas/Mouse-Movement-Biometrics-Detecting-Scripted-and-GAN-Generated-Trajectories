#!/usr/bin/env python3
"""
play_session.py
===============
Guided recording: starts record_session.py (paused), serves game.html on
localhost and opens it in your browser. The game chains click / move-to targets
from wherever your cursor is, and pauses or resumes the recorder for you, so
only the game's movements end up in the CSVs.

    python src/record/play_session.py --user-id user1 --tasks 200

Unknown flags are forwarded to record_session.py (e.g. --click-tolerance 4).
Besides the usual session_*.csv / meta_*.json it writes tasks_<id>.jsonl
(one line per target, pause and resume, with epoch timestamps and page
geometry) so you can label or filter actions later. Run it from an X11 session.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


def safe_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9-]+", value):
        raise argparse.ArgumentTypeError("use only letters, digits and '-'")
    return value


class Controller:
    """Owns the recorder process. SIGUSR1 toggles pause, so track the state here."""

    def __init__(self, proc: subprocess.Popen, log_path: Path):
        self.proc, self.log_path = proc, log_path
        self.paused = True  # recorder was started with --start-paused
        self.lock = threading.Lock()

    def alive(self) -> bool:
        return self.proc.poll() is None

    def set_paused(self, want: bool) -> None:
        with self.lock:
            if not self.alive():
                raise RuntimeError("recorder is not running")
            if want != self.paused:
                os.kill(self.proc.pid, signal.SIGUSR1)
                self.paused = want

    def log(self, entry: dict) -> None:
        with self.lock, self.log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def stop(self) -> None:
        with self.lock:
            if self.alive():
                if not self.paused:
                    os.kill(self.proc.pid, signal.SIGUSR1)
                    self.paused = True
                    time.sleep(0.5)  # recorder polls signals every 0.2 s
                self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def make_handler(ctrl: Controller, cfg: dict, meta_path: Path, folder: Path):
    page = (HERE / "game.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes = b"", ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/config":
                self._send(200, json.dumps(cfg).encode())
            else:
                self._send(404)

        def do_POST(self):
            n = min(int(self.headers.get("Content-Length") or 0), 65536)
            raw = self.rfile.read(n) if n else b""
            try:
                out = {"ok": True}
                if self.path == "/api/resume":
                    ctrl.set_paused(False)
                elif self.path == "/api/pause":
                    ctrl.set_paused(True)
                elif self.path == "/api/log":
                    entry = json.loads(raw or b"{}")
                    if isinstance(entry, dict):
                        ctrl.log(entry)
                elif self.path == "/api/finish":
                    ctrl.stop()
                    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
                    out.update(rows=meta.get("rows"), folder=str(folder))
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                else:
                    return self._send(404)
                self._send(200, json.dumps(out).encode())
            except Exception as exc:
                self._send(500, json.dumps({"ok": False, "error": str(exc)}).encode())

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user-id", type=safe_name, required=True)
    ap.add_argument("--session-id", type=safe_name, default=str(int(time.time())))
    ap.add_argument("--out-dir", type=Path, default=Path("data/raw/local"))
    ap.add_argument("--tasks", type=int, default=200, help="targets per session")
    ap.add_argument("--move-ratio", type=float, default=0.25, help="share of move-to targets (rest are clicks); Balabit is ~24% MM")
    ap.add_argument("--dwell", type=int, default=250, help="ms to rest inside a move target")
    ap.add_argument("--min-size", type=int, default=28, help="smallest target diameter, CSS px")
    ap.add_argument("--max-size", type=int, default=96, help="largest target diameter, CSS px")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--min-dist", type=int, default=180,
                help="minimum distance between consecutive targets in CSS px")
    args, extra = ap.parse_known_args()

    folder = args.out_dir / "training_files" / args.user_id
    meta_path = folder / f"meta_{args.session_id}.json"
    if meta_path.exists():
        sys.exit(f"Session {args.session_id} already exists in {folder}")

    cmd = [sys.executable, str(HERE / "record_session.py"),
           "--user-id", args.user_id, "--session-id", args.session_id,
           "--out-dir", str(args.out_dir), "--start-paused", "--no-hotkey", *extra]
    proc = subprocess.Popen(cmd)

    # record_session.py writes the meta file once its listeners are running
    deadline = time.monotonic() + 15
    while not meta_path.exists():
        if proc.poll() is not None:
            sys.exit("Recorder exited early, see its message above.")
        if time.monotonic() > deadline:
            proc.terminate()
            sys.exit("Recorder did not start within 15 s.")
        time.sleep(0.1)

    ctrl = Controller(proc, folder / f"tasks_{args.session_id}.jsonl")
    cfg = {"total": args.tasks, "move_ratio": args.move_ratio, "dwell_ms": args.dwell,
       "min_size": args.min_size, "max_size": args.max_size, "min_dist": args.min_dist}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ctrl, cfg, meta_path, folder))
    httpd.daemon_threads = True
    url = f"http://127.0.0.1:{httpd.server_port}/"
    print(f"Game at {url}  (Ctrl+C here aborts and saves what was recorded)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.stop()
        httpd.server_close()
        print(f"Done. Files are in {folder}")


if __name__ == "__main__":
    main()