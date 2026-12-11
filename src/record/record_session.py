#!/usr/bin/env python3
"""
record_session.py
=================
Record mouse activity on an Ubuntu **X11** session into Balabit-compatible CSVs
that process_balabit.py can read unchanged.

Layout (what process_balabit.py's session_files() expects)
    <out-dir>/training_files/<user_id>/session_<id>.csv
    <out-dir>/training_files/<user_id>/meta_<id>.json

The sidecar must NOT start with "session": process_balabit.py globs "session*"
and would try to parse it as a CSV.

Columns
    record timestamp  epoch seconds (session start + client timestamp)
    client timestamp  seconds since session start, strictly increasing (monotonic clock)
    button            NoButton | Left | Right | Middle   (Scroll with --include-scroll)
    state             Move | Pressed | Released   (Up/Down for scroll rows)
    x, y              integer pixels in the X11 root window (all monitors combined)

Controls
    Ctrl+C            stop and save
    Ctrl+Alt+P        pause / resume (also: kill -USR1 <pid>)

Drag-and-drop is not recorded. A press is held back until the button comes up:
if the pointer stayed within --click-tolerance pixels, Pressed and Released are
written; otherwise the whole gesture is discarded and a new part file starts, so
the movement before and after it is not stitched together.

Every resume starts a new part file (session_<id>-p2.csv, ...), so no action is
ever stitched together across a pause. Keystrokes are never stored; the
keyboard listener only watches for the pause hotkey.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

HEADER = ["record timestamp", "client timestamp", "button", "state", "x", "y"]
BUTTONS = {"left": "Left", "right": "Right", "middle": "Middle"}
MAX_COORD = 4096  # default of process_balabit.py


def screen_info() -> dict:
    """Current size of the X11 virtual screen and, if available, each monitor."""
    from Xlib import display  # imported late so --help works without a display

    d = display.Display()
    try:
        root = d.screen().root
        geo = root.get_geometry()  # live value, follows xrandr changes
        info = {"width": geo.width, "height": geo.height, "monitors": []}
        try:
            for m in root.xrandr_get_monitors().monitors:
                info["monitors"].append({
                    "x": m.x, "y": m.y, "primary": bool(m.primary),
                    "width": m.width_in_pixels, "height": m.height_in_pixels,
                })
        except Exception:  # RandR is optional metadata
            pass
        return info
    finally:
        d.close()


class Recorder:
    """Turns raw mouse callbacks into CSV rows. All public methods are thread-safe."""

    def __init__(self, folder: Path, session_id: str, screen: dict,
                 min_interval: float = 0.0, click_tolerance: int = 3):
        self.folder = folder
        self.session_id = session_id
        self.screen = screen
        self.min_interval = min_interval
        self.click_tolerance = click_tolerance

        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self.epoch0 = time.time()
        self.last_t = -1.0
        self.paused = False
        self.part = 0
        self.rows = 0
        self.files: list[str] = []
        self._file = None
        self._writer = None
        self._last_xy = None     # position of the last written row
        self._last_move_t = -1.0
        self._held: set[str] = set()  # buttons physically down
        self._press = None            # unwritten press: (t, button, x, y)
        self._dragged = False
        self.drags_discarded = 0

    # ---- output ------------------------------------------------------------
    def _open_part(self) -> None:
        self.part += 1
        suffix = "" if self.part == 1 else f"-p{self.part}"
        path = self.folder / f"session_{self.session_id}{suffix}.csv"
        self._file = path.open("x", newline="")  # never overwrite a recording
        self._writer = csv.writer(self._file, lineterminator="\n")
        self._writer.writerow(HEADER)
        self.files.append(path.name)

    def _close_part(self) -> None:
        if self._file:
            self._file.close()
        self._file = self._writer = None
        self._last_xy = None
        self._last_move_t = -1.0

    def _write(self, t: float, button: str, state: str, x: int, y: int) -> None:
        if self._file is None:  # opened lazily: no empty part files
            self._open_part()
        self._writer.writerow(
            [f"{self.epoch0 + t:.6f}", f"{t:.6f}", button, state, x, y])
        self._last_xy = (x, y)
        self.rows += 1

    # ---- helpers -------------------------------------------------------------
    def _now(self) -> float:
        # strictly increasing, even after rounding to microseconds
        self.last_t = max(time.monotonic() - self.t0, self.last_t + 1e-6)
        return self.last_t

    def _clamp(self, x: float, y: float) -> tuple[int, int]:
        return (min(max(int(x), 0), self.screen["width"] - 1),
                min(max(int(y), 0), self.screen["height"] - 1))

    # ---- events --------------------------------------------------------------
    def move(self, x: float, y: float) -> None:
        with self.lock:
            if self.paused:
                return
            x, y = self._clamp(x, y)
            if self._held:  # nothing is written while a button is down
                if self._press:
                    _, _, px, py = self._press
                    if max(abs(x - px), abs(y - py)) > self.click_tolerance:
                        self._dragged = True
                return
            if (x, y) == self._last_xy:  # zero-movement duplicate
                return
            t = self._now()
            if t - self._last_move_t < self.min_interval:
                return
            self._last_move_t = t
            self._write(t, "NoButton", "Move", x, y)

    def click(self, x: float, y: float, button: str, pressed: bool) -> None:
        with self.lock:
            x, y = self._clamp(x, y)
            if pressed:
                if not self._held and not self.paused:
                    self._press, self._dragged = (self._now(), button, x, y), False
                else:  # a second button during a hold is not a simple click
                    self._dragged = True
                self._held.add(button)
                return

            self._held.discard(button)
            if self._held or not self._press:
                return
            t, name, px, py = self._press
            self._press = None
            if max(abs(x - px), abs(y - py)) > self.click_tolerance:
                self._dragged = True
            if self._dragged:
                self.drags_discarded += 1
                self._close_part()  # the next row opens a new part file
                return
            self._write(t, name, "Pressed", px, py)
            self._write(self._now(), name, "Released", x, y)

    def scroll(self, x: float, y: float, dy: int) -> None:
        with self.lock:
            if not self.paused and dy:
                self._write(self._now(), "Scroll", "Up" if dy > 0 else "Down",
                            *self._clamp(x, y))

    # ---- control -------------------------------------------------------------
    def toggle_pause(self) -> None:
        with self.lock:
            self.paused = not self.paused
            if self.paused:
                self._close_part()
                self._press = None  # drop a click interrupted by the pause
            print("\n[PAUSED]  nothing is being recorded" if self.paused
                  else "\n[RECORDING]", flush=True)

    def flush(self) -> None:
        with self.lock:
            if self._file:
                self._file.flush()

    def close(self) -> None:
        with self.lock:
            self.paused = True
            self._close_part()


def write_meta(path: Path, meta: dict, rec: Recorder) -> None:
    meta.update(rows=rec.rows, files=rec.files, drags_discarded=rec.drags_discarded)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    tmp.replace(path)


def safe_name(value: str) -> str:
    # no "_" in session ids: process_balabit.py takes stem.split("_")[1]
    if not re.fullmatch(r"[A-Za-z0-9-]+", value):
        raise argparse.ArgumentTypeError("use only letters, digits and '-'")
    return value


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Record a Balabit-style mouse session (X11).")
    ap.add_argument("--user-id", type=safe_name, required=True, help="e.g. user1")
    ap.add_argument("--session-id", type=safe_name,
                    default=str(int(time.time())), help="default: current epoch second")
    ap.add_argument("--out-dir", type=Path, default=Path("data/raw/local"))
    ap.add_argument("--min-interval", type=float, default=0.0,
                    help="minimum seconds between Move/Drag rows (0 = keep all)")
    ap.add_argument("--click-tolerance", type=int, default=3,
                    help="pixels the pointer may move during a click before it counts as a drag")
    ap.add_argument("--duration", type=float, help="stop after this many seconds")
    ap.add_argument("--include-scroll", action="store_true", help="also log scroll rows")
    ap.add_argument("--no-hotkey", action="store_true",
                    help="no keyboard listener; pause with SIGUSR1 only")
    ap.add_argument("--start-paused", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    if os.environ.get("XDG_SESSION_TYPE") == "wayland" or os.environ.get("WAYLAND_DISPLAY"):
        sys.exit("Wayland session detected: global mouse capture would be silently "
                 "incomplete. Log in to an X11 (Xorg) session and run again.")
    if not os.environ.get("DISPLAY"):
        sys.exit("No DISPLAY: run this from a terminal inside your X11 desktop.")

    os.environ.setdefault("PYNPUT_BACKEND", "xorg")  # never fall back to uinput
    from pynput import keyboard, mouse

    folder = args.out_dir / "training_files" / args.user_id
    folder.mkdir(parents=True, exist_ok=True)
    meta_path = folder / f"meta_{args.session_id}.json"
    if meta_path.exists() or (folder / f"session_{args.session_id}.csv").exists():
        sys.exit(f"Session {args.session_id} already exists in {folder}")

    screen = screen_info()
    if max(screen["width"], screen["height"]) > MAX_COORD:
        print(f"[WARN] screen is {screen['width']}x{screen['height']}: pass "
              f"--max-coord {max(screen['width'], screen['height'])} to process_balabit.py")

    rec = Recorder(folder, args.session_id, screen, args.min_interval, args.click_tolerance)
    meta = {
        "user_id": args.user_id,
        "session_id": args.session_id,
        "host": platform.node(),
        "session_type": os.environ.get("XDG_SESSION_TYPE", "unknown"),
        "desktop": os.environ.get("XDG_CURRENT_DESKTOP", "unknown"),
        "started_at": datetime.now().astimezone().isoformat(),
        "min_interval": args.min_interval,
        "click_tolerance": args.click_tolerance,
        "screen": screen,
        "screen_changes": [],
    }

    # Signal handlers only set flags; the main loop does the locking work.
    stop, toggle = threading.Event(), threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.set())
    signal.signal(signal.SIGUSR1, lambda *_: toggle.set())

    if args.start_paused:
        rec.toggle_pause()

    def on_click(x, y, button, pressed):
        if button.name in BUTTONS:  # ignore side buttons
            rec.click(x, y, BUTTONS[button.name], pressed)

    def on_scroll(x, y, dx, dy):
        if args.include_scroll:
            rec.scroll(x, y, dy)

    listeners = [mouse.Listener(on_move=rec.move, on_click=on_click, on_scroll=on_scroll)]
    if not args.no_hotkey:
        listeners.append(keyboard.GlobalHotKeys({"<ctrl>+<alt>+p": rec.toggle_pause}))
    for listener in listeners:
        listener.start()
        listener.wait()

    write_meta(meta_path, meta, rec)
    print(f"Recording {screen['width']}x{screen['height']} to {folder} (PID {os.getpid()})\n"
          f"Ctrl+C stops, {'SIGUSR1' if args.no_hotkey else 'Ctrl+Alt+P'} pauses.", flush=True)

    started = last_check = time.monotonic()
    try:
        while not stop.wait(0.2):
            if toggle.is_set():
                toggle.clear()
                rec.toggle_pause()
            if not all(listener.is_alive() for listener in listeners):
                print("[ERROR] an input listener died; stopping")
                break
            now = time.monotonic()
            if args.duration and now - started >= args.duration:
                break
            if now - last_check >= 2.0:  # flush, and watch for docking / resolution changes
                last_check = now
                rec.flush()
                current = screen_info()
                if current != rec.screen:
                    rec.screen = current
                    meta["screen_changes"].append(
                        {"client_timestamp": round(now - rec.t0, 3), "screen": current})
                    write_meta(meta_path, meta, rec)
    finally:
        for listener in listeners:
            listener.stop()
        rec.close()
        meta["ended_at"] = datetime.now().astimezone().isoformat()
        write_meta(meta_path, meta, rec)
        print(f"\nSaved {rec.rows} rows in {len(rec.files)} file(s) -> {folder}")


if __name__ == "__main__":
    main()