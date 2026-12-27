"""The app's window: a page served to a browser on this computer.

The app publishes one state and one camera picture per frame. The page shows
them and sends back key presses and clicks, which the app collects with
``take_keys`` and ``take_click``.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..world.terrain import DATA_DIR

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html")
KEYS = "wxadrfctq"
# The page repeats held keys four times a second, so a lost page can't leave the drone moving.
HELD_KEY_EXPIRES_S = 0.8
LONG_POLL_S = 2.0
MAX_INPUT_BYTES = 4096


class Dashboard:
    def __init__(self, port: int = 8760):
        self._changed = threading.Condition()
        self._version = 0
        self._state: Dict = {"phase": "starting", "message": "Starting"}
        self._pictures: Dict[int, bytes] = {}
        self._tapped: List[str] = []
        self._held: List[str] = []
        self._held_at = 0.0
        self._click: Optional[Tuple[float, float]] = None
        self._last_visit = 0.0

        dashboard = self

        class Handler(_Handler):
            owner = dashboard

        try:
            self._server = _Server(("127.0.0.1", port), Handler)
        except OSError:  # taken by another program
            self._server = _Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def open_browser(self, wait_s: float = 2.5) -> None:
        """Open the page, unless one left open by an earlier run comes back first."""
        def open_if_unseen():
            time.sleep(wait_s)
            if self._last_visit == 0.0:
                webbrowser.open(self.url)
        threading.Thread(target=open_if_unseen, daemon=True).start()

    def publish(self, state: Dict, picture_bgr: Optional[np.ndarray] = None) -> None:
        jpeg = None
        if picture_bgr is not None:
            jpeg = cv2.imencode(".jpg", picture_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        with self._changed:
            self._version += 1
            self._state = state
            if jpeg is not None:
                self._pictures[self._version] = jpeg
                for old in [v for v in self._pictures if v <= self._version - 8]:
                    del self._pictures[old]
            self._changed.notify_all()

    def take_keys(self) -> List[str]:
        """Keys pressed since the last call or still held down."""
        with self._changed:
            keys, self._tapped = self._tapped, []
            if time.monotonic() - self._held_at < HELD_KEY_EXPIRES_S:
                keys += [k for k in self._held if k not in keys]
            return keys

    def take_click(self) -> Optional[Tuple[float, float]]:
        """The last click on the camera picture, as fractions of its width and height."""
        with self._changed:
            click, self._click = self._click, None
            return click

    def close(self, message: str = "Lustra has stopped") -> None:
        self.publish({"phase": "stopped", "message": message})
        time.sleep(0.3)  # let the page fetch it
        self._server.shutdown()
        self._server.server_close()

    # ------------------------------------------------------ used by the handler

    def wait_for_state(self, after: int) -> bytes:
        """The newest state, as soon as it isn't version ``after``."""
        with self._changed:
            self._last_visit = time.monotonic()
            self._changed.wait_for(lambda: self._version != after, LONG_POLL_S)
            return json.dumps({"version": self._version, "has_picture": self._version in self._pictures,
                               **self._state}, default=np.generic.item).encode()

    def picture(self, version: int) -> Optional[bytes]:
        with self._changed:
            return self._pictures.get(version)

    def receive(self, message: Dict) -> None:
        def known(keys):
            return [k for k in keys if isinstance(k, str) and len(k) == 1 and k in KEYS]

        with self._changed:
            if "tapped" in message:
                self._tapped += [k for k in known(message["tapped"]) if k not in self._tapped]
            if "held" in message:
                self._held, self._held_at = known(message["held"]), time.monotonic()
            if "click" in message:
                u, v = (float(c) for c in message["click"])
                if 0.0 <= u < 1.0 and 0.0 <= v < 1.0:
                    self._click = u, v


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, reusing an address would let two running apps share the port.
    allow_reuse_address = os.name != "nt"


class _Handler(BaseHTTPRequestHandler):
    owner: Dashboard

    def _is_local(self) -> bool:
        """False for other websites that point their own name at this computer."""
        return self.headers.get("Host", "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if not self._is_local():
            self.send_error(403)
        elif path == "/":
            with open(PAGE, "rb") as f:
                self._send(f.read(), "text/html; charset=utf-8")
        elif path == "/state":
            after = re.fullmatch(r"after=(\d+)", query)
            self._send(self.owner.wait_for_state(int(after[1]) if after else -1), "application/json")
        elif match := re.fullmatch(r"/camera/(\d+)\.jpg", path):
            picture = self.owner.picture(int(match[1]))
            self._send(picture, "image/jpeg") if picture else self.send_error(404)
        elif re.fullmatch(r"/map_photo_\d_\d\.jpg", path) and os.path.exists(os.path.join(DATA_DIR, path[1:])):
            with open(os.path.join(DATA_DIR, path[1:]), "rb") as f:
                self._send(f.read(), "image/jpeg", "max-age=3600")
        else:
            self.send_error(404)

    def do_POST(self):
        # Another website can't send this content type here without being refused by the browser.
        if not self._is_local() or self.headers.get("Content-Type") != "application/json":
            self.send_error(403)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.path != "/input" or not 0 < length <= MAX_INPUT_BYTES:
                raise ValueError
            self.owner.receive(json.loads(self.rfile.read(length)))
        except (ValueError, TypeError, AttributeError):
            self.send_error(400)
            return
        self._send(b"{}", "application/json")

    def _send(self, body: bytes, content_type: str, cache: str = "no-store") -> None:
        try:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:
            pass  # the page was closed

    def log_message(self, *_):
        pass
