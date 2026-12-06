"""Zero-dependency static launcher for the Offline Mobile + Watch Sync PWA."""

import functools
import http.server
import os
import socket
import socketserver
import threading
import time
import webbrowser
from pathlib import Path

MOBILE_DIR = Path(__file__).resolve().parent / "mobile"


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def open_browser(port: int) -> None:
    time.sleep(0.8)
    try:
        webbrowser.open(f"http://127.0.0.1:{port}")
    except Exception:
        pass


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    lan_ip = get_lan_ip()
    handler = functools.partial(QuietHandler, directory=str(MOBILE_DIR))
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    socketserver.ThreadingTCPServer.daemon_threads = True
    with socketserver.ThreadingTCPServer(("0.0.0.0", port), handler) as httpd:
        print("=" * 68)
        print("  HealthScreen AI — Offline Mobile & Watch-Synced PWA")
        print(f"  Laptop URL : http://127.0.0.1:{port}")
        print(f"  Phone Wi-Fi: http://{lan_ip}:{port}")
        print("  (App runs 100% on-device offline once opened or installed)")
        print("=" * 68)
        if os.environ.get("NO_BROWSER") != "1":
            threading.Thread(target=open_browser, args=(port,), daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
