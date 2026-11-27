"""
Quick Launcher for Personalized Multimodal AI Health Screening Research GUI (Phase 1)
"""

import sys
import os
import webbrowser
import threading
import time

def open_browser(port):
    time.sleep(1.2)
    url = f"http://127.0.0.1:{port}"
    print(f"\n[+] Opening Research GUI Workstation in browser: {url}\n")
    try:
        webbrowser.open(url)
    except Exception:
        pass

if __name__ == "__main__":
    from app import app
    port = 5000
    threading.Thread(target=open_browser, args=(port,), daemon=True).start()
    print("=" * 70)
    print("  PERSONALIZED MULTIMODAL AI HEALTH-RISK SCREENING")
    print("  Phase 1 Research Prototype & Clinical Decision Support GUI")
    print(f"  Local URL: http://127.0.0.1:{port}")
    print("=" * 70)
    app.run(host="127.0.0.1", port=port, debug=True)
