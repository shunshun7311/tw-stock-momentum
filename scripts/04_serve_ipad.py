from __future__ import annotations
import argparse
import functools
import http.server
import socket
import socketserver
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    ap = argparse.ArgumentParser(description="啟動區域網路伺服器，讓 iPad Safari 檢視台股動能儀表板")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    if not (DOCS_DIR / "index.html").exists():
        raise SystemExit(f"找不到 {DOCS_DIR / 'index.html'}，請先執行 python scripts/03_build_dashboard.py")

    ip = get_lan_ip()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DOCS_DIR))
    with socketserver.TCPServer(("0.0.0.0", args.port), handler) as httpd:
        print("====================================================")
        print("  台股動能與成交量儀表板已啟動（按 Ctrl+C 停止）")
        print(f"  本機網址：http://127.0.0.1:{args.port}/")
        print(f"  iPad 網址（同一 Wi-Fi）：http://{ip}:{args.port}/")
        print("  提示：在 iPad Safari 點「分享 → 加入主畫面」可當 App 用")
        print("====================================================")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n已停止伺服器。")


if __name__ == "__main__":
    main()
