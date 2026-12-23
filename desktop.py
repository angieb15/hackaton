"""
Second Look - desktop app (own window, no browser).

    python desktop.py

The interpretation station runs inside a native window (pywebview: WebKit on
macOS, Edge WebView2 on Windows). The local server is started on a free port
that only this computer can reach, and stops when the window is closed.

Packaged as "Second Look.app" with build_mac.sh. In the packaged app the
scans and records are kept in  ~/Documents/Second Look/
(inbox/ = scanner drop folder, storage/records.csv = all results).
"""
from __future__ import annotations

import os
import shutil
import sys
import threading
import time

import webview
from werkzeug.serving import make_server

import app as station


def allow_station_camera(port):
    """macOS: let the station's own page use the camera (picture only, no sound). macOS itself still asks
    the user once; without this the window would ask again at every photo session."""
    if sys.platform != "darwin":
        return
    import objc
    import WebKit
    from webview.platforms.cocoa import BrowserView

    @objc.typedSelector(b"v@:@@@q@?")                       # kind is a number, decide is a block
    def webView_requestMediaCapturePermissionForOrigin_initiatedByFrame_type_decisionHandler_(
            self, webview_, origin, frame, kind, decide):
        own = origin.host() == "127.0.0.1" and origin.port() == port
        camera = kind == WebKit.WKMediaCaptureTypeCamera
        decide(WebKit.WKPermissionDecisionGrant if own and camera else WebKit.WKPermissionDecisionDeny)

    objc.classAddMethods(BrowserView.BrowserDelegate,
                         [webView_requestMediaCapturePermissionForOrigin_initiatedByFrame_type_decisionHandler_])


class Api:
    """Functions the page can call through window.pywebview.api.* -
    things a browser page cannot do by itself (native save dialog)."""

    def __init__(self):
        self.window = None

    def export_csv(self, kind="report", who=None):
        """Save the report (Excel, in the app's colours) or the full data (CSV) where the user picks."""
        full = kind == "full"
        stamp = time.strftime('%Y%m%d_%H%M')
        name = f"second_look_full_data_{stamp}.csv" if full else f"second_look_report_{stamp}.xlsx"
        types = ("CSV (*.csv)",) if full else ("Excel (*.xlsx)",)
        path = self.window.create_file_dialog(webview.SAVE_DIALOG, save_filename=name, file_types=types)
        if not path:
            return {"ok": False, "cancelled": True}
        if isinstance(path, (list, tuple)):
            path = path[0]
        if full:
            shutil.copyfile(station.store.path, path)
        else:
            if not path.lower().endswith(".xlsx"):
                path += ".xlsx"
            with station.app.app_context():
                station.write_report_xlsx(path, who)
        return {"ok": True, "path": path}


def main():
    server = make_server("127.0.0.1", 0, station.app, threaded=True)   # port 0 = any free port
    port = server.server_port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=station.watch_inbox, daemon=True).start()
    print(f"Second Look desktop - data folder: {station.DATA}")

    allow_station_camera(port)
    api = Api()
    api.window = webview.create_window(
        "Second Look", f"http://127.0.0.1:{port}/", js_api=api,
        width=1440, height=920, min_size=(1100, 720), background_color="#f4f6fd",
    )
    webview.start(debug="--debug" in sys.argv)
    server.shutdown()          # window closed -> stop the server


if __name__ == "__main__":
    main()
