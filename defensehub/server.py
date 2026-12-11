"""Local HTTP server (`defensehub serve`) for interactive genome track browsing.

Binds strictly to 127.0.0.1 by default and lets the browser load GFF3 / FASTA files
directly from the server filesystem (solving Remote-SSH & VS Code webview file-picker limits).
"""
from __future__ import annotations

import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .browser import _empty_payload, _render_html_str

ALLOWED_EXTS = {
    ".gff", ".gff3", ".gtf",
    ".fna", ".fa", ".fasta", ".fas",
    ".html",
}


def _list_directory(dir_path: Path) -> dict:
    resolved = dir_path.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Not a directory: {resolved}")
    entries = []
    if resolved.parent != resolved:
        entries.append({"name": "..", "path": str(resolved.parent), "is_dir": True, "size": 0})
    dirs = []
    files = []
    for child in sorted(resolved.iterdir(), key=lambda p: p.name.lower()):
        if child.name.startswith("."):
            continue
        try:
            is_dir = child.is_dir()
            size = 0 if is_dir else child.stat().st_size
        except OSError:
            continue
        if is_dir:
            dirs.append({"name": child.name + "/", "path": str(child), "is_dir": True, "size": 0})
        elif child.suffix.lower() in ALLOWED_EXTS:
            files.append({"name": child.name, "path": str(child), "is_dir": False, "size": size})
    return {"cwd": str(resolved), "entries": entries + dirs + files}


def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    root_dir: Path | None = None,
    initial_html: Path | None = None,
    initial_gff: Path | None = None,
    initial_fasta: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer serving the genome browser and server-file API."""
    start_dir = (root_dir or Path.cwd()).expanduser().resolve()
    html_path = initial_html.expanduser().resolve() if initial_html else None
    gff_path = str(initial_gff.expanduser().resolve()) if initial_gff else ""
    fasta_path = str(initial_fasta.expanduser().resolve()) if initial_fasta else ""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Keep terminal output quiet unless debugging.
            pass

        def _send_json(self, obj: dict, status: int = HTTPStatus.OK) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_html(self, text: str) -> None:
            data = text.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_HEAD(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            route = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if route in ("/", "/index.html"):
                if html_path and html_path.is_file():
                    self._send_html(html_path.read_text(encoding="utf-8"))
                else:
                    self._send_html(_render_html_str(_empty_payload()))
                return

            if route == "/api/init":
                self._send_json({
                    "server_mode": True,
                    "cwd": str(start_dir),
                    "initial_gff": gff_path,
                    "initial_fasta": fasta_path,
                    "has_embedded_html": bool(html_path and html_path.is_file()),
                })
                return

            if route == "/api/list":
                target = Path(qs.get("dir", [str(start_dir)])[0])
                try:
                    self._send_json(_list_directory(target))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if route == "/api/file":
                raw = qs.get("path", [""])[0]
                if not raw:
                    self._send_json({"error": "Missing path parameter"}, status=HTTPStatus.BAD_REQUEST)
                    return
                target = Path(raw).expanduser().resolve()
                if not target.is_file():
                    self._send_json({"error": f"File not found: {target}"}, status=HTTPStatus.NOT_FOUND)
                    return
                if target.suffix.lower() not in ALLOWED_EXTS:
                    self._send_json(
                        {"error": f"Unsupported file type: {target.suffix}"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                try:
                    size = target.stat().st_size
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(size))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    with open(target, "rb") as fh:
                        while True:
                            chunk = fh.read(1024 * 1024)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    return ThreadingHTTPServer((host, port), Handler)


def serve_browser(
    target: Path | None = None,
    *,
    gff: Path | None = None,
    fasta: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    auto_port: bool = False,
) -> None:
    """Start the local genome track browser HTTP server until interrupted."""
    initial_html: Path | None = None
    initial_gff = gff
    initial_fasta = fasta
    root_dir = Path.cwd()

    if target is not None:
        tp = Path(target).expanduser().resolve()
        if not tp.exists():
            raise FileNotFoundError(f"Target not found: {tp}")
        if tp.is_file():
            low = tp.name.lower()
            root_dir = tp.parent
            if low.endswith(".html"):
                initial_html = tp
            elif low.endswith((".gff", ".gff3", ".gtf")):
                initial_gff = tp
            elif low.endswith((".fna", ".fa", ".fasta", ".fas")):
                initial_fasta = tp
            else:
                raise ValueError(f"Unsupported target file: {tp.name}")
        elif tp.is_dir():
            root_dir = tp
            cand1 = tp / "integrated" / "defense_browser.html"
            cand2 = tp / "defense_browser.html"
            if cand1.is_file():
                initial_html = cand1
            elif cand2.is_file():
                initial_html = cand2

    server = None
    max_tries = 100 if auto_port and port > 0 else 1
    last_err: OSError | None = None
    for offset in range(max_tries):
        try:
            server = create_server(
                host=host,
                port=port + offset,
                root_dir=root_dir,
                initial_html=initial_html,
                initial_gff=initial_gff,
                initial_fasta=initial_fasta,
            )
            break
        except OSError as exc:
            last_err = exc
    if server is None:
        raise last_err if last_err is not None else RuntimeError("Failed to bind server port")
    actual_port = server.server_address[1]
    print(f"DefenseHub Track Browser running at http://{host}:{actual_port}/", flush=True)
    if initial_html:
        print(f"  Preloaded HTML: {initial_html}", flush=True)
    if initial_gff:
        print(f"  Preloaded GFF3: {initial_gff}", flush=True)
    if initial_fasta:
        print(f"  Preloaded FASTA: {initial_fasta}", flush=True)
    print(f"  Server browse root: {root_dir}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        server.server_close()
