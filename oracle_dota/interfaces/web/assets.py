from __future__ import annotations

from pathlib import Path

_STATIC_CONTENT_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
}
_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
_STATIC_DIR = Path(__file__).resolve().parent / "static"


def load_app_html() -> str:
    return (_TEMPLATE_DIR / "app.html").read_text(encoding="utf-8")


def load_app_bundle_html() -> str:
    html = load_app_html()
    css = (_STATIC_DIR / "app.css").read_text(encoding="utf-8")
    js = (_STATIC_DIR / "app.js").read_text(encoding="utf-8")
    return (
        html.replace('  <link rel="stylesheet" href="/static/app.css">', f"  <style>\n{css}\n  </style>")
        .replace('  <script src="/static/app.js" defer></script>', f"  <script>\n{js}\n  </script>")
    )


def load_static_asset(name: str) -> tuple[bytes, str] | None:
    if "/" in name or "\\" in name or name.startswith("."):
        return None
    path = _STATIC_DIR / name
    if not path.is_file():
        return None
    content_type = _STATIC_CONTENT_TYPES.get(path.suffix, "application/octet-stream")
    return path.read_bytes(), content_type
