from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from ...ai_analysis import AIConfig, check_ai_connection
from ...config import ConfigError
from ...opendota import OpenDotaError
from ...services import runtime
from ...services.prediction import predict_from_payload as service_predict_from_payload
from ...services.review import review_finished_match as service_review_finished_match
from .assets import load_app_html, load_static_asset


APP_PAGE_HTML = load_app_html()


class OracleWebServer(ThreadingHTTPServer):
    daemon_threads = True


class OracleRequestHandler(BaseHTTPRequestHandler):
    server_version = "OracleDota/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(APP_PAGE_HTML)
            return
        if parsed.path.startswith("/static/"):
            self._send_static(parsed.path.removeprefix("/static/"))
            return
        if parsed.path == "/api/matches":
            params = parse_qs(parsed.query)
            limit = runtime.int_param(params, "limit", 30)
            self._handle_json(lambda: {"matches": runtime.load_matches(limit)})
            return
        if parsed.path == "/api/match-detail":
            params = parse_qs(parsed.query)
            match_id = runtime.int_param(params, "match_id", 0)
            self._handle_json(lambda: runtime.load_match_detail_payload(match_id))
            return
        if parsed.path == "/api/ai-status":
            self._handle_json(lambda: check_ai_connection(AIConfig.from_sources()))
            return
        if parsed.path == "/api/database-status":
            self._handle_json(lambda: runtime.source_manager().database_status_payload())
            return
        if parsed.path == "/api/sources":
            self._handle_json(lambda: runtime.source_manager().sources_payload())
            return
        if parsed.path.startswith("/api/sources/") and parsed.path.endswith("/setup-guide"):
            source_id = parsed.path.split("/")[3]
            self._handle_json(lambda: runtime.source_manager().setup_payload(source_id))
            return
        if parsed.path == "/api/database/integrity-audit/latest":
            self._handle_json(
                lambda: runtime.source_manager().latest_integrity_audit()
                or {"status": "not_run", "message": "Аудит еще не запускался."}
            )
            return
        if parsed.path == "/api/database/source-agreement":
            self._handle_json(lambda: runtime.source_manager().source_agreement())
            return
        if parsed.path == "/api/system/collection-audit":
            self._handle_json(lambda: runtime.source_manager().collection_audit())
            return
        if parsed.path == "/api/system/live-source-probe":
            self._handle_json(lambda: runtime.source_manager().live_source_probe())
            return
        if parsed.path == "/api/database/diagnostic-report":
            params = parse_qs(parsed.query)
            fmt = (params.get("format") or ["json"])[0]
            self._handle_json(lambda: runtime.source_manager().diagnostic_report(fmt))
            return
        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/predict":
            self._handle_json(lambda: service_predict_from_payload(self._read_json()))
            return
        if parsed.path == "/api/check-ai":
            self._handle_json(lambda: check_ai_connection(AIConfig.from_sources(self._read_json().get("ai_settings"))))
            return
        if parsed.path == "/api/export":
            self._handle_json(lambda: runtime.export_from_payload(self._read_json()))
            return
        if parsed.path == "/api/post-match-review":
            self._handle_json(lambda: service_review_finished_match(self._read_json()))
            return
        if parsed.path == "/api/update-database":
            self._handle_json(lambda: runtime.update_database(self._read_json()))
            return
        if parsed.path.startswith("/api/sources/") and parsed.path.endswith("/save-key"):
            source_id = parsed.path.split("/")[3]
            self._handle_json(lambda: runtime.source_manager().save_key(source_id, self._read_json().get("value")))
            return
        if parsed.path.startswith("/api/sources/") and parsed.path.endswith("/check"):
            source_id = parsed.path.split("/")[3]
            self._handle_json(lambda: runtime.source_manager().check_source(source_id))
            return
        if parsed.path == "/api/sources/check-all":
            self._handle_json(lambda: runtime.source_manager().check_all())
            return
        if parsed.path == "/api/database/test-collection":
            payload = self._read_json()
            self._handle_json(lambda: runtime.source_manager().test_collection(runtime.safe_int(payload.get("limit"), 20)))
            return
        if parsed.path == "/api/database/integrity-audit":
            self._handle_json(lambda: runtime.source_manager().integrity_audit())
            return
        if parsed.path == "/api/database/enrich":
            payload = self._read_json()
            self._handle_json(lambda: runtime.source_manager().enrich_database(runtime.safe_int(payload.get("limit"), 0) or None))
            return
        if parsed.path == "/api/system/self-test":
            self._handle_json(lambda: runtime.source_manager().self_test())
            return
        if parsed.path == "/api/system/collection-audit":
            self._handle_json(lambda: runtime.source_manager().collection_audit())
            return
        if parsed.path == "/api/system/live-source-probe":
            self._handle_json(lambda: runtime.source_manager().live_source_probe())
            return
        self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _handle_json(self, handler: Any) -> None:
        try:
            payload = handler()
        except (OpenDotaError, ConfigError, OSError, ValueError) as exc:
            self._send_json({"error": str(exc)}, status=400)
            return
        except Exception as exc:
            self._send_json({"error": f"Unexpected error: {exc}"}, status=500)
            return
        self._send_json(payload)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length).decode("utf-8")
        payload = json.loads(raw or "{}")
        if not isinstance(payload, dict):
            raise ValueError("Expected JSON object.")
        return payload

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, name: str) -> None:
        asset = load_static_asset(name)
        if asset is None:
            self._send_json({"error": "Static asset not found"}, status=404)
            return
        body, content_type = asset
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def create_server(port: int) -> OracleWebServer:
    return OracleWebServer(("127.0.0.1", port), OracleRequestHandler)
