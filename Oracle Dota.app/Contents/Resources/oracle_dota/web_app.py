from __future__ import annotations

import os
import threading
import webbrowser

from .interfaces.web.assets import load_app_bundle_html
from .interfaces.web.server import APP_PAGE_HTML, create_server
from .services import runtime
from .services.matches import (
    lineups_from_match_detail as _lineups_from_match_detail,
    lineups_from_payload as _lineups_from_payload,
    live_match_payload as _live_match_payload,
    optional_text as _optional_text,
    pandascore_match_payload as _pandascore_match_payload,
    safe_int as _safe_int,
)


_load_matches = runtime.load_matches
_load_live_matches = runtime.load_live_matches
_load_pandascore_matches = runtime.load_pandascore_matches
_load_match_detail_payload = runtime.load_match_detail_payload
_export_from_payload = runtime.export_from_payload
_update_database = runtime.update_database
_source_manager = runtime.source_manager
_pro_database_from_payload = runtime.pro_database_from_payload
_client = runtime.opendota_client
_int_param = runtime.int_param


def main() -> None:
    port = int(os.environ.get("ORACLE_DOTA_PORT") or os.environ.get("PORT") or 0)
    server = create_server(port)
    host, port = server.server_address
    url = f"http://{host}:{port}/"
    if os.environ.get("ORACLE_DOTA_NO_BROWSER") != "1":
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    print(f"Oracle Dota is running at {url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


APP_HTML = load_app_bundle_html()


if __name__ == "__main__":
    main()
