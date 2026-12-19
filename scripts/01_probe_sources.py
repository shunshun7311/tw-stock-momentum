from __future__ import annotations
import json, re, sys
from pathlib import Path
from datetime import date
import requests

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "source_probe.json"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; TWStockResearch/0.1)"}
TIMEOUT = 30

def get_json(url, params=None):
    r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json(), r.url, r.status_code

def summarize(obj):
    if isinstance(obj, dict):
        out = {"top_level_keys": list(obj.keys())[:40]}
        for k, v in obj.items():
            if isinstance(v, list) and v:
                out["sample_list_key"] = k
                out["sample_row_count"] = len(v)
                out["sample_row_type"] = type(v[0]).__name__
                out["sample_row"] = v[0] if isinstance(v[0], (dict, list)) else str(v[0])[:300]
                break
            if isinstance(v, dict) and v:
                out.setdefault("nested_keys", {})[k] = list(v.keys())[:20]
        return out
    if isinstance(obj, list):
        return {"top_level_type": "list", "count": len(obj), "sample": obj[0] if obj else None}
    return {"top_level_type": type(obj).__name__, "sample": str(obj)[:300]}

def main():
    results = {"probe_date": date.today().isoformat(), "sources": []}
    # TWSE documented OpenAPI daily market endpoint. Date query is supplied for historical day.
    twse_url = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
    for d in ["2026-10-30", "2026-10-29"]:
        ymd = d.replace("-", "")
        try:
            obj, final_url, status = get_json(twse_url, {"date": ymd, "type": "ALLBUT0999", "response": "json"})
            results["sources"].append({"name": "TWSE MI_INDEX", "date": d, "url": final_url,
                                       "http_status": status, "response": summarize(obj)})
        except Exception as e:
            results["sources"].append({"name": "TWSE MI_INDEX", "date": d, "error": repr(e)})

    # Discover TPEx endpoint and its query parameter names from the official Swagger document.
    swagger_url = "https://www.tpex.org.tw/openapi/swagger.json"
    try:
        spec, final_url, status = get_json(swagger_url)
        paths = spec.get("paths", {})
        found = []
        for path, methods in paths.items():
            if "tpex_mainboard_daily_close_quotes" in path:
                for method, operation in methods.items():
                    params = operation.get("parameters", [])
                    found.append({"path": path, "method": method,
                                  "parameters": [{"name": p.get("name"), "in": p.get("in"),
                                                  "required": p.get("required", False),
                                                  "schema": p.get("schema", {})} for p in params]})
        results["sources"].append({"name": "TPEx OpenAPI schema", "url": final_url,
                                   "http_status": status, "daily_close_operations": found,
                                   "swagger_paths_count": len(paths)})
    except Exception as e:
        results["sources"].append({"name": "TPEx OpenAPI schema", "error": repr(e)})

    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if not results["sources"]:
        sys.exit(2)

if __name__ == "__main__":
    main()
