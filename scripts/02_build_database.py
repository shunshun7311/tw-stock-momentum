from __future__ import annotations
import argparse, json, sqlite3, time, re, sys
from datetime import date, datetime, timedelta
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "database" / "tw_stock.db"
LOG_DIR = ROOT / "logs"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; TWStockResearch/0.1)"}
TIMEOUT = 35

def init_db(conn):
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS daily_prices (
      date TEXT NOT NULL, market TEXT NOT NULL, stock_id TEXT NOT NULL,
      stock_name TEXT, open_raw REAL, high_raw REAL, low_raw REAL, close_raw REAL,
      volume INTEGER, turnover INTEGER, transactions INTEGER, change_raw REAL,
      source TEXT NOT NULL, fetched_at TEXT NOT NULL,
      PRIMARY KEY(date, market, stock_id)
    );
    CREATE TABLE IF NOT EXISTS index_prices (
      date TEXT NOT NULL, index_id TEXT NOT NULL, close REAL,
      source TEXT NOT NULL, fetched_at TEXT NOT NULL,
      PRIMARY KEY(date, index_id)
    );
    CREATE TABLE IF NOT EXISTS data_log (
      id INTEGER PRIMARY KEY AUTOINCREMENT, requested_date TEXT, market TEXT,
      source TEXT, status TEXT, row_count INTEGER, message TEXT, logged_at TEXT
    );
    CREATE TABLE IF NOT EXISTS source_schema (
      id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, endpoint TEXT,
      observed_keys TEXT, observed_at TEXT
    );
    """)
    conn.commit()

def num(v):
    if v is None: return None
    s = str(v).strip().replace(",", "").replace("--", "")
    if s in ("", "-", "X", "除息", "除權"): return None
    try: return float(s)
    except ValueError: return None

def strip_html(v):
    if v is None: return ""
    return re.sub(r"<[^>]+>", "", str(v)).strip()

def get_json_with_retry(session, url, params=None, retries=3, backoff=2.0):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
            r.raise_for_status()
            return r.json(), r.url
        except (requests.RequestException, ValueError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(backoff * attempt)
    raise last_err

def normalize_date_str(v):
    """將常見西元或民國日期字串轉成 YYYY-MM-DD，無法辨識則回傳 None。"""
    if v is None:
        return None
    s = str(v).strip()
    m = re.fullmatch(r"(\d{4})[-/]?(\d{2})[-/]?(\d{2})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.fullmatch(r"(\d{2,3})[-/](\d{2})[-/](\d{2})", s)
    if m:
        return f"{int(m.group(1)) + 1911:04d}-{m.group(2)}-{m.group(3)}"
    m = re.fullmatch(r"(\d{3})(\d{2})(\d{2})", s)
    if m:
        return f"{int(m.group(1)) + 1911:04d}-{m.group(2)}-{m.group(3)}"
    return None

def parse_twse_tables(obj):
    stat = str(obj.get("stat", ""))
    if any(k in stat for k in ("查無資料", "沒有符合條件的資料", "很抱歉")):
        return [], [], []
    tables = obj.get("tables", [])
    parsed_rows = None
    row_fields = []
    index_rows = []
    for t in tables:
        fields = t.get("fields", [])
        rows = t.get("data", [])
        joined = "".join(fields)
        # 解析指數表（例如發行量加權股價指數）
        if "指數" in joined and "收盤指數" in joined:
            idx = {name: i for i, name in enumerate(fields)}
            name_col = next((i for n, i in idx.items() if "指數" in n and "收盤" not in n), None)
            close_col = idx.get("收盤指數")
            if name_col is not None and close_col is not None:
                for row in rows:
                    iname = str(row[name_col]).strip()
                    if iname == "發行量加權股價指數":
                        val = num(row[close_col])
                        if val is not None:
                            index_rows.append({"index_id": "TAIEX", "close": val})
        # Require the table with all individual daily trading rows.
        if ("證券代號" in joined and "收盤價" in joined and "成交金額" in joined):
            idx = {name: i for i, name in enumerate(fields)}
            def pick(row, *names):
                for n in names:
                    if n in idx: return row[idx[n]]
                return None
            parsed = []
            for row in rows:
                sid = str(pick(row, "證券代號")).strip()
                if not sid or not sid[0].isdigit(): continue
                sign = strip_html(pick(row, "漲跌(+/-)", "漲跌"))
                chg = num(pick(row, "漲跌價差"))
                if chg is not None:
                    if "-" in sign:
                        chg = -abs(chg)
                    elif "+" in sign:
                        chg = abs(chg)
                    elif "X" in sign.upper():
                        chg = None
                parsed.append({
                    "stock_id": sid, "stock_name": pick(row, "證券名稱"),
                    "volume": num(pick(row, "成交股數")), "turnover": num(pick(row, "成交金額")),
                    "open_raw": num(pick(row, "開盤價")), "high_raw": num(pick(row, "最高價")),
                    "low_raw": num(pick(row, "最低價")), "close_raw": num(pick(row, "收盤價")),
                    "change_raw": chg, "transactions": num(pick(row, "成交筆數"))
                })
            parsed_rows = parsed
            row_fields = fields
    if parsed_rows is not None:
        return parsed_rows, row_fields, index_rows
    raise ValueError(f"TWSE MI_INDEX 回應中找不到含證券代號/成交金額/收盤價的行情表（stat={stat}）；請檢查官方 API schema。")

def is_tpex_warrant(sid):
    """排除上櫃權證／牛熊證（6 碼以上且非 00 開頭的 ETF），與 TWSE ALLBUT0999 口徑一致。"""
    return len(sid) >= 6 and not sid.startswith("00")

def parse_tpex_daily_quotes(obj, expected_date):
    stat = str(obj.get("stat", "")).lower()
    if stat and stat not in ("ok", ""):
        if any(k in stat for k in ("查無資料", "沒有符合條件", "nodata", "no data")):
            return [], []
    obs_date = normalize_date_str(obj.get("date"))
    if obs_date and obs_date != expected_date:
        raise RuntimeError(f"TPEx 回傳資料日期 ({obs_date}) 與請求日期 ({expected_date}) 不符，停止寫入以避免資料污染。")
    tables = obj.get("tables", [])
    for t in tables:
        fields = t.get("fields", [])
        rows = t.get("data", [])
        joined = "".join(fields)
        if "代號" in joined and "收盤" in joined and "成交金額" in joined:
            if not rows:
                return [], fields
            idx = {name: i for i, name in enumerate(fields)}
            def pick(row, *names):
                for n in names:
                    if n in idx: return row[idx[n]]
                return None
            parsed = []
            for row in rows:
                sid = str(pick(row, "代號", "證券代號", "股票代號")).strip()
                if not sid or not sid[0].isdigit():
                    continue
                if is_tpex_warrant(sid):
                    continue
                parsed.append({
                    "stock_id": sid,
                    "stock_name": str(pick(row, "名稱", "證券名稱", "股票名稱") or "").strip(),
                    "open_raw": num(pick(row, "開盤", "開盤價")),
                    "high_raw": num(pick(row, "最高", "最高價")),
                    "low_raw": num(pick(row, "最低", "最低價")),
                    "close_raw": num(pick(row, "收盤", "收盤價")),
                    "change_raw": num(pick(row, "漲跌", "漲跌價差")),
                    "volume": num(pick(row, "成交股數", "成交量")),
                    "turnover": num(pick(row, "成交金額(元)", "成交金額", "成交值")),
                    "transactions": num(pick(row, "成交筆數")),
                })
            return parsed, fields
    raise ValueError(f"TPEx dailyQuotes 回應中找不到含代號/收盤/成交金額的行情表（stat={stat}）。")

def parse_tpex_otc_index(obj, expected_date):
    obs_date = normalize_date_str(obj.get("date"))
    if obs_date and obs_date != expected_date:
        return []
    for t in obj.get("tables", []):
        fields = t.get("fields", [])
        rows = t.get("data", [])
        if "類股名稱" in fields and "收市" in fields:
            name_col = fields.index("類股名稱")
            close_col = fields.index("收市")
            for row in rows:
                if str(row[name_col]).strip() == "櫃買指數":
                    val = num(row[close_col])
                    if val is not None:
                        return [{"index_id": "OTC", "close": val}]
    return []

def log(conn, d, market, source, status, n, msg):
    conn.execute("INSERT INTO data_log(requested_date,market,source,status,row_count,message,logged_at) VALUES(?,?,?,?,?,?,?)",
                 (d, market, source, status, n, msg, datetime.now().isoformat(timespec="seconds")))
    conn.commit()

def already_done(conn, d, market):
    row = conn.execute(
        "SELECT 1 FROM data_log WHERE requested_date=? AND market=? AND status IN ('OK','NO_DATA') LIMIT 1",
        (d, market),
    ).fetchone()
    return row is not None

def store_rows(conn, d, market, source, rows, keys, index_rows=None):
    now = datetime.now().isoformat(timespec="seconds")
    keys_json = json.dumps(keys, ensure_ascii=False)
    exists = conn.execute(
        "SELECT 1 FROM source_schema WHERE source=? AND observed_keys=? LIMIT 1",
        (market, keys_json),
    ).fetchone()
    if not exists:
        conn.execute("INSERT INTO source_schema(source,endpoint,observed_keys,observed_at) VALUES(?,?,?,?)",
                     (market, source, keys_json, now))
    for x in rows:
        conn.execute("""INSERT OR REPLACE INTO daily_prices
          (date,market,stock_id,stock_name,open_raw,high_raw,low_raw,close_raw,volume,turnover,transactions,change_raw,source,fetched_at)
          VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
          (d, market, x["stock_id"], x.get("stock_name"), x.get("open_raw"), x.get("high_raw"),
           x.get("low_raw"), x.get("close_raw"), int(x["volume"]) if x.get("volume") is not None else None,
           int(x["turnover"]) if x.get("turnover") is not None else None,
           int(x["transactions"]) if x.get("transactions") is not None else None,
           x.get("change_raw"), source, now))
    for idx in (index_rows or []):
        conn.execute("""INSERT OR REPLACE INTO index_prices
          (date,index_id,close,source,fetched_at) VALUES(?,?,?,?,?)""",
          (d, idx["index_id"], idx["close"], source, now))
    conn.commit()

def fetch_twse(session, d):
    url = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
    params = {"date": d.replace("-", ""), "type": "ALLBUT0999", "response": "json"}
    obj, final_url = get_json_with_retry(session, url, params=params)
    rows, fields, index_rows = parse_twse_tables(obj)
    return rows, fields, index_rows, final_url

TPEX_QUOTES_URL = "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes"
TPEX_INDEX_URL = "https://www.tpex.org.tw/www/zh-tw/indexInfo/sectinx"

def fetch_tpex(session, d):
    d_slash = d.replace("-", "/")
    obj, final_url = get_json_with_retry(session, TPEX_QUOTES_URL, params={"date": d_slash, "response": "json"})
    rows, keys = parse_tpex_daily_quotes(obj, d)
    index_rows = []
    if rows:
        idx_obj, _ = get_json_with_retry(session, TPEX_INDEX_URL, params={"date": d_slash, "response": "json"})
        index_rows = parse_tpex_otc_index(idx_obj, d)
    return rows, keys, index_rows, final_url

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-11-02")
    ap.add_argument("--end", default="2026-11-02")
    ap.add_argument("--delay", type=float, default=3.0, help="每次請求間隔秒數（建議 3~5 秒避免遭限流）")
    ap.add_argument("--limit-days", type=int, default=0, help="測試用；0代表全期間")
    ap.add_argument("--markets", default="TWSE,TPEX", help="要抓取的市場，逗號分隔（例如 TWSE 或 TWSE,TPEX）")
    ap.add_argument("--force", action="store_true", help="忽略 data_log 紀錄，強制重新抓取已完成的日期")
    args = ap.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if end < start: raise SystemExit("--end 不可早於 --start")
    markets = [m.strip().upper() for m in args.markets.split(",") if m.strip()]
    DB.parent.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)
    init_db(conn)
    session = requests.Session()
    dates = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5: dates.append(cur.isoformat())
        cur += timedelta(days=1)
    if args.limit_days: dates = dates[:args.limit_days]
    errors = []
    skipped = 0
    processed = 0
    for i, d in enumerate(dates, 1):
        did_request = False
        for market in markets:
            if not args.force and already_done(conn, d, market):
                skipped += 1
                continue
            did_request = True
            try:
                if market == "TWSE":
                    rows, keys, index_rows, url = fetch_twse(session, d); source = url
                elif market == "TPEX":
                    rows, keys, index_rows, url = fetch_tpex(session, d); source = url
                else:
                    raise ValueError(f"不支援的市場代碼：{market}")
                if rows or index_rows:
                    store_rows(conn, d, market, source, rows, keys, index_rows=index_rows)
                log(conn, d, market, source, "OK" if rows else "NO_DATA", len(rows), "")
            except Exception as e:
                msg = repr(e)
                errors.append({"date": d, "market": market, "error": msg})
                log(conn, d, market, market, "ERROR", 0, msg)
                # Do not continue a full backfill when endpoint/schema is not validated.
                print(f"[STOP] {d} {market}: {msg}")
                if i == 1 or market == "TPEX":
                    break
        processed = i
        if errors: break
        if i % 20 == 0: print(f"{i}/{len(dates)} dates processed (skipped={skipped})")
        if did_request:
            time.sleep(args.delay)
    report = {"start": args.start, "end": args.end, "markets": markets,
              "candidate_weekdays": len(dates), "processed_dates": processed,
              "skipped_market_days": skipped, "errors": errors,
              "db_path": str(DB), "tpex_endpoint": TPEX_QUOTES_URL if "TPEX" in markets else None}
    (LOG_DIR / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    conn.close()

if __name__ == "__main__":
    main()
