import sqlite3, json
from pathlib import Path
DB = Path(__file__).resolve().parents[1] / "database" / "tw_stock.db"
conn = sqlite3.connect(DB)
out = {}
for market in ("TWSE", "TPEX"):
    out[market] = conn.execute("""SELECT COUNT(*), COUNT(DISTINCT date), COUNT(DISTINCT stock_id),
      MIN(date), MAX(date), SUM(CASE WHEN close_raw IS NULL THEN 1 ELSE 0 END)
      FROM daily_prices WHERE market=?""", (market,)).fetchone()
out["duplicates"] = conn.execute("""SELECT COUNT(*) FROM (
 SELECT date,market,stock_id,COUNT(*) c FROM daily_prices
 GROUP BY date,market,stock_id HAVING c>1)""").fetchone()[0]
out["recent_rows"] = conn.execute("""SELECT date,market,COUNT(*) FROM daily_prices
 GROUP BY date,market ORDER BY date DESC,market LIMIT 10""").fetchall()
out["errors"] = conn.execute("SELECT requested_date,market,message FROM data_log WHERE status='ERROR' ORDER BY id DESC LIMIT 20").fetchall()
print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
conn.close()
