from __future__ import annotations
import json
import math
import re
import sqlite3
from datetime import datetime
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "database" / "tw_stock.db"
OUT_DIR = ROOT / "docs"
OUT_HTML = OUT_DIR / "index.html"
OUT_MANIFEST = OUT_DIR / "manifest.json"


def is_common_stock(sid: str) -> bool:
    """判斷是否為一般普通股（4 碼純數字且不以 0 開頭）。"""
    return bool(re.fullmatch(r"[1-9]\d{3}", str(sid).strip()))


def safe_round(v, n=2):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    return round(float(v), n)


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    return rsi.where(avg_loss != 0, 100.0)


def load_data():
    if not DB.exists():
        raise FileNotFoundError(f"找不到資料庫：{DB}，請先執行 scripts/02_build_database.py")
    conn = sqlite3.connect(DB)
    df = pd.read_sql_query(
        """
        SELECT date, market, stock_id, stock_name,
               open_raw, high_raw, low_raw, close_raw,
               volume, turnover, transactions, change_raw
        FROM daily_prices
        ORDER BY stock_id, market, date
        """,
        conn,
    )
    idx_df = pd.read_sql_query(
        "SELECT date, index_id, close FROM index_prices ORDER BY date",
        conn,
    )
    conn.close()
    return df, idx_df


def build_payload(df: pd.DataFrame, idx_df: pd.DataFrame) -> dict:
    if df.empty:
        raise ValueError("daily_prices 資料表為空，無法產生儀表板。")

    df["is_common"] = df["stock_id"].map(is_common_stock)
    df["turnover"] = df["turnover"].fillna(0).astype(float)
    df["volume"] = df["volume"].fillna(0).astype(float)
    df["close_raw"] = pd.to_numeric(df["close_raw"], errors="coerce")
    df["change_raw"] = pd.to_numeric(df["change_raw"], errors="coerce")

    dates = sorted(df["date"].unique().tolist())
    latest_date = dates[-1]

    # 指數表整理
    idx_pivot = idx_df.pivot(index="date", columns="index_id", values="close") if not idx_df.empty else pd.DataFrame()
    taiex_series = idx_pivot["TAIEX"].reindex(dates) if "TAIEX" in idx_pivot.columns else pd.Series(index=dates, dtype=float)
    otc_series = idx_pivot["OTC"].reindex(dates) if "OTC" in idx_pivot.columns else pd.Series(index=dates, dtype=float)

    # 計算大盤 20 日報酬率供相對強度 (RS) 使用
    taiex_ret20 = None
    otc_ret20 = None
    if len(dates) >= 21:
        t_valid = taiex_series.dropna()
        if len(t_valid) >= 21:
            taiex_ret20 = (t_valid.iloc[-1] / t_valid.iloc[-21] - 1) * 100
        o_valid = otc_series.dropna()
        if len(o_valid) >= 21:
            otc_ret20 = (o_valid.iloc[-1] / o_valid.iloc[-21] - 1) * 100

    # 逐檔計算均線、均量、動能與 RSI
    df = df.sort_values(["market", "stock_id", "date"]).reset_index(drop=True)
    grp = df.groupby(["market", "stock_id"], sort=False)

    df["prev_close"] = grp["close_raw"].shift(1)
    df["ma5"] = grp["close_raw"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    df["ma20"] = grp["close_raw"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    df["ma60"] = grp["close_raw"].transform(lambda s: s.rolling(60, min_periods=40).mean())
    df["high20"] = grp["close_raw"].transform(lambda s: s.rolling(20, min_periods=15).max())
    df["low20"] = grp["close_raw"].transform(lambda s: s.rolling(20, min_periods=15).min())
    df["turn_ma5"] = grp["turnover"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    df["turn_ma20"] = grp["turnover"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    df["ret5"] = grp["close_raw"].transform(lambda s: (s / s.shift(5) - 1) * 100)
    df["ret20"] = grp["close_raw"].transform(lambda s: (s / s.shift(20) - 1) * 100)
    df["ret60"] = grp["close_raw"].transform(lambda s: (s / s.shift(60) - 1) * 100)
    df["rsi14"] = grp["close_raw"].transform(lambda s: compute_rsi(s, 14))

    # 計算每日漲跌幅（優先用 change_raw / (close_raw - change_raw)，無則用 prev_close）
    base_price = (df["close_raw"] - df["change_raw"]).where(df["change_raw"].notna(), df["prev_close"])
    df["pct_chg"] = ((df["close_raw"] - base_price) / base_price.replace(0, float("nan"))) * 100
    df["vol_ratio"] = df["turnover"] / df["turn_ma20"].replace(0, float("nan"))
    df["bias20"] = (df["close_raw"] / df["ma20"].replace(0, float("nan")) - 1) * 100
    df["above_ma20"] = df["close_raw"].notna() & df["ma20"].notna() & (df["close_raw"] > df["ma20"])
    df["above_ma60"] = df["close_raw"].notna() & df["ma60"].notna() & (df["close_raw"] > df["ma60"])
    df["is_high20"] = df["close_raw"].notna() & df["high20"].notna() & (df["close_raw"] >= df["high20"])
    df["is_low20"] = df["close_raw"].notna() & df["low20"].notna() & (df["close_raw"] <= df["low20"])
    df["bull_align"] = (
        df["close_raw"].notna()
        & df["ma5"].notna()
        & df["ma20"].notna()
        & df["ma60"].notna()
        & (df["close_raw"] > df["ma5"])
        & (df["ma5"] > df["ma20"])
        & (df["ma20"] > df["ma60"])
    )

    # 每日市場量能與廣度時間序列
    market_daily = []
    adl_cum = 0
    for d in dates:
        sub = df[df["date"] == d]
        twse_turn = sub.loc[sub["market"] == "TWSE", "turnover"].sum() / 1e8
        tpex_turn = sub.loc[sub["market"] == "TPEX", "turnover"].sum() / 1e8
        total_turn = twse_turn + tpex_turn

        # 廣度指標以普通股為主（避免大量債券 ETF 稀釋股市動能）
        common = sub[sub["is_common"]]
        up_cnt = int((common["change_raw"] > 0).sum())
        down_cnt = int((common["change_raw"] < 0).sum())
        flat_cnt = int((common["change_raw"] == 0).sum())
        adl_cum += up_cnt - down_cnt

        valid_ma20 = int(common["ma20"].notna().sum())
        pct_ma20 = (common["above_ma20"].sum() / valid_ma20 * 100) if valid_ma20 else None
        valid_ma60 = int(common["ma60"].notna().sum())
        pct_ma60 = (common["above_ma60"].sum() / valid_ma60 * 100) if valid_ma60 else None

        hi20_cnt = int(common["is_high20"].sum())
        lo20_cnt = int(common["is_low20"].sum())

        market_daily.append(
            {
                "date": d,
                "twse_turn": safe_round(twse_turn, 2),
                "tpex_turn": safe_round(tpex_turn, 2),
                "total_turn": safe_round(total_turn, 2),
                "taiex": safe_round(taiex_series.get(d), 2),
                "otc": safe_round(otc_series.get(d), 2),
                "up": up_cnt,
                "down": down_cnt,
                "flat": flat_cnt,
                "adl": adl_cum,
                "pct_ma20": safe_round(pct_ma20, 1),
                "pct_ma60": safe_round(pct_ma60, 1),
                "hi20": hi20_cnt,
                "lo20": lo20_cnt,
            }
        )

    # 加上大盤 5日 / 20日均量
    md_df = pd.DataFrame(market_daily)
    md_df["turn_ma5"] = md_df["total_turn"].rolling(5, min_periods=1).mean()
    md_df["turn_ma20"] = md_df["total_turn"].rolling(20, min_periods=5).mean()
    for i, row in md_df.iterrows():
        market_daily[i]["turn_ma5"] = safe_round(row["turn_ma5"], 2)
        market_daily[i]["turn_ma20"] = safe_round(row["turn_ma20"], 2)

    # 最新交易日個股清單
    latest = df[df["date"] == latest_date].copy()
    stocks = []
    for _, r in latest.iterrows():
        bench_ret20 = taiex_ret20 if r["market"] == "TWSE" else otc_ret20
        rs20 = (r["ret20"] - bench_ret20) if (pd.notna(r["ret20"]) and bench_ret20 is not None) else None

        tags = []
        if pd.notna(r["vol_ratio"]) and r["vol_ratio"] >= 2.0 and pd.notna(r["pct_chg"]) and r["pct_chg"] > 0:
            tags.append("爆量上攻")
        elif pd.notna(r["vol_ratio"]) and r["vol_ratio"] >= 1.5 and pd.notna(r["pct_chg"]) and r["pct_chg"] > 0:
            tags.append("價漲量增")
        elif pd.notna(r["vol_ratio"]) and r["vol_ratio"] >= 2.0 and pd.notna(r["pct_chg"]) and r["pct_chg"] < 0:
            tags.append("爆量下殺")
        if bool(r["is_high20"]):
            tags.append("創20日高")
        if bool(r["bull_align"]):
            tags.append("均線多頭")

        stocks.append(
            {
                "id": r["stock_id"],
                "name": r["stock_name"] or "",
                "mkt": r["market"],
                "common": bool(r["is_common"]),
                "close": safe_round(r["close_raw"], 2),
                "chg": safe_round(r["change_raw"], 2),
                "pct": safe_round(r["pct_chg"], 2),
                "turn": safe_round(r["turnover"] / 1e8, 2),
                "turn20": safe_round((r["turn_ma20"] / 1e8) if pd.notna(r["turn_ma20"]) else None, 2),
                "vratio": safe_round(r["vol_ratio"], 2),
                "ret5": safe_round(r["ret5"], 2),
                "ret20": safe_round(r["ret20"], 2),
                "ret60": safe_round(r["ret60"], 2),
                "rs20": safe_round(rs20, 2),
                "rsi14": safe_round(r["rsi14"], 1),
                "bias20": safe_round(r["bias20"], 2),
                "bull": bool(r["bull_align"]),
                "hi20": bool(r["is_high20"]),
                "tags": tags,
            }
        )

    # 為前 220 檔最受矚目的個股建立近 60 日走勢快取（成交額前 120 + 量比前 50 + 20日動能前 50）
    top_ids = set()
    by_turn = sorted(stocks, key=lambda x: x["turn"] or 0, reverse=True)
    top_ids.update((x["mkt"], x["id"]) for x in by_turn[:120])
    by_vr = sorted([x for x in stocks if (x["turn"] or 0) >= 0.5], key=lambda x: x["vratio"] or 0, reverse=True)
    top_ids.update((x["mkt"], x["id"]) for x in by_vr[:50])
    by_mom = sorted([x for x in stocks if (x["turn"] or 0) >= 0.5], key=lambda x: x["ret20"] or -999, reverse=True)
    top_ids.update((x["mkt"], x["id"]) for x in by_mom[:50])

    hist_dates = dates[-60:]
    hist_df = df[df["date"].isin(hist_dates)]
    series_map = {}
    for (mkt, sid), sub in hist_df.groupby(["market", "stock_id"]):
        if (mkt, sid) not in top_ids:
            continue
        sub_idx = sub.set_index("date").reindex(hist_dates)
        series_map[f"{mkt}:{sid}"] = {
            "c": [safe_round(v, 2) for v in sub_idx["close_raw"]],
            "m20": [safe_round(v, 2) for v in sub_idx["ma20"]],
            "t": [safe_round(v / 1e8, 2) if pd.notna(v) else 0 for v in sub_idx["turnover"]],
        }

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "latest_date": latest_date,
        "date_range": [dates[0], dates[-1]],
        "trading_days": len(dates),
        "market_daily": market_daily,
        "stocks": stocks,
        "hist_dates": hist_dates,
        "series": series_map,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
<meta name="apple-mobile-web-app-title" content="台股動能雷達" />
<link rel="manifest" href="manifest.json" />
<title>台股動能與成交量儀表板</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #0b1220;
    --panel: #131c2e;
    --panel2: #1a2640;
    --border: #253453;
    --text: #e6edf7;
    --muted: #8ea1c0;
    --up: #ef4444;     /* 台股習慣：紅漲 */
    --down: #22c55e;   /* 台股習慣：綠跌 */
    --accent: #38bdf8;
    --gold: #f59e0b;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro TC", "Noto Sans TC", "Microsoft JhengHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    padding: env(safe-area-inset-top) 14px calc(24px + env(safe-area-inset-bottom)) 14px;
  }
  .container { max-width: 1280px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 10px; padding: 14px 0 12px; border-bottom: 1px solid var(--border);
  }
  h1 { margin: 0; font-size: 22px; font-weight: 700; letter-spacing: 0.5px; }
  .meta { font-size: 13px; color: var(--muted); }
  .pill {
    display: inline-block; padding: 3px 9px; border-radius: 999px;
    background: var(--panel2); border: 1px solid var(--border); font-size: 12px; color: var(--accent);
  }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px; margin: 16px 0;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 14px 16px;
  }
  .kpi-label { font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  .kpi-val { font-size: 24px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .up { color: var(--up); }
  .down { color: var(--down); }
  .charts-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 14px; margin-bottom: 16px;
  }
  .chart-card h2 {
    margin: 0 0 10px; font-size: 15px; font-weight: 600; color: var(--text);
    display: flex; justify-content: space-between; align-items: center;
  }
  .chart-wrap { position: relative; height: 240px; }
  .toolbar {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px;
  }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  .tab-btn {
    border: 1px solid var(--border); background: var(--panel); color: var(--text);
    padding: 10px 14px; border-radius: 10px; font-size: 14px; font-weight: 600;
    cursor: pointer; transition: 0.15s;
  }
  .tab-btn.active { background: var(--accent); color: #08101e; border-color: var(--accent); }
  input[type="search"], select {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; font-size: 14px; outline: none;
  }
  input[type="search"] { min-width: 180px; flex: 1; }
  label.chk {
    display: inline-flex; align-items: center; gap: 6px; font-size: 13px; color: var(--text);
    background: var(--panel2); border: 1px solid var(--border); padding: 9px 12px; border-radius: 10px;
    cursor: pointer; user-select: none;
  }
  .table-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; border-radius: 12px; border: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 14px; font-variant-numeric: tabular-nums; }
  th, td { padding: 11px 10px; text-align: right; border-bottom: 1px solid #1d2a44; white-space: nowrap; }
  th { background: var(--panel2); color: var(--muted); font-weight: 600; position: sticky; top: 0; cursor: pointer; user-select: none; }
  th:first-child, td:first-child { text-align: left; position: sticky; left: 0; background: var(--panel); z-index: 1; }
  th:first-child { background: var(--panel2); z-index: 2; }
  tbody tr { cursor: pointer; }
  tbody tr:hover td { background: #192742; }
  .tag {
    display: inline-block; font-size: 11px; padding: 2px 6px; border-radius: 6px;
    margin-left: 4px; background: #223456; color: #bae6fd;
  }
  .tag.hot { background: rgba(239, 68, 68, 0.22); color: #fca5a5; }
  .tag.gold { background: rgba(245, 158, 11, 0.22); color: #fcd34d; }
  .mkt-badge {
    font-size: 11px; padding: 1px 5px; border-radius: 4px; margin-right: 4px;
    background: #1e293b; color: var(--muted);
  }
  .notice {
    margin-top: 14px; font-size: 12px; color: var(--muted); line-height: 1.6;
  }
  /* Modal for individual stock chart */
  .modal-bg {
    display: none; position: fixed; inset: 0; background: rgba(4, 9, 18, 0.78);
    z-index: 50; align-items: center; justify-content: center; padding: 16px;
  }
  .modal-bg.open { display: flex; }
  .modal {
    width: min(760px, 100%); background: var(--panel); border: 1px solid var(--border);
    border-radius: 16px; padding: 18px; max-height: 90vh; overflow-y: auto;
  }
  .modal-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
  .close-btn {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 8px 14px; font-size: 14px; cursor: pointer;
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>📈 台股動能與成交量雷達</h1>
      <div class="meta" id="metaLine">載入中...</div>
    </div>
    <div>
      <span class="pill" id="rangePill"></span>
    </div>
  </header>

  <section class="kpi-grid" id="kpiGrid"></section>

  <section class="charts-grid">
    <div class="card chart-card">
      <h2>大盤成交金額與 20 日均量（億元）<span class="meta">上市 + 上櫃</span></h2>
      <div class="chart-wrap"><canvas id="turnChart"></canvas></div>
    </div>
    <div class="card chart-card">
      <h2>市場廣度動能（普通股站上均線比例 %）<span class="meta">20MA / 60MA</span></h2>
      <div class="chart-wrap"><canvas id="breadthChart"></canvas></div>
    </div>
    <div class="card chart-card">
      <h2>加權指數（TAIEX）與櫃買指數（OTC）<span class="meta">收盤走勢</span></h2>
      <div class="chart-wrap"><canvas id="indexChart"></canvas></div>
    </div>
    <div class="card chart-card">
      <h2>騰落線（ADL）與每日漲跌家數差<span class="meta">普通股廣度</span></h2>
      <div class="chart-wrap"><canvas id="adlChart"></canvas></div>
    </div>
  </section>

  <section class="card">
    <div class="tabs" id="tabs">
      <button class="tab-btn active" data-tab="surge">🔥 爆量強勢股</button>
      <button class="tab-btn" data-tab="momentum">🚀 波段動能王</button>
      <button class="tab-btn" data-tab="turnover">💰 資金焦點</button>
      <button class="tab-btn" data-tab="all">🔎 全市場篩選</button>
    </div>
    <div class="toolbar">
      <input type="search" id="searchBox" placeholder="搜尋代號或股名（例：2330、台積電）" />
      <select id="mktFilter">
        <option value="ALL">上市 + 上櫃</option>
        <option value="TWSE">僅上市 (TWSE)</option>
        <option value="TPEX">僅上櫃 (TPEX)</option>
      </select>
      <select id="minTurn">
        <option value="0">成交額不限</option>
        <option value="0.5" selected>成交額 ≥ 0.5 億</option>
        <option value="1">成交額 ≥ 1 億</option>
        <option value="5">成交額 ≥ 5 億</option>
        <option value="10">成交額 ≥ 10 億</option>
      </select>
      <label class="chk"><input type="checkbox" id="commonOnly" checked /> 僅普通股</label>
      <label class="chk"><input type="checkbox" id="bullOnly" /> 僅均線多頭</label>
    </div>
    <div class="meta" style="margin-bottom:8px;" id="countLine"></div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th data-sort="id">股票</th>
            <th data-sort="close">收盤</th>
            <th data-sort="pct">漲跌幅</th>
            <th data-sort="turn">成交額(億)</th>
            <th data-sort="vratio">量比(vs20日)</th>
            <th data-sort="ret5">5日%</th>
            <th data-sort="ret20">20日%</th>
            <th data-sort="rs20">相對大盤RS</th>
            <th data-sort="rsi14">RSI14</th>
            <th data-sort="bias20">20MA乖離</th>
          </tr>
        </thead>
        <tbody id="tbody"></tbody>
      </table>
    </div>
    <div class="notice">
      註：本頁採用官方盤後原始收盤價（<code>close_raw</code>）計算，尚未還原除權息因子；點選表格欄位標題可排序，點選熱門個股列可展開近 60 日價量走勢圖。在 iPad Safari 點「分享 → 加入主畫面」即可像 App 一樣全螢幕檢視。
    </div>
  </section>
</div>

<div class="modal-bg" id="modalBg">
  <div class="modal">
    <div class="modal-head">
      <div>
        <h2 style="margin:0;font-size:18px;" id="modalTitle"></h2>
        <div class="meta" id="modalSub"></div>
      </div>
      <button class="close-btn" id="closeModal">關閉</button>
    </div>
    <div class="chart-wrap" style="height:300px;"><canvas id="stockChart"></canvas></div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;

const fmt = (v, suffix = "") => (v === null || v === undefined ? "—" : `${v}${suffix}`);
const fmtSigned = (v, suffix = "") => (v === null || v === undefined ? "—" : `${v > 0 ? "+" : ""}${v}${suffix}`);
const cls = (v) => (v > 0 ? "up" : v < 0 ? "down" : "");

document.getElementById("metaLine").textContent = `最新交易日：${DATA.latest_date} ｜ 產生時間：${DATA.generated_at}`;
document.getElementById("rangePill").textContent = `${DATA.date_range[0]} ~ ${DATA.date_range[1]}（${DATA.trading_days} 交易日）`;

const md = DATA.market_daily;
const last = md[md.length - 1];
const prev = md.length > 1 ? md[md.length - 2] : last;
const turnRatio = last.turn_ma20 ? (last.total_turn / last.turn_ma20).toFixed(2) : "—";
const taiexDiff = (last.taiex && prev.taiex) ? (last.taiex - prev.taiex).toFixed(2) : null;
const otcDiff = (last.otc && prev.otc) ? (last.otc - prev.otc).toFixed(2) : null;

const kpis = [
  { label: "加權指數 (TAIEX)", val: fmt(last.taiex), sub: taiexDiff !== null ? `較前日 ${fmtSigned(Number(taiexDiff))}` : "", c: cls(Number(taiexDiff)) },
  { label: "櫃買指數 (OTC)", val: fmt(last.otc), sub: otcDiff !== null ? `較前日 ${fmtSigned(Number(otcDiff))}` : "", c: cls(Number(otcDiff)) },
  { label: "全市場總成交額", val: `${last.total_turn} 億`, sub: `上市 ${last.twse_turn} / 上櫃 ${last.tpex_turn} ｜ 量比 ${turnRatio}x`, c: "" },
  { label: "普通股漲跌家數", val: `${last.up} / ${last.down}`, sub: `平盤 ${last.flat} ｜ 差值 ${fmtSigned(last.up - last.down)}`, c: cls(last.up - last.down) },
  { label: "站上 20MA 比例", val: fmt(last.pct_ma20, "%"), sub: `站上 60MA：${fmt(last.pct_ma60, "%")}`, c: "" },
  { label: "創 20 日新高 / 新低", val: `${last.hi20} / ${last.lo20}`, sub: "普通股突破 vs 破底家數", c: cls(last.hi20 - last.lo20) },
];
document.getElementById("kpiGrid").innerHTML = kpis.map(k => `
  <div class="card">
    <div class="kpi-label">${k.label}</div>
    <div class="kpi-val ${k.c}">${k.val}</div>
    <div class="kpi-sub">${k.sub}</div>
  </div>
`).join("");

const labels = md.map(x => x.date.slice(5));
const baseOpts = {
  responsive: true, maintainAspectRatio: false,
  interaction: { mode: "index", intersect: false },
  plugins: { legend: { labels: { color: "#cbd5e1", boxWidth: 12, font: { size: 11 } } } },
  scales: {
    x: { ticks: { color: "#8ea1c0", maxTicksLimit: 8 }, grid: { color: "rgba(255,255,255,0.05)" } },
    y: { ticks: { color: "#8ea1c0" }, grid: { color: "rgba(255,255,255,0.07)" } },
  }
};

new Chart(document.getElementById("turnChart"), {
  type: "bar",
  data: {
    labels,
    datasets: [
      { label: "上市(億)", data: md.map(x => x.twse_turn), backgroundColor: "rgba(56,189,248,0.65)", stack: "s" },
      { label: "上櫃(億)", data: md.map(x => x.tpex_turn), backgroundColor: "rgba(245,158,11,0.7)", stack: "s" },
      { label: "20日均量", data: md.map(x => x.turn_ma20), type: "line", borderColor: "#f43f5e", borderWidth: 2, pointRadius: 0, tension: 0.2 }
    ]
  },
  options: baseOpts
});

new Chart(document.getElementById("breadthChart"), {
  type: "line",
  data: {
    labels,
    datasets: [
      { label: "站上 20MA %", data: md.map(x => x.pct_ma20), borderColor: "#38bdf8", borderWidth: 2, pointRadius: 0, tension: 0.2 },
      { label: "站上 60MA %", data: md.map(x => x.pct_ma60), borderColor: "#f59e0b", borderWidth: 2, pointRadius: 0, tension: 0.2 }
    ]
  },
  options: { ...baseOpts, scales: { ...baseOpts.scales, y: { ...baseOpts.scales.y, min: 0, max: 100 } } }
});

new Chart(document.getElementById("indexChart"), {
  type: "line",
  data: {
    labels,
    datasets: [
      { label: "TAIEX", data: md.map(x => x.taiex), borderColor: "#ef4444", borderWidth: 2, pointRadius: 0, yAxisID: "y" },
      { label: "OTC", data: md.map(x => x.otc), borderColor: "#38bdf8", borderWidth: 2, pointRadius: 0, yAxisID: "y1" }
    ]
  },
  options: {
    ...baseOpts,
    scales: {
      x: baseOpts.scales.x,
      y: { type: "linear", position: "left", ticks: { color: "#fca5a5" }, grid: { color: "rgba(255,255,255,0.06)" } },
      y1: { type: "linear", position: "right", ticks: { color: "#7dd3fc" }, grid: { drawOnChartArea: false } }
    }
  }
});

new Chart(document.getElementById("adlChart"), {
  type: "bar",
  data: {
    labels,
    datasets: [
      { label: "單日漲跌差", data: md.map(x => x.up - x.down), backgroundColor: md.map(x => (x.up - x.down) >= 0 ? "rgba(239,68,68,0.55)" : "rgba(34,197,94,0.55)"), yAxisID: "y" },
      { label: "累積騰落線(ADL)", data: md.map(x => x.adl), type: "line", borderColor: "#f59e0b", borderWidth: 2, pointRadius: 0, yAxisID: "y1" }
    ]
  },
  options: {
    ...baseOpts,
    scales: {
      x: baseOpts.scales.x,
      y: { type: "linear", position: "left", ticks: { color: "#8ea1c0" }, grid: { color: "rgba(255,255,255,0.06)" } },
      y1: { type: "linear", position: "right", ticks: { color: "#fcd34d" }, grid: { drawOnChartArea: false } }
    }
  }
});

// Table state
let state = { tab: "surge", sortKey: "vratio", sortDesc: true };

function renderTable() {
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const mkt = document.getElementById("mktFilter").value;
  const minTurn = Number(document.getElementById("minTurn").value);
  const commonOnly = document.getElementById("commonOnly").checked;
  const bullOnly = document.getElementById("bullOnly").checked;

  let rows = DATA.stocks.filter(s => {
    if (mkt !== "ALL" && s.mkt !== mkt) return false;
    if (commonOnly && !s.common) return false;
    if (bullOnly && !s.bull) return false;
    if ((s.turn || 0) < minTurn) return false;
    if (q && !s.id.toLowerCase().includes(q) && !s.name.toLowerCase().includes(q)) return false;
    if (state.tab === "surge") return (s.vratio || 0) >= 1.5 && (s.pct || 0) > 0;
    if (state.tab === "momentum") return (s.ret20 || -999) > 0 && (s.rs20 || -999) > 0;
    return true;
  });

  rows.sort((a, b) => {
    const va = a[state.sortKey] ?? -1e12;
    const vb = b[state.sortKey] ?? -1e12;
    if (typeof va === "string") return state.sortDesc ? vb.localeCompare(va) : va.localeCompare(vb);
    return state.sortDesc ? (vb - va) : (va - vb);
  });

  const shown = rows.slice(0, 120);
  document.getElementById("countLine").textContent = `符合條件 ${rows.length} 檔（顯示前 ${shown.length} 檔，點選列可看走勢）`;
  document.getElementById("tbody").innerHTML = shown.map(s => {
    const tagsHtml = (s.tags || []).map(t => `<span class="tag ${t.includes("爆量") ? "hot" : t.includes("多頭") ? "gold" : ""}">${t}</span>`).join("");
    const hasChart = Boolean(DATA.series[`${s.mkt}:${s.id}`]);
    return `<tr data-key="${s.mkt}:${s.id}" data-label="${s.id} ${s.name}">
      <td><span class="mkt-badge">${s.mkt === "TWSE" ? "市" : "櫃"}</span><b>${s.id}</b> ${s.name}${hasChart ? " 📊" : ""}${tagsHtml}</td>
      <td>${fmt(s.close)}</td>
      <td class="${cls(s.pct)}">${fmtSigned(s.pct, "%")}</td>
      <td>${fmt(s.turn)}</td>
      <td class="${(s.vratio || 0) >= 2 ? "up" : ""}">${fmt(s.vratio, "x")}</td>
      <td class="${cls(s.ret5)}">${fmtSigned(s.ret5, "%")}</td>
      <td class="${cls(s.ret20)}">${fmtSigned(s.ret20, "%")}</td>
      <td class="${cls(s.rs20)}">${fmtSigned(s.rs20, "%")}</td>
      <td>${fmt(s.rsi14)}</td>
      <td class="${cls(s.bias20)}">${fmtSigned(s.bias20, "%")}</td>
    </tr>`;
  }).join("");
}

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.tab = btn.dataset.tab;
    if (state.tab === "surge") { state.sortKey = "vratio"; state.sortDesc = true; }
    else if (state.tab === "momentum") { state.sortKey = "rs20"; state.sortDesc = true; }
    else if (state.tab === "turnover") { state.sortKey = "turn"; state.sortDesc = true; }
    renderTable();
  });
});

document.querySelectorAll("th[data-sort]").forEach(th => {
  th.addEventListener("click", () => {
    const k = th.dataset.sort;
    if (state.sortKey === k) state.sortDesc = !state.sortDesc;
    else { state.sortKey = k; state.sortDesc = true; }
    renderTable();
  });
});

["searchBox", "mktFilter", "minTurn", "commonOnly", "bullOnly"].forEach(id => {
  document.getElementById(id).addEventListener("input", renderTable);
  document.getElementById(id).addEventListener("change", renderTable);
});

let stockChart = null;
document.getElementById("tbody").addEventListener("click", (e) => {
  const tr = e.target.closest("tr");
  if (!tr) return;
  const key = tr.dataset.key;
  const s = DATA.series[key];
  if (!s) return;
  document.getElementById("modalTitle").textContent = `${tr.dataset.label}（近 ${DATA.hist_dates.length} 交易日）`;
  document.getElementById("modalSub").textContent = "紅線：收盤價 ｜ 黃線：20日均線 ｜ 藍柱：每日成交額（億元）";
  document.getElementById("modalBg").classList.add("open");
  if (stockChart) stockChart.destroy();
  stockChart = new Chart(document.getElementById("stockChart"), {
    type: "bar",
    data: {
      labels: DATA.hist_dates.map(d => d.slice(5)),
      datasets: [
        { label: "收盤價", data: s.c, type: "line", borderColor: "#ef4444", borderWidth: 2, pointRadius: 0, yAxisID: "y" },
        { label: "20MA", data: s.m20, type: "line", borderColor: "#f59e0b", borderWidth: 1.5, borderDash: [4, 3], pointRadius: 0, yAxisID: "y" },
        { label: "成交額(億)", data: s.t, backgroundColor: "rgba(56,189,248,0.45)", yAxisID: "y1" }
      ]
    },
    options: {
      ...baseOpts,
      scales: {
        x: baseOpts.scales.x,
        y: { type: "linear", position: "left", ticks: { color: "#fca5a5" }, grid: { color: "rgba(255,255,255,0.06)" } },
        y1: { type: "linear", position: "right", ticks: { color: "#7dd3fc" }, grid: { drawOnChartArea: false } }
      }
    }
  });
});

document.getElementById("closeModal").addEventListener("click", () => document.getElementById("modalBg").classList.remove("open"));
document.getElementById("modalBg").addEventListener("click", (e) => {
  if (e.target.id === "modalBg") document.getElementById("modalBg").classList.remove("open");
});

renderTable();
</script>
</body>
</html>
"""


def main():
    df, idx_df = load_data()
    payload = build_payload(df, idx_df)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    OUT_HTML.write_text(html, encoding="utf-8")
    manifest = {
        "name": "台股動能與成交量雷達",
        "short_name": "台股動能",
        "start_url": "./index.html",
        "display": "standalone",
        "background_color": "#0b1220",
        "theme_color": "#0b1220",
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] 已產生 iPad 儀表板：{OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    print(f"     涵蓋期間：{payload['date_range'][0]} ~ {payload['date_range'][1]}（{payload['trading_days']} 交易日，最新日 {len(payload['stocks'])} 檔）")


if __name__ == "__main__":
    main()
