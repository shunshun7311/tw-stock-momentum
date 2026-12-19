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
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(fv) or math.isinf(fv):
        return None
    return round(fv, n)


def safe_div(a, b):
    if a is None or b is None:
        return None
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return None
    if math.isnan(fa) or math.isnan(fb) or math.isinf(fa) or math.isinf(fb) or fb == 0.0:
        return None
    val = fa / fb
    return None if (math.isnan(val) or math.isinf(val)) else val


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    return rsi.where(avg_loss != 0, 100.0)


def pct_rank_map(items: list[dict], key: str, reverse: bool = False) -> dict[str, float]:
    """對合格池內的單一欄位計算橫斷面百分位排名（0~100）。"""
    valid = [(x["_k"], float(x[key])) for x in items if x.get(key) is not None]
    n = len(valid)
    if n == 0:
        return {}
    if n == 1:
        return {valid[0][0]: 50.0}
    valid.sort(key=lambda t: t[1])
    out = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and valid[j + 1][1] == valid[i][1]:
            j += 1
        avg_idx = (i + j) / 2.0
        pct = (avg_idx / (n - 1)) * 100.0
        if reverse:
            pct = 100.0 - pct
        for k in range(i, j + 1):
            out[valid[k][0]] = pct
        i = j + 1
    return out


def fish_head_bias_score(bias20):
    if bias20 is None:
        return None
    if 3.0 <= bias20 <= 8.0:
        return 100.0
    if 0.0 <= bias20 < 3.0:
        return (bias20 / 3.0) * 100.0
    if 8.0 < bias20 <= 12.0:
        return ((12.0 - bias20) / 4.0) * 100.0
    return 0.0


def fish_body_bias_score(bias20):
    if bias20 is None:
        return None
    if 5.0 <= bias20 <= 20.0:
        return 100.0
    if 0.0 <= bias20 < 5.0:
        return (bias20 / 5.0) * 100.0
    if 20.0 < bias20 <= 25.0:
        return 100.0 - ((bias20 - 20.0) / 5.0) * 80.0
    if bias20 > 25.0:
        return 20.0
    return 0.0


def weighted_score(parts: list[tuple[float | None, float]]) -> float | None:
    total_w = 0.0
    acc = 0.0
    for val, w in parts:
        if val is not None and not math.isnan(val) and not math.isinf(val):
            acc += val * w
            total_w += w
    if total_w <= 0.0:
        return None
    return round(acc / total_w, 1)


def score_fish_head_pool(stocks: list[dict]) -> None:
    """為全市場基準魚頭合格池（普通股、成交額>=1億）計算後端預設 fish_head_score。"""
    pool = [
        s for s in stocks
        if s["common"]
        and (s["turn"] or 0) >= 1.0
        and s["pct"] is not None and s["pct"] > 0
        and s["vratio"] is not None and s["vratio"] >= 1.5
        and s["bias20"] is not None and 0 <= s["bias20"] <= 12
        and (
            (s["mom_accel"] is not None and s["mom_accel"] > 0)
            or (s["ret20"] is not None and -5 <= s["ret20"] <= 20)
        )
        and s["rsi14"] is not None and 45 <= s["rsi14"] <= 70
    ]
    if not pool:
        return
    r_vr = pct_rank_map(pool, "vratio")
    r_ma = pct_rank_map(pool, "mom_accel")
    r_sq = pct_rank_map(pool, "volatility_squeeze", reverse=True)
    r_rs = pct_rank_map(pool, "rs20")
    for s in pool:
        k = s["_k"]
        s["fish_head_score"] = weighted_score([
            (r_vr.get(k), 0.30),
            (r_ma.get(k), 0.25),
            (r_sq.get(k), 0.20),
            (fish_head_bias_score(s["bias20"]), 0.15),
            (r_rs.get(k), 0.10),
        ])


def score_fish_body_pool(stocks: list[dict], mode: str) -> None:
    """為全市場基準魚身合格池（普通股、成交額>=0.5億）計算後端預設 fish_body_score。"""
    pool = [
        s for s in stocks
        if s["common"]
        and (s["turn"] or 0) >= 0.5
        and (s["bull"] or s["above_ma20_ma60"])
        and s["rs20"] is not None and s["rs20"] > 0
        and s["ret20"] is not None and s["ret20"] > 0
        and s["vratio"] is not None and 0.8 <= s["vratio"] <= 3.5
        and s["rsi14"] is not None and 50 <= s["rsi14"] <= 80
    ]
    if not pool:
        return
    if mode == "250d":
        r_12_1 = pct_rank_map(pool, "ret_12_1m")
        r_ra6 = pct_rank_map(pool, "risk_adj_ret_6_1m")
        r_h250 = pct_rank_map(pool, "high_250d_ratio")
        r_3_1 = pct_rank_map(pool, "ret_3_1m")
        r_b120 = pct_rank_map(pool, "ma120_bias")
        for s in pool:
            k = s["_k"]
            s["fish_body_score"] = weighted_score([
                (r_12_1.get(k), 0.25),
                (r_ra6.get(k), 0.25),
                (r_h250.get(k), 0.20),
                (r_3_1.get(k), 0.15),
                (r_b120.get(k), 0.15),
            ])
    else:
        r_60 = pct_rank_map(pool, "ret_60d")
        r_ra20 = pct_rank_map(pool, "risk_adj_ret_20d")
        r_h60 = pct_rank_map(pool, "high_60d_ratio")
        r_rs = pct_rank_map(pool, "rs20")
        for s in pool:
            k = s["_k"]
            s["fish_body_score"] = weighted_score([
                (r_60.get(k), 0.30),
                (r_ra20.get(k), 0.25),
                (r_h60.get(k), 0.20),
                (r_rs.get(k), 0.15),
                (fish_body_bias_score(s["bias20"]), 0.10),
            ])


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
    df["high_raw"] = pd.to_numeric(df["high_raw"], errors="coerce")
    df["change_raw"] = pd.to_numeric(df["change_raw"], errors="coerce")
    df["high_eff"] = df["high_raw"].where(df["high_raw"].notna() & (df["high_raw"] > 0), df["close_raw"])

    dates = sorted(df["date"].unique().tolist())
    latest_date = dates[-1]
    fish_body_mode = "250d" if len(dates) >= 250 else "75d"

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

    # 逐檔計算均線、均量、動能、波動與 RSI
    df = df.sort_values(["market", "stock_id", "date"]).reset_index(drop=True)
    grp = df.groupby(["market", "stock_id"], sort=False)

    df["prev_close"] = grp["close_raw"].shift(1)
    base_price = (df["close_raw"] - df["change_raw"]).where(df["change_raw"].notna(), df["prev_close"])
    df["pct_chg"] = ((df["close_raw"] - base_price) / base_price.replace(0, float("nan"))) * 100

    df["ma5"] = grp["close_raw"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    df["ma20"] = grp["close_raw"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    df["ma60"] = grp["close_raw"].transform(lambda s: s.rolling(60, min_periods=40).mean())
    df["high20_close"] = grp["close_raw"].transform(lambda s: s.rolling(20, min_periods=15).max())
    df["low20_close"] = grp["close_raw"].transform(lambda s: s.rolling(20, min_periods=15).min())
    df["high60_close"] = grp["close_raw"].transform(lambda s: s.rolling(60, min_periods=40).max())
    df["high60_intraday"] = grp["high_eff"].transform(lambda s: s.rolling(60, min_periods=40).max())

    df["turn_ma5"] = grp["turnover"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    df["turn_ma20"] = grp["turnover"].transform(lambda s: s.rolling(20, min_periods=10).mean())

    df["ret5"] = grp["close_raw"].transform(lambda s: (s / s.shift(5).replace(0, float("nan")) - 1) * 100)
    df["ret20"] = grp["close_raw"].transform(lambda s: (s / s.shift(20).replace(0, float("nan")) - 1) * 100)
    df["ret60"] = grp["close_raw"].transform(lambda s: (s / s.shift(60).replace(0, float("nan")) - 1) * 100)
    df["rsi14"] = grp["close_raw"].transform(lambda s: compute_rsi(s, 14))

    # 波動率（日報酬率標準差 %）
    df["vol_10d"] = grp["pct_chg"].transform(lambda s: s.rolling(10, min_periods=10).std())
    df["vol_20d"] = grp["pct_chg"].transform(lambda s: s.rolling(20, min_periods=15).std())
    df["vol_60d"] = grp["pct_chg"].transform(lambda s: s.rolling(60, min_periods=40).std())
    for vcol in ("vol_10d", "vol_20d", "vol_60d"):
        df.loc[df[vcol] == 0, vcol] = float("nan")

    # 選配長週期欄位（僅當整體資料 >= 250 交易日時計算）
    if fish_body_mode == "250d":
        df["ret_12_1m"] = grp["close_raw"].transform(
            lambda s: (s.shift(21) / s.shift(250).replace(0, float("nan")) - 1) * 100
        )
        df["ret_6_1m"] = grp["close_raw"].transform(
            lambda s: (s.shift(21) / s.shift(126).replace(0, float("nan")) - 1) * 100
        )
        df["ret_3_1m"] = grp["close_raw"].transform(
            lambda s: (s.shift(21) / s.shift(63).replace(0, float("nan")) - 1) * 100
        )
        df["vol_120d"] = grp["pct_chg"].transform(lambda s: s.rolling(120, min_periods=100).std())
        df.loc[df["vol_120d"] == 0, "vol_120d"] = float("nan")
        df["high250_intraday"] = grp["high_eff"].transform(lambda s: s.rolling(250, min_periods=200).max())
        df["ma120"] = grp["close_raw"].transform(lambda s: s.rolling(120, min_periods=100).mean())
    else:
        for col in ("ret_12_1m", "ret_6_1m", "ret_3_1m", "vol_120d", "high250_intraday", "ma120"):
            df[col] = float("nan")

    df["vol_ratio"] = df["turnover"] / df["turn_ma20"].replace(0, float("nan"))
    df["bias20"] = (df["close_raw"] / df["ma20"].replace(0, float("nan")) - 1) * 100
    df["ma60_bias"] = (df["close_raw"] / df["ma60"].replace(0, float("nan")) - 1) * 100
    df["ma120_bias"] = (df["close_raw"] / df["ma120"].replace(0, float("nan")) - 1) * 100
    df["above_ma20"] = df["close_raw"].notna() & df["ma20"].notna() & (df["close_raw"] > df["ma20"])
    df["above_ma60"] = df["close_raw"].notna() & df["ma60"].notna() & (df["close_raw"] > df["ma60"])
    df["above_ma20_ma60"] = df["above_ma20"] & df["above_ma60"]
    df["is_high20"] = df["close_raw"].notna() & df["high20_close"].notna() & (df["close_raw"] >= df["high20_close"])
    df["is_low20"] = df["close_raw"].notna() & df["low20_close"].notna() & (df["close_raw"] <= df["low20_close"])
    df["is_high60"] = df["close_raw"].notna() & df["high60_close"].notna() & (df["close_raw"] >= df["high60_close"])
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

        close_v = safe_round(r["close_raw"], 2)
        ret5_v = safe_round(r["ret5"], 2)
        ret20_v = safe_round(r["ret20"], 2)
        ret60_v = safe_round(r["ret60"], 2)
        vol10_v = safe_round(r["vol_10d"], 3)
        vol20_v = safe_round(r["vol_20d"], 3)
        vol60_v = safe_round(r["vol_60d"], 3)

        high_60d_ratio = safe_round(safe_div(r["close_raw"], r["high60_intraday"]), 4)
        volatility_squeeze = safe_round(safe_div(r["vol_10d"], r["vol_60d"]), 3)
        risk_adj_ret_20d = safe_round(safe_div(r["ret20"], r["vol_20d"]), 3)
        mom_accel = (
            safe_round(float(r["ret5"]) - float(r["ret20"]) / 4.0, 2)
            if (pd.notna(r["ret5"]) and pd.notna(r["ret20"]))
            else None
        )

        # 長週期欄位（僅 250d 模式計算）
        if fish_body_mode == "250d":
            ret_12_1m = safe_round(r["ret_12_1m"], 2)
            ret_6_1m = safe_round(r["ret_6_1m"], 2)
            ret_3_1m = safe_round(r["ret_3_1m"], 2)
            vol_120d = safe_round(r["vol_120d"], 3)
            risk_adj_ret_6_1m = safe_round(safe_div(r["ret_6_1m"], r["vol_120d"]), 3)
            high_250d_ratio = safe_round(safe_div(r["close_raw"], r["high250_intraday"]), 4)
            ma120 = safe_round(r["ma120"], 2)
            ma120_bias = safe_round(r["ma120_bias"], 2)
        else:
            ret_12_1m = None
            ret_6_1m = None
            ret_3_1m = None
            vol_120d = None
            risk_adj_ret_6_1m = None
            high_250d_ratio = None
            ma120 = None
            ma120_bias = None

        # 原有全市場通用標籤（供全市場篩選／資金焦點／舊子分頁使用）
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
                "_k": f"{r['market']}:{r['stock_id']}",
                "id": r["stock_id"],
                "name": r["stock_name"] or "",
                "mkt": r["market"],
                "sector": None,  # 預留產業欄位擴充點
                "common": bool(r["is_common"]),
                "close": close_v,
                "chg": safe_round(r["change_raw"], 2),
                "pct": safe_round(r["pct_chg"], 2),
                "turn": safe_round(r["turnover"] / 1e8, 2),
                "turn20": safe_round((r["turn_ma20"] / 1e8) if pd.notna(r["turn_ma20"]) else None, 2),
                "vratio": safe_round(r["vol_ratio"], 2),
                "ret5": ret5_v,
                "ret20": ret20_v,
                "ret60": ret60_v,
                "ret_60d": ret60_v,
                "rs20": safe_round(rs20, 2),
                "rsi14": safe_round(r["rsi14"], 1),
                "bias20": safe_round(r["bias20"], 2),
                "ma60": safe_round(r["ma60"], 2),
                "ma60_bias": safe_round(r["ma60_bias"], 2),
                "above_ma20_ma60": bool(r["above_ma20_ma60"]),
                "high_60d_ratio": high_60d_ratio,
                "vol_10d": vol10_v,
                "vol_20d": vol20_v,
                "vol_60d": vol60_v,
                "volatility_squeeze": volatility_squeeze,
                "risk_adj_ret_20d": risk_adj_ret_20d,
                "mom_accel": mom_accel,
                "is_high_20d": bool(r["is_high20"]),
                "is_high_60d": bool(r["is_high60"]),
                "bull": bool(r["bull_align"]),
                "hi20": bool(r["is_high20"]),
                "ret_12_1m": ret_12_1m,
                "ret_6_1m": ret_6_1m,
                "ret_3_1m": ret_3_1m,
                "vol_120d": vol_120d,
                "risk_adj_ret_6_1m": risk_adj_ret_6_1m,
                "high_250d_ratio": high_250d_ratio,
                "ma120": ma120,
                "ma120_bias": ma120_bias,
                "fish_body_mode": fish_body_mode,
                "fish_head_score": None,
                "fish_body_score": None,
                "tags": tags,
            }
        )

    # 計算後端基準策略分數（前端亦會依使用者當下篩選池動態重算橫斷面百分位）
    score_fish_head_pool(stocks)
    score_fish_body_pool(stocks, fish_body_mode)

    # 走勢圖快取：涵蓋成交額前 120 + 量比前 50 + 動能前 50 + 魚頭前 60 + 魚身前 60
    top_ids = set()
    by_turn = sorted(stocks, key=lambda x: x["turn"] or 0, reverse=True)
    top_ids.update((x["mkt"], x["id"]) for x in by_turn[:120])
    by_vr = sorted([x for x in stocks if (x["turn"] or 0) >= 0.5], key=lambda x: x["vratio"] or 0, reverse=True)
    top_ids.update((x["mkt"], x["id"]) for x in by_vr[:50])
    by_mom = sorted([x for x in stocks if (x["turn"] or 0) >= 0.5], key=lambda x: x["ret20"] or -999, reverse=True)
    top_ids.update((x["mkt"], x["id"]) for x in by_mom[:50])
    by_fh = sorted([x for x in stocks if x["fish_head_score"] is not None], key=lambda x: x["fish_head_score"], reverse=True)
    top_ids.update((x["mkt"], x["id"]) for x in by_fh[:60])
    by_fb = sorted([x for x in stocks if x["fish_body_score"] is not None], key=lambda x: x["fish_body_score"], reverse=True)
    top_ids.update((x["mkt"], x["id"]) for x in by_fb[:60])

    for s in stocks:
        s.pop("_k", None)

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
        "fish_body_mode": fish_body_mode,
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
    --warn-bg: rgba(239, 68, 68, 0.24);
    --warn-border: rgba(239, 68, 68, 0.55);
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro TC", "Noto Sans TC", "Microsoft JhengHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    padding: env(safe-area-inset-top) 14px calc(24px + env(safe-area-inset-bottom)) 14px;
  }
  .container { max-width: 1320px; margin: 0 auto; }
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
    gap: 12px; margin: 16px 0 12px;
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

  /* 市場環境燈號條 */
  .regime-banner {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 12px 16px; border-radius: 12px; margin-bottom: 16px;
    border: 1px solid var(--border); background: var(--panel);
  }
  .regime-banner.bull { background: rgba(239, 68, 68, 0.12); border-color: rgba(239, 68, 68, 0.45); }
  .regime-banner.neutral { background: rgba(245, 158, 11, 0.13); border-color: rgba(245, 158, 11, 0.45); }
  .regime-banner.bear { background: rgba(34, 197, 94, 0.12); border-color: rgba(34, 197, 94, 0.45); }
  .regime-left { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .regime-badge {
    font-size: 13px; font-weight: 700; padding: 4px 10px; border-radius: 999px;
    white-space: nowrap;
  }
  .regime-banner.bull .regime-badge { background: rgba(239, 68, 68, 0.28); color: #fecaca; }
  .regime-banner.neutral .regime-badge { background: rgba(245, 158, 11, 0.28); color: #fde68a; }
  .regime-banner.bear .regime-badge { background: rgba(34, 197, 94, 0.25); color: #bbf7d0; }
  .regime-text { font-size: 14px; font-weight: 500; color: var(--text); }
  .regime-metrics { font-size: 12px; color: var(--muted); }

  .charts-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(min(340px, 100%), 1fr));
    gap: 14px; margin-bottom: 16px;
  }
  .chart-card { min-width: 0; overflow: hidden; }
  .chart-card h2 {
    margin: 0 0 10px; font-size: 15px; font-weight: 600; color: var(--text);
    display: flex; justify-content: space-between; align-items: center;
  }
  .chart-wrap { position: relative; height: 240px; }

  /* 頂層模式切換列 */
  .mode-bar {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px; margin-bottom: 12px;
  }
  .mode-btn {
    border: 1px solid var(--border); background: var(--panel2); color: var(--text);
    padding: 12px 14px; border-radius: 12px; font-size: 15px; font-weight: 700;
    cursor: pointer; transition: 0.15s; text-align: center;
  }
  .mode-btn:hover { border-color: var(--accent); }
  .mode-btn.active {
    background: linear-gradient(135deg, #38bdf8, #2563eb);
    color: #ffffff; border-color: #60a5fa;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
  }
  .mode-btn.mode-head.active {
    background: linear-gradient(135deg, #f97316, #ef4444);
    border-color: #fb923c;
    box-shadow: 0 4px 14px rgba(239, 68, 68, 0.32);
  }
  .mode-btn.mode-body.active {
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    border-color: #38bdf8;
    box-shadow: 0 4px 14px rgba(56, 189, 248, 0.32);
  }

  /* 策略說明與風控提示條 */
  .strategy-tip {
    background: var(--panel2); border-left: 4px solid var(--accent);
    border-radius: 8px; padding: 10px 14px; margin-bottom: 12px;
    font-size: 13px; line-height: 1.55; color: #dbeafe;
  }
  .strategy-tip.head { border-left-color: #fb923c; background: rgba(249, 115, 22, 0.1); color: #ffedd5; }
  .strategy-tip.body { border-left-color: #38bdf8; background: rgba(56, 189, 248, 0.1); color: #e0f2fe; }

  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  .tab-btn {
    border: 1px solid var(--border); background: var(--panel); color: var(--text);
    padding: 9px 14px; border-radius: 10px; font-size: 14px; font-weight: 600;
    cursor: pointer; transition: 0.15s;
  }
  .tab-btn.active { background: var(--accent); color: #08101e; border-color: var(--accent); }
  .toolbar {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px;
  }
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
  .score-cell { font-weight: 700; color: #38bdf8; }
  .score-high { color: #fbbf24; }
  .tag {
    display: inline-block; font-size: 11px; padding: 2px 6px; border-radius: 6px;
    margin-left: 4px; background: #223456; color: #bae6fd;
  }
  .tag.hot { background: rgba(239, 68, 68, 0.24); color: #fca5a5; }
  .tag.gold { background: rgba(245, 158, 11, 0.22); color: #fcd34d; }
  .tag.cool { background: rgba(16, 185, 129, 0.22); color: #6ee7b7; }
  .tag.warn { background: var(--warn-bg); border: 1px solid var(--warn-border); color: #fecaca; font-weight: 700; }
  .mkt-badge {
    font-size: 11px; padding: 1px 5px; border-radius: 4px; margin-right: 4px;
    background: #1e293b; color: var(--muted);
  }
  .empty-state {
    text-align: center !important; padding: 32px 16px !important;
    color: var(--muted); font-size: 14px; position: static !important;
  }
  .notice {
    margin-top: 14px; font-size: 12px; color: var(--muted); line-height: 1.6;
  }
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
  .header-right {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  }
  .guide-btn {
    display: inline-flex; align-items: center; gap: 6px;
    background: linear-gradient(135deg, #1e3a5f, #1d4ed8);
    color: #f8fafc; border: 1px solid #3b82f6; border-radius: 999px;
    padding: 7px 14px; font-size: 13px; font-weight: 700; cursor: pointer;
    transition: 0.15s;
  }
  .guide-btn:hover { filter: brightness(1.12); }
  .guide-modal {
    width: min(860px, 100%); max-height: 90vh; overflow-y: auto;
    -webkit-overflow-scrolling: touch; line-height: 1.65; font-size: 14px;
  }
  .guide-modal .modal-head {
    position: sticky; top: -18px; background: var(--panel);
    padding: 12px 0; margin: -12px 0 12px; border-bottom: 1px solid var(--border); z-index: 5;
  }
  .guide-kicker { font-size: 11px; font-weight: 700; letter-spacing: 1px; color: #f59e0b; text-transform: uppercase; }
  .guide-h3 { margin: 20px 0 10px; font-size: 16px; color: #38bdf8; border-bottom: 1px solid var(--border); padding-bottom: 6px; }
  .guide-h4 { margin: 14px 0 8px; font-size: 14px; color: #f8fafc; }
  .guide-callout {
    background: rgba(56, 189, 248, 0.1); border-left: 4px solid #38bdf8;
    border-radius: 8px; padding: 12px 14px; margin: 12px 0; color: #e2e8f0;
  }
  .guide-diagram {
    background: #0f172a; border: 1px solid var(--border); border-radius: 12px;
    padding: 12px; margin: 14px 0; text-align: center;
  }
  .guide-diagram svg { width: 100%; height: auto; display: block; }
  .guide-caption { font-size: 12px; color: var(--muted); margin-top: 8px; }
  .guide-cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin: 12px 0; }
  .guide-box {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 12px; padding: 14px;
  }
  .guide-box.head-box { border-top: 3px solid #f97316; }
  .guide-box.body-box { border-top: 3px solid #38bdf8; }
  .guide-box ul { margin: 8px 0 0; padding-left: 18px; }
  .guide-box li { margin-bottom: 6px; font-size: 13px; color: #cbd5e1; }
  .guide-table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; margin: 10px 0; }
  .guide-table { width: 100%; border-collapse: collapse; font-size: 13px; }
  .guide-table th, .guide-table td {
    padding: 9px 10px; text-align: left !important; border-bottom: 1px solid #1e2d48;
    white-space: normal !important; position: static !important; background: transparent !important;
  }
  .guide-table th { background: var(--panel2) !important; color: #cbd5e1; font-weight: 600; cursor: default; }
  .guide-steps { list-style: none; padding: 0; margin: 10px 0; }
  .guide-steps li { display: flex; gap: 10px; align-items: flex-start; margin-bottom: 10px; font-size: 13px; color: #dbeafe; }
  .step-num {
    flex: 0 0 24px; height: 24px; border-radius: 999px; background: #1d4ed8; color: #fff;
    font-size: 12px; font-weight: 700; display: inline-flex; align-items: center; justify-content: center; margin-top: 2px;
  }
  .guide-disclaimer {
    background: rgba(148, 163, 184, 0.08); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 14px; margin-top: 16px; font-size: 12px; color: var(--muted);
  }
  @media (max-width: 640px) {
    .mode-bar { grid-template-columns: 1fr; }
    .charts-grid { grid-template-columns: 1fr; }
    .mode-btn { padding: 10px 12px; font-size: 14px; }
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
    <div class="header-right">
      <span class="pill" id="rangePill"></span>
      <button class="guide-btn" id="openGuideBtn" type="button">📖 使用說明書</button>
    </div>
  </header>

  <section class="kpi-grid" id="kpiGrid"></section>

  <!-- 市場環境燈號條 -->
  <section class="regime-banner" id="regimeBanner"></section>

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
    <!-- 頂層模式切換列 -->
    <div class="mode-bar" id="modeBar">
      <button class="mode-btn mode-head active" data-mode="head">🐟 魚頭（起漲點）</button>
      <button class="mode-btn mode-body" data-mode="body">🐠 魚身（主升段）</button>
      <button class="mode-btn" data-mode="all">🔎 全市場篩選</button>
    </div>

    <!-- 策略說明與風控提示條 -->
    <div class="strategy-tip head" id="strategyTip"></div>

    <!-- 子策略分頁列 -->
    <div class="tabs" id="subTabs"></div>

    <div class="toolbar">
      <input type="search" id="searchBox" placeholder="搜尋代號或股名（例：2330、台積電）" />
      <select id="mktFilter">
        <option value="ALL">上市 + 上櫃</option>
        <option value="TWSE">僅上市 (TWSE)</option>
        <option value="TPEX">僅上櫃 (TPEX)</option>
      </select>
      <select id="minTurn">
        <option value="0">成交額不限</option>
        <option value="0.5">成交額 ≥ 0.5 億</option>
        <option value="1" selected>成交額 ≥ 1 億</option>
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
            <th data-sort="activeScore">策略分數</th>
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
      註：本頁採用官方盤後原始收盤價（<code>close_raw</code>）計算，尚未還原除權息因子；點選表格欄位標題可排序，點選帶 📊 的個股列可展開近 60 日價量走勢圖。在 iPad Safari 點「分享 → 加入主畫面」即可像 App 一樣全螢幕檢視。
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

<!-- 使用說明書 Modal -->
<div class="modal-bg" id="guideModalBg">
  <div class="modal guide-modal">
    <div class="modal-head">
      <div>
        <div class="guide-kicker">TAIWAN STOCK MARKET MOMENTUM STRATEGY</div>
        <h2 style="margin:2px 0 0;font-size:19px;">📖 選股邏輯與使用說明書</h2>
        <div class="meta">整合「魚頭（起漲點）」與「魚身（主升段）」雙模式之篩選規則、評分架構與操作手冊</div>
      </div>
      <button class="close-btn" id="closeGuideBtn" type="button">關閉</button>
    </div>

    <p style="margin-top:0;color:#cbd5e1;">
      這套網站的目的不是報明牌，也不是預測哪家公司未來獲利最高，而是協助你回答一個具體問題：<strong>「在當下的台股市場環境裡，哪些股票正處於值得研究的起漲點或主升段？」</strong>
    </p>

    <div class="guide-callout">
      <b>核心操作三原則</b><br/>
      先看大盤環境（決定今天要不要出手、總倉位多大） → 再用量化分數（把研究範圍縮小到前段班） → 最後做資訊查核與停損紀律（排除紅旗地雷、控制下檔風險）。
    </div>

    <div class="guide-diagram">
      <svg viewBox="0 0 760 190" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="魚頭、魚身、魚尾策略定位示意圖">
        <rect x="8" y="8" width="236" height="148" rx="8" fill="rgba(245,158,11,0.12)" stroke="rgba(245,158,11,0.35)"/>
        <rect x="252" y="8" width="290" height="148" rx="8" fill="rgba(56,189,248,0.12)" stroke="rgba(56,189,248,0.35)"/>
        <rect x="550" y="8" width="202" height="148" rx="8" fill="rgba(239,68,68,0.12)" stroke="rgba(239,68,68,0.35)"/>
        <text x="126" y="30" text-anchor="middle" fill="#fcd34d" font-size="13" font-weight="700">🐟 魚頭：起漲點</text>
        <text x="397" y="30" text-anchor="middle" fill="#7dd3fc" font-size="13" font-weight="700">🐠 魚身：主升段</text>
        <text x="651" y="30" text-anchor="middle" fill="#fca5a5" font-size="13" font-weight="700">⚠️ 魚尾：過熱警戒</text>
        <polyline points="24,132 145,127 195,112 252,96 395,72 542,48 590,42 732,108" fill="none" stroke="#e2e8f0" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="195" cy="112" r="5.5" fill="#f59e0b"/>
        <text x="195" y="99" text-anchor="middle" fill="#fcd34d" font-size="11">突破點</text>
        <circle cx="395" cy="72" r="5.5" fill="#38bdf8"/>
        <text x="395" y="59" text-anchor="middle" fill="#7dd3fc" font-size="11">趨勢確認</text>
        <circle cx="590" cy="42" r="5.5" fill="#ef4444"/>
        <text x="635" y="56" text-anchor="middle" fill="#fca5a5" font-size="11">乖離過熱</text>
        <text x="126" y="174" text-anchor="middle" fill="#94a3b8" font-size="11">壓縮後放量突破・停損緊 (-6%～-8%)</text>
        <text x="397" y="174" text-anchor="middle" fill="#94a3b8" font-size="11">均線多頭穩定推升・守60MA/回撤15%</text>
        <text x="651" y="174" text-anchor="middle" fill="#94a3b8" font-size="11">高乖離警告・不建議追高</text>
      </svg>
      <div class="guide-caption">圖 1：策略定位示意——「魚頭」與「魚身」對應截然不同的風險報酬結構與進出場紀律。</div>
    </div>

    <h3 class="guide-h3">一、先看大盤環境燈號</h3>
    <p style="margin:6px 0;color:#cbd5e1;">每次開啟網站，請先確認頂部 6 張 KPI 卡片與市場環境燈號，判斷當下大盤與櫃買市場處於多頭、轉換或偏空階段，再決定開新倉的積極程度。</p>
    <div class="guide-table-wrap">
      <table class="guide-table">
        <thead><tr><th>環境燈號</th><th>判斷條件（對應 KPI）</th><th>操作建議</th><th>參考總倉位</th></tr></thead>
        <tbody>
          <tr><td><span class="tag hot">🔴 偏多環境</span></td><td>站上 20MA ≥ 50% 且 站上 60MA ≥ 35%</td><td>正常篩選與執行</td><td>80%–100%</td></tr>
          <tr><td><span class="tag gold">🟡 盤整／轉換</span></td><td>站上 20MA 介於 35%–50%，或 TAIEX 與 OTC 方向分歧</td><td>控管部位、嚴防假突破</td><td>40%–60%</td></tr>
          <tr><td><span class="tag cool">🟢 偏空環境</span></td><td>站上 20MA &lt; 35% 且單日漲跌差為負</td><td>謹慎或暫停開新倉</td><td>0%–20%</td></tr>
        </tbody>
      </table>
    </div>

    <h3 class="guide-h3">二、兩大策略選股邏輯與評分架構</h3>
    <p style="margin:6px 0;color:#cbd5e1;">網站將選股拆成兩種獨立思維。選錯模式，最容易發生「想買起漲卻追到高點」，或「想抱波段卻被短線洗盤出場」。不同模式算出來的「策略分數」僅限模式內比較，不可混比。</p>
    <div class="guide-cols">
      <div class="guide-box head-box">
        <b>🐟 魚頭模式（起漲點／剛突破）</b>
        <ul>
          <li><b>目標</b>：盤整壓縮後剛帶量點火、尚未遠離成本區。</li>
          <li><b>勝率／賠率</b>：勝率較低、假突破較多，但賠率高。</li>
          <li><b>硬條件</b>：漲跌幅 &gt; 0%、量比 ≥ 1.5、0% ≤ 20MA乖離 ≤ 12%、45 ≤ RSI14 ≤ 70，且動能加速或 20日% 介於 -5%～+20%。</li>
          <li><b>紀律</b>：建議每週檢視 1–2 次；停損參考跌破突破紅K低點或 -6%～-8%。</li>
        </ul>
      </div>
      <div class="guide-box body-box">
        <b>🐠 魚身模式（主升段／強者恆強）</b>
        <ul>
          <li><b>目標</b>：均線多頭已成形、相對大盤持續領先。</li>
          <li><b>勝率／賠率</b>：勝率較高、心態較穩，需防高乖離撞魚尾。</li>
          <li><b>硬條件</b>：均線多頭（站上 20MA／60MA）、RS &gt; 0、20日% &gt; 0%、0.8 ≤ 量比 ≤ 3.5、50 ≤ RSI14 ≤ 80。</li>
          <li><b>紀律</b>：建議每月底再平衡；新進看前 20 名、續抱放寬至前 40 名；停損 -10%～-12%，獲利逾 20% 改守 60MA 或回撤 15%。</li>
        </ul>
      </div>
    </div>

    <h4 class="guide-h4">1. 魚頭綜合評分權重（0–100，橫斷面百分位加權）</h4>
    <div class="guide-table-wrap">
      <table class="guide-table">
        <thead><tr><th>評分因子</th><th>權重</th><th>計算邏輯與代表意義</th></tr></thead>
        <tbody>
          <tr><td><b>量比點火</b></td><td>30%</td><td>量比(vs20日) 百分位，越高代表異常資金剛流入。</td></tr>
          <tr><td><b>動能加速</b></td><td>25%</td><td><code>5日% - (20日% / 4)</code>，衡量近 5 日轉強速度是否高於 20 日均速。</td></tr>
          <tr><td><b>波動壓縮比</b></td><td>20%</td><td><code>近10日波動 ÷ 近60日波動</code>（反向排名），數值越小代表盤整越緊。</td></tr>
          <tr><td><b>低乖離位階</b></td><td>15%</td><td>20MA乖離在 3%–8% 給滿分，向 0% 與 12% 線性遞減。</td></tr>
          <tr><td><b>相對大盤強度</b></td><td>10%</td><td>相對大盤RS 百分位，偏好剛由負翻正或維持微正的標的。</td></tr>
        </tbody>
      </table>
    </div>

    <h4 class="guide-h4">2. 魚身綜合評分權重（依歷史資料長度自動切換）</h4>
    <p style="margin:4px 0 8px;font-size:13px;color:var(--muted);">系統自動判斷資料天數：目前 75 交易日採用「標準版」，未來若擴充歷史資料至 250 交易日以上，自動升級為「250 日版」。</p>
    <div class="guide-table-wrap">
      <table class="guide-table">
        <thead><tr><th>評分維度</th><th>75 日標準版（目前資料）</th><th>250 日升級版（資料 ≥ 1 年）</th></tr></thead>
        <tbody>
          <tr><td><b>累積趨勢強度</b></td><td>60日報酬率（30%）</td><td>12–1 月報酬率（25%）</td></tr>
          <tr><td><b>風險調整動能</b></td><td>20日% ÷ 20日波動（25%）</td><td>6–1 月報酬 ÷ 120日波動（25%）</td></tr>
          <tr><td><b>距前高比率</b></td><td>收盤 ÷ 60日高點（20%）</td><td>收盤 ÷ 250日高點（20%）</td></tr>
          <tr><td><b>相對／近期強度</b></td><td>相對大盤RS（15%）</td><td>3–1 月報酬率（15%）</td></tr>
          <tr><td><b>均線結構與位階</b></td><td>20MA乖離位階（10%）</td><td>120MA乖離（15%，&gt;40% 強制警示）</td></tr>
        </tbody>
      </table>
    </div>

    <h4 class="guide-h4">3. 全市場篩選</h4>
    <p style="margin:4px 0;font-size:13px;color:#cbd5e1;">保留不套用魚頭或魚身硬門檻的自由查詢頁，方便手動輸入代號／股名查詢個股位置、比較上市櫃走勢，或自訂成交額與均線條件探索。</p>

    <h3 class="guide-h3">三、標準使用流程（5 步驟）</h3>
    <ol class="guide-steps">
      <li><span class="step-num">1</span><div><b>看燈號定心態</b>：先確認當日屬於偏多、盤整或偏空環境，決定今天是積極篩選、縮小倉位，還是先觀望。</div></li>
      <li><span class="step-num">2</span><div><b>選模式定目標</b>：想找盤整剛點火的早期機會切到魚頭；想找趨勢已成形的波段股切到魚身。</div></li>
      <li><span class="step-num">3</span><div><b>設基礎濾網</b>：建議維持勾選「僅普通股」，並將最低成交額設在 ≥ 1 億，降低冷門股的流動性與滑價風險。</div></li>
      <li><span class="step-num">4</span><div><b>看圖與紅旗查核</b>：依「策略分數」由高到低點開走勢圖，並花 3 分鐘查證公司近期月營收、財報、法說會或重大訊息。執行「負面一票否決」：排除財報異常、營業現金流連續惡化、重大訴訟或治理疑慮、以及無實質業務支撐的純題材炒作股。</div></li>
      <li><span class="step-num">5</span><div><b>紀律進出與留痕</b>：進場前先寫好停損與移動停利條件（魚頭守緊、魚身守均線），不因盤中感覺良好而隨意放寬停損或凹單。</div></li>
    </ol>

    <h3 class="guide-h3">四、常用欄位與標籤白話對照</h3>
    <div class="guide-table-wrap">
      <table class="guide-table">
        <thead><tr><th>欄位／標籤</th><th>白話意義與判讀重點</th></tr></thead>
        <tbody>
          <tr><td><b>策略分數</b></td><td>在當前合格股票池內計算（0–100），越高代表越符合該模式特徵；僅供決定研究優先順序。</td></tr>
          <tr><td><b>量比(vs20日)</b></td><td>今日成交量相對過去 20 日均量的倍數。≥ 1.5 代表明顯放量；&gt; 3.5 需留意短線過熱出貨。</td></tr>
          <tr><td><b>相對大盤RS</b></td><td>個股表現相較大盤的強弱。大於 0 代表跑贏大盤，是判斷資金是否集中的重要指標。</td></tr>
          <tr><td><b>20MA乖離</b></td><td>收盤價離 20 日均線有多遠。魚頭偏好低乖離（0%–12%），魚身超過 25% 亮起警示。</td></tr>
          <tr><td><b>RSI14</b></td><td>衡量近 14 日上漲力道。過低代表弱勢盤跌，高於 80 容易引發短線獲利了結拉回。</td></tr>
          <tr><td><span class="tag hot">爆量點火</span> <span class="tag">壓縮突破</span></td><td>（魚頭）整理期波動縮窄後剛帶量啟動，適合優先點開走勢圖確認突破結構是否紮實。</td></tr>
          <tr><td><span class="tag cool">低乖離轉強</span> <span class="tag">RS翻正</span></td><td>（魚頭）股價尚未遠離均線成本區，且相對大盤強度剛開始由弱轉強。</td></tr>
          <tr><td><span class="tag gold">均線多頭</span> <span class="tag hot">趨勢領先</span></td><td>（魚身）價格站穩 20MA／60MA，且相對強度排在合格池前 20%。</td></tr>
          <tr><td><span class="tag">貼近前高</span> <span class="tag cool">回檔守20MA</span></td><td>（魚身）上方套牢賣壓較輕，或拉回測試均線時仍具買盤支撐。</td></tr>
          <tr><td><span class="tag warn">過熱警示</span></td><td>（魚身）短中期乖離過大，容易遭遇急殺震盪，建議列為觀察等拉回整理，不直接追價。</td></tr>
        </tbody>
      </table>
    </div>

    <h3 class="guide-h3">五、風險提醒與實盤注意事項</h3>
    <ul style="padding-left:20px;margin:8px 0;color:#cbd5e1;font-size:13px;">
      <li style="margin-bottom:6px;"><b>分數高不等於無條件買進</b>：策略分數代表「值得優先研究的順序」。若隔日開盤大幅跳空或漲停鎖死，硬追將明顯壓縮風險報酬比。</li>
      <li style="margin-bottom:6px;"><b>控制個股與產業集中度</b>：強勢股前 20 名有時會高度集中於單一熱門族群。實務建議單一持股不超過總資金 10%，單一細分產業不超過 25%–30%。</li>
      <li><b>台股交易摩擦成本</b>：買賣涉及手續費、證交稅（0.3%）與滑價。頻繁進出排名微幅變動的股票會侵蝕報酬，因此魚身模式建議善用「買前 20、續抱前 40」緩衝區規則。</li>
    </ul>

    <div class="guide-disclaimer">
      <b>免責聲明</b>：本網站與說明書僅供量化研究、資訊整理與策略回測交流之用，不構成任何形式之投資建議、買賣邀約或獲利保證。過去績效不代表未來表現，投資人應審慎評估並自負交易風險。
    </div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;

const fmt = (v, suffix = "") => (v === null || v === undefined || Number.isNaN(v) ? "—" : `${v}${suffix}`);
const fmtFixed = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const fmtSigned = (v, suffix = "") => (v === null || v === undefined || Number.isNaN(v) ? "—" : `${v > 0 ? "+" : ""}${v}${suffix}`);
const cls = (v) => (v > 0 ? "up" : v < 0 ? "down" : "");

document.getElementById("metaLine").textContent = `最新交易日：${DATA.latest_date} ｜ 產生時間：${DATA.generated_at}`;
document.getElementById("rangePill").textContent = `${DATA.date_range[0]} ~ ${DATA.date_range[1]}（${DATA.trading_days} 交易日）`;

const md = DATA.market_daily;
const last = md[md.length - 1];
const prev = md.length > 1 ? md[md.length - 2] : last;
const turnRatio = last.turn_ma20 ? (last.total_turn / last.turn_ma20).toFixed(2) : "—";
const taiexDiff = (last.taiex != null && prev.taiex != null) ? Number((last.taiex - prev.taiex).toFixed(2)) : null;
const otcDiff = (last.otc != null && prev.otc != null) ? Number((last.otc - prev.otc).toFixed(2)) : null;
const netAdv = (last.up || 0) - (last.down || 0);

// 1) 6 張 KPI 卡片
const kpis = [
  { label: "加權指數 (TAIEX)", val: fmt(last.taiex), sub: taiexDiff !== null ? `較前日 ${fmtSigned(taiexDiff)}` : "", c: cls(taiexDiff) },
  { label: "櫃買指數 (OTC)", val: fmt(last.otc), sub: otcDiff !== null ? `較前日 ${fmtSigned(otcDiff)}` : "", c: cls(otcDiff) },
  { label: "全市場總成交額", val: `${last.total_turn} 億`, sub: `上市 ${last.twse_turn} / 上櫃 ${last.tpex_turn} ｜ 量比 ${turnRatio}x`, c: "" },
  { label: "普通股漲跌家數", val: `${last.up} / ${last.down}`, sub: `平盤 ${last.flat} ｜ 差值 ${fmtSigned(netAdv)}`, c: cls(netAdv) },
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

// 2) 市場環境燈號條 (Market Regime Banner)
(function renderRegime() {
  const ma20 = last.pct_ma20 ?? 0;
  const ma60 = last.pct_ma60 ?? 0;
  const divergent = taiexDiff !== null && otcDiff !== null && ((taiexDiff > 0 && otcDiff < 0) || (taiexDiff < 0 && otcDiff > 0));
  let level = "neutral";
  let badge = "🟡 盤整／轉換環境";
  let advice = "建議控管部位、嚴防假突破。";
  if (ma20 < 35 && netAdv < 0) {
    level = "bear";
    badge = "🟢 偏空警戒環境";
    advice = "建議降低倉位、謹慎開新倉。";
  } else if (ma20 >= 50 && ma60 >= 35 && !divergent) {
    level = "bull";
    badge = "🔴 偏多環境";
    advice = "市場廣度健康，建議正常執行策略。";
  }
  const el = document.getElementById("regimeBanner");
  el.className = `regime-banner ${level}`;
  el.innerHTML = `
    <div class="regime-left">
      <span class="regime-badge">${badge}</span>
      <span class="regime-text">${advice}</span>
    </div>
    <div class="regime-metrics">
      20MA廣度 ${fmt(last.pct_ma20, "%")} ｜ 60MA廣度 ${fmt(last.pct_ma60, "%")} ｜ TAIEX ${fmtSigned(taiexDiff)} / OTC ${fmtSigned(otcDiff)}${divergent ? "（大小型分歧）" : ""}
    </div>
  `;
})();

// 3) 4 張圖表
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

// 4) 橫斷面百分位排名與策略評分（前端依當前合格池動態重算，確保與篩選器完全同步）
function pctRankMap(items, key, reverse = false) {
  const valid = [];
  for (const s of items) {
    const v = s[key];
    if (v !== null && v !== undefined && Number.isFinite(v)) valid.push([`${s.mkt}:${s.id}`, v]);
  }
  const n = valid.length;
  const out = {};
  if (n === 0) return out;
  if (n === 1) { out[valid[0][0]] = 50; return out; }
  valid.sort((a, b) => a[1] - b[1]);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && valid[j + 1][1] === valid[i][1]) j++;
    const avgIdx = (i + j) / 2;
    let pct = (avgIdx / (n - 1)) * 100;
    if (reverse) pct = 100 - pct;
    for (let k = i; k <= j; k++) out[valid[k][0]] = pct;
    i = j + 1;
  }
  return out;
}

function weightedScore(parts) {
  let acc = 0, wSum = 0;
  for (const [v, w] of parts) {
    if (v !== null && v !== undefined && Number.isFinite(v)) {
      acc += v * w;
      wSum += w;
    }
  }
  return wSum > 0 ? Number((acc / wSum).toFixed(1)) : null;
}

function fishHeadBiasScore(b) {
  if (b === null || b === undefined || !Number.isFinite(b)) return null;
  if (b >= 3 && b <= 8) return 100;
  if (b >= 0 && b < 3) return (b / 3) * 100;
  if (b > 8 && b <= 12) return ((12 - b) / 4) * 100;
  return 0;
}

function fishBodyBiasScore(b) {
  if (b === null || b === undefined || !Number.isFinite(b)) return null;
  if (b >= 5 && b <= 20) return 100;
  if (b >= 0 && b < 5) return (b / 5) * 100;
  if (b > 20 && b <= 25) return 100 - ((b - 20) / 5) * 80;
  if (b > 25) return 20;
  return 0;
}

const SUB_TABS = {
  head: [
    { id: "head_pick", label: "🐟 魚頭精選" },
    { id: "surge", label: "🔥 爆量強勢股" },
    { id: "turnover", label: "💰 資金焦點" },
  ],
  body: [
    { id: "body_pick", label: "🐠 魚身精選" },
    { id: "momentum", label: "🚀 波段動能王" },
  ],
  all: [
    { id: "all_stocks", label: "🔎 全部標的" },
  ],
};

const STRATEGY_TIPS = {
  head: "🐟 魚頭（起漲點）｜目標：盤整壓縮後剛帶量點火、尚未遠離均線。勝率較低但賠率高；停損參考跌破突破紅K低點或 -6%～-8%，建議每週檢視。",
  body: `🐠 魚身（主升段）｜目標：均線多頭已成形、相對大盤持續領先（目前自動採用 ${DATA.fish_body_mode} 參數）。新進看前 20 名、續抱放寬至前 40 名；停損參考 -10%～-12%，獲利逾 20% 改守 60MA 或回撤 15%，建議每月底檢視。`,
  all: "🔎 全市場篩選｜不套用魚頭／魚身硬門檻，可自由搭配搜尋框、市場、成交額、僅普通股與僅均線多頭條件，點選表頭任意欄位即時排序。",
};

let state = {
  mode: "head",
  subTab: "head_pick",
  sortKey: "activeScore",
  sortDesc: true,
  userTouchedMinTurn: false,
};

function renderSubTabs() {
  const tipEl = document.getElementById("strategyTip");
  tipEl.className = `strategy-tip ${state.mode}`;
  tipEl.textContent = STRATEGY_TIPS[state.mode];

  const list = SUB_TABS[state.mode];
  const el = document.getElementById("subTabs");
  el.innerHTML = list.map(t => `
    <button class="tab-btn ${state.subTab === t.id ? "active" : ""}" data-subtab="${t.id}">${t.label}</button>
  `).join("");
  el.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      state.subTab = btn.dataset.subtab;
      if (state.subTab === "head_pick" || state.subTab === "body_pick") {
        state.sortKey = "activeScore"; state.sortDesc = true;
      } else if (state.subTab === "surge") {
        state.sortKey = "vratio"; state.sortDesc = true;
      } else if (state.subTab === "turnover") {
        state.sortKey = "turn"; state.sortDesc = true;
      } else if (state.subTab === "momentum") {
        state.sortKey = "rs20"; state.sortDesc = true;
      }
      renderSubTabs();
      renderTable();
    });
  });
}

function getFishHeadBadges(s) {
  const out = [];
  if (s.vratio !== null && s.vratio >= 2.0) out.push({ text: "爆量點火", cls: "hot" });
  if (s.bias20 !== null && s.bias20 >= 0 && s.bias20 <= 8 && s.pct !== null && s.pct > 0) out.push({ text: "低乖離轉強", cls: "cool" });
  if (s.is_high_20d === true) out.push({ text: "剛創20日高", cls: "gold" });
  if (s.volatility_squeeze !== null && s.volatility_squeeze <= 0.75) out.push({ text: "壓縮突破", cls: "" });
  if (s.rs20 !== null && s.rs20 > 0 && s.ret20 !== null && s.ret20 <= 10) out.push({ text: "RS翻正", cls: "" });
  return out;
}

function getFishBodyBadges(s, rsPct) {
  const out = [];
  const is250 = DATA.fish_body_mode === "250d";
  if (s.above_ma20_ma60 === true) out.push({ text: "均線多頭", cls: "gold" });
  if (rsPct !== undefined && rsPct >= 80) out.push({ text: "趨勢領先", cls: "hot" });
  if ((!is250 && s.high_60d_ratio !== null && s.high_60d_ratio >= 0.95) ||
      (is250 && s.high_250d_ratio !== null && s.high_250d_ratio >= 0.90)) {
    out.push({ text: "貼近前高", cls: "" });
  }
  if (s.bias20 !== null && s.bias20 >= 0 && s.bias20 <= 5 && s.ret20 !== null && s.ret20 > 0) {
    out.push({ text: "回檔守20MA", cls: "cool" });
  }
  if ((s.bias20 !== null && s.bias20 > 25) || (is250 && s.ma120_bias !== null && s.ma120_bias > 40)) {
    out.push({ text: "過熱警示", cls: "warn" });
  }
  return out;
}

function renderTable() {
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const mkt = document.getElementById("mktFilter").value;
  const minTurn = Number(document.getElementById("minTurn").value);
  const commonOnly = document.getElementById("commonOnly").checked;
  const bullOnly = document.getElementById("bullOnly").checked;

  // 基礎共用工具列篩選
  let base = DATA.stocks.filter(s => {
    if (mkt !== "ALL" && s.mkt !== mkt) return false;
    if (commonOnly && !s.common) return false;
    if (bullOnly && !s.bull) return false;
    if ((s.turn || 0) < minTurn) return false;
    if (q && !s.id.toLowerCase().includes(q) && !s.name.toLowerCase().includes(q)) return false;
    return true;
  });

  let rows = [];
  let scoreMap = {};
  let badgeMap = {};

  if (state.mode === "head" && state.subTab === "head_pick") {
    // 魚頭硬篩選
    rows = base.filter(s =>
      s.pct !== null && s.pct > 0 &&
      s.vratio !== null && s.vratio >= 1.5 &&
      s.bias20 !== null && s.bias20 >= 0 && s.bias20 <= 12 &&
      ((s.mom_accel !== null && s.mom_accel > 0) || (s.ret20 !== null && s.ret20 >= -5 && s.ret20 <= 20)) &&
      s.rsi14 !== null && s.rsi14 >= 45 && s.rsi14 <= 70
    );
    const rVr = pctRankMap(rows, "vratio");
    const rMa = pctRankMap(rows, "mom_accel");
    const rSq = pctRankMap(rows, "volatility_squeeze", true);
    const rRs = pctRankMap(rows, "rs20");
    for (const s of rows) {
      const k = `${s.mkt}:${s.id}`;
      scoreMap[k] = weightedScore([
        [rVr[k], 0.30],
        [rMa[k], 0.25],
        [rSq[k], 0.20],
        [fishHeadBiasScore(s.bias20), 0.15],
        [rRs[k], 0.10],
      ]);
      badgeMap[k] = getFishHeadBadges(s);
    }
  } else if (state.mode === "body" && state.subTab === "body_pick") {
    // 魚身硬篩選
    rows = base.filter(s =>
      (s.bull || s.above_ma20_ma60 === true) &&
      s.rs20 !== null && s.rs20 > 0 &&
      s.ret20 !== null && s.ret20 > 0 &&
      s.vratio !== null && s.vratio >= 0.8 && s.vratio <= 3.5 &&
      s.rsi14 !== null && s.rsi14 >= 50 && s.rsi14 <= 80
    );
    const rRs = pctRankMap(rows, "rs20");
    if (DATA.fish_body_mode === "250d") {
      const r12 = pctRankMap(rows, "ret_12_1m");
      const rRa6 = pctRankMap(rows, "risk_adj_ret_6_1m");
      const rH250 = pctRankMap(rows, "high_250d_ratio");
      const r3 = pctRankMap(rows, "ret_3_1m");
      const rB120 = pctRankMap(rows, "ma120_bias");
      for (const s of rows) {
        const k = `${s.mkt}:${s.id}`;
        scoreMap[k] = weightedScore([
          [r12[k], 0.25], [rRa6[k], 0.25], [rH250[k], 0.20], [r3[k], 0.15], [rB120[k], 0.15],
        ]);
        badgeMap[k] = getFishBodyBadges(s, rRs[k]);
      }
    } else {
      const r60 = pctRankMap(rows, "ret_60d");
      const rRa20 = pctRankMap(rows, "risk_adj_ret_20d");
      const rH60 = pctRankMap(rows, "high_60d_ratio");
      for (const s of rows) {
        const k = `${s.mkt}:${s.id}`;
        scoreMap[k] = weightedScore([
          [r60[k], 0.30], [rRa20[k], 0.25], [rH60[k], 0.20], [rRs[k], 0.15], [fishBodyBiasScore(s.bias20), 0.10],
        ]);
        badgeMap[k] = getFishBodyBadges(s, rRs[k]);
      }
    }
  } else if (state.subTab === "surge") {
    rows = base.filter(s => (s.vratio || 0) >= 1.5 && (s.pct || 0) > 0);
    for (const s of rows) {
      const k = `${s.mkt}:${s.id}`;
      scoreMap[k] = s.fish_head_score;
      badgeMap[k] = getFishHeadBadges(s);
    }
  } else if (state.subTab === "momentum") {
    rows = base.filter(s => (s.ret20 ?? -999) > 0 && (s.rs20 ?? -999) > 0);
    const rRs = pctRankMap(rows, "rs20");
    for (const s of rows) {
      const k = `${s.mkt}:${s.id}`;
      scoreMap[k] = s.fish_body_score;
      badgeMap[k] = getFishBodyBadges(s, rRs[k]);
    }
  } else {
    // 資金焦點 或 全市場篩選
    rows = base;
    for (const s of rows) {
      const k = `${s.mkt}:${s.id}`;
      scoreMap[k] = state.mode === "head" ? s.fish_head_score : state.mode === "body" ? s.fish_body_score : (s.fish_head_score ?? s.fish_body_score);
      badgeMap[k] = (s.tags || []).map(t => ({ text: t, cls: t.includes("爆量") ? "hot" : t.includes("多頭") ? "gold" : "" }));
    }
  }

  // 排序
  rows.sort((a, b) => {
    const ka = `${a.mkt}:${a.id}`, kb = `${b.mkt}:${b.id}`;
    const va = state.sortKey === "activeScore" ? (scoreMap[ka] ?? -1e12) : (a[state.sortKey] ?? -1e12);
    const vb = state.sortKey === "activeScore" ? (scoreMap[kb] ?? -1e12) : (b[state.sortKey] ?? -1e12);
    if (typeof va === "string" || typeof vb === "string") {
      return state.sortDesc ? String(vb).localeCompare(String(va)) : String(va).localeCompare(String(vb));
    }
    return state.sortDesc ? (vb - va) : (va - vb);
  });

  const shown = rows.slice(0, 120);
  document.getElementById("countLine").textContent = `符合條件 ${rows.length} 檔（顯示前 ${shown.length} 檔，點選帶 📊 列可看 60 日走勢）`;

  if (shown.length === 0) {
    document.getElementById("tbody").innerHTML = `
      <tr><td colspan="11" class="empty-state">目前篩選條件下無符合標的，可放寬成交額門檻、取消「僅均線多頭」或檢查上方市場環境。</td></tr>
    `;
    return;
  }

  document.getElementById("tbody").innerHTML = shown.map(s => {
    const k = `${s.mkt}:${s.id}`;
    const sc = scoreMap[k];
    const badges = badgeMap[k] || [];
    const tagsHtml = badges.map(t => `<span class="tag ${t.cls}">${t.text}</span>`).join("");
    const hasChart = Boolean(DATA.series[k]);
    return `<tr data-key="${k}" data-label="${s.id} ${s.name}">
      <td><span class="mkt-badge">${s.mkt === "TWSE" ? "市" : "櫃"}</span><b>${s.id}</b> ${s.name}${hasChart ? " 📊" : ""}${tagsHtml}</td>
      <td class="score-cell ${(sc ?? 0) >= 75 ? "score-high" : ""}">${sc !== null && sc !== undefined ? fmtFixed(sc, 1) : "—"}</td>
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

// 頂層模式切換事件
document.querySelectorAll(".mode-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.mode = btn.dataset.mode;
    const bullChk = document.getElementById("bullOnly");
    const minTurnSel = document.getElementById("minTurn");

    if (state.mode === "head") {
      state.subTab = "head_pick";
      state.sortKey = "activeScore";
      state.sortDesc = true;
      bullChk.checked = false;
      if (!state.userTouchedMinTurn) minTurnSel.value = "1";
    } else if (state.mode === "body") {
      state.subTab = "body_pick";
      state.sortKey = "activeScore";
      state.sortDesc = true;
      bullChk.checked = true;
      if (!state.userTouchedMinTurn) minTurnSel.value = "0.5";
    } else {
      state.subTab = "all_stocks";
      state.sortKey = "turn";
      state.sortDesc = true;
      bullChk.checked = false;
    }
    renderSubTabs();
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

document.getElementById("minTurn").addEventListener("change", () => {
  state.userTouchedMinTurn = true;
  renderTable();
});
["searchBox", "mktFilter", "commonOnly", "bullOnly"].forEach(id => {
  document.getElementById(id).addEventListener("input", renderTable);
  document.getElementById(id).addEventListener("change", renderTable);
});

// 個股走勢圖 Modal
let stockChart = null;
document.getElementById("tbody").addEventListener("click", (e) => {
  const tr = e.target.closest("tr");
  if (!tr || !tr.dataset.key) return;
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

const guideModalBg = document.getElementById("guideModalBg");
document.getElementById("openGuideBtn").addEventListener("click", () => guideModalBg.classList.add("open"));
document.getElementById("closeGuideBtn").addEventListener("click", () => guideModalBg.classList.remove("open"));
guideModalBg.addEventListener("click", (e) => {
  if (e.target.id === "guideModalBg") guideModalBg.classList.remove("open");
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    document.getElementById("modalBg").classList.remove("open");
    guideModalBg.classList.remove("open");
  }
});

renderSubTabs();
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
    fh_cnt = sum(1 for x in payload["stocks"] if x["fish_head_score"] is not None)
    fb_cnt = sum(1 for x in payload["stocks"] if x["fish_body_score"] is not None)
    print(f"[OK] 已產生 iPad 儀表板：{OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    print(f"     涵蓋期間：{payload['date_range'][0]} ~ {payload['date_range'][1]}（{payload['trading_days']} 交易日，模式={payload['fish_body_mode']}）")
    print(f"     最新日 {len(payload['stocks'])} 檔｜魚頭基準合格 {fh_cnt} 檔｜魚身基準合格 {fb_cnt} 檔")


if __name__ == "__main__":
    main()
