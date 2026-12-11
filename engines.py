import pandas as pd

def _num(df, col, default=0.0):
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").fillna(default)

def score_all(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # すべて公開情報から検証するための仮スコア。列がなければ中立値。
    ability = _num(out, "能力指数", 50)
    pace = _num(out, "展開適性", 50)
    form = _num(out, "近走指数", 50)
    training = _num(out, "調教指数", 50)
    market = _num(out, "市場評価", 50)
    value = _num(out, "期待値指数", 50)
    odds = _num(out, "単勝オッズ", 0)

    out["オオタケ仮スコア"] = 0.45 * ability + 0.35 * pace + 0.20 * form
    out["にくじゃが仮スコア"] = 0.60 * value + 0.25 * (100 - market) + 0.15 * odds.clip(0, 100)
    out["Yoshi仮スコア"] = 0.40 * form + 0.35 * training + 0.25 * market
    out["統合仮スコア"] = out[["オオタケ仮スコア", "にくじゃが仮スコア", "Yoshi仮スコア"]].mean(axis=1)
    out["統合順位"] = out["統合仮スコア"].rank(ascending=False, method="min").astype(int)
    return out.sort_values(["統合順位", "馬名"] if "馬名" in out.columns else ["統合順位"])

def backtest_win(df: pd.DataFrame) -> dict:
    # 1レース単位の簡易サンプル。公式払戻・レースID対応を実装する前の暫定版。
    if "着順" not in df.columns or "単勝オッズ" not in df.columns:
        return {"races": 0, "roi": 0.0, "profit": 0}
    d = df.copy()
    d["着順"] = pd.to_numeric(d["着順"], errors="coerce")
    d["単勝オッズ"] = pd.to_numeric(d["単勝オッズ"], errors="coerce")
    picks = d.sort_values("統合仮スコア", ascending=False).groupby("レースID", dropna=False).head(1) if "レースID" in d.columns else d.head(1)
    stake = 100
    profit = 0.0
    for _, row in picks.iterrows():
        if row.get("着順") == 1 and pd.notna(row.get("単勝オッズ")):
            profit += stake * (float(row["単勝オッズ"]) - 1)
        else:
            profit -= stake
    races = len(picks)
    invested = races * stake
    return {"races": races, "roi": ((profit + invested) / invested * 100) if invested else 0.0, "profit": profit}
