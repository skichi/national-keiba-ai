#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全国競馬AI用データ分離スクリプト
- 発走前に利用する候補情報
- レース後の結果情報
- 指定日より後の未来データ
を分けて保存します。

重要:
このスクリプトは「発走前に取得できた」と証明されていない集計成績・馬体重・人気・天候・馬場状態などを
予想特徴量から除外します。データ提供元の取得時刻が確認できた後に、必要な項目を追加してください。
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
import pandas as pd

FILES = {
    "horses": "202612_horselist.csv",
    "races": "202612_racelist.csv",
    "payouts": "202612_payback.csv",
}
KEYS = ["競馬場", "競走年月日", "レース番号"]
HORSE_KEYS = KEYS + ["馬番"]

# 発走前情報として比較的安全な候補。時刻・取得タイミングの確認後に本番採用すること。
HORSE_FEATURES = [
    "枠番", "帽色", "馬番", "馬名", "性", "齢", "毛色", "生年月日",
    "父馬名", "母馬名", "母父馬名", "騎手名", "騎手所属",
    "負担重量", "調教師", "調教師所属", "馬主氏名", "生産牧場名",
]
RACE_FEATURES = [
    "発走時刻", "競走種類名称", "レース名", "芝ダート区分",
    "回り", "距離", "頭数", "条件",
]

# 結果確定後の項目。予想特徴量には絶対に混ぜない。
HORSE_RESULT_FIELDS = ["着順", "タイム", "着差", "上がり3F", "人気"]
RACE_RESULT_FIELDS = [
    "上がり4F", "上がり3F",
    *[f"ハロンタイム{i}" for i in range(1, 16)],
    *[f"コーナー名称{i}" for i in range(1, 9)],
    *[f"コーナー通過順{i}" for i in range(1, 9)],
]
PAYOUT_RESULT_FIELDS = [
    c for c in [
        "単勝組番", "単勝払戻", "単勝人気",
        "複勝組番", "複勝払戻", "複勝人気",
        "枠複組番", "枠複払戻", "枠複人気",
        "枠単組番", "枠単払戻", "枠単人気",
        "馬複組番", "馬複払戻", "馬複人気",
        "馬単組番", "馬単払戻", "馬単人気",
        "ワイド組番", "ワイド払戻", "ワイド人気",
        "3連複組番", "3連複払戻", "3連複人気",
        "3連単組番", "3連単払戻", "3連単人気",
    ]
]

def read_csv_from_zip(zf: zipfile.ZipFile, filename: str) -> pd.DataFrame:
    raw = zf.read(filename)
    for enc in ("cp932", "utf-8-sig", "utf-8"):
        try:
            from io import BytesIO
            return pd.read_csv(BytesIO(raw), encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"文字コードを判定できません: {filename}")

def date_key(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    return pd.to_datetime(s, format="%Y%m%d", errors="coerce")

def available(df: pd.DataFrame, wanted: list[str]) -> list[str]:
    return [c for c in wanted if c in df.columns]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="元データZIPのパス")
    ap.add_argument("--cutoff", default="2026-12-13", help="予想基準日 YYYY-MM-DD")
    ap.add_argument("--out", default="prepared_data", help="出力フォルダ")
    args = ap.parse_args()

    cutoff = pd.Timestamp(args.cutoff)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.zip) as zf:
        names = set(zf.namelist())
        missing = [v for v in FILES.values() if v not in names]
        if missing:
            raise FileNotFoundError(f"ZIP内に必要なCSVがありません: {missing}")
        horses = read_csv_from_zip(zf, FILES["horses"])
        races = read_csv_from_zip(zf, FILES["races"])
        payouts = read_csv_from_zip(zf, FILES["payouts"])

    for df in (horses, races, payouts):
        if "競走年月日" not in df.columns:
            raise KeyError("競走年月日列がありません")
        df["_date"] = date_key(df["競走年月日"])

    # 未来データは独立保存。予想・学習データへ混ぜない。
    h_future = horses[horses["_date"] > cutoff].copy()
    r_future = races[races["_date"] > cutoff].copy()
    p_future = payouts[payouts["_date"] > cutoff].copy()

    h_known = horses[horses["_date"] <= cutoff].copy()
    r_known = races[races["_date"] <= cutoff].copy()
    p_known = payouts[payouts["_date"] <= cutoff].copy()

    # 発走前候補データ。集計成績・馬体重・人気・結果項目は含めない。
    hcols = available(h_known, HORSE_KEYS + HORSE_FEATURES)
    rcols = available(r_known, KEYS + RACE_FEATURES)
    prediction_horses = h_known[hcols].copy()
    prediction_races = r_known[rcols].copy()

    # レース後結果は別ファイルへ。キーと結果項目のみ。
    result_hcols = available(h_known, HORSE_KEYS + HORSE_RESULT_FIELDS)
    result_rcols = available(r_known, KEYS + RACE_RESULT_FIELDS)
    results_horses = h_known[result_hcols].copy()
    results_races = r_known[result_rcols].copy()

    # 払戻CSVは元の行を保持。重複キーを勝手に削除しない。
    payout_cols = KEYS + available(p_known, [c for c in PAYOUT_RESULT_FIELDS if c not in KEYS])
    results_payouts = p_known[available(p_known, payout_cols)].copy()

    # キー品質監査
    horse_key_dups = int(h_known.duplicated(HORSE_KEYS).sum())
    race_key_dups = int(r_known.duplicated(KEYS).sum())
    payout_dup_rows = int(p_known.duplicated(KEYS).sum())
    missing_horse_keys = int(h_known[HORSE_KEYS].isna().any(axis=1).sum())
    missing_race_keys = int(r_known[KEYS].isna().any(axis=1).sum())

    # 予想用馬データにレース条件を結合（結合後も結果項目は含めない）
    if not prediction_races.empty:
        merged = prediction_horses.merge(
            prediction_races, on=KEYS, how="left", validate="many_to_one",
            suffixes=("", "_race")
        )
    else:
        merged = prediction_horses.copy()

    outputs = {
        "prediction_horses.csv": prediction_horses,
        "prediction_races.csv": prediction_races,
        "prediction_features.csv": merged,
        "results_horses.csv": results_horses,
        "results_races.csv": results_races,
        "results_payouts.csv": results_payouts,
        "future_horses_excluded.csv": h_future.drop(columns=["_date"]),
        "future_races_excluded.csv": r_future.drop(columns=["_date"]),
        "future_payouts_excluded.csv": p_future.drop(columns=["_date"]),
    }
    for filename, df in outputs.items():
        df.to_csv(out / filename, index=False, encoding="utf-8-sig")

    audit = {
        "cutoff_date_inclusive": cutoff.strftime("%Y-%m-%d"),
        "source_rows": {
            "horses": len(horses), "races": len(races), "payouts": len(payouts)
        },
        "through_cutoff_rows": {
            "horses": len(h_known), "races": len(r_known), "payouts": len(p_known)
        },
        "future_excluded_rows": {
            "horses": len(h_future), "races": len(r_future), "payouts": len(p_future)
        },
        "output_rows": {k: len(v) for k, v in outputs.items()},
        "key_audit": {
            "duplicate_horse_keys": horse_key_dups,
            "duplicate_race_keys": race_key_dups,
            "duplicate_payout_keys_kept_not_deleted": payout_dup_rows,
            "rows_with_missing_horse_keys": missing_horse_keys,
            "rows_with_missing_race_keys": missing_race_keys,
        },
        "excluded_from_prediction_until_timestamp_verified": [
            "全成績", "ダート左成績", "ダート右成績", "当競馬場成績",
            "うち当距離成績", "最高タイム", "最高タイム良馬場",
            "騎手成績", "馬体重", "馬体重増減", "天候", "馬場", "人気",
        ],
        "warning": (
            "日付だけでは同日内の発走順・取得時刻を保証できません。"
            "本番学習前に各レースの発走時刻とデータ取得時刻を確認してください。"
        ),
    }
    (out / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
