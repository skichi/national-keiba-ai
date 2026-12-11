
import pandas as pd
import zipfile
from io import BytesIO
from pathlib import Path

HISTORY_DIR = Path("history_data")
HISTORY_DIR.mkdir(exist_ok=True)

ENCODINGS = ["cp932", "utf-8-sig", "utf-8"]

def read_csv(raw):
    for enc in ENCODINGS:
        try:
            return pd.read_csv(
                BytesIO(raw),
                encoding=enc,
                low_memory=False
            )
        except Exception:
            continue
    raise ValueError("CSVの文字コードを判定できません")

def classify(df):
    cols = set(map(str, df.columns))

    if {"馬番", "馬名", "競馬場", "競走年月日", "レース番号"}.issubset(cols):
        return "horses"

    if {"競馬場", "競走年月日", "レース番号", "着順"}.issubset(cols):
        return "results"

    if {"単勝組番", "単勝払戻金（円）"}.issubset(cols):
        return "payouts"

    return None

def make_race_id(df):
    d = df.copy()

    for col in ["競馬場", "競走年月日", "レース番号"]:
        d[col] = (
            d[col].astype("string")
            .str.replace(r"\.0$", "", regex=True)
            .str.strip()
        )

    d["レースID"] = (
        d["競馬場"] + "_" +
        d["競走年月日"] + "_" +
        d["レース番号"]
    )
    return d

def import_zip(uploaded_file):
    imported = []

    with zipfile.ZipFile(uploaded_file) as z:
        for name in z.namelist():
            if not name.lower().endswith(".csv"):
                continue
            if name.startswith("__MACOSX/"):
                continue

            df = read_csv(z.read(name))
            kind = classify(df)

            if kind is None:
                continue

            df = make_race_id(df)

            path = HISTORY_DIR / f"{kind}.csv"

            if path.exists():
                old = pd.read_csv(path, dtype=str)
                df = pd.concat([old, df], ignore_index=True)

            if kind == "horses":
                keys = ["レースID", "馬番"]
            elif kind == "results":
                keys = ["レースID", "馬番"]
            else:
                keys = ["レースID"]

            existing_keys = [k for k in keys if k in df.columns]

            if existing_keys:
                df = df.drop_duplicates(
                    subset=existing_keys,
                    keep="last"
                )

            df.to_csv(
                path,
                index=False,
                encoding="utf-8-sig"
            )

            imported.append({
                "type": kind,
                "rows": len(df)
            })

    return imported

def load_history(kind):
    path = HISTORY_DIR / f"{kind}.csv"

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path, dtype=str)

def build_past_features(target_date):
    horses = load_history("horses")
    results = load_history("results")

    if horses.empty or results.empty:
        return pd.DataFrame()

    if "馬名" not in horses.columns:
        return pd.DataFrame()

    if "馬名" not in results.columns:
        return pd.DataFrame()

    if "着順" not in results.columns:
        return pd.DataFrame()

    # 予想対象日より前のレースだけ使用
    horses["競走年月日"] = (
        horses["競走年月日"].astype(str)
    )

    results["競走年月日"] = (
        results["競走年月日"].astype(str)
    )

    target = str(target_date).replace("-", "")

    horses = horses[
        horses["競走年月日"] < target
    ].copy()

    results = results[
        results["競走年月日"] < target
    ].copy()

    if horses.empty or results.empty:
        return pd.DataFrame()

    merged = horses.merge(
        results[
            ["レースID", "馬番", "着順"]
        ],
        on=["レースID", "馬番"],
        how="inner"
    )

    merged["着順数値"] = pd.to_numeric(
        merged["着順"],
        errors="coerce"
    )

    merged = merged.dropna(
        subset=["着順数値"]
    )

    merged = merged.sort_values(
        "競走年月日"
    )

    features = merged.groupby(
        "馬名"
    ).agg(
        過去出走数=("着順数値", "count"),
        過去平均着順=("着順数値", "mean"),
        過去最高着順=("着順数値", "min"),
        過去最終出走日=("競走年月日", "max")
    ).reset_index()

    return features
