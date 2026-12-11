
import pandas as pd
import zipfile
from io import BytesIO
from pathlib import Path
import re

HISTORY_DIR = Path("history_data")
HISTORY_DIR.mkdir(exist_ok=True)

HISTORY_FILE = HISTORY_DIR / "horse_history.csv"

def read_csv(raw):
    for enc in ["cp932", "utf-8-sig", "utf-8"]:
        try:
            return pd.read_csv(
                BytesIO(raw),
                encoding=enc,
                low_memory=False,
                dtype=str
            )
        except Exception:
            pass
    raise ValueError("CSVを読み込めません")

def normalize_date(value):
    if pd.isna(value):
        return ""
    digits = re.sub(r"\D", "", str(value))
    return digits[:8] if len(digits) >= 8 else ""

def import_zip(uploaded_file):
    imported_rows = 0

    with zipfile.ZipFile(uploaded_file) as z:
        for name in z.namelist():
            if not name.lower().endswith(".csv"):
                continue
            if name.startswith("__MACOSX/"):
                continue

            df = read_csv(z.read(name))

            required = {
                "競馬場", "競走年月日",
                "レース番号", "馬番", "馬名"
            }

            if not required.issubset(df.columns):
                continue

            df["競走年月日"] = (
                df["競走年月日"].apply(normalize_date)
            )

            for col in ["競馬場", "レース番号", "馬番"]:
                df[col] = (
                    df[col].astype(str)
                    .str.replace(r"\.0$", "", regex=True)
                    .str.strip()
                )

            df["レースID"] = (
                df["競馬場"] + "_" +
                df["競走年月日"] + "_" +
                df["レース番号"]
            )

            if HISTORY_FILE.exists():
                old = pd.read_csv(
                    HISTORY_FILE,
                    dtype=str
                )
                df = pd.concat(
                    [old, df],
                    ignore_index=True
                )

            df = df.drop_duplicates(
                subset=["レースID", "馬番"],
                keep="last"
            )

            df.to_csv(
                HISTORY_FILE,
                index=False,
                encoding="utf-8-sig"
            )

            imported_rows = len(df)

    return imported_rows

def load_history():
    if not HISTORY_FILE.exists():
        return pd.DataFrame()

    return pd.read_csv(
        HISTORY_FILE,
        dtype=str
    )

def build_past_features(target_date):
    df = load_history()

    if df.empty:
        return pd.DataFrame()

    required = {"馬名", "競走年月日", "着順"}

    if not required.issubset(df.columns):
        return pd.DataFrame()

    target = normalize_date(target_date)

    df["日付"] = df["競走年月日"].apply(
        normalize_date
    )

    # 対象レース当日と未来のデータは使わない
    df = df[df["日付"] < target].copy()

    df["着順数値"] = pd.to_numeric(
        df["着順"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["着順数値"]
    )

    if df.empty:
        return pd.DataFrame()

    # 馬名と生年月日で識別する
    if "生年月日" in df.columns:
        df["馬識別キー"] = (
            df["馬名"].fillna("").astype(str) + "_" +
            df["生年月日"].fillna("").astype(str)
        )
    else:
        df["馬識別キー"] = df["馬名"].astype(str)

    df = df.sort_values("日付")

    features = df.groupby(
        "馬識別キー"
    ).agg(
        馬名=("馬名", "last"),
        過去出走数=("着順数値", "count"),
        過去平均着順=("着順数値", "mean"),
        過去最高着順=("着順数値", "min"),
        過去最終出走日=("日付", "max")
    ).reset_index()

    return features
