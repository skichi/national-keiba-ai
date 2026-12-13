
import pandas as pd
import zipfile
from io import BytesIO
from pathlib import Path
import re

HISTORY_DIR = Path("history_data")
HISTORY_DIR.mkdir(exist_ok=True)
HISTORY_FILE = HISTORY_DIR / "horse_history.csv"


# -------------------------
# CSV読み込み・データ整形
# -------------------------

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


def normalize_column(df, col):
    if col in df.columns:
        df[col] = (
            df[col].astype("string")
            .str.replace(r"\.0$", "", regex=True)
            .str.strip()
        )
    return df


def add_race_id(df):
    required = {
        "競馬場", "競走年月日", "レース番号"
    }

    if not required.issubset(df.columns):
        return None

    df = df.copy()
    df["競走年月日"] = df["競走年月日"].apply(
        normalize_date
    )

    for col in ["競馬場", "レース番号"]:
        normalize_column(df, col)

    df["レースID"] = (
        df["競馬場"].fillna("") + "_" +
        df["競走年月日"].fillna("") + "_" +
        df["レース番号"].fillna("")
    )

    return df


def make_horse_key(df):
    df = df.copy()

    # 生年月日・性別・血統情報も識別補助に使用
    identity_cols = [
        "馬名", "生年月日", "性",
        "父馬名", "母馬名"
    ]

    for col in identity_cols:
        if col not in df.columns:
            df[col] = ""

        df[col] = df[col].fillna("").astype(str).str.strip()

    df["馬識別キー"] = (
        df["馬名"] + "_" +
        df["生年月日"] + "_" +
        df["性"] + "_" +
        df["父馬名"] + "_" +
        df["母馬名"]
    )

    return df


# -------------------------
# ZIPから過去データを蓄積
# -------------------------

def import_zip(uploaded_file):

    horse_tables = []
    race_tables = []

    with zipfile.ZipFile(uploaded_file) as z:

        for name in z.namelist():

            if not name.lower().endswith(".csv"):
                continue

            if name.startswith("__MACOSX/"):
                continue

            df = read_csv(z.read(name))

            # 馬データ
            horse_required = {
                "競馬場", "競走年月日",
                "レース番号", "馬番", "馬名"
            }

            if horse_required.issubset(df.columns):
                keyed = add_race_id(df)

                if keyed is not None:
                    horse_tables.append(keyed)

            # レースデータ
            race_required = {
                "競馬場", "競走年月日",
                "レース番号", "距離"
            }

            if race_required.issubset(df.columns):
                keyed = add_race_id(df)

                if keyed is not None:
                    race_tables.append(keyed)

    if not horse_tables:
        raise ValueError("馬データが見つかりません")

    horses = pd.concat(
        horse_tables,
        ignore_index=True
    )

    # レース情報を馬データに追加
    if race_tables:

        races = pd.concat(
            race_tables,
            ignore_index=True
        )

        race_columns = [
            "レースID",
            "距離",
            "芝ダート区分",
            "馬場",
            "天候",
            "回り",
            "頭数",
            "条件",
            "競走種類名称"
        ]

        available = [
            c for c in race_columns
            if c in races.columns
        ]

        race_info = races[available].drop_duplicates(
            "レースID",
            keep="last"
        )

        extra_columns = [
            c for c in available
            if c != "レースID"
            and c not in horses.columns
        ]

        if extra_columns:
            horses = horses.merge(
                race_info[
                    ["レースID"] + extra_columns
                ],
                on="レースID",
                how="left",
                validate="many_to_one"
            )

    # 馬番の表記を統一
    normalize_column(horses, "馬番")

    # 既存データを読み込んで追加
    if HISTORY_FILE.exists():

        old = pd.read_csv(
            HISTORY_FILE,
            dtype=str,
            low_memory=False
        )

        combined = pd.concat(
            [old, horses],
            ignore_index=True,
            sort=False
        )

    else:
        combined = horses

    # 同じレースの同じ馬の重複を除外
    combined = combined.drop_duplicates(
        subset=["レースID", "馬番"],
        keep="last"
    )

    combined = make_horse_key(combined)

    combined.to_csv(
        HISTORY_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    return len(combined)


# -------------------------
# 蓄積データ読み込み
# -------------------------

def load_history():

    if not HISTORY_FILE.exists():
        return pd.DataFrame()

    df = pd.read_csv(
        HISTORY_FILE,
        dtype=str,
        low_memory=False
    )

    return df


# -------------------------
# 数値変換
# -------------------------

def numeric_series(df, col):

    if col not in df.columns:
        return pd.Series(
            float("nan"),
            index=df.index
        )

    return pd.to_numeric(
        df[col].astype(str).str.extract(
            r"^\s*(\d+(?:\.\d+)?)"
        )[0],
        errors="coerce"
    )


# -------------------------
# 過去成績集計
# -------------------------

def aggregate_results(df, prefix=""):

    result = df.groupby("馬識別キー").agg(
        過去出走数=("着順数値", "count"),
        過去平均着順=("着順数値", "mean"),
        過去最高着順=("着順数値", "min"),
        過去最終出走日=("日付", "max")
    ).reset_index()

    rates = df.groupby("馬識別キー").agg(
        勝利数=(
            "着順数値",
            lambda x: (x == 1).sum()
        ),
        連対数=(
            "着順数値",
            lambda x: (x <= 2).sum()
        ),
        複勝数=(
            "着順数値",
            lambda x: (x <= 3).sum()
        )
    ).reset_index()

    result = result.merge(
        rates,
        on="馬識別キー",
        how="left"
    )

    result["過去勝率"] = (
        result["勝利数"] /
        result["過去出走数"]
    )

    result["過去連対率"] = (
        result["連対数"] /
        result["過去出走数"]
    )

    result["過去複勝率"] = (
        result["複勝数"] /
        result["過去出走数"]
    )

    rename = {
        col: prefix + col
        for col in result.columns
        if col != "馬識別キー"
    }

    return result.rename(columns=rename)


def build_past_features(target_date):

    df = load_history()

    if df.empty:
        return pd.DataFrame()

    required = {
        "馬名", "競走年月日", "着順"
    }

    if not required.issubset(df.columns):
        return pd.DataFrame()

    target = normalize_date(target_date)

    if not target:
        raise ValueError(
            "予想対象日をYYYYMMDD形式で指定してください"
        )

    df = make_horse_key(df)

    df["日付"] = df["競走年月日"].apply(
        normalize_date
    )

    # 対象日当日・未来のレースを完全除外
    df = df[
        (df["日付"] != "") &
        (df["日付"] < target)
    ].copy()

    if df.empty:
        return pd.DataFrame()

    # 着順を数値化
    df["着順数値"] = numeric_series(
        df, "着順"
    )

    # 競走中止など数値でない結果は集計対象外
    df = df.dropna(
        subset=["着順数値"]
    )

    if df.empty:
        return pd.DataFrame()

    df["日付"] = pd.to_datetime(
        df["日付"],
        format="%Y%m%d",
        errors="coerce"
    )

    df = df.dropna(subset=["日付"])

    df = df.sort_values(
        ["馬識別キー", "日付"]
    )

    # 全過去成績
    features = aggregate_results(df)

    # 直近3走
    recent3 = (
        df.groupby("馬識別キー", group_keys=False)
        .tail(3)
    )

    recent3_features = aggregate_results(
        recent3,
        prefix="直近3走_"
    )

    features = features.merge(
        recent3_features,
        on="馬識別キー",
        how="left"
    )

    # 直近5走
    recent5 = (
        df.groupby("馬識別キー", group_keys=False)
        .tail(5)
    )

    recent5_features = aggregate_results(
        recent5,
        prefix="直近5走_"
    )

    features = features.merge(
        recent5_features,
        on="馬識別キー",
        how="left"
    )

    # 前走からの日数
    last_date = pd.to_datetime(
        features["過去最終出走日"],
        format="%Y%m%d",
        errors="coerce"
    )

    target_dt = pd.to_datetime(
        target,
        format="%Y%m%d"
    )

    features["前走からの日数"] = (
        target_dt - last_date
    ).dt.days

    # 競馬場・距離・馬場の経験数
    if "競馬場" in df.columns:

        course_count = df.groupby(
            "馬識別キー"
        )["競馬場"].nunique().rename(
            "過去競馬場数"
        )

        features = features.merge(
            course_count,
            on="馬識別キー",
            how="left"
        )

    if "距離" in df.columns:

        distance_count = df.groupby(
            "馬識別キー"
        )["距離"].nunique().rename(
            "過去距離数"
        )

        features = features.merge(
            distance_count,
            on="馬識別キー",
            how="left"
        )

    if "芝ダート区分" in df.columns:

        surface_count = df.groupby(
            "馬識別キー"
        )["芝ダート区分"].nunique().rename(
            "過去芝ダート区分数"
        )

        features = features.merge(
            surface_count,
            on="馬識別キー",
            how="left"
        )

    # 馬名を付加
    names = (
        df.sort_values("日付")
        .groupby("馬識別キー")["馬名"]
        .last()
        .rename("馬名")
    )

    features = features.merge(
        names,
        on="馬識別キー",
        how="left"
    )

    return features
