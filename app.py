
import streamlit as st
import pandas as pd
import zipfile
from io import BytesIO
from history import import_zip, load_history, build_past_features
st.set_page_config(
    page_title="全国競馬・三位一体AI",
    page_icon="🏇",
    layout="wide"
)

st.title("🏇 全国競馬・三位一体AI")
st.subheader("発走前データ・結果データ完全分離版")

st.warning(
    "データ漏洩防止：着順・タイム・上がり3F・人気・払戻金など、"
    "予想時点で確認できない項目は予想用データから除外します。"
)

uploaded = st.file_uploader(
    "公式ZIPまたはCSVを選択",
    type=["zip", "csv"]
)

# -------------------------
# CSV読み込み
# -------------------------

def read_csv(raw):
    last = None
    for enc in ("cp932", "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(
                BytesIO(raw),
                encoding=enc,
                low_memory=False
            )
        except Exception as e:
            last = e
    raise last


def classify(name, df):
    cols = set(map(str, df.columns))

    if {"単勝組番", "単勝払戻金（円）"}.issubset(cols):
        return "払戻"

    if {"馬番", "馬名", "騎手名", "負担重量", "調教師"}.issubset(cols):
        return "馬データ"

    if {"発走時刻", "距離", "頭数", "芝ダート区分"}.issubset(cols):
        return "レース一覧"

    return "未判定"


# -------------------------
# レースID作成
# -------------------------

def add_key(df):
    d = df.copy()

    required = ["競馬場", "競走年月日", "レース番号"]

    if not set(required).issubset(d.columns):
        return None

    for col in required:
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


# -------------------------
# 予想に使わない項目
# -------------------------

EXCLUDED_WORDS = [
    "着順",
    "確定着順",
    "タイム",
    "着差",
    "上がり",
    "上り",
    "人気",
    "払戻",
    "払戻金",
    "確定",
    "コーナー通過順位"
]


def split_prediction_and_result(df):
    excluded = [
        col for col in df.columns
        if any(word in str(col) for word in EXCLUDED_WORDS)
    ]

    prediction = df.drop(
        columns=excluded,
        errors="ignore"
    ).copy()

    result = df.copy()

    return prediction, result, excluded


# -------------------------
# ZIP・CSV処理
# -------------------------

if uploaded:

    raw_files = {}

    if uploaded.name.lower().endswith(".zip"):
        try:
            with zipfile.ZipFile(uploaded) as z:
                for name in z.namelist():
                    if (
                        name.lower().endswith(".csv")
                        and not name.startswith("__MACOSX/")
                    ):
                        raw_files[name] = read_csv(z.read(name))
        except Exception as e:
            st.error(f"ZIP読み込みエラー: {e}")
            st.stop()

    else:
        try:
            raw_files[uploaded.name] = read_csv(
                uploaded.getvalue()
            )
        except Exception as e:
            st.error(f"CSV読み込みエラー: {e}")
            st.stop()

    tables = {
        "レース一覧": [],
        "馬データ": [],
        "払戻": [],
        "未判定": []
    }

    for name, df in raw_files.items():
        kind = classify(name, df)

        st.write(
            f"**{name}** — {kind} — "
            f"{len(df):,}行 × {len(df.columns)}列"
        )

        keyed = add_key(df)

        if keyed is None:
            st.warning(f"{name}: レースIDを作成できません")
            continue

        tables[kind].append(keyed)

    races = pd.concat(
        tables["レース一覧"], ignore_index=True
    ) if tables["レース一覧"] else pd.DataFrame()

    horses = pd.concat(
        tables["馬データ"], ignore_index=True
    ) if tables["馬データ"] else pd.DataFrame()

    payouts = pd.concat(
        tables["払戻"], ignore_index=True
    ) if tables["払戻"] else pd.DataFrame()

    st.divider()
    st.header("① 読み込み結果")

    c1, c2, c3 = st.columns(3)
    c1.metric("レース一覧", len(races))
    c2.metric("馬データ", len(horses))
    c3.metric("払戻データ", len(payouts))

    if not races.empty and not horses.empty:

        st.divider()
        st.header("② データ品質チェック")

        st.write(
            f"レース一覧のレース数: "
            f"{races['レースID'].nunique():,}"
        )

        st.write(
            f"馬データのレース数: "
            f"{horses['レースID'].nunique():,}"
        )

        if "馬番" in horses.columns:
            st.write(
                f"馬番欠損: "
                f"{horses['馬番'].isna().sum():,}"
            )

            duplicate_horses = horses.duplicated(
                ["レースID", "馬番"],
                keep=False
            ).sum()

            st.write(
                f"レース内の馬番重複行: "
                f"{duplicate_horses:,}"
            )

        duplicate_races = races.duplicated(
            ["レースID"],
            keep=False
        ).sum()

        st.write(
            f"レース一覧の重複行: {duplicate_races:,}"
        )

        race_ids = set(races["レースID"].dropna())
        horse_ids = set(horses["レースID"].dropna())

        st.write(
            f"馬データとレース一覧の一致: "
            f"{len(race_ids & horse_ids):,}レース"
        )

        # -------------------------
        # ③ 発走前データ作成
        # -------------------------

        st.divider()
        st.header("③ 発走前データの作成")

        prediction_horses, result_horses, excluded_horses = (
            split_prediction_and_result(horses)
        )

        prediction_races, result_races, excluded_races = (
            split_prediction_and_result(races)
        )

        # レース一覧は1レース1行にする
        prediction_races = prediction_races.drop_duplicates(
            "レースID"
        )

        # 払戻データは絶対に結合しない
        prediction_data = prediction_horses.merge(
            prediction_races,
            on="レースID",
            how="left",
            suffixes=("", "_レース"),
            validate="many_to_one"
        )

        st.success("発走前データを作成しました。")

        st.write(
            f"予想用データ: {len(prediction_data):,}頭分"
        )

        st.write(
            f"予想用データのレース数: "
            f"{prediction_data['レースID'].nunique():,}"
        )

        st.write("予想用データから除外した馬データ項目")
        st.write(excluded_horses)

        st.write("予想用データから除外したレース項目")
        st.write(excluded_races)

        st.dataframe(
            prediction_data.head(15),
            use_container_width=True
        )

        # -------------------------
        # ④ 結果・払戻は独立管理
        # -------------------------

        st.divider()
        st.header("④ 結果・払戻データ")

        st.write(
            f"結果検証用馬データ: {len(result_horses):,}行"
        )

        st.write(
            f"払戻データ: {len(payouts):,}行"
        )

        if not payouts.empty:
            payout_ids = set(
                payouts["レースID"].dropna()
            )

            st.write(
                f"払戻データのレース数: "
                f"{len(payout_ids):,}"
            )

            missing = sorted(race_ids - payout_ids)

            if missing:
                st.warning(
                    f"払戻データ未収録: {len(missing)}レース"
                )
                st.write(missing)

        st.info(
            "払戻データは予想用データに結合していません。"
            "結果検証時に別途照合します。"
        )

        # -------------------------
        # ⑤ ダウンロード
        # -------------------------

        st.divider()
        st.header("⑤ データ出力")

        st.download_button(
            "予想用データCSV",
            prediction_data.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),
            "prediction_data.csv",
            "text/csv"
        )

        st.download_button(
            "結果検証用馬データCSV",
            result_horses.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),
            "result_horses.csv",
            "text/csv"
        )

        if not payouts.empty:
            st.download_button(
                "払戻専用CSV",
                payouts.to_csv(
                    index=False,
                    encoding="utf-8-sig"
                ),
                "payout_data.csv",
                "text/csv"
            )

        st.success(
            "データ分離完了。予想モデルへの投入はまだ行っていません。"
        )

    else:
        st.warning(
            "レース一覧と馬データの両方が必要です。"
        )

st.divider()
st.subheader("次の開発工程")

st.markdown("""
1. 発走前データの検査
2. 過去走データを時系列で作成
3. オオタケ式・にくじゃが式・Yoshi式を個別に再現
4. 各方式のバックテスト
5. 3方式の統合AIを構築
6. 券種別・競馬場別の回収率を検証
""")

st.divider()
st.header("⑥ 過去データ蓄積・管理")

history_zip = st.file_uploader(
    "過去の公式競馬データZIPを追加",
    type=["zip"],
    key="history_zip"
)

if history_zip is not None:
    if st.button("過去データを蓄積する"):
        try:
            count = import_zip(history_zip)
            st.success(
                f"過去データを蓄積しました。現在の登録行数: {count:,}"
            )
        except Exception as e:
            st.error(f"取込エラー: {e}")

history = load_history()

st.metric(
    "蓄積済み馬データ",
    f"{len(history):,}行"
)

if not history.empty:
    if "競走年月日" in history.columns:
        st.write(
            "収録期間:",
            history["競走年月日"].min(),
            "～",
            history["競走年月日"].max()
        )

    st.download_button(
        "蓄積データをバックアップ",
        history.to_csv(
            index=False,
            encoding="utf-8-sig"
        ),
        "horse_history.csv",
        "text/csv"
    )

st.divider()
st.header("⑦ 過去走データの検査")

target_date = st.text_input(
    "予想対象日（YYYYMMDD）",
    value="20261211"
)

if st.button("過去成績を集計する"):
    features = build_past_features(target_date)

    if features.empty:
        st.warning(
            "集計できる過去成績がありません。"
            "着順データや日付を確認してください。"
        )
    else:
        st.success(
            f"過去成績を集計しました。対象馬数: {len(features):,}"
        )

        st.dataframe(
            features,
            use_container_width=True
        )

        st.download_button(
            "過去成績CSVをダウンロード",
            features.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),
            "past_features.csv",
            "text/csv"
        )
