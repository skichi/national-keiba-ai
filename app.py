
import streamlit as st
import pandas as pd
import zipfile
import re
from io import BytesIO

from history import (
    import_zip,
    load_history,
    build_past_features,
    make_horse_key
)

# -------------------------
# アプリ設定
# -------------------------

st.set_page_config(
    page_title="全国競馬・三位一体AI",
    page_icon="🏇",
    layout="wide"
)

st.title("🏇 全国競馬・三位一体AI")
st.subheader("中央・地方・ばんえい対応 / 回収率重視")

st.warning(
    "データ漏洩防止：予想対象レースより後の成績は使用しません。"
    "着順・確定タイム・人気・払戻などは予想用データから除外します。"
)

# -------------------------
# 共通処理
# -------------------------

def normalize_date(value):
    if pd.isna(value):
        return ""

    digits = re.sub(r"\D", "", str(value))
    return digits[:8] if len(digits) >= 8 else ""


def read_csv(raw):
    last_error = None

    for enc in ("cp932", "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(
                BytesIO(raw),
                encoding=enc,
                low_memory=False,
                dtype=str
            )
        except Exception as e:
            last_error = e

    raise last_error


def classify(name, df):
    cols = set(map(str, df.columns))

    if (
        "単勝組番" in cols
        or any("払戻金" in c for c in cols)
    ):
        return "払戻"

    if {
        "馬番", "馬名", "騎手名",
        "負担重量", "調教師"
    }.issubset(cols):
        return "馬データ"

    if {
        "発走時刻", "距離",
        "頭数", "芝ダート区分"
    }.issubset(cols):
        return "レース一覧"

    return "未判定"


def add_key(df):
    d = df.copy()

    required = [
        "競馬場",
        "競走年月日",
        "レース番号"
    ]

    if not set(required).issubset(d.columns):
        return None

    d["競走年月日"] = (
        d["競走年月日"].apply(normalize_date)
    )

    for col in ["競馬場", "レース番号"]:
        d[col] = (
            d[col].astype("string")
            .str.replace(r"\.0$", "", regex=True)
            .str.strip()
        )

    d["レースID"] = (
        d["競馬場"].fillna("") + "_" +
        d["競走年月日"].fillna("") + "_" +
        d["レース番号"].fillna("")
    )

    return d


# -------------------------
# 予想用・結果用データ分離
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
    "確定",
    "コーナー通過順位"
]


def split_prediction_and_result(df):
    excluded = [
        col for col in df.columns
        if any(
            word in str(col)
            for word in EXCLUDED_WORDS
        )
    ]

    prediction = df.drop(
        columns=excluded,
        errors="ignore"
    ).copy()

    result = df.copy()

    return prediction, result, excluded


# -------------------------
# 過去成績を日付ごとに結合
# -------------------------

def attach_past_features(prediction_horses):

    if prediction_horses.empty:
        return prediction_horses

    horses = make_horse_key(
        prediction_horses.copy()
    )

    horses["競走年月日"] = (
        horses["競走年月日"].apply(normalize_date)
    )

    output = []

    dates = sorted(
        horses["競走年月日"].dropna().unique()
    )

    for target_date in dates:

        if not target_date:
            continue

        daily = horses[
            horses["競走年月日"] == target_date
        ].copy()

        # 対象日より前の成績だけを集計
        features = build_past_features(
            target_date
        )

        if features.empty:
            daily["過去成績取得済み"] = False
            output.append(daily)
            continue

        # 馬名は元の出走馬データを使う
        if "馬名" in features.columns:
            features = features.drop(
                columns=["馬名"]
            )

        # 同じ馬の重複がないか確認
        features = features.drop_duplicates(
            subset=["馬識別キー"],
            keep="last"
        )

        merged = daily.merge(
            features,
            on="馬識別キー",
            how="left",
            validate="many_to_one"
        )

        merged["過去成績取得済み"] = (
            merged["過去出走数"].notna()
            if "過去出走数" in merged.columns
            else False
        )

        output.append(merged)

    if not output:
        return horses

    return pd.concat(
        output,
        ignore_index=True
    )


# -------------------------
# ZIP・CSVアップロード
# -------------------------

uploaded = st.file_uploader(
    "公式ZIPまたはCSVを選択",
    type=["zip", "csv"]
)

if uploaded:

    raw_files = {}

    if uploaded.name.lower().endswith(".zip"):

        try:
            with zipfile.ZipFile(uploaded) as z:

                for name in z.namelist():

                    if not name.lower().endswith(".csv"):
                        continue

                    if name.startswith("__MACOSX/"):
                        continue

                    raw_files[name] = read_csv(
                        z.read(name)
                    )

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

    st.header("① 読み込み結果")

    for name, df in raw_files.items():

        kind = classify(name, df)

        st.write(
            f"**{name}** — {kind} — "
            f"{len(df):,}行 × {len(df.columns)}列"
        )

        keyed = add_key(df)

        if keyed is None:
            st.warning(
                f"{name}: レースIDを作成できません"
            )
            continue

        tables[kind].append(keyed)

    races = (
        pd.concat(
            tables["レース一覧"],
            ignore_index=True
        )
        if tables["レース一覧"]
        else pd.DataFrame()
    )

    horses = (
        pd.concat(
            tables["馬データ"],
            ignore_index=True
        )
        if tables["馬データ"]
        else pd.DataFrame()
    )

    payouts = (
        pd.concat(
            tables["払戻"],
            ignore_index=True
        )
        if tables["払戻"]
        else pd.DataFrame()
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("レース一覧", len(races))
    c2.metric("馬データ", len(horses))
    c3.metric("払戻データ", len(payouts))

    # -------------------------
    # データ品質検査
    # -------------------------

    if not races.empty and not horses.empty:

        st.divider()
        st.header("② データ品質チェック")

        st.write(
            "レース一覧のレース数:",
            races["レースID"].nunique()
        )

        st.write(
            "馬データのレース数:",
            horses["レースID"].nunique()
        )

        if "馬番" in horses.columns:

            st.write(
                "馬番欠損:",
                horses["馬番"].isna().sum()
            )

            duplicate_horses = horses.duplicated(
                ["レースID", "馬番"],
                keep=False
            ).sum()

            st.write(
                "レース内の馬番重複行:",
                duplicate_horses
            )

        duplicate_races = races.duplicated(
            ["レースID"],
            keep=False
        ).sum()

        st.write(
            "レース一覧の重複行:",
            duplicate_races
        )

        race_ids = set(
            races["レースID"].dropna()
        )

        horse_ids = set(
            horses["レースID"].dropna()
        )

        st.write(
            "馬データとレース一覧の一致:",
            len(race_ids & horse_ids),
            "レース"
        )

        # -------------------------
        # 発走前データ作成
        # -------------------------

        st.divider()
        st.header("③ 発走前データ作成")

        prediction_horses, result_horses, excluded_horses = (
            split_prediction_and_result(horses)
        )

        prediction_races, result_races, excluded_races = (
            split_prediction_and_result(races)
        )

        prediction_races = (
            prediction_races.drop_duplicates(
                "レースID",
                keep="last"
            )
        )

        # 払戻データは結合しない
        try:

            prediction_data = prediction_horses.merge(
                prediction_races,
                on="レースID",
                how="left",
                suffixes=("", "_レース"),
                validate="many_to_one"
            )

        except Exception as e:

            st.error(
                f"レースデータ結合エラー: {e}"
            )
            st.stop()

        st.success(
            "発走前データを作成しました。"
        )

        st.write(
            f"予想用データ: {len(prediction_data):,}頭分"
        )

        # -------------------------
        # 過去成績結合
        # -------------------------

        st.divider()
        st.header("④ 過去成績の自動結合")

        if st.button(
            "過去成績を出走馬に結合する",
            type="primary"
        ):

            try:

                enriched_data = attach_past_features(
                    prediction_data
                )

                st.session_state[
                    "enriched_prediction_data"
                ] = enriched_data

                st.success(
                    "過去成績の結合が完了しました。"
                )

            except Exception as e:

                st.error(
                    f"過去成績の結合エラー: {e}"
                )

        if "enriched_prediction_data" in st.session_state:

            enriched_data = st.session_state[
                "enriched_prediction_data"
            ]

            matched = (
                enriched_data["過去成績取得済み"].sum()
                if "過去成績取得済み" in enriched_data.columns
                else 0
            )

            st.metric(
                "過去成績を取得できた馬",
                f"{int(matched):,}頭"
            )

            st.metric(
                "予想用データ総数",
                f"{len(enriched_data):,}頭"
            )

            st.dataframe(
                enriched_data.head(30),
                use_container_width=True
            )

            st.download_button(
                "過去成績結合済みCSVをダウンロード",
                enriched_data.to_csv(
                    index=False,
                    encoding="utf-8-sig"
                ),
                "prediction_with_history.csv",
                "text/csv"
            )

        st.write(
            "予想用データから除外した馬データ項目:",
            excluded_horses
        )

        st.write(
            "予想用データから除外したレース項目:",
            excluded_races
        )

        # -------------------------
        # 結果・払戻データ
        # -------------------------

        st.divider()
        st.header("⑤ 結果・払戻データ")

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
                "払戻データのレース数:",
                len(payout_ids)
            )

            missing = sorted(
                race_ids - payout_ids
            )

            if missing:

                st.warning(
                    f"払戻データ未収録: {len(missing)}レース"
                )

        st.info(
            "払戻データは予想用データに結合していません。"
        )

        # -------------------------
        # ダウンロード
        # -------------------------

        st.divider()
        st.header("⑥ データ出力")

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

# -------------------------
# 過去データ蓄積・管理
# -------------------------

st.divider()
st.header("⑦ 過去データ蓄積・管理")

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
                f"過去データを蓄積しました。"
                f"現在の登録行数: {count:,}"
            )

        except Exception as e:

            st.error(
                f"取込エラー: {e}"
            )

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

# -------------------------
# 過去走データ検査
# -------------------------

st.divider()
st.header("⑧ 過去走データの検査")

target_date = st.text_input(
    "予想対象日（YYYYMMDD）",
    value="20261216"
)

if st.button("過去成績を集計する"):

    try:

        features = build_past_features(
            target_date
        )

        if features.empty:

            st.warning(
                "集計できる過去成績がありません。"
            )

        else:

            st.success(
                f"過去成績を集計しました。"
                f"対象馬数: {len(features):,}"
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

    except Exception as e:

        st.error(
            f"集計エラー: {e}"
        )

# -------------------------
# 今後の開発工程
# -------------------------

st.divider()
st.header("⑨ 次の開発工程")

st.markdown("""
1. 発走前データと過去成績の結合検証
2. 競馬場別・距離別・馬場別の成績強化
3. オオタケ式予想ロジックの再現
4. にくじゃが式予想ロジックの再現
5. Yoshi式予想ロジックの再現
6. 3方式と独自AIの統合
7. 券種別・競馬場別バックテスト
8. 中央・地方・ばんえいの専用AI開発
""")

st.caption(
    "注意：この段階では予想モデルの学習・実際の馬券購入は行いません。"
)
