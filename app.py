import streamlit as st
import pandas as pd
import zipfile
from io import BytesIO

st.set_page_config(page_title="全国競馬・三位一体AI", page_icon="🏇", layout="wide")
st.title("🏇 全国競馬・三位一体AI")
st.subheader("公式データ結合・検証準備")

st.warning(
    "重要：現在読み込んでいる馬データには「着順・タイム・上がり3F・人気」が含まれています。"
    "レース後に確定する項目を予想特徴量に混ぜるとデータ漏洩になります。"
    "この画面では結合と項目分離まで行い、予想モデルにはまだ投入しません。"
)

uploaded = st.file_uploader("公式ZIPまたはCSVを選択", type=["zip", "csv"])

def read_csv(raw):
    last = None
    for enc in ("cp932", "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(BytesIO(raw), encoding=enc, low_memory=False)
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

def add_key(df):
    d = df.copy()
    required = ["競馬場", "競走年月日", "レース番号"]
    if not set(required).issubset(d.columns):
        return None
    d["競走年月日"] = d["競走年月日"].astype(str).str.replace(r"\\.0$", "", regex=True).str.strip()
    d["レース番号"] = d["レース番号"].astype(str).str.replace(r"\\.0$", "", regex=True).str.strip()
    d["レースID"] = (
        d["競馬場"].astype(str).str.strip() + "_" +
        d["競走年月日"] + "_" + d["レース番号"]
    )
    return d

if uploaded:
    raw_files = {}
    if uploaded.name.lower().endswith(".zip"):
        try:
            with zipfile.ZipFile(uploaded) as z:
                for n in z.namelist():
                    if n.lower().endswith(".csv") and not n.startswith("__MACOSX/"):
                        raw_files[n] = read_csv(z.read(n))
        except Exception as e:
            st.error(f"ZIPの読み込みに失敗: {e}")
    else:
        try:
            raw_files[uploaded.name] = read_csv(uploaded.getvalue())
        except Exception as e:
            st.error(f"CSVの読み込みに失敗: {e}")

    tables = {}
    for name, df in raw_files.items():
        kind = classify(name, df)
        st.write(f"**{name}** — {kind} — {len(df):,}行 × {len(df.columns)}列")
        if kind != "未判定":
            keyed = add_key(df)
            if keyed is not None:
                tables.setdefault(kind, []).append(keyed)

    if tables:
        st.divider()
        st.subheader("データ結合チェック")
        for kind in ("レース一覧", "馬データ", "払戻"):
            frames = tables.get(kind, [])
            st.write(f"{kind}: {sum(len(x) for x in frames):,}行 / {len(frames)}ファイル")

        if "馬データ" in tables:
            horses = pd.concat(tables["馬データ"], ignore_index=True)
            st.write(f"馬データのレース数: {horses['レースID'].nunique():,}")
            if "馬番" in horses.columns:
                st.write(f"馬データの馬番欠損: {horses['馬番'].isna().sum():,}")
        if "レース一覧" in tables:
            races = pd.concat(tables["レース一覧"], ignore_index=True)
            st.write(f"レース一覧のレース数: {races['レースID'].nunique():,}")
        if "払戻" in tables:
            payouts = pd.concat(tables["払戻"], ignore_index=True)
            st.write(f"払戻データのレース数: {payouts['レースID'].nunique():,}")

        if all(k in tables for k in ("レース一覧", "馬データ", "払戻")):
            races = pd.concat(tables["レース一覧"], ignore_index=True)
            horses = pd.concat(tables["馬データ"], ignore_index=True)
            payouts = pd.concat(tables["払戻"], ignore_index=True)
            # race-level context -> each horse; payout kept separate to avoid accidental leakage
            merged = horses.merge(
                races.drop_duplicates("レースID"),
                on="レースID", how="left", suffixes=("", "_レース")
            )
            payout_cols = ["レースID"] + [
                c for c in payouts.columns
                if "払戻金" in c or "組番" in c or "人気" in c
            ]
            payout_summary = payouts[payout_cols].drop_duplicates("レースID")
            merged = merged.merge(payout_summary, on="レースID", how="left", suffixes=("", "_払戻"))
            st.success("3種類のデータをレースIDで結合しました（結合結果の確認用）。")
            st.write(f"結合後: {len(merged):,}頭分 / {merged['レースID'].nunique():,}レース")
            st.dataframe(merged.head(15), use_container_width=True)
            st.download_button(
                "結合データCSVをダウンロード",
                merged.to_csv(index=False).encode("utf-8-sig"),
                "joined_race_data_check.csv",
                "text/csv"
            )
        else:
            st.info("3種類のCSVが同じZIP内にそろっているか確認してください。")

st.divider()
st.subheader("次の開発工程")
st.markdown("""
1. レースID・馬番の重複と欠損を検査
2. 発走前に分かる項目とレース後に確定する項目を分離
3. 過去走データを時系列で作成
4. 3方式を個別に再現・検証
5. 券種別の払戻計算とウォークフォワード検証
""")
