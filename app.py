import streamlit as st
import pandas as pd
import zipfile
from io import BytesIO

st.set_page_config(page_title="全国競馬・三位一体AI", page_icon="🏇", layout="wide")
st.title("🏇 全国競馬・三位一体AI")
st.caption("全国地方競馬データの取込・検証画面")

st.info("現在は公式ZIP内CSVの読込・項目確認段階です。予想スコアや回収率は、データの結合と発走前情報の切り分けを確認してから計算します。")

uploaded = st.file_uploader("地方競馬公式のレース情報ZIP、またはCSVを選択", type=["zip", "csv"])

def read_csv_bytes(raw):
    last_error = None
    for enc in ("cp932", "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(BytesIO(raw), encoding=enc, low_memory=False)
        except Exception as e:
            last_error = e
    raise last_error

if uploaded is not None:
    files = {}
    if uploaded.name.lower().endswith(".zip"):
        try:
            with zipfile.ZipFile(uploaded) as zf:
                for name in zf.namelist():
                    if name.lower().endswith(".csv"):
                        files[name.split("/")[-1]] = read_csv_bytes(zf.read(name))
        except Exception as e:
            st.error(f"ZIPを読み込めませんでした: {e}")
    else:
        try:
            files[uploaded.name] = read_csv_bytes(uploaded.getvalue())
        except Exception as e:
            st.error(f"CSVを読み込めませんでした: {e}")

    if files:
        st.success(f"{len(files)}個のCSVを読み込みました")
        for name, df in files.items():
            with st.expander(f"{name} — {len(df):,}行 / {len(df.columns)}列", expanded=True):
                st.write("列名")
                st.code(" / ".join(map(str, df.columns)))
                st.dataframe(df.head(8), use_container_width=True)
        all_columns = set()
        for df in files.values():
            all_columns.update(map(str, df.columns))
        st.subheader("公式データ項目の確認")
        checks = {
            "出馬表": ["競馬場", "競走年月日", "レース番号", "馬番", "馬名", "騎手名", "着順"],
            "レース一覧": ["競馬場", "競走年月日", "レース番号", "距離", "馬場"],
            "払戻金": ["競馬場", "競走年月日", "レース番号", "単勝払戻金（円）"],
        }
        for label, cols in checks.items():
            found = [c for c in cols if c in all_columns]
            st.write(f"**{label}**: {len(found)}/{len(cols)}項目確認")
        st.caption("項目名が確認できたら、次にレースIDの生成・出馬表と払戻の結合・ばんえい分離を実装します。")

st.divider()
st.subheader("開発順序")
st.markdown("""
1. 公式ZIPのCSV構造を確認
2. レースIDを作り、出馬表・レース一覧・払戻を結合
3. 予想時点で利用可能な情報だけを抽出
4. オオタケ式・にくじゃが式・Yoshi式を個別検証
5. 全券種の回収率を検証し、統合AIを構築
6. ばんえい専用モデルを追加
""")
