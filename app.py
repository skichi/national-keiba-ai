import streamlit as st
import pandas as pd
from engines import score_all, backtest_win

st.set_page_config(page_title="全国競馬・三位一体AI", page_icon="🏇", layout="wide")
st.title("🏇 全国競馬・三位一体AI")
st.caption("オオタケ式・にくじゃが式・Yoshi式の公開情報ベース仮説モデル。現在は検証用プロトタイプです。")

st.warning("現段階では3方式の本来の非公開計算式を再現したものではありません。実測データで検証・改善するための土台です。")
st.subheader("レースデータCSVを読み込む")
st.write("CSVには最低限、馬名・単勝オッズ・着順の列が必要です。各方式の特徴量列は任意です。")
uploaded = st.file_uploader("CSVファイル", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    st.write("読み込んだデータ", df.head(20))
    scored = score_all(df)
    st.subheader("3方式の評価と統合スコア")
    st.dataframe(scored, use_container_width=True)
    if "着順" in scored.columns and "単勝オッズ" in scored.columns:
        st.subheader("単勝の簡易検証")
        result = backtest_win(scored)
        st.metric("対象レース数", result["races"])
        st.metric("仮想回収率", f'{result["roi"]:.1f}%')
        st.metric("仮想収支", f'{result["profit"]:+,.0f}')
        st.caption("簡易検証値です。公式払戻データと購入条件を整備するまでは実際の回収率として扱わないでください。")
    st.download_button("評価結果CSVをダウンロード", scored.to_csv(index=False).encode("utf-8-sig"), "scores.csv", "text/csv")
else:
    st.info("まずはCSVをアップロードしてください。データ仕様と公式結果データの整備は次の工程で行います。")

st.divider()
st.subheader("開発ロードマップ")
st.markdown("""
1. 全国の地方競馬データを取り込む
2. 3方式を別々に再現・検証する
3. ばんえい専用モデルを追加する
4. 券種別・競馬場別にウォークフォワード検証する
5. 検証結果に基づいて統合AIを調整する
""")
