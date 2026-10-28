"""KoEmoKit integrated Streamlit UI."""

import streamlit as st
from csv_app import main as csv_main

st.set_page_config(page_title="KoEmoKit", page_icon="💬", layout="wide")

st.title("KoEmoKit")
st.write("한국어 문장의 감정 분류 결과를 비교하고 검토하는 프로젝트입니다.")

tab1, tab2 = st.tabs(["단일 문장 분석 · 준비 중", "CSV 대화 분석"])

with tab1:
    st.subheader("단일 문장 분석")
    st.info("단일 문장 분석은 아직 지원하지 않습니다. 현재는 CSV 대화 분석을 이용해 주세요.")
    st.text_area("분석할 문장을 입력하세요", disabled=True)
    st.button("분석", disabled=True)

with tab2:
    csv_main()