"""KoEmoKit integrated Streamlit UI."""

import streamlit as st
from csv_app import main as csv_main

st.title("KoEmoKit")
st.write("한국어 문장의 감정 분류 결과를 비교하고 검토하는 프로젝트입니다.")

tab1, tab2 = st.tabs(["문장 감정 분석", "CSV 대화 분석"])

with tab1:
    st.subheader("문장 감정 분석")

    text = st.text_area("분석할 문장을 입력하세요")

    if st.button("분석", disabled=not text.strip()):
        st.info("모델 연결 전 임시 화면입니다.")

with tab2:
    csv_main()
