"""Minimal Streamlit entry point for UI work."""

import streamlit as st


st.set_page_config(page_title="KoEmoKit", page_icon="💬")
st.title("KoEmoKit")
st.write("한국어 문장의 감정 분류 결과를 비교하고 검토하는 프로젝트입니다.")

text = st.text_area("분석할 문장을 입력하세요")
if st.button("분석", disabled=not text.strip()):
    st.info("모델 연결 전 임시 화면입니다. 공통 predict() 인터페이스가 준비되면 결과를 표시합니다.")

