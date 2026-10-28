"""CSV integration screen. Run: python -m streamlit run app/csv_app.py"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from koemokit.dialogue_csv import read_dialogue_csv
from koemokit.csv_io import CSVValidationError
from koemokit.web_workflow import (
    PredictorConfigurationError, analyze_dialogue_upload, load_conversation_predictor,
)


EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "data/examples/sample_dialogues.csv"
FACTORY_ENV = "KOEMOKIT_PREDICTOR_FACTORY"


def _result_table(results):
    records = []
    for row in results:
        confidence = row["confidence"]
        review = row["needs_review"]
        is_mock = row["is_mock"]
        records.append({
            "ID": row["id"],
            "감정": row["emotion"],
            "예측 점수": "—" if confidence is None else f"{confidence:.1%}",
            "검토": "미판정" if review is None else "필요" if review else "불필요",
            "결과 유형": "가상 분석" if is_mock is True else "모델 결과" if is_mock is False else "유형 미확인",
            "첫 번째 발화": row["hs01"],
            "두 번째 발화": row["hs02"],
            "세 번째 발화": row.get("hs03", ""),
            "모델": row["model_id"] or "확인 안 됨",
        })
    return pd.DataFrame(records)


def main() -> None:
    st.set_page_config(page_title="KoEmoKit · CSV 분석", page_icon="💬", layout="wide")
    st.title("대화 CSV 분석")
    st.caption("파일 확인부터 대화별 결과·통계·다운로드까지 한 화면에서 확인하세요.")
    factory_spec = os.environ.get(FACTORY_ENV)

    with st.sidebar:
        st.markdown("### KoEmoKit")
        st.caption("한국어 대화 감정 분석")
        source = st.radio("입력 선택", ["CSV 업로드", "예제로 시작"], key="csv_source")
        encoding_label = st.selectbox("파일 인코딩", ["UTF-8 (기본)", "CP949"], key="csv_encoding")
        encoding = "utf-8-sig" if encoding_label == "UTF-8 (기본)" else "cp949"
        uploaded = None
        if source == "CSV 업로드":
            uploaded = st.file_uploader("대화 CSV 파일", type=["csv"], key="csv_upload",
                                        help="최대 20 MiB · 필수 열 id, hs01, hs02 · 선택 열 hs03")
        st.download_button("예제 CSV 받기", EXAMPLE_PATH.read_bytes(),
                           file_name="sample_dialogues.csv", mime="text/csv", key="csv_example_download")
        with st.expander("입력 형식 안내"):
            st.markdown("**한 행은 같은 사용자의 대화 한 건입니다.**")
            st.code("id,hs01,hs02,hs03\n001,내일 발표가 있어.,실수할까 봐 걱정돼.,준비를 다시 확인했어.", language="csv")
            st.caption("첫째·둘째 발화는 필수, 셋째 발화는 선택입니다. 각 발화는 최대 2,000자이며 다른 사람의 답변은 넣지 않습니다.")

    if factory_spec is None:
        st.warning("개발용 Mock 분석기입니다. 감정값은 화면·연동 확인용 가상 결과이며 예측 점수는 제공하지 않습니다.")
    else:
        st.info("서버에 연결된 분석기를 사용합니다. 결과 유형과 모델 정보는 분석 결과에서 확인할 수 있습니다.")

    data = None
    filename = ""
    if source == "예제로 시작":
        data, filename = EXAMPLE_PATH.read_bytes(), "sample_dialogues.csv"
    elif uploaded is not None:
        data, filename = uploaded.getvalue(), uploaded.name

    digest = None if data is None else hashlib.sha256(data).hexdigest()
    signature = (source, filename, digest, encoding, factory_spec)
    if st.session_state.get("csv_signature") != signature:
        st.session_state.pop("csv_report", None)
        st.session_state.pop("csv_error", None)
        st.session_state["csv_signature"] = signature
    if st.session_state.get("csv_provider_spec", object()) != factory_spec:
        st.session_state.pop("csv_provider", None)
        st.session_state["csv_provider_spec"] = factory_spec

    rows = None
    if data is None:
        st.info("왼쪽에서 CSV 파일을 올리거나 ‘예제로 시작’을 선택하세요.")
    else:
        try:
            rows = read_dialogue_csv(io.BytesIO(data), encoding=encoding)
        except (ValueError, TypeError, OSError, LookupError) as exc:
            st.error(f"파일을 확인해 주세요. {exc}")
        if rows is not None:
            st.subheader("입력 미리보기")
            st.caption(f"{filename} · 대화 {len(rows):,}건 · 아래 표는 최대 50행이며 분석은 전체 행을 사용합니다.")
            st.dataframe(pd.DataFrame(rows[:50]), hide_index=True, use_container_width=True)

    clicked = st.button("대화 분석하기", type="primary", key="csv_analyze", disabled=rows is None)
    if clicked:
        st.session_state.pop("csv_report", None)
        st.session_state.pop("csv_error", None)
        try:
            with st.spinner("대화별 분석 결과와 다운로드 파일을 준비하고 있습니다…"):
                if "csv_provider" not in st.session_state:
                    st.session_state["csv_provider"] = load_conversation_predictor(factory_spec)
                st.session_state["csv_report"] = analyze_dialogue_upload(
                    data, st.session_state["csv_provider"], encoding=encoding,
                )
        except (CSVValidationError, PredictorConfigurationError) as exc:
            st.session_state["csv_error"] = str(exc)
        except Exception:
            st.session_state["csv_error"] = "분석을 완료하지 못했습니다. 분석기 연결 상태를 확인해 주세요."

    if st.session_state.get("csv_error"):
        st.error(st.session_state["csv_error"])
    report = st.session_state.get("csv_report")
    if report is None:
        return

    st.divider()
    st.subheader("분석 결과")
    if any(row["is_mock"] is True for row in report.results):
        st.info("가상 분석 결과가 포함되어 있습니다. ‘가상 분석’ 표시를 확인하세요. 점수가 없는 값은 ‘—’로 표시합니다.")
    if any(row["is_mock"] is None for row in report.results):
        st.info("분석 유형을 제공하지 않은 행은 ‘유형 미확인’으로 구분합니다.")
    totals = st.columns(3)
    totals[0].metric("분석한 대화", f"{report.summary['total']:,}")
    totals[1].metric("검토 필요", f"{report.summary['review']['required']:,}")
    totals[2].metric("미판정", f"{report.summary['review']['unknown']:,}")

    st.dataframe(_result_table(report.results), hide_index=True, use_container_width=True)
    chart, details = st.columns([2, 1])
    distribution = pd.DataFrame([
        {"감정": row["emotion"], "대화 수": row["count"], "비율": f"{row['ratio']:.1%}"}
        for row in report.summary["emotions"]
    ])
    with chart:
        st.markdown("#### 감정별 대화 수")
        st.bar_chart(distribution.set_index("감정")[["대화 수"]])
    with details:
        st.markdown("#### 감정 분포")
        st.dataframe(distribution, hide_index=True, use_container_width=True)

    st.markdown("#### 결과 내려받기")
    st.caption("전체 결과를 내려받습니다. 원래 ID·발화·추가 컬럼과 분석 정보가 함께 저장됩니다.")
    downloads = st.columns(2)
    downloads[0].download_button("CSV 다운로드", report.csv_data, file_name="dialogue_results.csv",
                                 mime="text/csv", key="csv_download")
    downloads[1].download_button("JSON 다운로드", report.json_data, file_name="dialogue_results.json",
                                 mime="application/json", key="csv_json_download")


if __name__ == "__main__":
    main()
