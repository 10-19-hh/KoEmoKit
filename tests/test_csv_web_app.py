"""User-facing CSV app flows, without network access or model downloads."""

import csv
import io
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from koemokit.predictors import MockPredictor
from koemokit.schema import LABEL_SET_VERSION, Prediction


ROOT = Path(__file__).resolve().parents[1]
CSV_APP = ROOT / "app" / "csv_app.py"
INTEGRATED_APP = ROOT / "app" / "streamlit_app.py"
SAMPLE = ROOT / "data" / "examples" / "sample_dialogues.csv"
FACTORY_ENV = "KOEMOKIT_PREDICTOR_FACTORY"


@pytest.fixture(autouse=True)
def default_model_configuration(monkeypatch):
    monkeypatch.delenv(FACTORY_ENV, raising=False)


@pytest.fixture
def configured_provider(monkeypatch):
    """Install a local provider behind the same public factory as a real model."""
    module = ModuleType("koemokit_test_web_provider")
    module.instances = []
    module.calls = []

    class LocalProvider:
        def predict_conversation(self, conversation):
            module.calls.append(conversation)
            return Prediction(
                conversation.text,
                "기쁨",
                0.8,
                model_id="local-test-conversation-v1",
                is_mock=False,
            )

    def create():
        provider = LocalProvider()
        module.instances.append(provider)
        return provider

    module.create = create
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv(FACTORY_ENV, f"{module.__name__}:create")
    return module


@pytest.fixture(params=[CSV_APP, INTEGRATED_APP], ids=["csv", "integrated"])
def app_path(request):
    return request.param


def start_app(app_path):
    app = AppTest.from_file(app_path, default_timeout=15).run()
    assert not app.exception
    return app

def use_example(app):
    app.radio(key="csv_source").set_value("예제로 시작").run()
    assert not app.exception
    return app


def analyze(app):
    assert not app.button(key="csv_analyze").disabled
    app.button(key="csv_analyze").click().run()
    assert not app.exception
    return app


def report_exists(app):
    return "csv_report" in app.session_state and app.session_state["csv_report"] is not None


def result_downloads(app):
    return [
        button for button in app.download_button
        if button.key in {"csv_download", "csv_json_download"}
    ]


def upload(app, data, name="dialogues.csv"):
    app.file_uploader(key="csv_upload").set_value((name, data, "text/csv")).run()
    assert not app.exception
    return app


def test_initial_upload_is_empty_and_explicitly_identifies_mock(app_path):
    app = start_app(app_path)
    assert app.radio(key="csv_source").value == "CSV 업로드"
    assert app.button(key="csv_analyze").disabled
    assert not report_exists(app)
    assert not result_downloads(app)
    assert any("mock" in warning.value.lower() for warning in app.warning)
    assert not app.text_input


def test_example_results_and_downloads_preserve_unknown_values(monkeypatch, app_path):
    downloads = []
    original = DeltaGenerator.download_button

    def record_download(container, label, data, *args, **kwargs):
        downloads.append((label, data, kwargs.get("file_name"), kwargs.get("mime")))
        return original(container, label, data, *args, **kwargs)

    monkeypatch.setattr(DeltaGenerator, "download_button", record_download)
    app = analyze(use_example(start_app(app_path)))
    report = app.session_state["csv_report"]
    assert len(report.results) == 3
    assert [metric.value for metric in app.metric] == ["3", "0", "3"]
    assert all(row["confidence"] is None for row in report.results)
    assert all(row["needs_review"] is None for row in report.results)
    assert all(row["is_mock"] is True for row in report.results)
    assert all(row["label_set_version"] == LABEL_SET_VERSION for row in report.results)
    assert report.results[1]["hs03"] == ""

    records = [frame.value.to_dict("records") for frame in app.dataframe]
    assert any(any("—" in row.values() for row in table) for table in records)
    assert any(
        any("mock-conversation-v1" in row.values() for row in table)
        for table in records
    )
    csv_payload = next(data for _, data, name, _ in downloads if name == "dialogue_results.csv")
    json_payload = next(data for _, data, name, _ in downloads if name == "dialogue_results.json")
    assert csv_payload == report.csv_data
    assert json_payload == report.json_data
    csv_rows = list(csv.DictReader(io.StringIO(csv_payload.decode("utf-8-sig"))))
    assert [row["id"] for row in csv_rows] == ["001", "002", "003"]
    assert all(row["confidence"] == row["needs_review"] == "" for row in csv_rows)
    assert json.loads(json_payload) == {"results": report.results, "summary": report.summary}
    assert len(result_downloads(app)) == 2


def test_configured_provider_runs_only_on_analyze_and_survives_download_reruns(configured_provider, app_path):
    app = use_example(start_app(app_path))
    assert configured_provider.calls == []
    analyze(app)
    assert len(configured_provider.instances) == 1
    assert len(configured_provider.calls) == 3
    report = app.session_state["csv_report"]
    assert all(row["is_mock"] is False for row in report.results)
    assert all(row["model_id"] == "local-test-conversation-v1" for row in report.results)
    app.run()
    app.download_button(key="csv_download").click().run()
    assert not app.exception
    assert app.session_state["csv_report"] == report
    assert len(configured_provider.instances) == 1
    assert len(configured_provider.calls) == 3
    analyze(app)
    assert len(configured_provider.instances) == 1
    assert len(configured_provider.calls) == 6


def test_source_change_removes_old_results_and_downloads(app_path):
    app = analyze(use_example(start_app(app_path)))
    app.radio(key="csv_source").set_value("CSV 업로드").run()
    assert not app.exception
    assert not report_exists(app)
    assert not result_downloads(app)
    assert app.button(key="csv_analyze").disabled


def test_file_replacement_clears_results_and_invalid_input_cannot_call_model(configured_provider, app_path):
    app = analyze(upload(start_app(app_path), SAMPLE.read_bytes()))
    assert len(configured_provider.calls) == 3
    invalid = "id,hs01,hs02\ninvalid,첫 발화,\n".encode("utf-8-sig")
    upload(app, invalid)
    assert app.error
    assert app.button(key="csv_analyze").disabled
    assert not report_exists(app)
    assert not result_downloads(app)
    assert len(configured_provider.calls) == 3


def test_changing_encoding_clears_report_and_cp949_upload_can_be_analyzed(app_path):
    data = "id,hs01,hs02,hs03\n001,오늘 일이 끝났어.,마음이 기뻐.,\n".encode("cp949")
    app = upload(start_app(app_path), data)
    assert app.error
    assert app.button(key="csv_analyze").disabled
    app.selectbox(key="csv_encoding").select("CP949").run()
    analyze(app)
    assert app.session_state["csv_report"].results[0]["hs01"] == "오늘 일이 끝났어."
    app.selectbox(key="csv_encoding").select("UTF-8 (기본)").run()
    assert not app.exception
    assert app.error
    assert app.button(key="csv_analyze").disabled
    assert not report_exists(app)
    assert not result_downloads(app)


@pytest.mark.parametrize("factory_spec", ["", "missing_web_provider:create", "no_colon"])
def test_explicit_invalid_model_setting_never_falls_back_to_mock(monkeypatch, factory_spec, app_path):
    mock_calls = []

    def record_mock(self, conversation):
        mock_calls.append(conversation)
        return Prediction(conversation.text, "기쁨", is_mock=True)

    monkeypatch.setattr(MockPredictor, "predict_conversation", record_mock)
    monkeypatch.setenv(FACTORY_ENV, factory_spec)
    app = use_example(start_app(app_path))
    if not app.button(key="csv_analyze").disabled:
        app.button(key="csv_analyze").click().run()
    assert not app.exception
    assert app.error
    assert not report_exists(app)
    assert not result_downloads(app)
    assert mock_calls == []


def test_server_factory_change_removes_existing_report_and_reloads_provider(monkeypatch, configured_provider, app_path):
    app = analyze(use_example(start_app(app_path)))
    assert len(configured_provider.calls) == 3
    monkeypatch.setenv(FACTORY_ENV, "missing_web_provider:create")
    app.run()
    assert not app.exception
    assert not report_exists(app)
    assert not result_downloads(app)
    if not app.button(key="csv_analyze").disabled:
        app.button(key="csv_analyze").click().run()
    assert app.error
    assert not report_exists(app)
    assert len(configured_provider.calls) == 3


@pytest.mark.parametrize("failure_stage", ["factory", "prediction"])
@pytest.mark.parametrize("error_type", [RuntimeError, ValueError])
def test_model_failures_show_safe_error_and_never_publish_partial_results(configured_provider, failure_stage, error_type, app_path):
    marker = "INTERNAL_ONLY_MODEL_FAILURE_C:/private/model/token"

    def fail(*args, **kwargs):
        raise error_type(marker)

    if failure_stage == "factory":
        configured_provider.create = fail
    else:
        original_create = configured_provider.create

        def create_failing_provider():
            provider = original_create()
            provider.predict_conversation = fail
            return provider

        configured_provider.create = create_failing_provider
    app = use_example(start_app(app_path))
    if not app.button(key="csv_analyze").disabled:
        app.button(key="csv_analyze").click().run()
    assert not app.exception
    assert app.error
    assert not report_exists(app)
    assert not result_downloads(app)
    assert marker not in "\n".join(error.value for error in app.error)

def test_integrated_tabs_and_disabled_single_sentence():
    app = start_app(INTEGRATED_APP)

    assert [tab.label for tab in app.tabs] == [
        "단일 문장 분석 · 준비 중",
        "CSV 대화 분석",
    ]
    assert any("아직 지원하지 않습니다" in info.value for info in app.info)
    assert app.text_area[0].disabled
    assert app.button[0].disabled