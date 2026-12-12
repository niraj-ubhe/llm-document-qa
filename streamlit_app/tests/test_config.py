from streamlit_app.api_client import DEFAULT_BACKEND_URL
from streamlit_app.config import load_config


def test_streamlit_secrets_take_priority_over_environment():
    config = load_config(
        {
            "BACKEND_API_URL": "https://secrets.example/",
            "BACKEND_API_KEY": " secret-key ",
        },
        {
            "BACKEND_API_URL": "https://environment.example",
            "BACKEND_API_KEY": "environment-key",
        },
    )
    assert config.backend_api_url == "https://secrets.example"
    assert config.backend_api_key == "secret-key"
    assert config.protected_actions_ready


def test_environment_variables_are_used_when_secrets_are_missing():
    config = load_config(
        {},
        {
            "BACKEND_API_URL": "https://environment.example/",
            "BACKEND_API_KEY": "environment-key",
        },
    )
    assert config.backend_api_url == "https://environment.example"
    assert config.backend_api_key == "environment-key"
    assert config.protected_actions_ready


def test_url_defaults_but_api_key_never_does():
    config = load_config({}, {})
    assert config.backend_api_url == DEFAULT_BACKEND_URL
    assert config.backend_url_valid
    assert config.backend_api_key == ""
    assert not config.has_api_key
    assert not config.protected_actions_ready


def test_invalid_markdown_wrapped_url_is_reported_as_invalid():
    config = load_config(
        {"BACKEND_API_URL": "[https://llm-document-qa.onrender.com](https://llm-document-qa.onrender.com)"},
        {},
    )
    assert not config.backend_url_valid
