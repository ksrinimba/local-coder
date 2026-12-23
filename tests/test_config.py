import pytest

from local_coder.config import TEMPLATE, Config, ConfigError, create_if_missing, load


def write(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_template_matches_defaults(tmp_path):
    assert load(write(tmp_path, TEMPLATE)) == Config()


def test_create_never_overwrites(tmp_path):
    path = tmp_path / "new" / "config.toml"
    assert create_if_missing(path)
    path.write_text("# mine")
    assert not create_if_missing(path)
    assert path.read_text() == "# mine"


def test_precedence_is_flags_then_file_then_defaults(tmp_path):
    path = write(tmp_path, '[model]\nname = "file"\ntemperature = 0.5')
    config = load(path, {"model.name": "flag"})
    assert config.model.name == "flag"
    assert config.model.temperature == 0.5
    assert config.model.max_output_tokens == 4096


def test_context_tokens_and_url_are_normalised(tmp_path):
    path = write(
        tmp_path, '[server]\nbase_url = "http://localhost:1235/v1/"\n[model]\ncontext_tokens = 9000'
    )
    config = load(path)
    assert config.server.base_url == "http://localhost:1235/v1"
    assert config.model.context_tokens == 9000
    assert load(path, {"model.context_tokens": "auto"}).model.context_tokens is None


@pytest.mark.parametrize(
    ("text", "setting"),
    [
        ("[model]\ntemprature = 1", "model.temprature"),
        ("[modle]\nname = 'x'", "modle"),
        ("model = 3", "model"),
        ("[model]\nmax_output_tokens = true", "model.max_output_tokens"),
        ("[model]\ntemperature = nan", "model.temperature"),
        ("[model]\ncontext_tokens = 'big'", "model.context_tokens"),
        ("[server]\ntimeout_seconds = 0", "server.timeout_seconds"),
        ("[server]\nbase_url = 'http://localhost:1234'", "server.base_url"),
        ("[server]\nbase_url = 'localhost:1234/v1'", "server.base_url"),
        ("[server]\nbase_url = 'http://localhost:port/v1'", "server.base_url"),
        ("[understand]\nallow_model_lookup = 1", "understand.allow_model_lookup"),
        ("[understand]\nconfirm_match = 'always'", "understand.confirm_match"),
        ("[understand]\nshow_tests = 'no'", "understand.show_tests"),
        ("[understand]\nintent_model = false", "understand.intent_model"),
    ],
)
def test_errors_name_the_setting(tmp_path, text, setting):
    with pytest.raises(ConfigError, match=setting):
        load(write(tmp_path, text))


def test_reports_all_problems_and_bad_toml(tmp_path):
    with pytest.raises(ConfigError) as error:
        load(write(tmp_path, "[model]\nname = 1\ntemperature = 9"))
    assert "model.name" in str(error.value) and "model.temperature" in str(error.value)
    with pytest.raises(ConfigError, match="not valid TOML"):
        load(write(tmp_path, "[model"))
