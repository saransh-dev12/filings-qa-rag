import pytest

from filings_qa.cli import build_parser, main


def test_help_lists_every_command(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for cmd in (
        "migrate",
        "ingest",
        "process",
        "index",
        "query",
        "validate-eval",
        "serve",
        "eval",
        "ablate",
        "report",
        "build-ci-fixture",
    ):
        assert cmd in out


def test_config_error_returns_exit_code_2(capsys):
    assert main(["index", "--embedder", "st", "--chunk-words", "4"]) == 2
    assert "config error" in capsys.readouterr().err


def test_validate_eval_passes_on_committed_fixture():
    assert (
        main(
            [
                "validate-eval",
                "--questions",
                "eval/fixtures/ci_questions.jsonl",
                "--documents",
                "eval/fixtures/ci_documents.jsonl",
            ]
        )
        == 0
    )


def test_parser_builds():
    assert build_parser().prog == "filings-qa"
