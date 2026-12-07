import io
from pathlib import Path

import pytest

from ragsql.cli import main, split_statements


def test_split_statements_ignores_semicolon_inside_quotes() -> None:
    sql = "SELECT * FROM docs WHERE title = 'a;b'; SHOW COLLECTIONS;"
    assert split_statements(sql) == [
        "SELECT * FROM docs WHERE title = 'a;b'",
        "SHOW COLLECTIONS",
    ]


def test_cli_command_and_demo_file(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(repo_root)

    out = io.StringIO()
    err = io.StringIO()
    rc = main(["-f", "examples/demo.sql"], out=out, err=err)
    output = out.getvalue()
    assert rc == 0
    assert err.getvalue() == ""
    assert "Ingested" in output
    assert "company_docs" in output
    assert "EXPLAIN ANALYZE (optimizer=ON)" in output
    assert "Applied Rules:" in output
    assert "Citations:" in output
    assert "examples/sample_docs/hr_leave.md" in output
    # Ensure no local absolute home path leaks in CLI output
    assert "/Users/" not in output


def test_cli_repl_and_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(repo_root)

    inp = io.StringIO("SHOW COLLECTIONS;\nSELECT * FROM missing;\n.exit\n")
    out = io.StringIO()
    err = io.StringIO()
    rc = main([], inp=inp, out=out, err=err)
    assert rc == 0
    assert "RAGSQL v0.1 Interactive Shell" in out.getvalue()
    assert "Error:" in err.getvalue()
