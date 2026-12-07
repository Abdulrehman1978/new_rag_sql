import duckdb
import lark

import ragsql


def test_package_imports_and_version() -> None:
    assert ragsql.__version__ == "0.1.0"
    assert hasattr(lark, "Lark")
    assert duckdb.connect(":memory:").execute("SELECT 1").fetchone() == (1,)
