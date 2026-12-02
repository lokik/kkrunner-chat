"""Linux process stat parsing, including unusual process names."""

import pytest


@pytest.mark.parametrize("name", [b"normal", b"a name with spaces", b"name) with (parentheses)",
                                  "výpočet".encode("utf-8"), b"invalid\xff) name"])
def test_proc_stat_parser_preserves_field_positions(tmp_path, name):
    from kkrunner.support.procfs import read_proc_stat

    path = tmp_path / "stat"
    fields = ["S", "1", "42", "42"] + ["0"] * 15 + ["12345"]
    path.write_bytes(b"42 (" + name + b") " + (" ".join(fields) + "\n").encode("ascii"))
    assert read_proc_stat(path) == fields
    with pytest.raises(FileNotFoundError):
        read_proc_stat(tmp_path / "missing")
