from __future__ import annotations

import pytest

from duecheck import config, fetch


def test_checksum_mismatch_is_refused_and_removed(tmp_path):
    fake = tmp_path / "fake.xls"
    fake.write_bytes(b"not the workbook")
    paths = config.Paths(home=tmp_path / "home")
    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch.fetch(paths, source=fake)
    assert not paths.raw_file.exists()
