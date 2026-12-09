from pathlib import Path

import pytest

from splendor_ai.artifacts.output import replace_file, replacement_path


def test_failed_writer_cannot_damage_a_concurrent_publication(tmp_path: Path) -> None:
    destination = tmp_path / "progress.json"
    destination.write_bytes(b"previous")
    with pytest.raises(OSError, match="interrupted"):
        with replacement_path(destination) as pending:
            pending.write_bytes(b"partial")
            assert destination.read_bytes() == b"previous"
            replace_file(destination, b"committed")
            pending.write_bytes(b"still partial")
            raise OSError("interrupted")

    assert destination.read_bytes() == b"committed"
    assert set(tmp_path.iterdir()) == {destination}
