from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

path = Path(__file__).resolve().parents[1] / "colab-session-monitor.py"
spec = spec_from_file_location("colab_session_monitor", path)
monitor = module_from_spec(spec)
spec.loader.exec_module(monitor)


@pytest.mark.parametrize(("stdout", "keys"), [
    ("[colab] No active sessions found on server.\n", None),
    ("[?] endpoint | Hardware: L4\n", frozenset({"endpoint"})),
    ("", frozenset({monitor.PROBE_FAILED})),
])
def test_probe_distinguishes_absence_from_unrecognized_listing(monkeypatch, stdout, keys):
    monkeypatch.setattr(monitor, "CLI", SimpleNamespace(call=lambda _: SimpleNamespace(stdout=stdout), display="colab"))
    observation = monitor.session_probe()
    if keys is None:
        assert observation is None
    else:
        assert observation.keys == keys
