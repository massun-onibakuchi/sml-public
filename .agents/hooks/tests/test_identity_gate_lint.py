from pathlib import Path

import pytest

import identity_gate_lint
from identity_gate_lint import in_scope, main, render, scan_source

GATED = [
    pytest.param(
        """
def check(qualified, revision):
    if qualified.get("revision") != revision:
        raise SystemExit("stale qualification")
""",
        "revision identity",
        id="revision-equality",
    ),
    pytest.param(
        """
def check(qualification, sha256_file, ROOT):
    require(
        qualification["uv_lock_sha256"] == sha256_file(ROOT / "uv.lock"),
        "lockfile identity",
    )
""",
        "lockfile identity",
        id="lockfile-digest",
    ),
    pytest.param(
        """
def check(receipt, design_path, sha256_file):
    if receipt.get("design_sha256") != sha256_file(design_path):
        raise SystemExit("stale design")
""",
        "record digest",
        id="record-digest",
    ),
    pytest.param(
        """
def check(teacher_configs, TEACHER_CONFIG_SHA256):
    if teacher_configs[0].get("config_sha256") != TEACHER_CONFIG_SHA256:
        raise SystemExit("teacher config drifted")
""",
        "pinned digest",
        id="pinned-digest",
    ),
    pytest.param(
        """
def check(report, run):
    if report["verdict"] == "GO":
        run()
    else:
        raise SystemExit("not qualified")
""",
        "administrative marker",
        id="uppercase-status-in-else-branch",
    ),
    pytest.param(
        """
import sys


def check(qualification):
    if not qualification["qualified"]:
        sys.exit("not qualified")
""",
        "administrative marker",
        id="marker-truthiness-and-sys-exit",
    ),
    pytest.param(
        """
def check(request, MAX_ATTEMPTS):
    if request["attempt_count"] >= MAX_ATTEMPTS:
        raise RuntimeError("too many attempts")
""",
        "administrative marker",
        id="attempt-counter",
    ),
    pytest.param(
        """
def check(eta_hours):
    require(11.5 <= eta_hours <= 14.5, "ETA outside frozen range")
""",
        "time or cost budget",
        id="eta-range",
    ),
    pytest.param(
        """
import time


def check(lease, LEASE_SECONDS):
    if time.time() - lease["heartbeat"] > LEASE_SECONDS:
        raise RuntimeError("lease expired")
""",
        "time or cost budget",
        id="lease-expiry",
    ),
]

CLEAN = [
    pytest.param(
        """
def check(receipt, bundle, sha256_file):
    if receipt["payload_sha256"] != sha256_file(bundle):
        raise SystemExit("corrupt payload")
    if receipt["bundle_sha256"] != sha256_file(bundle):
        raise SystemExit("corrupt bundle")
""",
        id="payload-integrity",
    ),
    pytest.param(
        """
def check(run, FEATURE_CONTRACTS):
    if run["preparation"]["feature_contract"] not in FEATURE_CONTRACTS:
        raise ValueError("unsupported feature contract")
""",
        id="semantic-compatibility",
    ),
    pytest.param(
        """
def parse(contract, raw, load):
    if contract == "sml-gumbel-alphazero-v6":
        for row in load(raw):
            if row is None:
                raise ValueError("null row")
""",
        id="dispatch-with-nested-raise",
    ),
    pytest.param(
        """
def check(receipt, unit):
    if receipt["training_identity"] != unit["training_identity"]:
        raise SystemExit("resume identity mismatch")
    if receipt["row_identity_sha256"] != unit["row_identity_sha256"]:
        raise SystemExit("row identity mismatch")
""",
        id="substantive-identity",
    ),
    pytest.param(
        """
def check(gate):
    if gate["verdict"] not in ("success", "harm", "equivalence"):
        raise SystemExit("unknown verdict")
    if gate["status"] == "inferior":
        raise SystemExit("policy regressed")
""",
        id="scientific-outcome",
    ),
    pytest.param(
        """
def check(args, row_budget, rows, batches_per_epoch, attempt):
    if args.train_hours <= 0:
        raise ValueError("positive hours required")
    if row_budget < len(rows):
        raise SystemExit("budget too small")
    if batches_per_epoch != 820:
        raise SystemExit("wrong shape")
    if 0 <= attempt["recurring_seconds"] <= attempt["elapsed_seconds"]:
        raise SystemExit("impossible timings")
""",
        id="shape-and-sanity-checks",
    ),
    pytest.param(
        """
def check(token, vocab, response):
    if token not in vocab:
        raise KeyError(token)
    if response.status != 200:
        raise RuntimeError("http error")
""",
        id="bare-name-lookalikes",
    ),
    pytest.param(
        """
def check(value):
    if set(value) != {"contract", "revision", "uv_lock_sha256"}:
        raise SystemExit("unexpected keys")
""",
        id="schema-key-set",
    ),
    pytest.param(
        """
def record(receipt, revision, eta_hours):
    receipt["revision"] = revision
    receipt["eta_hours"] = eta_hours
    if revision == receipt["revision"]:
        receipt["consistent"] = True
""",
        id="recorded-without-gate",
    ),
    pytest.param(
        """
def check(model, config, sha256_bytes, canonical_json_bytes):
    if model["config_sha256"] != sha256_bytes(canonical_json_bytes(config)):
        raise ValueError("checkpoint does not match its config")
""",
        id="computed-config-integrity",
    ),
    pytest.param(
        """
def check(value):
    if not isinstance(value.get("deadline_epoch"), int) or value["deadline_epoch"] <= 0:
        raise ValueError("malformed request")
""",
        id="schema-subexpression",
    ),
]


@pytest.mark.parametrize(("source", "label"), GATED)
def test_reports_administrative_gates(source: str, label: str) -> None:
    findings = scan_source("artifacts/x.py", source)
    assert [f.label for f in findings] == [label]


@pytest.mark.parametrize("source", CLEAN)
def test_ignores_substantive_and_recorded_values(source: str) -> None:
    assert scan_source("artifacts/x.py", source) == []


def test_assertions_gate_production_code_but_not_tests() -> None:
    source = """
def check(receipt, revision):
    assert receipt["revision"] == revision
"""
    assert scan_source("artifacts/x.py", source)
    assert scan_source("tests/test_x.py", source) == []


def test_finding_span_covers_the_whole_guard_statement() -> None:
    source = """
def check(qualification, revision):
    if qualification.get("revision") != revision:
        raise SystemExit("stale")
"""
    finding = scan_source("artifacts/x.py", source)[0]
    assert finding.span == (3, 4)
    assert finding.line == 3


def test_scope_covers_python_sources_only() -> None:
    assert in_scope("artifacts/experiments/x/2026-01-01-y/campaign.py")
    assert in_scope("splendor_ai/loop/controller.py")
    assert not in_scope("artifacts/experiments/x/2026-01-01-y/design.json")


def test_render_names_each_site_and_the_remedy() -> None:
    findings = scan_source(
        "artifacts/x.py",
        """
def check(qualified, revision):
    if qualified["revision"] != revision:
        raise SystemExit("stale")
""",
    )
    message = render(findings)
    assert "artifacts/x.py:3 (revision identity)" in message
    assert "evidence, not execution eligibility" in message


REVISION_GATE = """
def check(qualified, revision):
    if qualified["revision"] != revision:
        raise SystemExit("stale")
"""
ATTEMPT_GATE = """
def gate(request, MAX_ATTEMPTS):
    if request["attempt_count"] >= MAX_ATTEMPTS:
        raise RuntimeError("too many attempts")
"""


def test_session_reports_each_finding_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(identity_gate_lint, "STATE_DIR", tmp_path / "state")
    monkeypatch.chdir(tmp_path)
    module = tmp_path / "campaign.py"

    def stop(session: str) -> str:
        main(["text", "--session-id", session, str(module)])
        return capsys.readouterr().out

    module.write_text(REVISION_GATE)
    assert "(revision identity)" in stop("a")
    module.write_text("import os\n\n" + REVISION_GATE)
    assert stop("a") == ""

    module.write_text(REVISION_GATE + ATTEMPT_GATE)
    fresh = stop("a")
    assert "(administrative marker)" in fresh
    assert "(revision identity)" not in fresh

    assert "(revision identity)" in stop("b")
