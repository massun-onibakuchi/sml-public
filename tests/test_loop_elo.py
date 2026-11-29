import math
from pathlib import Path

import pytest

from splendor_ai.loop.records import GenerationRecord, MonitorRecord
from splendor_ai.loop.elo import (
    PairedResult,
    chain_elo,
    generation_elo_scalars,
    monitor_elo_scalars,
)

ROOT = "0" * 64


def _model(digest: str) -> dict:
    return {"actor": {"payload_sha256": digest * 64}}


def _elo(mean: float) -> float:
    return 400 * math.log10(mean / (1 - mean))


def _generation(index: int, incumbent: str, challenger: str, mean: float, decision: str):
    resulting = challenger if decision == "promote" else incumbent
    return GenerationRecord(
        Path("."),
        {
            "loop": {"generation_index": index},
            "incumbent": _model(incumbent),
            "challenger": _model(challenger),
            "arena": {"pair_count": "800"},
            "gate": {"sample_mean": mean, "standard_error": 0.01},
            "decision": decision,
            "resulting_incumbent": _model(resulting),
        },
    )


def test_gate_ladder_follows_lineage_and_accumulates_error() -> None:
    edge_se = 400 / math.log(10) * 0.01 / (0.6 * 0.4)
    scalars = generation_elo_scalars(
        ROOT,
        [
            _generation(0, "0", "1", 0.6, "promote"),
            _generation(1, "1", "2", 0.45, "reject"),
            _generation(2, "1", "3", 0.6, "promote"),
        ],
    )

    assert scalars[0]["elo/incumbent"] == pytest.approx(_elo(0.6))
    # A rejected challenger is rated but leaves the incumbent where it was.
    assert scalars[1]["elo/challenger"] == pytest.approx(_elo(0.6) + _elo(0.45))
    assert scalars[1]["elo/incumbent"] == pytest.approx(_elo(0.6))
    assert scalars[2]["elo/incumbent"] == pytest.approx(2 * _elo(0.6))
    assert scalars[2]["elo/incumbent_se"] == pytest.approx(math.sqrt(2) * edge_se)
    assert scalars[2]["elo/censored"] == 0.0


def test_monitor_reference_moves_only_on_improvement() -> None:
    def record(index: int, actor: str, reference: str, mean: float, verdict: str):
        return MonitorRecord(
            Path("."),
            {
                "loop": {"generation_index": index},
                "actor": _model(actor),
                "reference": _model(reference),
                "arena": {"pair_count": "200"},
                "statistics": {"sample_mean": mean, "standard_error": 0.02},
                "verdict": verdict,
            },
        )

    scalars = monitor_elo_scalars(
        ROOT,
        [
            record(0, "1", "0", 0.55, "inconclusive"),
            record(3, "2", "0", 0.7, "improved"),
            record(5, "3", "2", 0.6, "inconclusive"),
        ],
    )

    assert sorted(scalars) == [0, 3, 5]
    assert scalars[0]["elo/reference"] == 0.0
    assert scalars[3]["elo/reference"] == pytest.approx(_elo(0.7))
    assert scalars[5]["elo/actor"] == pytest.approx(_elo(0.7) + _elo(0.6))
    assert scalars[5]["elo/reference"] == pytest.approx(_elo(0.7))


def test_degenerate_arena_censors_its_descendants_without_se() -> None:
    bound = 400 * math.log10(2 * 800 - 1)
    scalars = generation_elo_scalars(
        ROOT,
        [
            _generation(0, "0", "1", 1.0, "promote"),
            _generation(1, "1", "2", 0.6, "reject"),
            _generation(2, "1", "3", 0.0, "reject"),
        ],
    )

    assert scalars[0]["elo/incumbent"] == pytest.approx(bound)
    assert scalars[1]["elo/challenger"] == pytest.approx(bound + _elo(0.6))
    assert scalars[2]["elo/challenger"] == pytest.approx(0.0)
    for step in scalars.values():
        assert step["elo/censored"] == 1.0
        assert "elo/challenger_se" not in step and "elo/incumbent_se" not in step


@pytest.mark.parametrize(
    "results",
    [
        [PairedResult("1" * 64, "2" * 64, 800, 0.6, 0.01)],
        [
            PairedResult("1" * 64, ROOT, 800, 0.6, 0.01),
            PairedResult("1" * 64, ROOT, 800, 0.6, 0.01),
        ],
    ],
    ids=["unrated-opponent", "rated-twice"],
)
def test_non_tree_evidence_is_rejected(results: list[PairedResult]) -> None:
    with pytest.raises(ValueError, match="Elo"):
        chain_elo(ROOT, results)
