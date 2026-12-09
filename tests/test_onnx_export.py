import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from splendor_game import Catalog

pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from splendor_ai.eat.onnx_export import _probe  # noqa: E402
from splendor_ai.training.checkpoint import export_onnx_model  # noqa: E402
from splendor_ai.eat.actor import open_onnx_model  # noqa: E402
from splendor_ai.eat.model import build_eat_model, save_eat_checkpoint  # noqa: E402
from splendor_ai.eat.layout import ENTITY_COUNT, ENTITY_WIDTH, PLAYER_COUNT  # noqa: E402
from splendor_ai.bindings._cppsml import AnalysisEpisode  # noqa: E402
from splendor_ai.arena.play import (  # noqa: E402
    run_arena,
    run_evaluation_arena,
    run_timed_arena,
)
from splendor_ai.arena.results import record_arena  # noqa: E402
from splendor_ai.artifacts.identity import (  # noqa: E402
    canonical_json_bytes,
)
from tests.helpers import read_decisions  # noqa: E402
from splendor_ai.sources.self_play import (  # noqa: E402
    generate_self_play_source,
)
from splendor_ai.starts.states import import_start_state_set  # noqa: E402
from splendor_ai.sources.supervised import (  # noqa: E402
    open_supervised_source,
)
from tests.helpers import ARCHITECTURE_VARIANTS, pack_eat_rows, teacher  # noqa: E402
from splendor_ai.bindings import STANDARD_CATALOG as CATALOG  # noqa: E402


def test_random_and_teacher_evaluation_arena_is_native_and_deterministic(
    checkpoint, tmp_path: Path
) -> None:
    source = open_supervised_source(checkpoint.root.parents[1] / "source")
    request = {
        "max_game_plies": source.manifest["max_game_plies"],
        "start_source": {"kind": "initial_setup"},
        "player_a": {"contract": "sml-uniform-random-policy-v2"},
        "player_b": teacher(),
        "arena_root": 144,
        "pair_count": 2,
    }

    first = run_evaluation_arena(request, catalog_path=CATALOG)
    second = run_evaluation_arena(request, catalog_path=CATALOG)

    assert first == second
    assert first["players"] == {
        "player_a": request["player_a"],
        "player_b": request["player_b"],
    }
    assert first["pair_count"] == "2"
    assert first["game_contract"] == "sml-game-2p-blind-v1"
    assert first["max_game_plies"] == request["max_game_plies"]
    assert first["catalog"] == source.manifest["catalog"]
    assert first["arena_root"] == "144"
    assert [
        game["player_a_seat"] for pair in first["pairs"] for game in pair["games"]
    ] == [0, 1, 0, 1]
    assert first["aggregate"]["games"] == "4"
    assert (
        sum(int(first["aggregate"][field]) for field in ("wins", "draws", "losses"))
        == 4
    )
    assert [pair["pair_score"] for pair in first["pairs"]] == [
        sum(
            {"loss": 0.0, "draw": 0.5, "win": 1.0}[game["result"]]
            for game in pair["games"]
        )
        / 2
        for pair in first["pairs"]
    ]
    assert [summary["seat"] for summary in first["by_player_a_seat"]] == [0, 1]

    state_schema = pa.schema(
        [
            pa.field("start_coordinate", pa.uint64(), nullable=False),
            pa.field(
                "state",
                read_decisions(source.decision_parts).schema.field("observation").type,
                nullable=False,
            ),
        ]
    )
    authored = pa.Table.from_arrays(
        [
            pa.array([0], type=pa.uint64()),
            read_decisions(source.decision_parts)["observation"].slice(0, 1),
        ],
        schema=state_schema,
    )
    starts = import_start_state_set(
        authored,
        request["max_game_plies"],
        tmp_path / "evaluation-starts",
        catalog_path=CATALOG,
    )
    supplied = run_evaluation_arena(
        {
            **request,
            "start_source": {
                "kind": "supplied_states",
                "artifact": starts.artifact_ref,
            },
            "pair_count": 1,
        },
        start_states=starts,
        catalog_path=CATALOG,
    )
    assert supplied["pairs"][0]["start_coordinate"] == "0"
    assert supplied["start_source"]["artifact"] == starts.artifact_ref

    model = export_onnx_model(checkpoint, tmp_path / "model")
    search = {
        "contract": "sml-puct-v12",
        "simulation_budget": 4,
        "c_puct": 1.5,
        "prior_temperature": 1.0,
        "fpu_reduction": 0.25,
        "root_noise": None,
        "move_selection": {"temperature": 0.0, "opening": None},
        "reuse_tree": True,
        "cleanup": None,
        "model_simulations": 4,
        "proof": None,
    }
    search_policy = {
        "contract": "sml-pv-search-policy-v3",
        "model": model.artifact_ref,
        "search": search,
    }
    mixed = run_evaluation_arena(
        {**request, "player_b": search_policy, "pair_count": 1},
        model_locations={model.artifact_ref["payload_sha256"]: model},
        catalog_path=CATALOG,
    )
    # Resolution fills the defaulted opening schedule (`sml-puct-v12`).
    assert mixed["players"]["player_b"] == {
        **search_policy, "search": {**search, "prior_opening": None}
    }

    serial_promotion = run_arena(
        model,
        model,
        {
            "max_game_plies": request["max_game_plies"],
            "start_source": request["start_source"],
            "search": search,
            "arena_root": request["arena_root"],
            "pair_count": 3,
        },
        catalog_path=CATALOG,
        concurrent_games=1,
        parallel_workers=1,
    )
    promotion = run_arena(
        model,
        model,
        {
            "max_game_plies": request["max_game_plies"],
            "start_source": request["start_source"],
            "search": search,
            "arena_root": request["arena_root"],
            "pair_count": 3,
        },
        catalog_path=CATALOG,
        concurrent_games=8,
        parallel_workers=2,
    )
    repeated_promotion = run_arena(
        model,
        model,
        {
            "max_game_plies": request["max_game_plies"],
            "start_source": request["start_source"],
            "search": search,
            "arena_root": request["arena_root"],
            "pair_count": 3,
        },
        catalog_path=CATALOG,
        concurrent_games=8,
        parallel_workers=2,
    )
    promotion, repeated_promotion, serial_promotion = (
        record_arena(games, {"start_source": request["start_source"], "search": search, "pair_count": 3})
        for games in (promotion, repeated_promotion, serial_promotion)
    )
    assert promotion == repeated_promotion
    assert promotion["schedule_sha256"] == serial_promotion["schedule_sha256"]
    assert promotion["pair_count"] == serial_promotion["pair_count"] == "3"
    result_scores = {"loss": 0.0, "draw": 0.5, "win": 1.0}
    count_field = {"loss": "losses", "draw": "draws", "win": "wins"}
    seat_counts = [{"games": 0, "wins": 0, "draws": 0, "losses": 0} for _ in range(2)]
    terminations = {"target_score_equal_turns": 0, "max_game_plies": 0}
    schedule = []
    for index, pair in enumerate(promotion["pairs"]):
        assert pair["pair_index"] == str(index)
        assert (
            pair["pair_score"]
            == sum(result_scores[game["result"]] for game in pair["games"]) / 2
        )
        for seat, game in enumerate(pair["games"]):
            assert game["orientation"] == seat
            assert game["challenger_seat"] == seat
            assert game["terminal_reason"] != "max_game_plies" or (
                game["result"] == "draw"
            )
            seat_counts[seat]["games"] += 1
            seat_counts[seat][count_field[game["result"]]] += 1
            terminations[game["terminal_reason"]] += 1
        schedule.append(
            {
                "pair_index": pair["pair_index"],
                "start_coordinate": pair["start_coordinate"],
                "games": [
                    {
                        key: game[key]
                        for key in ("orientation", "episode_seed", "challenger_seat")
                    }
                    for game in pair["games"]
                ],
            }
        )
    assert (
        promotion["schedule_sha256"]
        == hashlib.sha256(canonical_json_bytes(schedule)).hexdigest()
    )
    assert promotion["by_challenger_seat"] == [
        {"seat": seat, **{key: str(value) for key, value in counts.items()}}
        for seat, counts in enumerate(seat_counts)
    ]
    assert promotion["aggregate"] == {
        field: str(sum(counts[field] for counts in seat_counts))
        for field in seat_counts[0]
    }
    assert promotion["termination_counts"] == {
        reason: str(value) for reason, value in terminations.items()
    }
    peer_search = run_evaluation_arena(
        {
            **request,
            "player_a": search_policy,
            "player_b": search_policy,
            "pair_count": 1,
        },
        model_locations={model.artifact_ref["payload_sha256"]: model},
        catalog_path=CATALOG,
        concurrent_games=1,
        parallel_workers=1,
    )
    for promotion_game, evaluation_game in zip(
        serial_promotion["pairs"][0]["games"],
        peer_search["pairs"][0]["games"],
        strict=True,
    ):
        assert {
            key: promotion_game[key]
            for key in ("orientation", "episode_seed", "terminal_reason", "result")
        } == {
            key: evaluation_game[key]
            for key in ("orientation", "episode_seed", "terminal_reason", "result")
        }
        assert promotion_game["challenger_seat"] == evaluation_game["player_a_seat"]
    assert peer_search["budget_matched"] and not mixed["budget_matched"]
    for evidence, searchers in ((peer_search, ("player_a", "player_b")), (mixed, ("player_b",))):
        totals = {player: dict.fromkeys(evidence["work"][player], 0) for player in evidence["work"]}
        for game in (game for pair in evidence["pairs"] for game in pair["games"]):
            for player, work in game["work"].items():
                decisions = work["main_decisions"] + work["cleanup_decisions"]
                assert 0 < work["turns"] and work["main_decisions"] <= work["turns"]
                assert work["cleanup_decisions"] <= work["turns"]
                assert decisions > 0 or player not in searchers
                for name, value in work.items():
                    totals[player][name] += value
        assert evidence["work"] == {
            player: {name: str(value) for name, value in counts.items()}
            for player, counts in totals.items()
        }
    # Fresh-tree search stops once decided; charged only simulations run.
    stopping = {**search_policy, "search": {**search, "simulation_budget": 8, "reuse_tree": False}}
    early = run_evaluation_arena(
        {**request, "player_a": stopping, "player_b": stopping, "pair_count": 1},
        model_locations={model.artifact_ref["payload_sha256"]: model},
        catalog_path=CATALOG,
    )
    allowance = sum(
        8 * (int(work["main_decisions"]) + int(work["cleanup_decisions"]))
        for work in early["work"].values()
    )
    spent = sum(int(work["simulations"]) for work in early["work"].values())
    assert 0 < spent < allowance

    gumbel_promotion = run_arena(
        model,
        model,
        {
            "max_game_plies": request["max_game_plies"],
            "start_source": request["start_source"],
            "search": {
                "contract": "sml-gumbel-alphazero-v8",
                "simulation_budget": 1,
                "max_considered_candidates": 4,
                "improvement_scale": 1.0,
                "reuse_tree": True,
                "model_simulations": 1,
                "proof": None,
            },
            "arena_root": request["arena_root"],
            "pair_count": 1,
        },
        catalog_path=CATALOG,
    )
    assert gumbel_promotion.result.shape == (1, 2, 2)


def _session_input_names(session) -> list[str]:
    return [item.name for item in session.get_inputs()]


def _run_session(session, probe):
    return session.run(
        [item.name for item in session.get_outputs()],
        {
            name: probe[name].contiguous().numpy()
            for name in _session_input_names(session)
        },
    )


def _runtime_library() -> Path:
    package = Path(ort.__file__).parent / "capi"
    candidates = [
        path
        for pattern in (
            "libonnxruntime.so*",
            "libonnxruntime.*.dylib",
            "onnxruntime.dll",
        )
        for path in package.glob(pattern)
        if "providers" not in path.name
    ]
    assert len(set(candidates)) == 1
    return candidates[0]


def test_inference_parity_separates_head_rounding_from_scalar_conversion():
    from splendor_ai.eat.onnx_export import _assert_inference_parity

    mask = torch.tensor([[True, True, False]])
    policy = torch.tensor([[0.0, 1.0, -1e9]])
    wdl = torch.tensor([[0.0, 0.0, 0.0]])
    rounded_policy = policy.clone()
    rounded_policy[mask] += 2e-5
    rounded_wdl = wdl + torch.tensor([[0.0, 0.0, 6e-6]])
    probabilities = rounded_wdl.double().softmax(-1)
    value = (probabilities[:, 2] - probabilities[:, 0]).float()
    # Common policy offsets and WDL rounding are not conversion defects.
    _assert_inference_parity((policy, wdl), (rounded_policy, rounded_wdl, value), mask)
    with pytest.raises(AssertionError):
        _assert_inference_parity(
            (policy, wdl), (rounded_policy, rounded_wdl, value + 2e-6), mask
        )
    changed_policy = policy.clone()
    changed_policy[0, 0] += 8e-5  # Raw ceiling passes; the prior error does not.
    with pytest.raises(AssertionError):
        _assert_inference_parity((policy, wdl), (changed_policy, wdl), mask)


def test_export_publishes_closed_dynamic_artifact_and_rejects_tampering(
    checkpoint, tmp_path: Path
) -> None:
    artifact = export_onnx_model(checkpoint, tmp_path / "model")
    assert artifact.artifact_ref == {
        "kind": "sml-eat-onnx-v5",
        "payload_sha256": artifact.manifest["payload_sha256"],
    }
    assert artifact.manifest["source_checkpoint"] == checkpoint.artifact_ref
    assert set(path.name for path in artifact.root.iterdir()) == {
        "manifest.json",
        "model.onnx",
    }
    session = ort.InferenceSession(
        str(artifact.root / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    assert [item["name"] for item in artifact.manifest["interface"]["inputs"]] == [
        item.name for item in session.get_inputs()
    ]
    assert [item["name"] for item in artifact.manifest["interface"]["outputs"]] == [
        item.name for item in session.get_outputs()
    ]
    names = _session_input_names(session)

    def probe(batch: int, candidates: int) -> dict[str, torch.Tensor]:
        arguments = _probe(batch, candidates, (candidates,) * batch).model_args()
        return dict(zip(names, arguments, strict=True))

    for batch, candidates in ((1, 1), (2, 4), (3, 6)):
        policy, wdl = _run_session(session, probe(batch, candidates))
        assert policy.shape == (batch, candidates)
        assert wdl.shape == (batch, 3)
        assert np.isfinite(policy).all()
        assert np.isfinite(wdl).all()

    # Padded illegal columns are masked, not scored.
    legal = probe(2, 4)
    pad_values = {
        "candidate_action_tokens": 0.0,
        "action_masks": False,
        "entity_reference_indices": -1,
        "eligible_nobles": False,
    }
    padded = dict(legal)
    for name, fill in pad_values.items():
        value = legal[name]
        padding = torch.full((2, 3, *value.shape[2:]), fill, dtype=value.dtype)
        padded[name] = torch.cat((value, padding), dim=1)
    policy, wdl = _run_session(session, legal)
    padded_policy, padded_wdl = _run_session(session, padded)
    np.testing.assert_allclose(policy, padded_policy[:, :4], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(wdl, padded_wdl, rtol=1e-4, atol=1e-5)
    assert np.equal(padded_policy[:, 4:], np.float32(-1e9)).all()

    with pytest.raises(FileExistsError):
        export_onnx_model(checkpoint, artifact.root)

    tampered = tmp_path / "tampered"
    shutil.copytree(artifact.root, tampered)
    graph = tampered / "model.onnx"
    payload = bytearray(graph.read_bytes())
    payload[len(payload) // 2] ^= 1
    graph.write_bytes(payload)
    with pytest.raises(ValueError, match="graph payload"):
        open_onnx_model(tampered)

    pointer = tmp_path / "pointer"
    shutil.copytree(artifact.root, pointer)
    (pointer / "model.onnx").write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        f"oid sha256:{artifact.manifest['graph']['sha256']}\n"
        f"size {artifact.manifest['graph']['byte_count']}\n"
    )
    with pytest.raises(ValueError, match="Git LFS pointer"):
        open_onnx_model(pointer)


def test_cuda_fp16_graph_preserves_io_but_needs_explicit_native_opt_in(tmp_path: Path) -> None:
    import onnx
    from splendor_ai.bindings.onnx_runtime import runtime_library
    from splendor_ai.eat.config import EAT_MODEL_CONTRACT, REFERENCE_ARCHITECTURE
    from splendor_ai.eat.onnx_export import (
        _check_mixed_outputs, _create_session, _mixed_graph, _native_outputs, _run_session as heads,
    )

    config = dict(contract=EAT_MODEL_CONTRACT, width=256, state_layers=6, attention_heads=8,
                  feed_forward_width=640, dropout=0., value_readout=dict(kind='candidate_pool', heads=4),
                  architecture=dict(REFERENCE_ARCHITECTURE, feed_forward='swiglu', attention_gate=True))
    model = build_eat_model(config, 7).eval()
    actor = export_onnx_model(save_eat_checkpoint(tmp_path/'weights.pt', model), tmp_path/'full')
    graph = _mixed_graph(model, onnx.load(actor.root/'model.onnx'), 'packed')
    marked = tmp_path/'half.onnx'
    onnx.save(graph, marked)
    session = _create_session(marked, ['CPUExecutionProvider'])
    reference = _create_session(actor.root/'model.onnx', ['CPUExecutionProvider'])
    for probe in (_probe(2, 1, (1, 1)), _probe(2, 557, (557, 3))):
        policy, wdl = heads(session, probe)
        assert policy.dtype == wdl.dtype == torch.float32
        assert torch.all(policy[~probe.action_masks] == -1e9)
        assert torch.isfinite(policy).all() and torch.isfinite(wdl).all()
        # Probe what search consumes, QKV folded or not.
        wdl_prob = wdl.double().softmax(-1)
        _check_mixed_outputs(
            heads(reference, probe), policy, wdl_prob[:, 2] - wdl_prob[:, 0], probe.action_masks
        )
    with pytest.raises(ValueError, match='requires SML_ONNX_PROVIDER=cuda-fp16'):
        _native_outputs(marked, runtime_library(), probe)


def test_native_evaluation_rejects_graphs_it_cannot_bind_the_pool_table_into(
    checkpoint, tmp_path: Path
) -> None:
    import onnx

    from splendor_ai.bindings.onnx_runtime import runtime_library
    from splendor_ai.eat.onnx_export import _native_outputs

    artifact = export_onnx_model(checkpoint, tmp_path / "model")
    payload = (artifact.root / "model.onnx").read_bytes()
    graph = onnx.load_from_string(payload)
    pool = next(item for item in graph.graph.input if item.name == "pool_card_tokens")
    pool.type.tensor_type.shape.dim[1].dim_value = ENTITY_WIDTH - 1
    reshaped = tmp_path / "reshaped.onnx"
    onnx.save(graph, reshaped)
    truncated = tmp_path / "truncated.onnx"
    truncated.write_bytes(payload[: len(payload) // 2])
    probe = _probe(1, 3, (3,))

    with pytest.raises(ValueError, match="pool_card_tokens is not float32"):
        _native_outputs(reshaped, runtime_library(), probe)
    with pytest.raises(ValueError, match="not a well-formed model"):
        _native_outputs(truncated, runtime_library(), probe)


def test_export_and_native_arena_canary(
    checkpoint,
    tmp_path: Path,
) -> None:
    model = export_onnx_model(checkpoint, tmp_path / "model")
    assert model.artifact_ref["kind"] == "sml-eat-onnx-v5"
    assert model.manifest["interface"]["inputs"][0]["shape"] == [
        "B",
        ENTITY_COUNT,
        ENTITY_WIDTH,
    ]

    source = open_supervised_source(checkpoint.root.parents[1] / "source")
    evidence = run_arena(
        model,
        model,
        {
            "max_game_plies": source.manifest["max_game_plies"],
            "start_source": {"kind": "initial_setup"},
            "search": {
                "contract": "sml-puct-v12",
                "simulation_budget": 1,
                "c_puct": 1.5,
                "prior_temperature": 1.0,
                "fpu_reduction": 0.25,
                "root_noise": None,
                "move_selection": {"temperature": 1.0, "opening": None},
                "reuse_tree": True,
                "cleanup": None,
                "model_simulations": 1,
                "proof": None,
            },
            "arena_root": 202608319999,
            "pair_count": 1,
        },
        catalog_path=CATALOG,
        concurrent_games=2,
        parallel_workers=1,
    )
    assert evidence.aggregate()["games"] == "2"


def test_a_timed_arena_searches_each_turn_on_its_clock(checkpoint, tmp_path: Path) -> None:
    model = export_onnx_model(checkpoint, tmp_path / "model")
    search = {
        "contract": "sml-puct-v12",
        "simulation_budget": 1,
        "c_puct": 1.5,
        "prior_temperature": 1.0,
        "fpu_reduction": 0.25,
        "root_noise": None,
        "move_selection": {"temperature": 0.0, "opening": None},
        "reuse_tree": True,
        "cleanup": None,
        "model_simulations": 1,
        "proof": None,
    }
    searched = {"contract": "sml-pv-search-policy-v3", "model": model.artifact_ref, "search": search}
    no_heuristics = {
        "horizon_turns": 30.0,
        "minimum_turns_to_go": 8.0,
        "settle_after": None,
        "extension": 1.0,
    }
    clock = {
        "kind": "turn",
        "milliseconds": 20,
        "simulated": None,
        "allocation": {"player_a": no_heuristics, "player_b": None},
    }
    request = {
        "max_game_plies": 12,
        "start_source": {"kind": "initial_setup"},
        "player_a": searched,
        "player_b": {"contract": "sml-uniform-random-policy-v2"},
        "arena_root": 7,
        "pair_count": 1,
        "time_control": clock,
    }
    locations = {model.artifact_ref["payload_sha256"]: model}

    evidence = run_timed_arena(request, model_locations=locations, catalog_path=CATALOG)

    assert set(evidence["termination_counts"]) == {
        "target_score_equal_turns", "max_game_plies", "timeout"
    }
    for game in evidence["pairs"][0]["games"]:
        work = game["work"]["player_a"]
        budget_ms = clock["milliseconds"] * (work["main_decisions"] - work["resolved_stops"])
        # The timer rounds clock time already spent to whole milliseconds on
        # each decision. The arena rounds the sum of actual elapsed time once.
        decisions = work["main_decisions"] + work["cleanup_decisions"]
        assert budget_ms > 0
        assert work["clock_ms"] >= budget_ms - (decisions + 1) // 2
        assert work["simulations"] > work["main_decisions"] + work["cleanup_decisions"]
    assert sum(
        game["work"]["player_a"]["resolved_stops"] for game in evidence["pairs"][0]["games"]
    ) >= 1, "the closing seat's cap-resolved decision stops without heuristic settling"

    simulated = {
        **request,
        "player_b": searched,
        "time_control": {
            **clock,
            "kind": "bank",
            "milliseconds": 400,
            "simulated": {
                "simulation_microseconds": 100,
                "evaluation_microseconds": 1000,
                "call_microseconds": 0,
            },
        },
    }
    first, again = (
        run_timed_arena(
            simulated, model_locations=locations, catalog_path=CATALOG, concurrent_games=2
        )
        for _ in range(2)
    )
    assert first == again
    assert first["termination_counts"]["timeout"] == "0"
    for game in first["pairs"][0]["games"]:
        for work in game["work"].values():
            assert 0 < work["clock_ms"] <= 400
            assert work["evaluations"] > work["main_decisions"]
    unreused = {**searched, "search": {**search, "reuse_tree": False}}
    with pytest.raises(ValueError, match="open-ended"):
        run_timed_arena({**request, "player_a": unreused}, model_locations=locations)


def test_graph_reuse_rejects_untraced_integer_initializer(monkeypatch):
    import onnx
    from splendor_ai.eat import graph_reuse

    class Weighted(torch.nn.Module):
        config = {}
        weight: torch.nn.Parameter

        def __init__(self, weight):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([weight]))

    def trace(model, optimize):
        make = onnx.helper
        weight = model.weight.detach().numpy()
        initializers = [onnx.numpy_helper.from_array(weight, "weight")]
        nodes = []
        if optimize:
            initializers.append(onnx.numpy_helper.from_array(weight.astype(np.int64), "new_int"))
            converted = "new_int"
        else:
            nodes.append(make.make_node("Cast", ["weight"], ["raw_int"], to=onnx.TensorProto.INT64))
            converted = "raw_int"
        nodes.extend([
            make.make_node("Cast", [converted], ["t"], to=onnx.TensorProto.FLOAT),
            make.make_node("Add", ["t", "weight"], ["result"]),
        ])
        output = make.make_tensor_value_info("result", onnx.TensorProto.FLOAT, [1])
        return make.make_model(make.make_graph(nodes, "threshold", [], [output], initializers))

    monkeypatch.setattr(graph_reuse, "_last", None)
    monkeypatch.setattr(graph_reuse, "_declined", set())
    first = Weighted(0.25)
    graph_reuse.remember(first, trace(first, True))
    # The differential probe stays below 1, so cannot detect the fold.
    assert graph_reuse.refreshed(Weighted(0.5), trace) is None
    assert graph_reuse.refreshed(Weighted(1.25), trace) is None


def test_repeated_export_writes_the_graph_a_fresh_export_writes(
    checkpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later export rebinds the earlier graph to new weights."""
    from splendor_ai.eat import graph_reuse

    monkeypatch.setattr(graph_reuse, "_last", None)
    monkeypatch.setattr(graph_reuse, "_declined", set())
    model = build_eat_model(
        checkpoint.manifest["resolved_run"]["model"]["resolved_config"], 0
    )
    model.load_state_dict(checkpoint.model_state(), strict=True)
    export_onnx_model(save_eat_checkpoint(tmp_path / "first.pt", model), tmp_path / "first")
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.05)
    weights = save_eat_checkpoint(tmp_path / "second.pt", model)
    rebound = export_onnx_model(weights, tmp_path / "rebound")
    assert graph_reuse._last is not None and graph_reuse._last.planned
    monkeypatch.setattr(graph_reuse, "_last", None)
    fresh = export_onnx_model(weights, tmp_path / "fresh")
    assert (rebound.root / "model.onnx").read_bytes() == (fresh.root / "model.onnx").read_bytes()
    assert rebound.manifest == fresh.manifest


@pytest.mark.parametrize("variant", list(ARCHITECTURE_VARIANTS))
def test_structural_variants_export_qualified_actors_that_play(
    checkpoint, tmp_path: Path, variant: str
) -> None:
    """Every variant alone and together, both phases, K=1 and K=557."""
    config = {
        **checkpoint.manifest["resolved_run"]["model"]["resolved_config"],
        "architecture": ARCHITECTURE_VARIANTS[variant],
    }
    model = build_eat_model(config, 5)
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.05)
    actor = export_onnx_model(save_eat_checkpoint(tmp_path / "variant.pt", model), tmp_path / "onnx")
    assert actor.manifest["model_config"] == config
    policy = {"contract": "sml-pv-raw-policy-v7", "model": actor.artifact_ref,
              "selection": "sampled",
              "exploration": {"floor": 0.2, "reference": {"null_share": None}},
              "proof": None}
    arena = run_evaluation_arena(
        {"max_game_plies": 160, "start_source": {"kind": "initial_setup"}, "player_a": policy,
         "player_b": policy, "arena_root": 3, "pair_count": 1},
        model_locations={actor.artifact_ref["payload_sha256"]: actor},
        catalog_path=CATALOG,
    )
    assert int(arena["aggregate"]["games"]) == 2


def test_evaluation_arena_choices_replay_each_game_exactly(
    checkpoint, tmp_path: Path
) -> None:
    model = build_eat_model(
        checkpoint.manifest["resolved_run"]["model"]["resolved_config"], 0
    )
    model.load_state_dict(checkpoint.model_state(), strict=True)
    model.eval()
    weights = save_eat_checkpoint(tmp_path / "actor.pt", model)
    actor = export_onnx_model(weights, tmp_path / "actor")
    assert actor.manifest["source_checkpoint"] == {
        "kind": "sml-eat-checkpoint-v5",
        "payload_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    actor = open_onnx_model(actor.root)
    searched = export_onnx_model(checkpoint, tmp_path / "searched")
    max_game_plies = 120
    value = run_evaluation_arena(
        {
            "max_game_plies": max_game_plies,
            "start_source": {"kind": "initial_setup"},
            "player_a": {
                "contract": "sml-pv-raw-policy-v7",
                "model": actor.artifact_ref,
                "selection": "sampled",
                "exploration": None,
                "proof": None,
            },
            "player_b": {
                "contract": "sml-pv-search-policy-v3",
                "model": searched.artifact_ref,
                "search": {
                    "contract": "sml-puct-v12",
                    "simulation_budget": 4,
                    "c_puct": 0.75,
                    "prior_temperature": 1.0,
                    "fpu_reduction": 0.0,
                    "root_noise": None,
                    "move_selection": {"temperature": 0.0, "opening": None},
                    "reuse_tree": False,
                    "cleanup": None,
                    "model_simulations": 0,
                    "proof": None,
                },
            },
            "arena_root": 6060,
            "pair_count": 2,
        },
        model_locations={
            actor.artifact_ref["payload_sha256"]: actor.root,
            searched.artifact_ref["payload_sha256"]: searched.root,
        },
        catalog_path=CATALOG,
        concurrent_games=3,
        parallel_workers=1,
    )
    for pair in value["pairs"]:
        for game in pair["games"]:
            episode = AnalysisEpisode(
                Catalog(CATALOG),
                PLAYER_COUNT,
                max_game_plies,
                int(pair["start_coordinate"]),
                int(game["episode_seed"]),
            )
            asked = [0, 0]
            blind = [0, 0]
            null = [0, 0]
            for key, log_probability in zip(
                game["choices"], game["choice_log_probabilities"], strict=True
            ):
                assert not episode.is_terminal()
                sampled = episode.current_player() == game["player_a_seat"]
                asked[not sampled] += 1
                blind[not sampled] += key.startswith("main|reserve_blind|")
                null[not sampled] += key.startswith("main|take|d=0,0,0,0,0,0|")
                if sampled:
                    batch = pack_eat_rows([episode.features()])
                    with torch.no_grad():
                        logits, _ = model(*batch.model_args())
                    expected = torch.log_softmax(logits[0], -1)[episode.choices().index(key)]
                    assert log_probability == pytest.approx(float(expected), abs=1e-4)
                else:
                    assert log_probability is None
                episode.select(key)
            assert episode.is_terminal()
            terminal = json.loads(episode.terminal())
            assert terminal["reason"] == game["terminal_reason"]
            # Sole winner; else a draw.
            winner = terminal["winners"][0] if len(terminal["winners"]) == 1 else None
            assert game["result"] == (
                "draw"
                if winner is None
                else "win" if winner == game["player_a_seat"] else "loss"
            )
            for index, player in enumerate(("player_a", "player_b")):
                work = game["work"][player]
                assert asked[index] == work["main_decisions"] + work["cleanup_decisions"]
                assert blind[index] == work["blind_reservations"]
                assert null[index] == work["null_takes"]


def test_raw_policy_records_the_mixture_law(checkpoint, tmp_path: Path) -> None:
    """μ mixes the softmax with the stage reference (uniform over present families,
    intents, parameters; null holds its take share).
    """
    from collections import Counter

    from splendor_ai.bindings._cppsml import _evaluator_work
    from splendor_game import ACTION_FAMILIES

    model = build_eat_model(
        checkpoint.manifest["resolved_run"]["model"]["resolved_config"], 0
    )
    model.load_state_dict(checkpoint.model_state(), strict=True)
    model.eval()
    actor = export_onnx_model(checkpoint, tmp_path / "actor")
    floor = 0.5
    share = 0.25
    max_game_plies = 120
    policy = {
        "contract": "sml-pv-raw-policy-v7",
        "model": actor.artifact_ref,
        "selection": "sampled",
        "exploration": {"floor": floor, "reference": {"null_share": share}},
        "proof": None,
    }
    before = _evaluator_work()["evaluator_requests"]
    value = run_evaluation_arena(
        {
            "max_game_plies": max_game_plies,
            "start_source": {"kind": "initial_setup"},
            "player_a": policy,
            "player_b": {**policy, "exploration": None},
            "arena_root": 6161,
            "pair_count": 2,
        },
        model_locations={actor.artifact_ref["payload_sha256"]: actor.root},
        catalog_path=CATALOG,
        concurrent_games=4,
        parallel_workers=1,
    )
    # Decoders share each request; the longest game sets the count.
    assert _evaluator_work()["evaluator_requests"] - before == max(
        len(game["choices"]) for pair in value["pairs"] for game in pair["games"]
    )
    families_seen: Counter[str] = Counter()
    checked = shared = 0
    for pair in value["pairs"]:
        for game in pair["games"]:
            episode = AnalysisEpisode(
                Catalog(CATALOG), PLAYER_COUNT, max_game_plies, int(pair["start_coordinate"]),
                int(game["episode_seed"]),
            )
            for key, log_probability in zip(
                game["choices"], game["choice_log_probabilities"], strict=True
            ):
                explorer = episode.current_player() == game["player_a_seat"]
                batch = pack_eat_rows([episode.features()])
                with torch.no_grad():
                    logits, _ = model(*batch.model_args())
                softmax = torch.softmax(logits[0], -1)
                tree = episode.choice_table()
                family, intent, null = (
                    np.asarray(tree["family"]), np.asarray(tree["intent"]),
                    np.asarray(tree["null_take"]).astype(bool),
                )
                takes = len(set(intent[family == ACTION_FAMILIES.index("take")].tolist()))
                prior = []
                for index in range(episode.choice_count()):
                    within = intent[family == family[index]]
                    members = len(set(within.tolist()))
                    stage = 1.0 / members
                    if family[index] == ACTION_FAMILIES.index("take") and null.any() and takes > 1:
                        stage = share if null[index] else (1 - share) / (takes - 1)
                    prior.append(
                        stage / len(set(family.tolist())) / int((intent == intent[index]).sum())
                    )
                torch.testing.assert_close(
                    torch.as_tensor(episode.exploration_law(share), dtype=softmax.dtype),
                    torch.tensor(prior, dtype=softmax.dtype),
                )
                law = (1 - floor) * softmax + floor * torch.tensor(prior) if explorer else softmax
                chosen = episode.choices().index(key)
                assert log_probability == pytest.approx(float(torch.log(law[chosen])), abs=1e-4)
                if explorer:
                    families_seen[key.split("|")[1] if key.startswith("main|") else "cleanup"] += 1
                    checked += 1
                    shared += bool(null.any())
                episode.select(key)
            assert episode.is_terminal()
    assert checked > 20 and shared > 0
    # The uniform reference keeps support for the starved blind-reserve family.
    assert families_seen["reserve_blind"] > 0

    with pytest.raises(ValueError, match="sampled selection"):
        run_evaluation_arena(
            {
                "max_game_plies": max_game_plies,
                "start_source": {"kind": "initial_setup"},
                "player_a": {**policy, "selection": "greedy"},
                "player_b": policy,
                "arena_root": 6161,
                "pair_count": 1,
            },
            model_locations={actor.artifact_ref["payload_sha256"]: actor.root},
            catalog_path=CATALOG,
        )


def _game_facts(episode, seat: int) -> tuple[int, int, list[bool], list[bool]]:
    """Leading prestige, seat bonuses, and per choice: blind reserve, reaches target and
    lead (purchase plus one noble).
    """
    import json

    catalog = json.loads(CATALOG.read_bytes())
    card_prestige = {card[0]: card[3] for card in catalog["cards"]}
    noble_prestige = {noble[0]: noble[1] for noble in catalog["nobles"]}
    players = json.loads(episode.observe(seat))["players"]
    prestige = [player["prestige"] for player in players]
    bar = max(15, *(value for other, value in enumerate(prestige) if other != seat))
    blind, finishing = [], []
    for choice in json.loads(episode.choice_details()):
        blind.append(choice["key"].startswith("main|reserve_blind|"))
        main = choice["phase"] == "main"
        gain = 0
        if main and choice["family"] in ("buy_visible", "buy_reserved"):
            gain += card_prestige[choice["card"]]
        if main:
            gain += max((noble_prestige[noble] for noble in choice["eligible_nobles"]), default=0)
        finishing.append(main and prestige[seat] + gain >= bar)
    return max(prestige), sum(players[seat]["bonuses"]), blind, finishing


@pytest.mark.parametrize("learner", ["both", "player_a"])
def test_recorded_rows_are_the_learner_seats_decisions(
    checkpoint, tmp_path: Path, learner: str
) -> None:
    """Grouped by game and seat in play order; a capped game pays 0."""
    from splendor_ai.arena.play import RecordedMatchup, record_initial_setups
    from splendor_ai.policies.evaluation import raw_policy

    actor = export_onnx_model(checkpoint, tmp_path / "actor")
    models = {actor.artifact_ref["payload_sha256"]: actor}
    floored = raw_policy(actor, exploration={"floor": 0.5, "reference": {"null_share": None}})
    plain = raw_policy(actor)
    max_game_plies = 80  # some games hit the cap
    matchups = [
        RecordedMatchup(floored, plain, learner, 6262, 2),
        RecordedMatchup(floored, plain, "player_a", 6363, 1),
    ]
    played, rows = record_initial_setups(
        matchups, models, max_game_plies=max_game_plies,
        catalog_path=CATALOG, workers=2, concurrent=3,
    )
    view_fields = ("entity_tokens", "entity_masks", "unknown_cards")
    offsets = rows["candidate_offsets"]
    capped = games = row = first_pair = finishes = 0
    for matchup, arena in zip(matchups, played, strict=True):
        choices = arena.choices.to_pylist()
        log_probabilities = arena.choice_log_probabilities.to_pylist()
        for pair, coordinate in enumerate(arena.start_coordinate.tolist()):
            for orientation in range(2):
                trajectories: dict[int, list[tuple]] = {}
                episode = AnalysisEpisode(
                    Catalog(CATALOG), PLAYER_COUNT, max_game_plies, coordinate,
                    int(arena.episode_seed[pair, orientation]),
                )
                for key, log_probability in zip(
                    choices[2 * pair + orientation],
                    log_probabilities[2 * pair + orientation],
                    strict=True,
                ):
                    seat = episode.current_player()
                    if matchup.learner == "both" or seat == orientation:
                        trajectories.setdefault(seat, []).append((
                            episode.features(), episode.choices(),
                            episode.phase(),
                            episode.game_ply() // 2, key, log_probability,
                            _game_facts(episode, seat),
                            {name: np.asarray(column) for name, column in episode.choice_table().items()},
                        ))
                    episode.select(key)
                terminal = json.loads(episode.terminal())
                games += 1
                capped += terminal["reason"] == "max_game_plies"
                for seat in sorted(trajectories):
                    # Sole winner; else a draw.
                    winner = terminal["winners"][0] if len(terminal["winners"]) == 1 else None
                    reward = (
                        0.0 if terminal["reason"] == "max_game_plies" or winner is None
                        else 1.0 if winner == seat else -1.0
                    )
                    for features, keys, phase, turn, key, logp, facts, tree in trajectories[seat]:
                        first, end = offsets[row], offsets[row + 1]
                        assert rows["game"][row] == 2 * (first_pair + pair) + orientation
                        assert rows["seat"][row] == seat
                        assert rows["phase"][row] == ("main", "cleanup").index(phase)
                        assert rows["turn"][row] == turn
                        assert rows["reward"][row] == reward
                        assert rows["chosen"][row] == keys.index(key)
                        assert rows["behavior_logp"][row] == logp
                        leader, bonuses, blind, finishing = facts
                        assert rows["leader_prestige"][row] == leader
                        assert rows["bonuses"][row] == bonuses
                        assert rows["blind"][first:end].tolist() == blind
                        assert rows["finishing"][first:end].tolist() == finishing
                        finishes += sum(finishing)
                        for name, column in (
                            ("family", "tree_family"), ("intent", "tree_intent"),
                            ("null_take", "null_take"),
                        ):
                            np.testing.assert_array_equal(rows[column][first:end], tree[name])
                        for name in (*view_fields, "decision_context"):
                            np.testing.assert_array_equal(rows[name][row], features[name])
                        for name in ("candidate_action_tokens", "entity_reference_indices",
                                     "eligible_nobles"):
                            np.testing.assert_array_equal(rows[name][first:end], features[name])
                        row += 1
        first_pair += matchup.pairs
    assert row == len(rows["game"]) > 0
    assert 0 < capped < games
    assert finishes > 0

    with pytest.raises(ValueError, match="sampled raw policy"):
        record_initial_setups(
            [RecordedMatchup(raw_policy(actor, "greedy"), plain, "player_a", 6262, 1)],
            models, max_game_plies=max_game_plies, catalog_path=CATALOG,
            workers=1, concurrent=4,
        )


def test_fixed_state_search_preserves_addresses_and_rejects_reuse(checkpoint, tmp_path):
    from splendor_ai.bindings._cppsml import (
        _evaluator_work,
        _search_states_arrow,
    )
    from splendor_ai.policies.search import resolve_search

    model = export_onnx_model(checkpoint, tmp_path / "model")
    max_game_plies = 120
    clean_search = {
        "contract": "sml-puct-v12",
        "simulation_budget": 2,
        "c_puct": 1.5,
        "prior_temperature": 1.0,
        "fpu_reduction": 0.25,
        "root_noise": None,
        "move_selection": {"temperature": 1.0, "opening": None},
        "reuse_tree": False,
        "cleanup": None,
        "model_simulations": 2,
        "proof": None,
    }
    source = generate_self_play_source(
        {
            "contract": "sml-self-play-generation-v3",
            "max_game_plies": max_game_plies,
            "start_source": {"kind": "initial_setup"},
            "execution_root": 314,
            "group_count": 1,
            "generator": model.artifact_ref,
            "search": clean_search,
            "playout_cap": None,
            "loop": None,
        },
        model,
        tmp_path / "source",
        catalog_path=CATALOG,
        concurrent_games=2,
        parallel_workers=1,
    )
    rows = read_decisions(source.decision_parts)
    initial_rows = rows.filter(pa.compute.equal(rows["decision_ordinal"], 0)).slice(
        0, 2
    )
    bounded_max_game_plies = 2

    def search_rows(search, concurrent_roots):
        coordinates = np.arange(initial_rows.num_rows, dtype=np.uint64)
        states = pa.Table.from_arrays(
            [pa.array(coordinates), initial_rows["observation"],
             pa.nulls(len(coordinates), pa.string())],
            schema=pa.schema(
                [
                    pa.field("start_coordinate", pa.uint64(), nullable=False),
                    initial_rows.schema.field("observation").with_name("state"),
                    pa.field("first_choice", pa.string(), nullable=True),
                ]
            ),
        )
        return _search_states_arrow(
            states.to_reader(),
            coordinates,
            str(CATALOG),
            bounded_max_game_plies,
            model.native,
            str(_runtime_library()),
            resolve_search(search),
            19,
            concurrent_roots,
        ).read_all()

    before = _evaluator_work()
    serial = search_rows(clean_search, 1)
    after = _evaluator_work()
    assert (
        after["evaluator_rows"] - before["evaluator_rows"] <= initial_rows.num_rows * 3
    )
    for row in range(serial.num_rows):
        keys = serial["candidate_keys"][row].as_py()
        visits = serial["visit_counts"][row].as_py()
        q_values = serial["mean_action_values"][row].as_py()
        assert len(keys) == serial["candidate_count"][row].as_py()
        assert serial["selected_action_key"][row].as_py() in keys
        assert len(q_values) == len(visits)
        for visit, value in zip(visits, q_values):
            assert (value is not None) == (visit > 0)
            if value is not None:
                assert -1.0 <= value <= 1.0
        assert -1.0 <= serial["root_evaluator_value"][row].as_py() <= 1.0
    batched = search_rows(clean_search, 2)
    assert serial["visit_counts"] == batched["visit_counts"]
    np.testing.assert_allclose(
        np.asarray(serial["policy_target"].combine_chunks().values),
        np.asarray(batched["policy_target"].combine_chunks().values),
    )
    with pytest.raises(ValueError, match="fresh trees"):
        search_rows({**clean_search, "reuse_tree": True}, 2)
    with pytest.raises(ValueError, match="improvement_scale"):
        search_rows(
            {
                "contract": "sml-gumbel-alphazero-v8",
                "simulation_budget": 2,
                "max_considered_candidates": 16,
                "improvement_scale": 0,
                "reuse_tree": False,
                "model_simulations": 0,
                "proof": None,
            },
            2,
        )
