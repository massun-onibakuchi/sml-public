"""Fail-visible access to the native experiment capabilities."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import ModuleType

STANDARD_CATALOG = Path(__file__).resolve().parents[2] / "cppsml/data/sml-standard-catalog-v1/catalog.json"

# Load the dependency's shared core before resolving the AI extension (also in editable
# installs, where the two Python packages need not be adjacent on disk).
import_module("splendor_game")


try:
    from . import _cppsml as _native
except ImportError as error:
    _native = None
    _native_import_error = error
else:
    _native_import_error = None


_CONTRACT_NAMES = (
    "ARENA_RESULTS",
    "ARENA_TERMINAL_REASONS",
    "ARENA_WORK_FIELDS",
    "CATALOG_CONTRACT",
    "CATALOG_SHA256",
    "EAT_CARD_ZONES",
    "EAT_ENTITY_COLUMNS",
    "EAT_ENTITY_KINDS",
    "EAT_LAYOUT",
    "EAT_REFERENCE_RANGES",
    "EAT_FEATURE_CONTRACT",
    "EAT_MODEL_CONTRACT",
    "EAT_ONNX_INPUT_SPECS",
    "EAT_ONNX_INTERFACE_CONTRACT",
    "GAME_CONTRACT",
    "GUMBEL_CONTRACT",
    "NNUE_CHOICE_ROW_CONTRACT",
    "NNUE_MAX_HIDDEN",
    "NNUE_MAX_WIDTH",
    "NNUE_POLICY_CONTRACT",
    "NNUE_SEAT_OFFSETS",
    "NNUE_ROW_CONTRACT",
    "NNUE_VALUE_CONTRACT",
    "OPPONENT_DENIAL_POLICY_CONTRACT",
    "ONNX_OUTPUT_SPECS",
    "PLAYER_COUNT",
    "POINT_RUSH_POLICY_CONTRACT",
    "PUCT_CONTRACT",
    "RANDOM_POLICY_CONTRACT",
    "RAW_POLICY_CONTRACT",
    "RESERVE_ANCHOR_POLICY_CONTRACT",
    "SEARCH_POLICY_CONTRACT",
    "SEED_CONTRACT",
    "STAGED_ACTION_CONTRACT",
    "TARGET_PRESTIGE",
    "TEACHER_POLICY_CONTRACT",
)


def _require_native() -> ModuleType:
    if _native is None:
        raise ImportError(
            "splendor_ai native extension is unavailable; build the package first"
        ) from _native_import_error
    return _native


def __getattr__(name: str) -> object:
    if name not in _CONTRACT_NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    native = _require_native()
    try:
        return getattr(native, name)
    except AttributeError as error:
        raise ImportError(
            f"the built native extension does not publish {name!r}; "
            "rebuild it with `uv run python setup.py build_ext --inplace`"
        ) from error


def derive64(root: int, domain: str, coordinates: tuple[int, ...] = ()) -> int:
    return _require_native().derive64(root, domain, coordinates)


def game_identity() -> dict[str, object]:
    """The game every artifact and run of this build plays: its contract, the catalog's
    identity and the candidate (staged action) contract. A fresh mapping per call."""
    native = _require_native()
    return {
        "game_contract": native.GAME_CONTRACT,
        "catalog": {"contract": native.CATALOG_CONTRACT, "payload_sha256": native.CATALOG_SHA256},
        "candidate_contract": native.STAGED_ACTION_CONTRACT,
    }


__all__ = [*_CONTRACT_NAMES, "STANDARD_CATALOG", "derive64", "game_identity"]
