from __future__ import annotations

"""Text-unit construction, identity matching and auto-acceptance policy."""

from dataclasses import dataclass
from typing import Any

from .bubbles import build_text_units
from .matching import match_units, match_units_by_paired_ids
from .models import PagePair, TextUnit, UnitMatch


@dataclass
class TextMatchStageResult:
    source_units: list[TextUnit]
    target_units: list[TextUnit]
    match_result: Any
    matches: list[UnitMatch]
    accepted: list[UnitMatch]


def accepted_matches(
    pair: PagePair,
    registration_confidence: float,
    source_units: list[TextUnit],
    target_units: list[TextUnit],
    matches: list[UnitMatch],
    *,
    config: Any,
) -> list[UnitMatch]:
    # Ordinary active modes never bypass the page-pair confidence safety gate.
    if pair.confidence < config.pairing.confidence_floor:
        return []
    if registration_confidence < config.qa.registration_min_confidence:
        return []
    su = {u.id: u for u in source_units}
    tu = {u.id: u for u in target_units}
    accepted: list[UnitMatch] = []
    for match in matches:
        s, t = su.get(match.source_unit_id), tu.get(match.target_unit_id)
        if s is None or t is None:
            continue
        if match.relation != "one_to_one":
            continue
        if match.confidence < config.matching.review_confidence:
            continue
        if s.confidence < config.ocr.min_confidence or t.confidence < config.ocr.min_confidence:
            continue
        if s.kind not in config.matching.auto_apply_kinds or t.kind not in config.matching.auto_apply_kinds:
            continue
        if not s.text.strip():
            continue
        accepted.append(match)
    return accepted


def run_text_matching_stage(
    pair: PagePair,
    registration: Any,
    source_blocks,
    target_blocks,
    source_bubbles,
    target_bubbles,
    *,
    config: Any,
    mode_contract: Any,
    mode: str,
    use_paired_diff: bool,
) -> TextMatchStageResult:
    source_units = build_text_units(source_blocks, source_bubbles, "src")
    target_units = build_text_units(target_blocks, target_bubbles, "dst")
    match_result = match_units(source_units, target_units, registration, config.matching)
    matches = match_result.matches
    accepted = accepted_matches(
        pair,
        float(registration.confidence),
        source_units,
        target_units,
        matches,
        config=config,
    )
    return TextMatchStageResult(
        source_units=source_units,
        target_units=target_units,
        match_result=match_result,
        matches=matches,
        accepted=accepted,
    )


__all__ = ["TextMatchStageResult", "accepted_matches", "run_text_matching_stage"]
