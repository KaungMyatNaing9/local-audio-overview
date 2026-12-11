#!/usr/bin/env python3
"""Compare the lexical check and the entailment check on the labeled lines.

Stdout is the count report. The README copies that report and does not
restate the figures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from audio_overview.errors import AudioOverviewError
from audio_overview.script.entailment import (
    ENTAILMENT_THRESHOLD,
    MODEL_ID,
    check_entailment,
    download_nli_model,
    nli_weights_ready,
)
from audio_overview.script.grounding import check_grounding
from audio_overview.types import ScriptLine

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "tests" / "fixtures" / "grounding_labels.json"
HOSTS = {"Maya", "Leo"}


def main() -> int:
    cases = json.loads(LABELS.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise AudioOverviewError(f"{LABELS} does not contain labeled lines.")
    if not nli_weights_ready():
        print(f"downloading {MODEL_ID}", file=sys.stderr)
        download_nli_model()
    supported = 0
    unsupported = 0
    lexical_correct = 0
    entailment_correct = 0
    lexical_missed_unsupported = 0
    entailment_missed_unsupported = 0
    disagreements = 0
    for case in cases:
        label = case["label"]
        if label not in {"supported", "unsupported"}:
            raise AudioOverviewError(f"{case.get('id', '?')} has label {label!r}.")
        line = (ScriptLine("Maya", case["line"], "Check"),)
        lexical_flagged = bool(check_grounding(line, case["source"], HOSTS))
        entailment_flagged = bool(check_entailment(line, case["source"]))
        is_supported = label == "supported"
        if is_supported:
            supported += 1
            lexical_ok = not lexical_flagged
            entailment_ok = not entailment_flagged
        else:
            unsupported += 1
            lexical_ok = lexical_flagged
            entailment_ok = entailment_flagged
            if not lexical_flagged:
                lexical_missed_unsupported += 1
            if not entailment_flagged:
                entailment_missed_unsupported += 1
        if lexical_ok:
            lexical_correct += 1
        if entailment_ok:
            entailment_correct += 1
        if lexical_flagged != entailment_flagged:
            disagreements += 1
    print(f"model: {MODEL_ID}")
    print(f"threshold: {ENTAILMENT_THRESHOLD}")
    print(f"labeled: {supported + unsupported}")
    print(f"supported: {supported}")
    print(f"unsupported: {unsupported}")
    print(f"lexical_correct: {lexical_correct}")
    print(f"entailment_correct: {entailment_correct}")
    print(f"lexical_missed_unsupported: {lexical_missed_unsupported}")
    print(f"entailment_missed_unsupported: {entailment_missed_unsupported}")
    print(f"disagreements: {disagreements}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AudioOverviewError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
