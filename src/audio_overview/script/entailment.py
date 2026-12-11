"""Optional entailment check. The lexical check still runs beside it.

A line is flagged when no source sentence or paragraph reaches
``ENTAILMENT_THRESHOLD`` on the entailment label. Short reactions such as
"Go on" are not claims, so they are not scored. This is a local model
verdict, not a proof that a paraphrase is true.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

from audio_overview.errors import AudioOverviewError
from audio_overview.settings import ENV_NLI_MODEL
from audio_overview.speech.voices import model_dir
from audio_overview.textutil import collapse, sentences
from audio_overview.types import GroundingFlag, ScriptLine

MODEL_ID = "cross-encoder/nli-deberta-v3-xsmall"
NLI_DIR_NAME = "cross-encoder-nli-deberta-v3-xsmall"
ENTAILMENT_THRESHOLD = 0.5
ENTAILMENT_KIND = "entailment"
ENTAILMENT_REASON = "not entailed by the source"
_WEIGHTS = ("config.json", "model.safetensors")
_DOWNLOAD_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "spm.model",
)
_REACTION_KEYS = frozenset(
    {
        "go on",
        "go on i'm following",
        "that's fascinating",
        "that is fascinating",
    }
)
_LOADED: dict[str, tuple[object, object, object]] = {}

Scorer = Callable[[list[tuple[str, str]]], list[float]]


def nli_model_dir() -> Path:
    override = os.environ.get(ENV_NLI_MODEL)
    if override:
        return Path(override).expanduser()
    return model_dir() / "nli" / NLI_DIR_NAME


def nli_weights_ready(directory: Path | None = None) -> bool:
    path = directory or nli_model_dir()
    return all((path / name).is_file() for name in _WEIGHTS)


def source_premises(source_text: str) -> tuple[str, ...]:
    """Paragraphs and sentences. Either one is enough to support a line.

    A long paragraph can bury a sentence past the model's context window.
    Scoring the sentences as well keeps that sentence available.
    """

    text = source_text.strip()
    if not text:
        return ()
    found: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        flat = " ".join(value.split())
        if flat and flat not in seen:
            seen.add(flat)
            found.append(flat)

    for block in re.split(r"\n\s*\n", text):
        add(block)
    for sentence in sentences(text):
        add(sentence)
    return tuple(found)


def download_nli_model(dest: Path | None = None) -> Path:
    directory = dest or nli_model_dir()
    directory.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise AudioOverviewError(_install_message()) from exc
    try:
        snapshot_download(MODEL_ID, local_dir=directory, allow_patterns=list(_DOWNLOAD_FILES))
    except Exception as exc:
        raise AudioOverviewError(f"Could not download {MODEL_ID}: {exc}") from exc
    if not nli_weights_ready(directory):
        raise AudioOverviewError(f"Download finished, but the NLI weights are missing in {directory}.")
    return directory


def check_entailment(
    lines: tuple[ScriptLine, ...] | list[ScriptLine],
    source_text: str,
    *,
    scorer: Scorer | None = None,
) -> tuple[GroundingFlag, ...]:
    pending = [(index, line) for index, line in enumerate(lines) if not _is_reaction(line.text)]
    if not pending:
        return ()
    premises = source_premises(source_text)
    if not premises:
        return tuple(_flag(index, line) for index, line in pending)
    pairs: list[tuple[str, str]] = []
    spans: list[tuple[int, ScriptLine, int, int]] = []
    for index, line in pending:
        start = len(pairs)
        pairs.extend((premise, line.text) for premise in premises)
        spans.append((index, line, start, len(pairs)))
    if scorer is None:
        scorer = _model_scorer(require_nli_model())
    scores = scorer(pairs)
    if len(scores) != len(pairs):
        raise AudioOverviewError("The entailment scorer returned the wrong number of scores.")
    flags: list[GroundingFlag] = []
    for index, line, start, end in spans:
        if max(scores[start:end]) >= ENTAILMENT_THRESHOLD:
            continue
        flags.append(_flag(index, line))
    return tuple(flags)


def require_nli_model() -> Path:
    directory = nli_model_dir()
    if not nli_weights_ready(directory):
        raise AudioOverviewError(
            "NLI model weights were not found.\n"
            f"Looked in {directory}.\n"
            + _install_message()
            + "\nThen download the model with: python scripts/compare_grounding.py"
        )
    return directory


def _install_message() -> str:
    return "Install the extra with: pip install 'audio-overview[entailment]'"


def _flag(index: int, line: ScriptLine) -> GroundingFlag:
    return GroundingFlag(
        line_index=index,
        speaker=line.speaker,
        text=line.text,
        span=line.text,
        kind=ENTAILMENT_KIND,
        reason=ENTAILMENT_REASON,
    )


def _is_reaction(text: str) -> bool:
    folded = collapse(text)
    folded = re.sub(r"[^a-z0-9'\s]", " ", folded)
    folded = re.sub(r"\s+", " ", folded).strip()
    return folded in _REACTION_KEYS


def _model_scorer(directory: Path) -> Scorer:
    tokenizer, model, torch = _load(directory)
    entailment_index = _entailment_index(model)

    def score(pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        results: list[float] = []
        for start in range(0, len(pairs), 8):
            chunk = pairs[start : start + 8]
            premises = [pair[0] for pair in chunk]
            hypotheses = [pair[1] for pair in chunk]
            encoded = tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = model(**encoded).logits
                probs = torch.softmax(logits, dim=-1)
            results.extend(float(value) for value in probs[:, entailment_index])
        return results

    return score


def _entailment_index(model: object) -> int:
    config = getattr(model, "config", None)
    mapping = getattr(config, "id2label", None) or {}
    for key, name in mapping.items():
        if str(name).lower() == "entailment":
            return int(key)
    raise AudioOverviewError(f"The NLI model config has no entailment label: {MODEL_ID}.")


def _load(directory: Path) -> tuple[object, object, object]:
    key = str(directory.resolve())
    cached = _LOADED.get(key)
    if cached is not None:
        return cached
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers.utils import logging as transformers_logging
    except ImportError as exc:
        raise AudioOverviewError(_install_message()) from exc
    transformers_logging.set_verbosity_error()
    if hasattr(transformers_logging, "disable_progress_bar"):
        transformers_logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(directory, local_files_only=True)
    model.eval()
    loaded = (tokenizer, model, torch)
    _LOADED[key] = loaded
    return loaded
