import json

import pytest

from audio_overview.cli import main
from audio_overview.errors import AudioOverviewError
from audio_overview.output import write_sidecars
from audio_overview.script.entailment import check_entailment, nli_weights_ready, source_premises
from audio_overview.script.fake import FakeBackend
from audio_overview.script.grounding import check_grounding
from audio_overview.script.pipeline import write_script
from audio_overview.settings import Settings
from audio_overview.types import Document, GroundingFlag, ScriptDraft, ScriptLine, Section
from tests.conftest import FIXTURES, SAMPLE

LABELS = FIXTURES / "grounding_labels.json"
HOSTS = {"Maya", "Leo"}


def _cases() -> list[dict[str, str]]:
    payload = json.loads(LABELS.read_text(encoding="utf-8"))
    assert isinstance(payload, list)
    return payload


def _line(text: str) -> tuple[ScriptLine, ...]:
    return (ScriptLine("Maya", text, "Check"),)


def test_source_premises_keep_the_paragraph_and_the_sentence() -> None:
    text = "The door is green. It opened in 1998.\n\nMina teaches folding."
    premises = source_premises(text)
    assert "The door is green. It opened in 1998." in premises
    assert "It opened in 1998." in premises
    assert "Mina teaches folding." in premises


def test_threshold_decides_the_flag() -> None:
    source = "The basin is behind the building."
    line = _line("The basin is on the roof.")

    def scores(value: float):
        def scorer(pairs: list[tuple[str, str]]) -> list[float]:
            return [value] * len(pairs)

        return scorer

    flagged = check_entailment(line, source, scorer=scores(0.49))
    assert [flag.kind for flag in flagged] == ["entailment"]
    assert check_entailment(line, source, scorer=scores(0.5)) == ()


def test_reactions_are_not_scored() -> None:
    seen: list[list[tuple[str, str]]] = []

    def scorer(pairs: list[tuple[str, str]]) -> list[float]:
        seen.append(pairs)
        return [0.0] * len(pairs)

    lines = (
        ScriptLine("Leo", "Go on.", "Room"),
        ScriptLine("Maya", "Go on, I'm following.", "Room"),
        ScriptLine("Leo", "That's fascinating.", "Room"),
    )
    assert check_entailment(lines, "It opened in 1998.", scorer=scorer) == ()
    assert seen == []


def test_missing_nli_weights_are_an_error(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUDIO_OVERVIEW_NLI_MODEL", str(tmp_path / "missing-nli"))
    with pytest.raises(AudioOverviewError, match="compare_grounding"):
        check_entailment(_line("It opened in 1998."), "It opened in 1998.")


def test_cli_refuses_entailment_without_weights(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AUDIO_OVERVIEW_NLI_MODEL", str(tmp_path / "missing-nli"))
    output = tmp_path / "episode.mp3"
    code = main(
        [
            str(SAMPLE),
            "-o",
            str(output),
            "--backend",
            "fake",
            "--tts",
            "tone",
            "--entailment",
            "--quiet",
        ]
    )
    assert code == 1
    assert not output.exists()
    assert "NLI model weights" in capsys.readouterr().err


def test_labeled_file_covers_the_gap_kinds() -> None:
    cases = _cases()
    assert len(cases) >= 60
    assert len({case["id"] for case in cases}) == len(cases)
    topics = {case["topic"] for case in cases}
    assert {"paraphrase", "negation", "number", "partial"} <= topics
    caught: list[str] = []
    missed: list[str] = []
    for case in cases:
        assert case["label"] in {"supported", "unsupported"}
        flags = check_grounding(_line(case["line"]), case["source"], HOSTS)
        if case["label"] == "supported":
            assert flags == (), case["id"]
            continue
        if flags:
            caught.append(case["id"])
        else:
            missed.append(case["id"])
    assert caught
    assert missed


def test_pipeline_records_an_entailment_flag(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    def fake(lines, source_text, scorer=None):
        del source_text, scorer
        return (
            GroundingFlag(
                line_index=0,
                speaker=lines[0].speaker,
                text=lines[0].text,
                span=lines[0].text,
                kind="entailment",
                reason="not entailed by the source",
            ),
        )

    monkeypatch.setattr("audio_overview.script.pipeline.check_entailment", fake)
    document = Document(
        "Notes",
        "It opened in 1998.",
        "memory",
        "text",
        (Section("Overview", "It opened in 1998.", 2),),
    )
    draft = write_script(
        document,
        FakeBackend(document),
        Settings(entailment=True, repair=False),
    )
    assert draft.entailment is True
    assert any(flag.kind == "entailment" for flag in draft.flags)
    paths = write_sidecars(tmp_path / "episode.mp3", document, draft, Settings(), None, None, None)
    payload = json.loads(paths["grounding"].read_text(encoding="utf-8"))
    assert payload["method"] == "lexical+entailment"
    assert "entailment" in payload["checked"]
    assert payload["entailment_model"] == "cross-encoder/nli-deberta-v3-xsmall"


def test_lexical_report_stays_lexical_without_the_flag(tmp_path) -> None:
    document = Document("Notes", "It opened in 1998.", "memory", "text")
    draft = ScriptDraft(
        lines=_line("It opened in 1998.") + (ScriptLine("Leo", "Go on.", "Check"),),
        outline=(),
        flags=(),
        backend="fake",
        repaired=False,
    )
    paths = write_sidecars(tmp_path / "episode.mp3", document, draft, Settings(), None, None, None)
    payload = json.loads(paths["grounding"].read_text(encoding="utf-8"))
    assert payload["method"] == "lexical"
    assert "entailment_model" not in payload


@pytest.mark.needs_weights
@pytest.mark.skipif(not nli_weights_ready(), reason="NLI model weights are not downloaded")
def test_labeled_lines_get_an_entailment_decision() -> None:
    """The model scores every labeled line. Agreement is not required.

    The comparison script prints how often the decisions match the labels.
    That set is not a benchmark the model has to pass.
    """

    for case in _cases():
        flags = check_entailment(_line(case["line"]), case["source"])
        assert all(flag.kind == "entailment" for flag in flags)
