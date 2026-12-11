"""Checks that run before the audio stack is imported."""

from __future__ import annotations

import sys

from audio_overview.errors import AudioOverviewError


def require_supported_python(version: tuple[int, int] | None = None) -> None:
    """Refuse interpreters other than 3.10, 3.11, and 3.12.

    Python 3.13 removes ``audioop``, which the audio writer imports.
    """

    current = version if version is not None else sys.version_info[:2]
    if current >= (3, 10) and current < (3, 13):
        return
    found = ".".join(str(part) for part in current)
    raise AudioOverviewError(
        "audio-overview needs Python 3.10, 3.11, or 3.12 "
        f"(this interpreter is {found}). "
        "Python 3.13 removes the audioop module that audio encoding imports."
    )
