from queue import Queue
from threading import Event

import pytest
import torch

from speech_to_speech.pipeline.events import SpeechStartedEvent, SpeechStoppedEvent
from speech_to_speech.pipeline.messages import VADAudio
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.VAD.vad_handler import VADHandler
from tests.test_vad_iterator import _FakeVADModel

CHUNK = 512  # 32 ms at 16 kHz
SPEECH, SILENCE = 0.9, 0.0


def _run(monkeypatch: pytest.MonkeyPatch, probs: list[float], **vad_args):
    """Feed one chunk per probability through a real VADHandler; return its events and final audio."""
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: (_FakeVADModel(probs), None))
    events: Queue = Queue()
    tracker = SpeculativeTurnTracker()
    handler = VADHandler(
        Event(),
        Queue(),
        Queue(),
        setup_kwargs={
            "should_listen": Event(),
            "speculative_turns": tracker,
            "text_output_queue": events,
            "thresh": 0.6,
            "min_silence_ms": 64,
            "min_speech_ms": 384,
            "speech_pad_ms": 0,
            "smart_turn": False,
            **vad_args,
        },
    )
    handler.should_listen.set()
    finals: list[VADAudio] = []
    for _ in probs:
        finals += [out for out in handler.process(bytes(CHUNK * 2)) if out.mode == "final"]
    return [events.get_nowait() for _ in range(events.qsize())], finals, tracker


def _started_stopped(events):
    return (
        [e for e in events if isinstance(e, SpeechStartedEvent)],
        [e for e in events if isinstance(e, SpeechStoppedEvent)],
    )


# 45 chunks (1440 ms) of unbroken speech, a short end, a 1.3 s pause, then speaking again.
LONG_SPEECH_THEN_PAUSE_THEN_SPEECH = [SPEECH] * 45 + [SILENCE] * 5 + [SILENCE] * 40 + [SPEECH] * 15 + [SILENCE] * 5


def test_cut_in_answers_long_speech_and_continuation_does_not_interrupt(monkeypatch):
    events, finals, tracker = _run(monkeypatch, LONG_SPEECH_THEN_PAUSE_THEN_SPEECH, max_turn_ms=1000)

    started, stopped = _started_stopped(events)
    assert [(e.turn_id, e.reopened, e.interrupt_response) for e in started] == [
        ("turn_1", False, True),
        ("turn_2", False, False),  # the continuation: a new turn that leaves the answer alone
        ("turn_2", True, True),  # speech after a real pause follows the usual rules, interrupting included
    ]
    assert [(e.turn_id, e.turn_revision) for e in stopped] == [("turn_1", 0), ("turn_2", 0), ("turn_2", 1)]
    assert [(f.turn_id, f.turn_revision) for f in finals] == [("turn_1", 0), ("turn_2", 0), ("turn_2", 1)]
    # The cut turn ends where max_turn_ms was reached, well before the speech did.
    assert stopped[0].audio_end_ms == 1024
    assert finals[0].audio.size == 32 * CHUNK
    # Its answer is committed, so the continuing speech cannot make it stale.
    assert tracker.is_committed("turn_1", 0)
    assert tracker.is_latest("turn_1", 0)


def test_cut_in_disabled_by_default_keeps_one_turn(monkeypatch):
    events, finals, _ = _run(monkeypatch, [SPEECH] * 45 + [SILENCE] * 5)

    started, stopped = _started_stopped(events)
    assert [(e.turn_id, e.interrupt_response) for e in started] == [("turn_1", True)]
    assert [e.turn_id for e in stopped] == ["turn_1"]
    assert [f.audio.size for f in finals] == [48 * CHUNK]


def test_cut_in_does_not_discard_speech_longer_than_max_speech_ms_budget(monkeypatch):
    # max_turn_ms is independent of max_speech_ms: each cut piece fits the limit, the whole speech does not.
    _, finals, _ = _run(monkeypatch, [SPEECH] * 45 + [SILENCE] * 5, max_turn_ms=1000, max_speech_ms=1600)

    assert len(finals) == 2


def test_max_turn_ms_requires_silero_and_positive(monkeypatch):
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: (_FakeVADModel([]), None))
    for bad in ({"max_turn_ms": 0}, {"max_turn_ms": 1000, "vad": "firered"}):
        with pytest.raises(ValueError, match="max_turn_ms"):
            VADHandler(
                Event(),
                Queue(),
                Queue(),
                setup_kwargs={"should_listen": Event(), "speculative_turns": SpeculativeTurnTracker(), **bad},
            )
