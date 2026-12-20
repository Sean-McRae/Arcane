import random

from server.loop_guard import LoopGuard


def first_fire(ids, **kw):
    guard = LoopGuard(**kw)
    for i, token in enumerate(ids):
        if guard.feed(token):
            return i + 1, guard.verdict
    return None, None


def test_exact_loop_fires_after_window():
    ids = list(range(3000)) + list(range(10000, 10200)) * 60
    at, verdict = first_fire(ids)
    assert at is not None and verdict[0] == 200 and at <= 3000 + 2048 + 400


def test_noisy_loop_fires():
    random.seed(0)
    cycle = list(range(20000, 20900))
    ids = list(range(1000)) + [t if random.random() > 0.01 else 7 for _ in range(30) for t in cycle]
    at, verdict = first_fire(ids)
    assert at is not None and verdict[0] == 900


def test_no_fire_without_repetition():
    random.seed(1)
    ids = [random.randrange(150000) for _ in range(27200)]
    assert first_fire(ids) == (None, None)


def test_counting_is_not_a_loop():
    # One changed token in every 12: an enumeration, not a loop (match 0.92 < 0.98).
    ids = []
    for k in range(3000):
        ids += [1, 2, 3, 4, 5, 6, 100000 + k, 8, 9, 10, 11, 12]
    assert first_fire(ids) == (None, None)


def test_fires_once():
    guard = LoopGuard()
    fired = sum(guard.feed(t) for t in list(range(10000, 10100)) * 200)
    assert fired == 1


# End to end through the HTTP handler (server/http.py complete()), with the scripted backends of test_think_budget.
import json as _json
from unittest import mock as _mock

from server import metrics as _metrics
from server.tests.test_think_budget import (ANSWER, CLOSE, IM_END, PROMPT, REASON, LinkedBackend, SequenceBackend,
                                            chat, run)


def _logged_lines(backend, body, **service):
    lines = []
    with _mock.patch.object(_metrics, "emit", lines.append):
        _, reply = run(backend, body, **service)
    return reply, lines


def test_guard_closes_a_looping_think_block_and_the_turn_answers():
    for backend in (SequenceBackend(([REASON] * 6000, "length"), ([ANSWER, IM_END], "stop")),
                    LinkedBackend(([REASON] * 6000, "length"), ([ANSWER, IM_END], "stop"))):
        reply, lines = _logged_lines(backend, chat(max_tokens=32000), think_loop_guard=True)
        assert backend.jobs[0].cancelled.is_set()
        ids, request, _ = backend.submissions[1]
        assert ids == PROMPT + [REASON] * 2112 + list(CLOSE)  # first check with a full window plus one period
        assert reply["choices"][0]["message"]["content"] == "ok"
        details = reply["usage"]["completion_tokens_details"]
        assert details["reasoning_closed_at"] == 2112 and details["reasoning_closed_by"] == "loop_guard"
        guard = [_json.loads(l.split(" ", 1)[1]) for l in lines if l.startswith("arcane_loop_guard ")]
        assert len(guard) == 1 and guard[0]["period"] == 1 and guard[0]["completion_tokens"] == 2112
        assert guard[0]["cap_tokens"] == 27200


def test_guard_off_runs_to_the_cap():
    backend = SequenceBackend(([REASON] * 28000, "length"), ([ANSWER, IM_END], "stop"))
    reply, lines = _logged_lines(backend, chat(max_tokens=32000), think_loop_guard=False)
    assert reply["usage"]["completion_tokens_details"]["reasoning_closed_by"] == "answer_room"
    assert not [l for l in lines if l.startswith("arcane_loop_guard ")]
