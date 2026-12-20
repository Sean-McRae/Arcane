"""The segment memo and shallow message copies keep the exact IDs of a fresh encode, at a much lower CPU cost."""
import collections
import threading
from types import SimpleNamespace

from server import qwen4_format as q4
from server.http import handler_for


class _Plain:
    """A stand-in plain tokenizer: one token per character, and a call count."""

    def __init__(self):
        self.calls = 0

    def encode(self, text, add_special_tokens=False):
        self.calls += 1
        return SimpleNamespace(ids=[ord(c) for c in text])


def _segment_tokenizer():
    tok = q4.Qwen4SegmentTokenizer.__new__(q4.Qwen4SegmentTokenizer)
    tok._tiktoken = None
    tok._control_re = None
    tok._hf_plain = _Plain()
    tok.control_ids = {}
    tok._memo = collections.OrderedDict()
    tok._memo_chars = 0
    tok._memo_lock = threading.Lock()
    return tok


def test_memo_returns_the_fresh_ids_and_encodes_once():
    tok = _segment_tokenizer()
    text = "hello world " * 20
    first = tok.tokens_for_segment(text)
    calls = tok._hf_plain.calls
    second = tok.tokens_for_segment(text)
    assert list(first) == list(second) == [ord(c) for c in text]
    assert tok._hf_plain.calls == calls  # a hit does not encode
    assert isinstance(second, tuple)  # no list copy for to_tokens
    assert tok.tokenize_segment(text) == list(first)  # the public list contract stays


def test_short_segments_are_memoized_too():
    tok = _segment_tokenizer()
    text = "Answer. "  # 8 characters: the old threshold of 256 encoded every turn again
    tok.tokenize_segment(text)
    calls = tok._hf_plain.calls
    tok.tokenize_segment(text)
    assert tok._hf_plain.calls == calls


def test_short_text_below_the_floor_stays_inline_and_equal():
    tok = _segment_tokenizer()
    assert tok.tokens_for_segment("abc") == [ord(c) for c in "abc"]
    assert tok.tokenize_segment("") == []


def test_eviction_keeps_values_equal():
    tok = _segment_tokenizer()
    old_limit = q4.Qwen4SegmentTokenizer.MEMO_ENTRIES
    q4.Qwen4SegmentTokenizer.MEMO_ENTRIES = 2
    try:
        texts = ["first segment", "second segment", "third segment", "fourth segment"]
        for text in texts:
            assert tok.tokenize_segment(text) == [ord(c) for c in text]
        assert len(tok._memo) == 2
        assert tok._memo_chars == sum(len(key[1]) for key in tok._memo)
        for text in texts:
            assert tok.tokenize_segment(text) == [ord(c) for c in text]
    finally:
        q4.Qwen4SegmentTokenizer.MEMO_ENTRIES = old_limit


def test_normalize_messages_does_not_change_the_caller_messages():
    enc = q4.Qwen4ChatEncoder(_segment_tokenizer())
    messages = [
        {"role": "developer", "content": "system"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning": "thought", "content": "ok"},
        {"role": "user", "content": "next"},
    ]
    normalized = enc.normalize_messages(messages, preserve_thinking=False)
    assert messages[0]["role"] == "developer"  # the input stays as it was
    assert "reasoning" in messages[2] and "reasoning_content" not in messages[2]
    assert normalized[0]["role"] == "system"
    assert normalized[2]["reasoning_content"] == []
    # Nested values are shared read-only, so a deep copy of the conversation is not needed.
    assert normalized[1]["content"] == "hi"


def test_to_tokens_uses_tokens_for_segment_without_a_list_copy():
    class Tok:
        def tokenize_segment(self, text, allow_special=False):
            raise AssertionError("to_tokens must use tokens_for_segment when it exists")

        def tokens_for_segment(self, text, allow_special=False):
            return (1, 2) if text == "a" else (3,)

    enc = q4.Qwen4ChatEncoder(Tok())
    segments = [q4.EncodeSegment("a", True), q4.EncodeSegment("b", False)]
    assert enc.to_tokens(segments) == [1, 2, 3]


def test_streaming_handler_disables_nagle():
    service = SimpleNamespace(api_key=None, client_request_id_header="X-Client-Request-Id")
    assert handler_for(service).disable_nagle_algorithm is True
