import pytest

from open_webui.utils.context_compaction import (
    _chunk_messages_by_tokens,
    _get_model_context_length,
    _resolve_token_threshold,
)


def test_get_model_context_length_variants():
    models = {
        "m-top": {"context_length": 200000},
        "m-openai": {"openai": {"context_length": 500000}},
        "m-numctx": {"info": {"params": {"num_ctx": 128000}}},
    }
    assert _get_model_context_length(models, "m-top") == 200000
    assert _get_model_context_length(models, "m-openai") == 500000
    assert _get_model_context_length(models, "m-numctx") == 128000
    assert _get_model_context_length(models, "missing") is None


def test_resolve_token_threshold_uses_80_percent_of_active_model():
    models = {
        "big-1m": {"context_length": 1000000},
        "small-128k": {"context_length": 128000},
    }
    assert _resolve_token_threshold(80000, None, {}, models=models, model_id="big-1m") == 800000
    assert _resolve_token_threshold(80000, None, {}, models=models, model_id="small-128k") == 102400
    assert _resolve_token_threshold(80000, 150000, {}, models=models, model_id="big-1m") == 150000
    assert _resolve_token_threshold(80000, None, {}, models=models, model_id="unknown") == 80000


def test_chunk_messages_by_tokens_splits_oversized_batches():
    msgs = [
        {"role": "user", "content": "a" * 4000},
        {"role": "assistant", "content": "b" * 4000},
        {"role": "user", "content": "c" * 4000},
    ]
    chunks = _chunk_messages_by_tokens(msgs, max_tokens=1500)
    assert len(chunks) == 3
    assert [c[0]["content"][0] for c in chunks] == ["a", "b", "c"]
