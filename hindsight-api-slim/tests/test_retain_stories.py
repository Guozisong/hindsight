"""`story` retain chunking: parsing, splitting a conversation into pieces of work, and the piece texts it hands extraction."""

import dataclasses
import json

import pytest

from hindsight_api.engine.retain import stories


def _session(n: int) -> str:
    return "\n".join(
        json.dumps({"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"}) for i in range(n)
    )


def test_parse_turns_drops_repeated_boilerplate_after_first_and_keeps_timestamps():
    rules = "RULES: reply in JSON"
    content = "\n".join(json.dumps({"role": "user", "content": f"q{i}\n{rules}"}) for i in range(6))
    turns = stories.parse_turns(stories.turn_lines(content))
    assert [t.text for t in turns][:2] == [f"q0\n{rules}", "q1"]
    dated = stories.parse_turns([json.dumps({"role": "user", "content": "hi", "timestamp": "2023-05-08T13:56:00Z"})])
    assert dated[0].at == "2023-05-08T13:56:00Z" and "2023-05-08T13:56" in stories.outline(dated)


def test_pieces_cover_every_turn_once_and_join_tiny_tails():
    turns = stories.parse_turns(stories.turn_lines(_session(12)))
    # a start at 10 leaves a 2-turn tail (a verdict cut off its task): it joins the piece before
    assert stories.pieces_from_starts(turns, [0, 5, 10, 99, -1]) == [list(range(0, 5)), list(range(5, 12))]
    # a header turn split off alone joins the piece after it
    assert stories.pieces_from_starts(turns, [1]) == [list(range(0, 12))]
    # a short piece in the middle joins the piece before it
    assert stories.pieces_from_starts(turns, [4, 6]) == [list(range(0, 6)), list(range(6, 12))]


@pytest.mark.asyncio
async def test_piece_texts_keep_the_documents_own_lines():
    content = "\n".join(
        json.dumps({"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}", "timestamp": f"t{i}"})
        for i in range(12)
    )

    async def ask(prompt, model, scope):
        return stories.Split(starts=[0, 6])

    pieces = await stories.piece_texts(content, ask)
    lines = content.splitlines()
    assert pieces == ["\n".join(lines[:6]), "\n".join(lines[6:])]
    assert await stories.piece_texts("plain prose", ask) == ["plain prose"]


def test_a_conversation_is_json_lines_or_a_json_array_of_turns_and_anything_else_is_prose():
    turns = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert stories.is_conversation("\n".join(json.dumps(t) for t in turns))
    assert stories.turn_lines(json.dumps(turns)) == [json.dumps(t) for t in turns]
    for prose in ["plain prose", "[1, 2]", "[]", '{"role": "user"}', "[not json", ""]:
        assert not stories.is_conversation(prose), prose


def test_only_a_conversation_on_a_story_bank_is_kept_whole():
    class Story:
        retain_chunking = "story"

    class Fixed:
        retain_chunking = "fixed"

    assert stories.reads_whole_document(Story(), _session(4))
    assert not stories.reads_whole_document(Story(), "plain prose")
    assert not stories.reads_whole_document(Fixed(), _session(4))


@pytest.mark.asyncio
async def test_story_extraction_reads_each_piece_whole_and_maps_its_facts_back(monkeypatch):
    """Each conversation piece is one extraction input; prose passes through; facts and chunks point at their item.
    A split reply that misses the schema is asked again rather than failing the retain."""
    from types import SimpleNamespace

    from hindsight_api.config import _get_raw_config
    from hindsight_api.engine.response_models import TokenUsage
    from hindsight_api.engine.retain import fact_extraction
    from hindsight_api.engine.retain.types import ExtractedFact, ExtractionResult, RetainContent

    replies = iter([{}, {"starts": [0, 6]}])  # a model that first answers `{}`

    class LLM:
        async def call(self, **kwargs):
            return SimpleNamespace(
                content=kwargs["response_format"].model_validate(next(replies)),
                usage=TokenUsage(input_tokens=10, output_tokens=1, total_tokens=11),
            )

    seen = {}

    async def extract(pieces, llm_config, config, **kwargs):
        seen["pieces"] = [p.content for p in pieces]
        seen["chunking"] = (config.retain_chunking, config.retain_chunk_size)
        facts = [ExtractedFact(fact_text=f"fact {i}", fact_type="world", content_index=i) for i in range(len(pieces))]
        return ExtractionResult(facts, [], TokenUsage(input_tokens=100, output_tokens=5, total_tokens=105))

    monkeypatch.setattr(fact_extraction, "extract_facts_from_contents", extract)
    conversation = _session(12)
    contents = [RetainContent(content=conversation), RetainContent(content="plain prose")]
    config = dataclasses.replace(_get_raw_config(), retain_chunking="story")

    result = await fact_extraction._extract_facts_story(contents, LLM(), config)

    lines = conversation.splitlines()
    assert seen["pieces"] == ["\n".join(lines[:6]), "\n".join(lines[6:]), "plain prose"]
    assert seen["chunking"] == ("fixed", stories.PIECE_CHAR_CAP)
    assert [(f.content_index, f.chunk_index) for f in result.facts] == [(0, 0), (0, 0), (1, 1)]
    assert [(c.chunk_text, c.fact_count) for c in result.chunks] == [(conversation, 2), ("plain prose", 1)]
    assert result.usage.total_tokens == 105 + 11  # the one split call that answered, plus extraction


@pytest.mark.asyncio
async def test_a_story_bank_never_slices_a_conversation_into_sub_batches():
    """A big retain is sliced into sub-batches unless story chunking must read one of its items whole; the bank's
    config is resolved only when some item is a conversation."""
    from types import SimpleNamespace

    from hindsight_api.engine.memory_engine import MemoryEngine

    resolved = []

    def engine(chunking: str):
        async def resolve(bank_id, request_context, strategy):
            resolved.append(bank_id)
            return SimpleNamespace(retain_chunking=chunking)

        return SimpleNamespace(_resolve_retain_config=resolve)

    talk = [{"content": _session(6)}]
    prose = [{"content": "plain prose"}]
    assert await MemoryEngine._reads_a_whole_document(engine("story"), "b", None, None, talk)
    assert not await MemoryEngine._reads_a_whole_document(engine("fixed"), "b", None, None, talk)
    resolved.clear()
    assert not await MemoryEngine._reads_a_whole_document(engine("story"), "b", None, None, prose)
    assert resolved == []
