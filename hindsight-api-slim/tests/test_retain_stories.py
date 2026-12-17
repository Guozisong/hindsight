"""`story` retain chunking: parsing, splitting a conversation into pieces of work, and the piece texts it hands extraction."""

import json

import pytest

from hindsight_api.engine.retain import stories as ep


def _session(n: int) -> str:
    return "\n".join(
        json.dumps({"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"}) for i in range(n)
    )


def test_parse_turns_drops_repeated_boilerplate_after_first_and_keeps_timestamps():
    rules = "RULES: reply in JSON"
    content = "\n".join(json.dumps({"role": "user", "content": f"q{i}\n{rules}"}) for i in range(6))
    turns = ep.parse_turns(ep.turn_lines(content))
    assert [t.text for t in turns][:2] == [f"q0\n{rules}", "q1"]
    dated = ep.parse_turns([json.dumps({"role": "user", "content": "hi", "timestamp": "2023-05-08T13:56:00Z"})])
    assert dated[0].at == "2023-05-08T13:56:00Z" and "2023-05-08T13:56" in ep.outline(dated)


def test_pieces_cover_every_turn_once_and_join_tiny_tails():
    turns = ep.parse_turns(ep.turn_lines(_session(12)))
    # a start at 10 leaves a 2-turn tail (a verdict cut off its task): it joins the piece before
    assert ep.pieces_from_starts(turns, [0, 5, 10, 99, -1]) == [list(range(0, 5)), list(range(5, 12))]
    # a header turn split off alone joins the piece after it
    assert ep.pieces_from_starts(turns, [1]) == [list(range(0, 12))]
    # a short piece in the middle joins the piece before it
    assert ep.pieces_from_starts(turns, [4, 6]) == [list(range(0, 6)), list(range(6, 12))]


@pytest.mark.asyncio
async def test_rlm_piece_texts_keep_the_documents_own_lines():
    content = "\n".join(
        json.dumps({"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}", "timestamp": f"t{i}"})
        for i in range(12)
    )

    async def ask(prompt, model, scope):
        return ep.Split(starts=[0, 6])

    pieces = await ep.piece_texts(content, ask)
    lines = content.splitlines()
    assert pieces == ["\n".join(lines[:6]), "\n".join(lines[6:])]
    assert await ep.piece_texts("plain prose", ask) == ["plain prose"]


def test_a_conversation_is_json_lines_or_a_json_array_of_turns_and_anything_else_is_prose():
    turns = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert ep.is_conversation("\n".join(json.dumps(t) for t in turns))
    assert ep.turn_lines(json.dumps(turns)) == [json.dumps(t) for t in turns]
    for prose in ["plain prose", "[1, 2]", "[]", '{"role": "user"}', "[not json", ""]:
        assert not ep.is_conversation(prose), prose


def test_only_a_conversation_on_an_rlm_bank_is_kept_whole():
    class Config:
        retain_chunking = "story"

    class Chunked:
        retain_chunking = "fixed"

    assert ep.reads_whole_document(Config(), _session(4))
    assert not ep.reads_whole_document(Config(), "plain prose")
    assert not ep.reads_whole_document(Chunked(), _session(4))
