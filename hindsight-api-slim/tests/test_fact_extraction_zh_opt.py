"""Unit tests for Chinese/bilingual fact extraction optimizations.

Covers:
1. Bare pronoun entity filtering and CJK user entity unification ("user" -> "用户").
2. Chinese sentence-aware chunking and output-retry splitting on CJK punctuation.
3. Chinese relative temporal fallback (_infer_temporal_date).
4. Chinese empty-value placeholder filtering and de-duplicated CJK fact assembly.
5. Concise prompt consistency (no self-contradicting preference skip example, pronoun guard).
"""

import dataclasses
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from hindsight_api.config import _get_raw_config
from hindsight_api.engine.response_models import LLMCallResult, TokenUsage
from hindsight_api.engine.retain.fact_extraction import (
    _build_combined_fact_text,
    _build_extraction_prompt_and_schema,
    _extract_facts_from_chunk,
    _extract_non_empty_field,
    _infer_temporal_date,
    _normalize_extracted_entities,
    _split_chunk_for_output_retry,
    chunk_text,
)


def _make_config(**overrides):
    defaults = {
        "retain_extraction_mode": "concise",
        "retain_extract_causal_links": False,
        "retain_llm_max_retries": 1,
        "llm_max_retries": 1,
        "llm_initial_backoff": 0.0,
        "llm_max_backoff": 0.0,
        "llm_temperature_retain": 0.1,
        "llm_strict_schema_retain": False,
    }
    defaults.update(overrides)
    return dataclasses.replace(_get_raw_config(), **defaults)


def _make_llm(mock_response):
    from hindsight_api.engine.llm_wrapper import LLMProvider

    llm = MagicMock(spec=LLMProvider)
    llm.provider = "mock"
    llm.model = "mock-model"
    llm.call = AsyncMock(return_value=LLMCallResult(content=mock_response, usage=TokenUsage()))
    return llm


class TestEntityNormalization:
    def test_unifies_user_entity_and_drops_bare_pronouns_on_cjk_fact(self):
        entities = ["user", "用户", "杭州联华华商集团", "她", "“他”", "这个", "经济学读物", "someone"]
        result = _normalize_extracted_entities(
            entities,
            fact_text="用户在杭州联华华商集团上班，喜欢读经济学读物。",
        )
        assert result == ["用户", "杭州联华华商集团", "经济学读物"]

    def test_preserves_user_label_on_english_fact_and_drops_pronouns(self):
        entities = ["user", "Alice", "she", "they", "someone", "Kubernetes", "alice"]
        result = _normalize_extracted_entities(
            entities,
            fact_text="Alice leads the Kubernetes infrastructure team.",
        )
        assert result == ["user", "Alice", "Kubernetes"]

    def test_drops_all_chinese_bare_pronouns_and_empty_quotes(self):
        entities = ["我", "你", "他", "她", "它", "他们", "这个", "那个", "对方", "“”", "  "]
        assert _normalize_extracted_entities(entities, fact_text="用户今天去跑步。") == []


class TestChineseChunking:
    def test_chunks_long_chinese_prose_at_sentence_boundaries(self):
        sentences = [f"这是第{i}段测试内容，用来验证中文长段落会在句号处干净切分。" for i in range(1, 15)]
        text = "".join(sentences)
        chunks = chunk_text(text, max_chars=80)
        assert len(chunks) >= 3
        for chunk in chunks:
            assert len(chunk) <= 80
            # No sentence should be sliced mid-clause around "测试内容"
            assert "测" not in chunk[:1] or chunk.startswith("测试")
        # Round-trip preserves full content
        assert "".join(chunks) == text

    def test_output_retry_split_prefers_chinese_sentence_ending(self):
        sentence = "用户每天早上七点起床去西湖边慢跑十公里，配速稳定在五分十分左右。"
        long_text = sentence * 25  # > _MIN_SPLIT_CHUNK_CHARS (500)
        split = _split_chunk_for_output_retry(long_text)
        assert split is not None
        first_half, second_half = split
        assert first_half.endswith("。")
        assert second_half.startswith("用户")
        assert first_half + second_half == long_text


class TestChineseTemporalFallback:
    @pytest.mark.parametrize(
        ("text", "expected_day"),
        [
            ("用户大前天去体检了", "2026-12-15T00:00:00+00:00"),
            ("用户前天买了新跑鞋", "2026-12-16T00:00:00+00:00"),
            ("用户昨晚加班到十一点", "2026-12-17T00:00:00+00:00"),
            ("用户昨天跑了十公里", "2026-12-17T00:00:00+00:00"),
            ("用户今晚要看球赛", "2026-12-18T00:00:00+00:00"),
            ("用户明天上午有评审会", "2026-12-19T00:00:00+00:00"),
            ("用户后天出差去上海", "2026-12-20T00:00:00+00:00"),
            ("用户上周去了医院复查", "2026-12-11T00:00:00+00:00"),
            ("用户下周要考软考", "2026-12-25T00:00:00+00:00"),
            ("用户3天前开始控制碳水", "2026-12-15T00:00:00+00:00"),
            ("用户2周后准备参加半马", "2027-01-01T00:00:00+00:00"),
            ("User went running yesterday", "2026-12-17T00:00:00+00:00"),
        ],
    )
    def test_infers_relative_dates(self, text, expected_day):
        ref = datetime(2026, 12, 18, 10, 30, tzinfo=timezone.utc)
        assert _infer_temporal_date(text, ref) == expected_day


class TestCombinedFactTextAndPlaceholders:
    @pytest.mark.parametrize(
        "placeholder", ["N/A", "n/a", "none", "null", "无", "未知", "不适用", "暂无", "未提及", "没有"]
    )
    def test_extract_non_empty_field_filters_placeholders(self, placeholder):
        assert _extract_non_empty_field({"where": placeholder}, "where") is None

    def test_deduplicates_redundant_cjk_dimensions(self):
        combined = _build_combined_fact_text(
            what="用户在杭州联华华商集团上班。",
            when=None,
            where="杭州联华华商集团",
            who="用户",
            why=None,
        )
        assert combined == "用户在杭州联华华商集团上班。"

    def test_keeps_non_redundant_cjk_dimensions_with_chinese_labels(self):
        combined = _build_combined_fact_text(
            what="用户周末去爬山。",
            when="2026-12-19",
            where="北高峰",
            who="用户、妈妈",
            why="放松解压",
        )
        assert combined == "用户周末去爬山。 | 时间：2026-12-19 | 地点：北高峰 | 人物：用户、妈妈 | 放松解压"

    def test_preserves_english_format_for_upstream_compatibility(self):
        combined = _build_combined_fact_text(
            what="Alice visited Paris",
            when="2023",
            where="Paris",
            who="Alice",
            why="vacation",
        )
        assert combined == "Alice visited Paris | When: 2023 | Where: Paris | Involving: Alice | vacation"


class TestPromptAndChunkExtraction:
    def test_concise_prompt_has_no_coffee_contradiction_and_forbids_pronoun_entities(self):
        prompt = _build_extraction_prompt_and_schema(_make_config()).system_prompt
        assert "skip coffee preference - too trivial" not in prompt
        assert "NEVER include bare unnamed pronouns as entities" in prompt

    @pytest.mark.asyncio
    async def test_extract_facts_from_chunk_cleans_chinese_fact_end_to_end(self):
        llm_response = {
            "facts": [
                {
                    "what": "用户在杭州联华华商集团上班。",
                    "when": "未知",
                    "where": "杭州联华华商集团",
                    "who": "user",
                    "why": "无",
                    "fact_kind": "conversation",
                    "fact_type": "world",
                    "entities": ["user", "用户", "她", "杭州联华华商集团"],
                },
                {
                    "what": "用户昨晚跑了十公里。",
                    "when": "昨晚",
                    "where": "暂无",
                    "who": "用户",
                    "why": "不适用",
                    "fact_kind": "event",
                    "fact_type": "world",
                    "entities": ["user", "跑步"],
                },
            ]
        }
        facts, _ = await _extract_facts_from_chunk(
            chunk="我在杭州联华华商集团上班，昨晚跑了十公里。",
            chunk_index=0,
            total_chunks=1,
            event_date=datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc),
            context="用户与傻妞对话",
            llm_config=_make_llm(llm_response),
            config=_make_config(),
        )
        assert len(facts) == 2
        assert facts[0].fact == "用户在杭州联华华商集团上班。"
        assert facts[0].entities == ["用户", "杭州联华华商集团"]
        assert facts[1].fact == "用户昨晚跑了十公里。"
        assert facts[1].occurred_start == "2026-12-17T00:00:00+00:00"
        assert facts[1].occurred_end == "2026-12-17T00:00:00+00:00"
        assert facts[1].entities == ["用户", "跑步"]

    def test_companion_custom_prompt_drops_conflicting_assistant_source_rules_and_keeps_json_examples(self):
        cfg = _make_config(
            retain_extraction_mode="custom",
            retain_custom_instructions=(
                '你是私人长期记忆语义筛选器。严禁抽取傻妞说的话。'
                '若无长期事实，返回 {"facts": []}。'
            ),
        )
        prompt = _build_extraction_prompt_and_schema(cfg).system_prompt
        assert "SOURCE — WHO SAID IT" not in prompt
        assert "Assistant said the staging server runs Ubuntu 22.04" not in prompt
        assert "Returning an empty list" in prompt
        assert "aim for 15-45 CJK characters" in prompt
        assert '{"facts": []}' in prompt
