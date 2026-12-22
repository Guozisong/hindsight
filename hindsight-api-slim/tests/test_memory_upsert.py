"""Unit tests for Companion Speaker/Salience gates and Memory-Aware Upsert (ADD / UPDATE / NOOP)."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.retain.fact_extraction import (
    _build_combined_fact_text,
    _filter_companion_fact,
    _is_companion_custom_mode,
)
from hindsight_api.engine.retain.memory_upsert import (
    apply_memory_aware_upsert,
    cosine_similarity,
    deduplicate_intra_batch,
    normalize_fact_text,
)
from hindsight_api.engine.retain.types import ExtractedFact


class TestCompanionExtractionGates:
    def test_drops_assistant_subject_and_experience_facts(self):
        assert _filter_companion_fact("傻妞说当前会话尚未接入 Google Maps MCP。", "world", {}) is None
        assert _filter_companion_fact("傻妞建议在高德地图中手动搜索路线。", "world", {}) is None
        assert _filter_companion_fact("用户点击高德链接后没有反应。", "world", {}) is None
        assert _filter_companion_fact("用户在杭州导航回家，行程涉及庆春路一带与闸弄口。", "world", {}) is None
        assert _filter_companion_fact("用户做了某事", "experience", {}) is None
        assert _filter_companion_fact("用户今天问了天气", "world", {"durability": "ephemeral"}) is None

    def test_trims_general_pricing_trivia_from_valid_user_fact(self):
        raw = (
            "用户是 Gemini Pro 用户；Google AI Pro 用户每月可能领取开发者赠金，"
            "但不会直接降低 Google Maps Experience 的价格或改变其免费额度。"
        )
        cleaned = _filter_companion_fact(raw, "world", {})
        assert cleaned == "用户是 Gemini Pro 用户。"
        assert (
            _filter_companion_fact(
                "Google AI Pro 用户每月可能领取开发者赠金，但不会改变 Google Maps Experience 的免费额度。",
                "world",
                {},
            )
            is None
        )

    def test_clean_text_omits_pipe_dimensions_for_cjk(self):
        text = _build_combined_fact_text(
            "用户骑自行车通勤偏好避开车流和人流的清静路线。",
            when="2026年12月22日（星期二）",
            where="杭州",
            who="用户",
            why="用于规划更清静的骑行路线",
            clean_text=True,
        )
        assert text == "用户骑自行车通勤偏好避开车流和人流的清静路线。"
        assert "|" not in text

        # Default clean_text=False keeps backward compatibility
        legacy = _build_combined_fact_text("用户在杭州跑步。", "昨天", "西湖", "用户", None)
        assert "时间：昨天" in legacy

    def test_is_companion_custom_mode_detection(self):
        cfg = SimpleNamespace(
            retain_extraction_mode="custom",
            retain_custom_instructions="只抽取用户本人事实，严禁抽取傻妞的台词。",
            retain_mission="",
        )
        assert _is_companion_custom_mode(cfg) is True
        plain = SimpleNamespace(retain_extraction_mode="concise", retain_custom_instructions=None, retain_mission=None)
        assert _is_companion_custom_mode(plain) is False


class TestMemoryAwareUpsert:
    def test_intra_batch_dedup_keeps_richer_fact(self):
        f1 = ExtractedFact(fact_text="用户在拱墅区上班。", fact_type="world", entities=["用户", "拱墅区"])
        f2 = ExtractedFact(
            fact_text="用户目前在杭州联华华商集团上班，工作地点在杭州市拱墅区。",
            fact_type="world",
            entities=["用户", "杭州联华华商集团", "拱墅区"],
        )
        f3 = ExtractedFact(fact_text="用户喜欢喝可乐。", fact_type="world", entities=["用户", "可乐"])
        # f1 & f2 have high cosine similarity (>= 0.90), f3 is orthogonal
        embs = [[1.0, 0.0, 0.0], [0.99, 0.14, 0.0], [0.0, 0.0, 1.0]]
        kept, kept_embs, idx_map = deduplicate_intra_batch([f1, f2, f3], embs)
        assert len(kept) == 2
        assert kept[0].fact_text == f2.fact_text
        assert kept[1].fact_text == f3.fact_text
        assert idx_map == [None, 0, 1]
        assert len(kept_embs) == 2

    @pytest.mark.asyncio
    async def test_cross_document_fast_noop_and_gray_zone_update(self, monkeypatch):
        old_commute_id = str(uuid.uuid4())
        old_work_id = str(uuid.uuid4())

        class FakeConn:
            def __init__(self):
                self.executed = []

            def transaction(self):
                class _Tx:
                    async def __aenter__(self_inner):
                        return None

                    async def __aexit__(self_inner, *args):
                        return False

                return _Tx()

            async def fetch(self, sql, *args):
                vec_str = args[0]
                if vec_str.startswith("[1.000000"):
                    # Exact/subsumed match -> fast NOOP
                    return [
                        {
                            "id": uuid.UUID(old_work_id),
                            "text": "用户目前在杭州联华华商集团上班，工作地点在杭州市拱墅区。",
                            "similarity": 0.94,
                        }
                    ]
                if vec_str.startswith("[0.000000,1.000000"):
                    # Gray zone (0.83) -> triggers LLM UPDATE
                    return [
                        {
                            "id": uuid.UUID(old_commute_id),
                            "text": "用户通常骑自行车上下班。",
                            "similarity": 0.83,
                        }
                    ]
                return []

            async def execute(self, sql, *args):
                self.executed.append((sql, args))
                return "UPDATE 1"

        fake_conn = FakeConn()

        class FakePool:
            ops = None

            async def acquire(self):
                return fake_conn

            async def release(self, conn):
                return None

        from hindsight_api.engine import memories as memories_mod
        from hindsight_api.engine.retain import fact_storage, memory_upsert

        invalidated_calls: list[tuple[str, str, str | None]] = []

        class FakeStore:
            async def invalidate_memory(self, *, conn, fq_table, bank_id, unit_id, reason):
                invalidated_calls.append((bank_id, unit_id, reason))
                return True

        monkeypatch.setattr(memories_mod, "get_memories", lambda: FakeStore())
        monkeypatch.setattr(fact_storage, "delete_stale_observations_for_memories", AsyncMock(return_value=1))
        monkeypatch.setattr(
            memory_upsert.embedding_processing,
            "generate_embeddings_batch",
            AsyncMock(return_value=[[0.0, 0.95, 0.31]]),
        )

        class FakeLLM:
            async def call(self, **kwargs):
                return SimpleNamespace(
                    content=(
                        '{"decisions":[{"index":1,"action":"UPDATE",'
                        f'"supersede_ids":["{old_commute_id}"],'
                        '"merged_text":"用户通常骑自行车上下班，偏好避开车流和人流的清静路线。"}]}'
                    )
                )

        f_dup = ExtractedFact(fact_text="用户在拱墅区上班。", fact_type="world")
        f_refine = ExtractedFact(fact_text="用户骑车通勤偏好避开车流人流。", fact_type="world")
        f_new = ExtractedFact(fact_text="用户的家乡是四川巴中。", fact_type="world")
        embs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

        res = await apply_memory_aware_upsert(
            [f_dup, f_refine, f_new],
            embs,
            pool=FakePool(),
            bank_id="shanniu",
            llm_config=FakeLLM(),
            embeddings_model=object(),
            format_date_fn=lambda dt: "December 2026",
            exclude_document_id="doc-current",
        )

        # f_dup dropped (NOOP), f_refine merged + superseded old_commute_id, f_new kept (ADD)
        assert res.dropped_count == 1
        assert res.superseded_count == 1
        assert res.merged_count == 1
        assert [f.fact_text for f in res.extracted_facts] == [
            "用户通常骑自行车上下班，偏好避开车流和人流的清静路线。",
            "用户的家乡是四川巴中。",
        ]
        assert res.retained_index_by_original == [None, 0, 1]
        assert invalidated_calls == [("shanniu", old_commute_id, "memory_upsert:superseded")]
        assert normalize_fact_text("用户，喜欢：可乐！") == "用户喜欢可乐"
        assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
