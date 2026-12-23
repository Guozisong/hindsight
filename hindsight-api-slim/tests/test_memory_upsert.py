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
    ExistingMemoryMatch,
    apply_memory_aware_upsert,
    char_bigram_jaccard,
    cosine_similarity,
    deduplicate_intra_batch,
    normalize_fact_text,
    select_upsert_candidates,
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
        f1 = ExtractedFact(fact_text="用户骑自行车上下班。", fact_type="world", entities=["用户", "骑自行车"])
        f2 = ExtractedFact(
            fact_text="用户平时骑自行车上下班。",
            fact_type="world",
            entities=["用户", "骑自行车"],
        )
        f3 = ExtractedFact(fact_text="用户喜欢喝可乐。", fact_type="world", entities=["用户", "可乐"])
        # f1 & f2 share both high cosine (>= 0.90) AND high lexical 2-gram overlap
        embs = [[1.0, 0.0, 0.0], [0.99, 0.14, 0.0], [0.0, 0.0, 1.0]]
        kept, kept_embs, idx_map = deduplicate_intra_batch([f1, f2, f3], embs)
        assert len(kept) == 2
        assert kept[0].fact_text == f2.fact_text
        assert kept[1].fact_text == f3.fact_text
        assert idx_map == [None, 0, 1]
        assert len(kept_embs) == 2

    def test_anisotropic_high_cosine_never_drops_unrelated_chinese_facts(self):
        # Regression test: English-only embeddings (bge-small-en-v1.5) assign 0.95+ cosine
        # similarity to unrelated Chinese facts. Intra-batch dedup must preserve ALL distinct facts.
        f_home = ExtractedFact(fact_text="用户目前住在闸弄口地铁站附近。", fact_type="world")
        f_work = ExtractedFact(fact_text="用户目前就职于庆春路86号的公司。", fact_type="world")
        f_commute = ExtractedFact(fact_text="用户通常在早上八点上班、下午五点下班，并以骑自行车方式通勤。", fact_type="world")
        embs = [[1.0, 0.0], [0.99, 0.14], [0.98, 0.20]]
        kept, _, idx_map = deduplicate_intra_batch([f_home, f_work, f_commute], embs)
        assert len(kept) == 3
        assert idx_map == [0, 1, 2]
        assert char_bigram_jaccard(normalize_fact_text(f_home.fact_text), normalize_fact_text(f_commute.fact_text)) < 0.1

    @pytest.mark.asyncio
    async def test_cross_document_high_cosine_unrelated_chinese_routes_to_llm_not_fast_noop(self):
        # Regression test: "喜欢吃恰巴塔口感的面包" vs "用户的家乡是四川巴中" with cosine=0.96
        # must NOT fast-NOOP; it must consult the LLM and remain ADD.
        hometown_id = str(uuid.uuid4())
        llm_called = []

        class FakeConn:
            async def fetch(self, sql, *args):
                return [{"id": uuid.UUID(hometown_id), "text": "用户的家乡是四川巴中。", "similarity": 0.96}]

        class FakePool:
            ops = None

            async def acquire(self):
                return FakeConn()

            async def release(self, conn):
                return None

        class FakeLLM:
            async def call(self, **kwargs):
                llm_called.append(True)
                return SimpleNamespace(content='{"decisions":[{"index":0,"action":"ADD","supersede_ids":[],"merged_text":""}]}')

        f_bread = ExtractedFact(fact_text="用户喜欢吃恰巴塔这类外皮有嚼劲、内部大孔洞松软口感的面包。", fact_type="world")
        res = await apply_memory_aware_upsert(
            [f_bread],
            [[1.0, 0.0]],
            pool=FakePool(),
            bank_id="shanniu",
            llm_config=FakeLLM(),
            embeddings_model=object(),
            format_date_fn=lambda dt: "December 2026",
            exclude_document_id="doc-w1",
        )
        assert llm_called == [True]
        assert res.dropped_count == 0
        assert [f.fact_text for f in res.extracted_facts] == [f_bread.fact_text]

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
                            "text": "用户在拱墅区上班。",
                            "similarity": 0.96,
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

        # f_dup dropped (NOOP), f_refine updated old_commute_id IN-PLACE (not inserted under doc-current!),
        # f_new kept (ADD) under doc-current
        assert res.dropped_count == 1
        assert res.superseded_count == 1
        assert res.merged_count == 1
        assert [f.fact_text for f in res.extracted_facts] == [
            "用户的家乡是四川巴中。",
        ]
        assert res.retained_index_by_original == [None, None, 0]
        assert invalidated_calls == []
        assert len(fake_conn.executed) == 1
        sql, args = fake_conn.executed[0]
        assert "UPDATE " in sql and "consolidated_at = NULL" in sql
        assert "mentioned_at = now()" in sql and "event_date = now()" in sql
        assert args[0] == old_commute_id
        assert args[1] == "shanniu"
        assert args[2] == "用户通常骑自行车上下班，偏好避开车流和人流的清静路线。"
        assert normalize_fact_text("用户，喜欢：可乐！") == "用户喜欢可乐"
        assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)

    def test_select_upsert_candidates_keeps_high_cosine_low_lexical_same_domain(self):
        # High-cosine same-domain Chinese facts ("上班时间" vs "午休时间") have 0 bigram
        # overlap; semantic Top-K must keep them ahead of unrelated lexical collisions.
        lunch_norm = normalize_fact_text("用户所在公司的作息规定中午11点半至下午1点为午休时间。")
        matches = [
            ExistingMemoryMatch("id-work", "用户通常早上八点上班、下午五点下班。", 0.882),
            ExistingMemoryMatch("id-commute", "用户平时骑折叠车通勤。", 0.810),
            ExistingMemoryMatch("id-noise-1", "用户所在公司的食堂菜品丰富。", 0.720),
            ExistingMemoryMatch("id-noise-2", "用户所在城市的公园很多。", 0.715),
            ExistingMemoryMatch("id-noise-3", "用户所在小区的物业不错。", 0.712),
            ExistingMemoryMatch("id-noise-4", "用户所在团队正在做重构。", 0.710),
            ExistingMemoryMatch("id-noise-5", "用户所在部门每周五开会。", 0.708),
            ExistingMemoryMatch("id-noise-6", "用户所在行业变化很快。", 0.705),
        ]
        selected = select_upsert_candidates(lunch_norm, matches)
        selected_ids = [m.unit_id for m in selected]
        assert selected_ids[0] == "id-work"
        assert "id-commute" in selected_ids
        assert len(selected_ids) <= 10

    @pytest.mark.asyncio
    async def test_multi_record_same_domain_consolidation_updates_primary_and_invalidates_conflict(self, monkeypatch):
        bike_id = str(uuid.uuid4())
        transit_id = str(uuid.uuid4())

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
                return [
                    {
                        "id": uuid.UUID(bike_id),
                        "text": "用户目前使用迪卡侬折叠车通勤，并计划再购买一辆公路车。",
                        "similarity": 0.87,
                    },
                    {
                        "id": uuid.UUID(transit_id),
                        "text": "用户回家时偏好乘坐公共交通，并在步行距离与避开拥挤站点之间取得平衡。",
                        "similarity": 0.85,
                    },
                ]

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
        pruned_obs_ids: list[list[str]] = []

        class FakeStore:
            async def invalidate_memory(self, *, conn, fq_table, bank_id, unit_id, reason):
                invalidated_calls.append((bank_id, unit_id, reason))
                return True

        async def fake_prune(conn, bank_id, unit_ids, ops=None):
            pruned_obs_ids.append(list(unit_ids))
            return len(unit_ids)

        monkeypatch.setattr(memories_mod, "get_memories", lambda: FakeStore())
        monkeypatch.setattr(fact_storage, "delete_stale_observations_for_memories", fake_prune)
        monkeypatch.setattr(
            memory_upsert.embedding_processing,
            "generate_embeddings_batch",
            AsyncMock(return_value=[[0.0, 0.99, 0.14]]),
        )

        class FakeLLM:
            async def call(self, **kwargs):
                return SimpleNamespace(
                    content=(
                        '{"decisions":[{"index":0,"action":"UPDATE",'
                        f'"supersede_ids":["{bike_id}","{transit_id}"],'
                        '"merged_text":"用户目前使用迪卡侬折叠车通勤，通常在不下雨时骑车、下雨时改乘地铁或公交车，并计划再购买一辆公路车。"}]}'
                    )
                )

        f_habit = ExtractedFact(fact_text="用户通常在不下雨时骑车通勤，下雨时改乘地铁或公交车。", fact_type="world")
        res = await apply_memory_aware_upsert(
            [f_habit],
            [[0.0, 1.0, 0.0]],
            pool=FakePool(),
            bank_id="shanniu",
            llm_config=FakeLLM(),
            embeddings_model=object(),
            format_date_fn=lambda dt: "December 2026",
            exclude_document_id="doc-w3",
        )

        # Primary updated in-place with refreshed timestamps; conflicting sibling invalidated; zero new insert
        assert res.extracted_facts == []
        assert res.superseded_count == 2
        assert res.merged_count == 1
        assert invalidated_calls == [("shanniu", transit_id, "memory_upsert:superseded")]
        assert pruned_obs_ids == [[bike_id, transit_id]]
        sql, args = fake_conn.executed[0]
        assert "mentioned_at = now()" in sql and "event_date = now()" in sql
        assert args[0] == bike_id
