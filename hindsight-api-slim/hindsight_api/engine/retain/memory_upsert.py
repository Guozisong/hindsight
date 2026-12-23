"""
Memory-aware upsert (ADD / UPDATE / NOOP) for the retain pipeline.

Addresses Hindsight's "blind retain" limitation where newly extracted facts are
inserted without inspecting existing memories in the same bank — causing
near-duplicate fragments and stale contradictory facts to accumulate in the
`world` layer.

Pipeline (runs outside the Phase-2 write transaction, before entity resolution):
  0. Intra-batch dedup: collapse identical/near-identical facts extracted from the
     same chunk (exact normalized match, containment, or cosine >= 0.90).
  1. Cross-document pgvector lookup: fetch top-3 valid existing memories in the
     same bank (excluding the current document_id being replaced) with cosine
     similarity >= 0.78.
  2. Fast deterministic path + batched LLM gray-zone judgment:
     - Exact / subset / cosine >= 0.92 (shorter/equal) -> NOOP (skip insert).
     - Strict enrichment (`old in new`, cosine >= 0.85) -> UPDATE (supersede old).
     - Gray zone (`0.78 <= sim < 0.92`) -> one batched LLM call deciding
       `ADD` / `NOOP` / `UPDATE` (with optional `merged_text` & `supersede_ids`).
  3. Safe invalidation of superseded units + pruning of their derived
     observations, plus targeted re-embedding for merged texts.

Gated by `HINDSIGHT_API_RETAIN_MEMORY_UPSERT=true` (default off so upstream
unit tests and existing deployments remain unaffected unless opted in).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import unicodedata
import uuid
from dataclasses import dataclass
from typing import Any

from ..db_utils import acquire_with_retry
from ..schema import fq_store_table
from . import embedding_processing, fact_storage
from .types import ExtractedFact

logger = logging.getLogger(__name__)

_NORM_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_SELF_SUBJECT_PREFIX_RE = re.compile(r"^(?:用户的|用户|theuser|user)")

INTRA_BATCH_SIM_THRESHOLD = 0.90
INTRA_BATCH_LEXICAL_THRESHOLD = 0.65
VECTOR_CANDIDATE_THRESHOLD = 0.70
FAST_NOOP_SIM_THRESHOLD = 0.94
FAST_NOOP_LEXICAL_THRESHOLD = 0.72
FAST_SUPERSEDE_SIM_THRESHOLD = 0.85

_UPSERT_SYSTEM_PROMPT = """你是长期记忆库写入决策器，负责在写入新事实前对照已有记忆去重、演进与同主题归并，确保同一生活主题在长期记忆库中只保留 1 条最新、完整、无矛盾的主干陈述。
严格输出合法 JSON 对象：{"decisions":[{"index":0,"action":"ADD|NOOP|UPDATE","supersede_ids":[],"merged_text":""}]}。

决策规则：
1. NOOP：已有记忆已经完整覆盖这条新事实（仅换了说法、是一次性过程复述、或信息比已有记忆更简略），直接丢弃不重复写入。
2. ADD：仅当新事实与 existing 中所有记忆都属于**完全不同的生活主题域**（例如“住址”与“通勤出行”、“家乡”与“饮食口味”、“上班作息”与“饮食偏好”）时才独立新增；即使主语都是“用户”也绝不可跨主题乱合并。
3. UPDATE（同主题唯一主干归并 / 细节补充 / 冲突淘汰 —— 优先级高于 ADD）：
   - 只要新事实与 existing 中的 **1 条或多条**已有记忆属于**同一生活主题域**，**严禁再 ADD 第二条**，必须选择 UPDATE 将它们融合成唯一 1 条完整陈述！
   - 常见必须归并的同一生活主题域：
     * 【通勤与出行】：骑车通勤、下雨坐地铁/公交、买车计划、乘车/选路偏好 → 必须统一合并为 1 条通勤出行记忆，绝不拆成“骑折叠车通勤”和“回家坐公共交通”两条；
     * 【工作与日常作息】：上下班时间、午休时间、睡眠规律 → 必须统一合并为 1 条作息记忆；
     * 【居住地 / 工作单位与职业 / 家乡背景 / 同一品类饮食口味】：各自只保留 1 条最新完整事实。
   - **多条归并与冲突修正**：若 existing 中已存在多条同主题记录，或某条旧记录与新事实存在矛盾/以偏概全（例如旧记忆笼统写“回家偏好坐公共交通”，新事实明确说“不下雨骑车、下雨才坐地铁公交”），**必须把所有相关/重叠/矛盾的已有记忆 id 全部填入 supersede_ids**（主记录放第 1 位，其余被并入或淘汰的旧记录 id 放后面）！
   - `supersede_ids` 中的每个 id 必须严格来自该候选的 existing 列表；
   - `merged_text` 写出融合修正后的单句干净中文事实（不要带 `| 时间：...` 或 `(2026-...)` 括号拼接后缀）；
   - **保留未失效要点，消除过期矛盾**：旧记忆中仍然成立的要点（如“使用迪卡侬折叠车”“计划买公路车”）必须完整保留；已被新事实推翻或笼统失真的旧说法必须修正掉，不能自相矛盾地并列写入。
4. 每个 candidate index 必须恰好输出一条决策，不要编造不存在的 id，不要输出任何额外解释。"""


@dataclass
class ExistingMemoryMatch:
    """One valid existing memory unit retrieved by vector similarity."""

    unit_id: str
    text: str
    similarity: float


@dataclass
class UpsertResult:
    """Outcome of memory-aware upsert filtering on an extracted fact batch."""

    extracted_facts: list[ExtractedFact]
    embeddings: list[list[float]]
    retained_index_by_original: list[int | None]
    dropped_count: int = 0
    superseded_count: int = 0
    merged_count: int = 0


def is_memory_upsert_enabled() -> bool:
    """Whether memory-aware upsert is enabled via environment flag."""
    return os.environ.get("HINDSIGHT_API_RETAIN_MEMORY_UPSERT", "").strip().lower() in ("1", "true", "yes")


def normalize_fact_text(text: str) -> str:
    """Normalize a fact string for exact/containment comparison."""
    nfkc = unicodedata.normalize("NFKC", text or "").casefold()
    return _NORM_STRIP_RE.sub("", nfkc)


def _strip_self_subject(norm: str) -> str:
    """Strip common leading user-subject tokens so lexical overlap measures content, not '用户'."""
    stripped = _SELF_SUBJECT_PREFIX_RE.sub("", norm)
    return stripped if len(stripped) >= 2 else norm


def char_bigram_jaccard(norm_a: str, norm_b: str) -> float:
    """Character 2-gram Jaccard similarity on subject-stripped normalized text.

    Guards deterministic vector thresholds against anisotropic or English-only
    embeddings (e.g. `bge-small-en-v1.5`) that assign 0.90+ cosine similarity to
    completely unrelated Chinese sentences.
    """
    a = _strip_self_subject(norm_a)
    b = _strip_self_subject(norm_b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < 2 or len(b) < 2:
        set_a = set(a)
        set_b = set(b)
    else:
        set_a = {a[i : i + 2] for i in range(len(a) - 1)}
        set_b = {b[i : i + 2] for i in range(len(b) - 1)}
    union = len(set_a | set_b)
    return (len(set_a & set_b) / union) if union else 0.0


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two dense vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    return dot / denom if denom > 0.0 else 0.0


def deduplicate_intra_batch(
    facts: list[ExtractedFact],
    embeddings: list[list[float]],
    *,
    sim_threshold: float = INTRA_BATCH_SIM_THRESHOLD,
    lexical_threshold: float = INTRA_BATCH_LEXICAL_THRESHOLD,
) -> tuple[list[ExtractedFact], list[list[float]], list[int | None]]:
    """Collapse exact, contained, or lexically-confirmed near-duplicate facts within a batch."""
    if len(facts) <= 1:
        return list(facts), list(embeddings), list(range(len(facts)))

    kept_facts: list[ExtractedFact] = []
    kept_embeddings: list[list[float]] = []
    kept_norms: list[str] = []
    kept_orig_indices: list[int] = []
    index_map: list[int | None] = [None] * len(facts)

    for idx, (fact, emb) in enumerate(zip(facts, embeddings, strict=True)):
        norm = normalize_fact_text(fact.fact_text)
        matched_pos: int | None = None
        for k_pos, (k_norm, k_emb) in enumerate(zip(kept_norms, kept_embeddings, strict=True)):
            if not norm or not k_norm:
                continue
            if norm == k_norm or (min(len(norm), len(k_norm)) >= 4 and (norm in k_norm or k_norm in norm)):
                matched_pos = k_pos
                break
            if (
                char_bigram_jaccard(norm, k_norm) >= lexical_threshold
                and cosine_similarity(emb, k_emb) >= sim_threshold
            ):
                matched_pos = k_pos
                break

        if matched_pos is None:
            new_pos = len(kept_facts)
            kept_facts.append(fact)
            kept_embeddings.append(emb)
            kept_norms.append(norm)
            kept_orig_indices.append(idx)
            index_map[idx] = new_pos
        else:
            # Prefer the richer (longer) statement between two intra-batch duplicates
            if len(norm) > len(kept_norms[matched_pos]):
                prev_orig = kept_orig_indices[matched_pos]
                index_map[prev_orig] = None
                kept_facts[matched_pos] = fact
                kept_embeddings[matched_pos] = emb
                kept_norms[matched_pos] = norm
                kept_orig_indices[matched_pos] = idx
                index_map[idx] = matched_pos

    return kept_facts, kept_embeddings, index_map


def select_upsert_candidates(
    new_norm: str,
    matches: list[ExistingMemoryMatch],
    *,
    semantic_top: int = 6,
    lexical_top: int = 4,
    max_total: int = 10,
) -> list[ExistingMemoryMatch]:
    """Select upsert comparison candidates by combining semantic Top-K and lexical Top-K.

    Pure lexical sorting can push high-cosine same-domain Chinese facts (e.g.
    "上班时间" vs "午休时间" or "折叠车通勤" vs "下雨坐地铁公交", which share few
    character 2-grams) out of the LLM window. Taking the union of semantic Top-6
    and positive-overlap lexical Top-4 keeps both strong multilingual vector hits
    and exact-wording matches in view.
    """
    if not matches:
        return []

    by_semantic = sorted(matches, key=lambda m: m.similarity, reverse=True)
    selected: list[ExistingMemoryMatch] = []
    seen_ids: set[str] = set()

    for m in by_semantic[:semantic_top]:
        if m.unit_id not in seen_ids:
            selected.append(m)
            seen_ids.add(m.unit_id)

    scored_lexical: list[tuple[float, float, ExistingMemoryMatch]] = []
    for m in matches:
        if m.unit_id in seen_ids:
            continue
        lex = char_bigram_jaccard(new_norm, normalize_fact_text(m.text))
        if lex > 0.0:
            scored_lexical.append((lex, m.similarity, m))
    scored_lexical.sort(key=lambda item: (item[0], item[1]), reverse=True)

    for _lex, _sim, m in scored_lexical[:lexical_top]:
        if len(selected) >= max_total:
            break
        selected.append(m)
        seen_ids.add(m.unit_id)

    for m in by_semantic[semantic_top:]:
        if len(selected) >= max_total:
            break
        if m.unit_id not in seen_ids:
            selected.append(m)
            seen_ids.add(m.unit_id)

    return selected[:max_total]


async def _query_similar_existing(
    pool: Any,
    bank_id: str,
    embeddings: list[list[float]],
    *,
    exclude_document_id: str | None = None,
    min_similarity: float = VECTOR_CANDIDATE_THRESHOLD,
    limit: int = 12,
) -> list[list[ExistingMemoryMatch]]:
    """Find top-K valid existing memories in `bank_id` for each candidate embedding."""
    if not pool or not bank_id or not embeddings:
        return [[] for _ in embeddings]

    results: list[list[ExistingMemoryMatch]] = []
    table = fq_store_table("memory_units")
    try:
        async with acquire_with_retry(pool) as conn:
            for emb in embeddings:
                if not emb:
                    results.append([])
                    continue
                vec_str = "[" + ",".join(f"{x:.6f}" for x in emb) + "]"
                if exclude_document_id:
                    rows = await conn.fetch(
                        f"""
                        SELECT id, text, 1 - (embedding <=> $1::vector) AS similarity
                        FROM {table}
                        WHERE bank_id = $2
                          AND fact_type IN ('world', 'experience')
                          AND (document_id IS NULL OR document_id != $3)
                          AND embedding IS NOT NULL
                          AND 1 - (embedding <=> $1::vector) >= $4
                        ORDER BY embedding <=> $1::vector
                        LIMIT $5
                        """,
                        vec_str,
                        bank_id,
                        exclude_document_id,
                        min_similarity,
                        limit,
                    )
                else:
                    rows = await conn.fetch(
                        f"""
                        SELECT id, text, 1 - (embedding <=> $1::vector) AS similarity
                        FROM {table}
                        WHERE bank_id = $2
                          AND fact_type IN ('world', 'experience')
                          AND embedding IS NOT NULL
                          AND 1 - (embedding <=> $1::vector) >= $3
                        ORDER BY embedding <=> $1::vector
                        LIMIT $4
                        """,
                        vec_str,
                        bank_id,
                        min_similarity,
                        limit,
                    )
                results.append(
                    [
                        ExistingMemoryMatch(
                            unit_id=str(row["id"]),
                            text=str(row["text"] or ""),
                            similarity=float(row["similarity"] or 0.0),
                        )
                        for row in rows
                    ]
                )
    except Exception:
        logger.warning("[MEMORY_UPSERT] pgvector lookup failed — falling back to normal ADD", exc_info=True)
        return [[] for _ in embeddings]
    return results


def _parse_json_object(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                return None
        return None


async def _judge_gray_zone_with_llm(
    llm_config: Any,
    gray_items: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Ask the retain LLM to classify gray-zone candidates as ADD / NOOP / UPDATE."""
    if not llm_config or not gray_items:
        return {}
    try:
        payload = json.dumps({"candidates": gray_items}, ensure_ascii=False)
        resp = await llm_config.call(
            messages=[
                {"role": "system", "content": _UPSERT_SYSTEM_PROMPT},
                {"role": "user", "content": payload},
            ],
            scope="retain",
            skip_validation=True,
        )
        content = getattr(resp, "content", resp)
        parsed = _parse_json_object(content)
        if not parsed or not isinstance(parsed.get("decisions"), list):
            return {}
        decisions: dict[int, dict[str, Any]] = {}
        for item in parsed["decisions"]:
            if not isinstance(item, dict):
                continue
            idx = item.get("index")
            action = str(item.get("action") or "").strip().upper()
            if isinstance(idx, int) and action in ("ADD", "NOOP", "UPDATE"):
                decisions[idx] = {
                    "action": action,
                    "supersede_ids": item.get("supersede_ids") if isinstance(item.get("supersede_ids"), list) else [],
                    "merged_text": str(item.get("merged_text") or "").strip(),
                }
        return decisions
    except Exception:
        logger.warning("[MEMORY_UPSERT] LLM gray-zone judgment failed — falling back to ADD", exc_info=True)
        return {}


async def _apply_in_place_updates(
    pool: Any,
    bank_id: str,
    updates: list[tuple[str, str, list[float], list[str]]],
) -> tuple[set[str], int]:
    """Update primary existing units in-place (preserving their original document_id)
    and invalidate any extra merged-away units.

    Updating in-place instead of invalidating + re-inserting under the current rolling
    conversation window prevents later full-replace re-ingests of that window from
    wiping merged details that originally came from an older document.

    Args:
        updates: List of `(primary_unit_id, new_text, new_embedding, extra_supersede_ids)`.

    Returns:
        `(updated_primary_ids, extra_invalidated_count)`.
    """
    if not pool or not bank_id or not updates:
        return set(), 0

    validated: list[tuple[uuid.UUID, str, str, list[uuid.UUID]]] = []
    all_affected_ids: list[str] = []
    for primary_id, new_text, new_emb, extra_ids in updates:
        try:
            p_uuid = uuid.UUID(primary_id)
        except ValueError:
            continue
        extra_uuids: list[uuid.UUID] = []
        for eid in extra_ids:
            if eid == primary_id:
                continue
            try:
                extra_uuids.append(uuid.UUID(eid))
            except ValueError:
                continue
        vec_str = "[" + ",".join(f"{x:.6f}" for x in new_emb) + "]"
        validated.append((p_uuid, new_text, vec_str, extra_uuids))
        all_affected_ids.append(str(p_uuid))
        all_affected_ids.extend(str(u) for u in extra_uuids)

    if not validated:
        return set(), 0

    from ...config import get_config
    from ..memories import get_memories
    from ..schema import _is_oracle

    sv_clause = ""
    try:
        if not _is_oracle():
            from ..db.ops_postgresql import pg_search_vector_expr

            sv_expr = pg_search_vector_expr(get_config(), text_col="$3", context_col="context")
            if sv_expr:
                sv_clause = f", search_vector = {sv_expr}"
    except Exception:
        sv_clause = ""

    mu = fq_store_table("memory_units")
    ops = getattr(pool, "ops", None)
    store = get_memories()
    updated_ids: set[str] = set()
    extra_invalidated = 0

    try:
        async with acquire_with_retry(pool) as conn:
            async with conn.transaction():
                await fact_storage.delete_stale_observations_for_memories(
                    conn, bank_id, list(dict.fromkeys(all_affected_ids)), ops=ops
                )
                for p_uuid, new_text, vec_str, extra_uuids in validated:
                    res = await conn.execute(
                        f"""
                        UPDATE {mu}
                        SET text = $3,
                            embedding = $4::vector,
                            event_date = now(),
                            mentioned_at = now(),
                            consolidated_at = NULL,
                            consolidation_failed_at = NULL,
                            consolidation_outage_failures = NULL,
                            consolidation_outage_at = NULL,
                            updated_at = now(){sv_clause}
                        WHERE id = $1 AND bank_id = $2
                        """,
                        str(p_uuid),
                        bank_id,
                        new_text,
                        vec_str,
                    )
                    parts = str(res).split()
                    affected = int(parts[-1]) if parts and parts[-1].isdigit() else 1
                    if affected > 0:
                        updated_ids.add(str(p_uuid))
                        for e_uuid in extra_uuids:
                            ok = await store.invalidate_memory(
                                conn=conn,
                                fq_table=fq_store_table,
                                bank_id=bank_id,
                                unit_id=str(e_uuid),
                                reason="memory_upsert:superseded",
                            )
                            if ok:
                                extra_invalidated += 1
        return updated_ids, extra_invalidated
    except Exception:
        logger.warning("[MEMORY_UPSERT] in-place update failed — falling back to ADD", exc_info=True)
        return set(), 0


async def _invalidate_superseded_units(
    pool: Any,
    bank_id: str,
    unit_ids: list[str],
) -> int:
    """Soft-invalidate superseded existing units and prune their stale observations."""
    unique_ids = list(dict.fromkeys(uid for uid in unit_ids if uid))
    if not pool or not bank_id or not unique_ids:
        return 0

    parsed_uuids: list[uuid.UUID] = []
    for uid in unique_ids:
        try:
            parsed_uuids.append(uuid.UUID(uid))
        except ValueError:
            continue
    if not parsed_uuids:
        return 0

    from ..memories import get_memories

    ops = getattr(pool, "ops", None)
    store = get_memories()
    invalidated = 0
    try:
        async with acquire_with_retry(pool) as conn:
            async with conn.transaction():
                await fact_storage.delete_stale_observations_for_memories(
                    conn, bank_id, [str(u) for u in parsed_uuids], ops=ops
                )
                for u in parsed_uuids:
                    ok = await store.invalidate_memory(
                        conn=conn,
                        fq_table=fq_store_table,
                        bank_id=bank_id,
                        unit_id=str(u),
                        reason="memory_upsert:superseded",
                    )
                    if ok:
                        invalidated += 1
        return invalidated
    except Exception:
        logger.warning("[MEMORY_UPSERT] failed to invalidate superseded units", exc_info=True)
        return 0


async def apply_memory_aware_upsert(
    facts: list[ExtractedFact],
    embeddings: list[list[float]],
    *,
    pool: Any,
    bank_id: str | None,
    llm_config: Any,
    embeddings_model: Any,
    format_date_fn: Any,
    exclude_document_id: str | None = None,
    log_buffer: list[str] | None = None,
) -> UpsertResult:
    """Run intra-batch dedup + cross-document Memory-Aware Upsert (ADD / UPDATE / NOOP)."""
    if not facts or not embeddings or len(facts) != len(embeddings):
        return UpsertResult(facts, embeddings, list(range(len(facts))))

    # Stage 0: Intra-batch deduplication
    dedup_facts, dedup_embeddings, intra_map = deduplicate_intra_batch(facts, embeddings)
    intra_dropped = len(facts) - len(dedup_facts)

    # Stage 1: Cross-document pgvector similarity lookup
    matches_per_fact = await _query_similar_existing(
        pool,
        bank_id or "",
        dedup_embeddings,
        exclude_document_id=exclude_document_id,
    )

    # Stage 2: Fast deterministic classification + gray-zone queue
    actions: list[dict[str, Any]] = [{"action": "ADD", "supersede_ids": [], "merged_text": ""} for _ in dedup_facts]
    gray_items: list[dict[str, Any]] = []
    allowed_ids_by_idx: dict[int, set[str]] = {}

    for idx, (fact, matches) in enumerate(zip(dedup_facts, matches_per_fact, strict=True)):
        if not matches:
            continue
        new_norm = normalize_fact_text(fact.fact_text)
        ranked_matches = select_upsert_candidates(new_norm, matches)
        allowed_ids = {m.unit_id for m in ranked_matches}
        allowed_ids_by_idx[idx] = allowed_ids

        # Deterministic fast NOOP: exact, strict substring, or both very high cosine AND
        # high character 2-gram overlap (never drop purely on anisotropic vector cosine).
        noop_hit = False
        supersede_hit: str | None = None
        for m in ranked_matches:
            old_norm = normalize_fact_text(m.text)
            if not old_norm:
                continue
            if new_norm == old_norm or (len(new_norm) >= 4 and new_norm in old_norm):
                noop_hit = True
                break
            lex = char_bigram_jaccard(new_norm, old_norm)
            if (
                m.similarity >= FAST_NOOP_SIM_THRESHOLD
                and lex >= FAST_NOOP_LEXICAL_THRESHOLD
                and len(new_norm) <= len(old_norm) + 4
            ):
                noop_hit = True
                break
            if (
                len(old_norm) >= 4
                and old_norm in new_norm
                and len(new_norm) > len(old_norm)
                and m.similarity >= FAST_SUPERSEDE_SIM_THRESHOLD
            ):
                supersede_hit = m.unit_id

        if noop_hit:
            actions[idx] = {"action": "NOOP", "supersede_ids": [], "merged_text": ""}
        elif supersede_hit:
            actions[idx] = {"action": "UPDATE", "supersede_ids": [supersede_hit], "merged_text": ""}
        else:
            gray_items.append(
                {
                    "index": idx,
                    "candidate": fact.fact_text,
                    "existing": [
                        {"id": m.unit_id, "text": m.text, "similarity": round(m.similarity, 3)}
                        for m in ranked_matches
                    ],
                }
            )

    if gray_items:
        llm_decisions = await _judge_gray_zone_with_llm(llm_config, gray_items)
        for idx, decision in llm_decisions.items():
            if 0 <= idx < len(actions):
                valid_supersedes = [
                    str(uid) for uid in decision.get("supersede_ids", []) if str(uid) in allowed_ids_by_idx.get(idx, set())
                ]
                action = decision["action"]
                if action == "UPDATE" and not valid_supersedes:
                    action = "ADD"
                actions[idx] = {
                    "action": action,
                    "supersede_ids": valid_supersedes,
                    "merged_text": decision.get("merged_text", ""),
                }

    # Stage 3: Execute cross-document UPDATEs in-place on their stable original units
    # so subsequent full-replace re-ingests of the current rolling window cannot wipe
    # merged details that originated in older documents. Fall back to normal ADD if
    # the target row vanished concurrently or pool is unavailable.
    in_place_plan: list[tuple[int, str, str, list[float], list[str], bool]] = []
    claimed_primary_ids: set[str] = set()
    reembed_plan_indices: list[int] = []
    reembed_facts: list[ExtractedFact] = []

    for idx, (fact, emb, act) in enumerate(zip(dedup_facts, dedup_embeddings, actions, strict=True)):
        if act["action"] != "UPDATE" or not act["supersede_ids"]:
            continue
        primary_id = act["supersede_ids"][0]
        if primary_id in claimed_primary_ids:
            # Two facts targeting the same existing unit in one batch: let the second ADD safely
            actions[idx] = {"action": "ADD", "supersede_ids": [], "merged_text": ""}
            continue
        claimed_primary_ids.add(primary_id)
        merged_text = act.get("merged_text", "").strip()
        text_changed = bool(merged_text and len(merged_text) >= 4 and merged_text != fact.fact_text)
        final_text = merged_text if text_changed else fact.fact_text
        extra_ids = [uid for uid in act["supersede_ids"][1:] if uid not in claimed_primary_ids]
        claimed_primary_ids.update(extra_ids)
        plan_pos = len(in_place_plan)
        in_place_plan.append((idx, primary_id, final_text, emb, extra_ids, text_changed))
        if text_changed:
            reembed_plan_indices.append(plan_pos)
            # Shallow clone via fact mutation copy for date-augmented embedding
            cloned = ExtractedFact(
                fact_text=final_text,
                fact_type=fact.fact_type,
                entities=list(fact.entities),
                occurred_start=fact.occurred_start,
                occurred_end=fact.occurred_end,
                where=fact.where,
                mentioned_at=fact.mentioned_at,
            )
            reembed_facts.append(cloned)

    if reembed_facts and embeddings_model is not None and format_date_fn is not None:
        try:
            aug = embedding_processing.augment_texts_with_dates(reembed_facts, format_date_fn)
            new_embs = await embedding_processing.generate_embeddings_batch(embeddings_model, aug)
            for plan_pos, new_emb in zip(reembed_plan_indices, new_embs, strict=True):
                idx, primary_id, final_text, _old_emb, extra_ids, text_changed = in_place_plan[plan_pos]
                in_place_plan[plan_pos] = (idx, primary_id, final_text, new_emb, extra_ids, text_changed)
        except Exception:
            logger.warning("[MEMORY_UPSERT] re-embedding merged facts failed — keeping original embeddings", exc_info=True)

    updated_primary_ids: set[str] = set()
    extra_invalidated = 0
    if in_place_plan and pool and bank_id:
        updated_primary_ids, extra_invalidated = await _apply_in_place_updates(
            pool,
            bank_id,
            [(primary_id, final_text, new_emb, extra_ids) for _, primary_id, final_text, new_emb, extra_ids, _ in in_place_plan],
        )

    plan_by_idx = {item[0]: item for item in in_place_plan}

    # Build final list of facts to INSERT under the current document
    final_facts: list[ExtractedFact] = []
    final_embeddings: list[list[float]] = []
    dedup_to_final: list[int | None] = [None] * len(dedup_facts)
    cross_dropped = 0
    merged_count = 0
    superseded_count = extra_invalidated

    for idx, (fact, emb, act) in enumerate(zip(dedup_facts, dedup_embeddings, actions, strict=True)):
        if act["action"] == "NOOP":
            cross_dropped += 1
            continue
        if idx in plan_by_idx:
            _, primary_id, final_text, new_emb, _extra_ids, text_changed = plan_by_idx[idx]
            if primary_id in updated_primary_ids:
                # Handled safely in-place on its original document — do not duplicate under current window
                superseded_count += 1
                if text_changed:
                    merged_count += 1
                continue
            # Fallback if target unit vanished concurrently: insert merged text normally
            if text_changed:
                fact.fact_text = final_text
                merged_count += 1
            emb = new_emb
        pos = len(final_facts)
        final_facts.append(fact)
        final_embeddings.append(emb)
        dedup_to_final[idx] = pos

    # Compose original index -> final index mapping for causal relation remapping
    retained_map: list[int | None] = [
        None if d_idx is None else dedup_to_final[d_idx] for d_idx in intra_map
    ]

    total_dropped = intra_dropped + cross_dropped
    if log_buffer is not None and (total_dropped or superseded_count or merged_count):
        log_buffer.append(
            f"  Memory upsert: kept={len(final_facts)}, dropped={total_dropped} "
            f"(intra={intra_dropped}, cross={cross_dropped}), "
            f"in_place_updated={len(updated_primary_ids)}, superseded={superseded_count}, merged={merged_count}"
        )

    return UpsertResult(
        extracted_facts=final_facts,
        embeddings=final_embeddings,
        retained_index_by_original=retained_map,
        dropped_count=total_dropped,
        superseded_count=superseded_count,
        merged_count=merged_count,
    )
