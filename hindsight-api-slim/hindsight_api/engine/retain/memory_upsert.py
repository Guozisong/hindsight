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
VECTOR_CANDIDATE_THRESHOLD = 0.78
FAST_NOOP_SIM_THRESHOLD = 0.94
FAST_NOOP_LEXICAL_THRESHOLD = 0.72
FAST_SUPERSEDE_SIM_THRESHOLD = 0.85

_UPSERT_SYSTEM_PROMPT = """你是长期记忆库写入决策器，负责在写入新事实前对照已有记忆去重与演进。
严格输出合法 JSON 对象：{"decisions":[{"index":0,"action":"ADD|NOOP|UPDATE","supersede_ids":[],"merged_text":""}]}。

决策规则：
1. NOOP：已有记忆已经完整覆盖这条新事实（仅换了说法、是一次性过程复述、或信息比已有记忆更简略），直接丢弃不重复写入。
2. ADD：这是与已有记忆**不同主题或不同维度**的新信息（例如“住址”与“通勤方式”、“家乡”与“饮食口味”、“上班时间”与“面包偏好”），即使主语都是“用户”也必须独立保留，绝不可误判为 NOOP 或覆盖。
3. UPDATE：新事实与某条已有记忆说的是**同一主题/同一维度**，补充了更完整细节（例如已有“骑车上下班”，新增“骑车偏好避开车流人流的清静路线”），或明确更新/更正了旧状态（如搬家、换工作、计划调整、偏好反转）。
   - 此时必须在 supersede_ids 中只填写被替代/合并的已有记忆 id（必须严格来自该候选的 existing 列表）；
   - 在 merged_text 中写出合并更新后的单句干净中文事实（不要带 `| 时间：...` 等拼接后缀）。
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


async def _query_similar_existing(
    pool: Any,
    bank_id: str,
    embeddings: list[list[float]],
    *,
    exclude_document_id: str | None = None,
    min_similarity: float = VECTOR_CANDIDATE_THRESHOLD,
    limit: int = 8,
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
        # Re-rank candidates so lexically overlapping existing facts surface first
        # even when an English-centric embedding assigns uniformly high cosine to CJK.
        ranked_matches = sorted(
            matches,
            key=lambda m: (char_bigram_jaccard(new_norm, normalize_fact_text(m.text)), m.similarity),
            reverse=True,
        )[:5]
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

    # Stage 3: Build final kept list, collect supersede IDs, re-embed any merged texts
    final_facts: list[ExtractedFact] = []
    final_embeddings: list[list[float]] = []
    dedup_to_final: list[int | None] = [None] * len(dedup_facts)
    supersede_ids: list[str] = []
    reembed_positions: list[int] = []
    cross_dropped = 0
    merged_count = 0

    for idx, (fact, emb, act) in enumerate(zip(dedup_facts, dedup_embeddings, actions, strict=True)):
        if act["action"] == "NOOP":
            cross_dropped += 1
            continue
        pos = len(final_facts)
        if act["action"] == "UPDATE":
            supersede_ids.extend(act["supersede_ids"])
            merged_text = act.get("merged_text", "").strip()
            if merged_text and len(merged_text) >= 4 and merged_text != fact.fact_text:
                fact.fact_text = merged_text
                reembed_positions.append(pos)
                merged_count += 1
        final_facts.append(fact)
        final_embeddings.append(emb)
        dedup_to_final[idx] = pos

    if reembed_positions and embeddings_model is not None and format_date_fn is not None:
        try:
            merged_facts = [final_facts[p] for p in reembed_positions]
            aug = embedding_processing.augment_texts_with_dates(merged_facts, format_date_fn)
            new_embs = await embedding_processing.generate_embeddings_batch(embeddings_model, aug)
            for pos, new_emb in zip(reembed_positions, new_embs, strict=True):
                final_embeddings[pos] = new_emb
        except Exception:
            logger.warning("[MEMORY_UPSERT] re-embedding merged facts failed — keeping original embeddings", exc_info=True)

    superseded_count = 0
    if supersede_ids and pool and bank_id:
        superseded_count = await _invalidate_superseded_units(pool, bank_id, supersede_ids)

    # Compose original index -> final index mapping for causal relation remapping
    retained_map: list[int | None] = [
        None if d_idx is None else dedup_to_final[d_idx] for d_idx in intra_map
    ]

    total_dropped = intra_dropped + cross_dropped
    if log_buffer is not None and (total_dropped or superseded_count or merged_count):
        log_buffer.append(
            f"  Memory upsert: kept={len(final_facts)}, dropped={total_dropped} "
            f"(intra={intra_dropped}, cross={cross_dropped}), superseded={superseded_count}, merged={merged_count}"
        )

    return UpsertResult(
        extracted_facts=final_facts,
        embeddings=final_embeddings,
        retained_index_by_original=retained_map,
        dropped_count=total_dropped,
        superseded_count=superseded_count,
        merged_count=merged_count,
    )
