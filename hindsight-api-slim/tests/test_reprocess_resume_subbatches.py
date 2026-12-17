"""#7291: a reprocess that resumes after a worker restart must not extract committed sub-batches again.

A long document is retained in sub-batches that share one operation. When the worker dies
mid-reprocess the operation runs again from sub-batch 1. Sub-batch 1 is skipped by the
operation checkpoint; later sub-batches must skip the chunks they already committed too,
otherwise their facts are extracted and stored a second time.
"""

import asyncio
from datetime import datetime, timezone

import pytest

from hindsight_api.config import clear_config_cache

pytestmark = pytest.mark.xdist_group("worker_tests")


@pytest.fixture(autouse=True)
def _split_env(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_RETAIN_CHUNK_SIZE", "500")
    monkeypatch.setenv("HINDSIGHT_API_RETAIN_BATCH_TOKENS", "700")
    monkeypatch.setenv("HINDSIGHT_API_ENABLE_AUTO_CONSOLIDATION", "false")
    monkeypatch.setenv("HINDSIGHT_API_ENABLE_OBSERVATIONS", "false")
    clear_config_cache()
    yield
    clear_config_cache()


def _body() -> str:
    return "\n\n".join(
        f"[Turn {i}] Assistant: progress {i}: " + " ".join(f"w{i:03d}t{j:03d}" for j in range(60)) for i in range(18)
    )


async def _units(memory, bank_id, document_id, request_context) -> list[str]:
    result = await memory.list_memory_units(
        bank_id, document_id=document_id, limit=10000, request_context=request_context
    )
    return [u["id"] for u in result["items"]]


@pytest.mark.asyncio
@pytest.mark.timeout(600)
async def test_resumed_reprocess_skips_committed_subbatches(memory, request_context):
    bank_id = f"test_reprocess_resume_{datetime.now(timezone.utc).timestamp()}"
    document_id = "doc-resume"
    body = _body()
    try:
        await memory.retain_batch_async(
            bank_id=bank_id, contents=[{"content": body, "document_id": document_id}], request_context=request_context
        )
        submitted = await memory.reprocess_document(
            bank_id=bank_id, document_id=document_id, request_context=request_context
        )
        status = None
        for _ in range(600):
            status = await memory.get_operation_status(
                bank_id=bank_id, operation_id=submitted["operation_id"], request_context=request_context
            )
            if status["status"] in ("completed", "failed"):
                break
            await asyncio.sleep(0.1)
        assert status and status["status"] == "completed", status
        child_id = status["child_operations"][0]["operation_id"]

        after_reprocess = await _units(memory, bank_id, document_id, request_context)
        chunks = await memory.list_document_chunks(bank_id, document_id, limit=10000, request_context=request_context)
        assert len(chunks["items"]) >= 8, "body too small to split into several sub-batches"

        # The worker restarts and runs the same reprocess operation again, from the top.
        await memory.retain_batch_async(
            bank_id=bank_id,
            contents=[{"content": body, "document_id": document_id, "update_mode": "replace", "force_reextract": True}],
            operation_id=child_id,
            request_context=request_context,
        )

        after_resume = await _units(memory, bank_id, document_id, request_context)
        assert sorted(after_resume) == sorted(after_reprocess), (
            f"resume changed the document's facts: {len(after_reprocess)} -> {len(after_resume)}"
        )
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)
