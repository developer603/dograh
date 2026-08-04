"""Client for Finmozhi KB (RAGFlow) — the external KB backend documents are
ingested into from Dograh's /files feature.

finmozhi patch (2026-07-23): per AGENTS.md ("Keep route handlers thin...
external calls belong in services/... if tasks/ or another route could reuse
it, it must live in services/"), this owns ALL RAGFlow HTTP calls so both
tasks/knowledge_base_processing.py (upload) and routes/knowledge_base.py
(delete) share one implementation instead of duplicating it.

finmozhi patch (2026-07-27): added retrieve(). Until now this module only
covered the WRITE half — upload/parse/delete — while the voice-agent retrieval
tool (services/workflow/tools/knowledge_base.py) still read Dograh's own
pgvector chunk table. Ingestion therefore wrote to RAGFlow and retrieval read
from a table nothing had written to since 2026-07-23, so agents could never
retrieve an uploaded document. retrieve() closes that seam; the tool now calls
it instead of embedding the query locally.
"""

import asyncio
import os

import httpx
from loguru import logger

RAGFLOW_BASE_URL = os.environ.get("RAGFLOW_BASE_URL", "https://finmozhikb.wawa.brioworkx.com")
RAGFLOW_API_KEY = os.environ.get("RAGFLOW_API_KEY", "")
RAGFLOW_DATASET_ID = os.environ.get("RAGFLOW_DATASET_ID", "")

# --- Retrieval tuning (all three are per-REQUEST params on /api/v1/retrieval;
# none of them can be set on the dataset, which is why they live here and not in
# RAGFlow's KB config). Defaults match RAGFlow's own documented defaults.
#
# RAGFLOW_RERANK_ID: when set, RAGFlow swaps the vector-cosine term for a rerank
# score, so the composite becomes weighted-keyword + weighted-rerank rather than
# weighted-keyword + weighted-vector. Defaults to OFF: measured 2026-07-27,
# Qwen3-Reranker-8B ranked co-payment chunks above the literal "Pre-Existing
# Diseases Waiting Period" section for a PED-waiting-period question, with all
# candidates compressed into a 0.879-0.953 band. See the compose comment for the
# full measurement and the conditions for turning it back on.
RAGFLOW_RERANK_ID = os.environ.get("RAGFLOW_RERANK_ID", "")
# Weight of the vector/rerank term; keyword (BM25) weight is 1 - this. RAGFlow
# defaults to 0.3 (70% keyword), which measurably loses on paraphrased questions
# against this corpus — bge-m3 dense retrieval carries it. Default here is 0.8.
RAGFLOW_VECTOR_SIMILARITY_WEIGHT = float(
    os.environ.get("RAGFLOW_VECTOR_SIMILARITY_WEIGHT", "0.8")
)
RAGFLOW_SIMILARITY_THRESHOLD = float(
    os.environ.get("RAGFLOW_SIMILARITY_THRESHOLD", "0.2")
)
# How many dense candidates RAGFlow evaluates (and, when reranking is on, feeds
# to the reranker). RAGFlow's default is 1024, i.e. "the whole corpus" for any
# realistic KB — that MUST NOT be used here.
#
# Qwen3-Reranker-8B shares GPU-0 with the chat model and dequantizes int8 weights
# to bf16 on every forward pass, so its footprint scales with batch size and is
# NOT released afterwards (it holds its high-water mark until the process is
# restarted — see the rerank service comment in the brioworkx-ai-platform
# compose). Measured 2026-07-27 against this 159-chunk corpus: top_k 32 keeps
# GPU-0 flat at ~82.2 GB even with 4 concurrent queries, while top_k 64 OOMs on
# the FIRST request and ratchets the card to ~97 GB, after which every
# subsequent rerank fails until brioworkx-rerank is restarted.
#
# 32 is also plenty of headroom for a voice agent that surfaces 2-3 chunks.
# Do not raise this without re-running that concurrency test.
RAGFLOW_TOP_K = int(os.environ.get("RAGFLOW_TOP_K", "32"))
RETRIEVAL_TIMEOUT_SECONDS = 20.0

# RAGFlow's chunking/embedding runs async after the parse trigger. We poll for
# completion so Dograh's own document record ends up with the REAL chunk count.
#
# 2026-07-27: raised 180 -> 780. 180s was tuned against a 6-chunk status report
# that parses in seconds; it is nowhere near enough for a real document. Measured
# on a 2.0MB / 22-page insurance prospectus with layout_recognize=DeepDOC, ONE
# page-range took 322s (79s OCR + layout analysis + visual-model figure
# extraction + embedding + indexing), and RAGFlow splits a document into several
# such ranges. The old value guaranteed a false "failed" on every real upload.
#
# Upper bound is WorkerSettings.job_timeout in tasks/arq.py (1800s) minus the
# S3 download and RAGFlow upload either side of the wait — keep a wide margin so
# ARQ never kills the job mid-poll, which would skip the resume bookkeeping.
PARSE_POLL_INTERVAL_SECONDS = 2
PARSE_POLL_TIMEOUT_SECONDS = 780


class ParseTimeout(RuntimeError):
    """wait_for_parse gave up while RAGFlow was still making progress.

    Distinct from a parse FAILURE: RAGFlow is still working server-side and the
    document's ragflow_document_id is already persisted, so re-running the
    ingestion task resumes the same document instead of uploading a second copy.
    Callers should NOT record this as a terminal failure.
    """


def is_configured() -> bool:
    return bool(RAGFLOW_API_KEY and RAGFLOW_DATASET_ID)


def _headers() -> dict:
    return {"Authorization": f"Bearer {RAGFLOW_API_KEY}"}


async def upload_and_trigger_parse(file_path: str, filename: str, mime_type: str) -> str:
    """Upload a file into the configured RAGFlow dataset and trigger parsing.

    Returns the RAGFlow-side document ID. Does NOT wait for parsing to finish —
    callers should persist the returned ID before calling wait_for_parse, so a
    retry resumes against this same RAGFlow document instead of uploading a
    second copy (RAGFlow has no upsert-by-external-key; every upload creates a
    brand-new document, auto-renamed "name(1)", "name(2)", ... on collision).
    """
    if not is_configured():
        raise RuntimeError(
            "RAGFLOW_API_KEY / RAGFLOW_DATASET_ID are not configured — cannot "
            "ingest into Finmozhi KB."
        )

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
        with open(file_path, "rb") as fh:
            resp = await client.post(
                f"{RAGFLOW_BASE_URL}/api/v1/datasets/{RAGFLOW_DATASET_ID}/documents",
                headers=_headers(),
                files={"file": (filename, fh, mime_type or "application/octet-stream")},
            )
        resp.raise_for_status()
        body = resp.json()
        if body.get("code") != 0:
            raise RuntimeError(f"RAGFlow upload failed: {body.get('message')}")

        ragflow_document_id = body["data"][0]["id"]

        parse_resp = await client.post(
            f"{RAGFLOW_BASE_URL}/api/v1/datasets/{RAGFLOW_DATASET_ID}/chunks",
            headers={**_headers(), "Content-Type": "application/json"},
            json={"document_ids": [ragflow_document_id]},
        )
        parse_resp.raise_for_status()
        parse_body = parse_resp.json()
        if parse_body.get("code") != 0:
            raise RuntimeError(f"RAGFlow parse trigger failed: {parse_body.get('message')}")

    return ragflow_document_id


async def wait_for_parse(ragflow_document_id: str) -> int:
    """Poll RAGFlow until the document finishes parsing. Returns the chunk count.

    RAGFlow's own parser config retries failing sub-steps (parser_config.graphrag.
    retry_attempts) — a document can pass through a transient "run": "FAIL" reading
    before self-recovering to "DONE" moments later (observed in practice: a VLM
    figure-extraction sub-step 400 briefly flipped run to FAIL, then the document
    finished normally with all chunks intact). So a single FAIL sighting isn't
    treated as terminal — only a FAIL that's still there after one more poll is.
    """
    status_url = f"{RAGFLOW_BASE_URL}/api/v1/datasets/{RAGFLOW_DATASET_ID}/documents"
    elapsed = 0
    consecutive_fails = 0
    last_doc = None

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
        while elapsed < PARSE_POLL_TIMEOUT_SECONDS:
            resp = await client.get(status_url, headers=_headers(), params={"id": ragflow_document_id})
            resp.raise_for_status()
            body = resp.json()
            if body.get("code") != 0 or not body.get("data", {}).get("docs"):
                raise RuntimeError(f"RAGFlow status check failed: {body.get('message')}")

            doc = body["data"]["docs"][0]
            last_doc = doc
            if doc.get("run") == "DONE":
                return doc.get("chunk_count", 0)

            if doc.get("run") == "FAIL":
                consecutive_fails += 1
                if consecutive_fails > 1:
                    raise RuntimeError(
                        f"RAGFlow parsing failed for document {ragflow_document_id}: "
                        f"{doc.get('progress_msg') or 'unknown error'}"
                    )
            else:
                consecutive_fails = 0

            await asyncio.sleep(PARSE_POLL_INTERVAL_SECONDS)
            elapsed += PARSE_POLL_INTERVAL_SECONDS

    raise ParseTimeout(
        f"RAGFlow is still parsing document {ragflow_document_id} after "
        f"{PARSE_POLL_TIMEOUT_SECONDS}s (last status: "
        f"{last_doc and last_doc.get('run')}, progress: "
        f"{last_doc and last_doc.get('progress')}). Parsing continues server-side; "
        f"re-running ingestion for this document will resume it."
    )


async def retrieve(
    question: str,
    limit: int = 3,
    ragflow_document_ids: list | None = None,
) -> list:
    """Retrieve chunks from Finmozhi KB for `question`.

    Returns a list of dicts shaped like Dograh's own retrieval results
    ({"text", "filename", "similarity", "chunk_index"}) so the voice-agent tool
    in services/workflow/tools/knowledge_base.py can consume them unchanged.

    `ragflow_document_ids` narrows the search to specific RAGFlow documents —
    these are RAGFlow's ids, NOT Dograh's document_uuids; the caller is
    responsible for translating via docling_metadata["ragflow_document_id"].
    Passing None searches the whole dataset.

    Raises on transport/API failure — the caller owns the fallback, since a
    silent empty result is indistinguishable from "no matching content" and
    would let the agent believe the KB is simply empty.
    """
    if not is_configured():
        raise RuntimeError(
            "RAGFLOW_API_KEY / RAGFLOW_DATASET_ID are not configured — cannot "
            "retrieve from Finmozhi KB."
        )

    payload = {
        "question": question,
        "dataset_ids": [RAGFLOW_DATASET_ID],
        "page": 1,
        "page_size": limit,
        "similarity_threshold": RAGFLOW_SIMILARITY_THRESHOLD,
        "vector_similarity_weight": RAGFLOW_VECTOR_SIMILARITY_WEIGHT,
        "top_k": RAGFLOW_TOP_K,
    }
    if ragflow_document_ids:
        payload["document_ids"] = ragflow_document_ids
    if RAGFLOW_RERANK_ID:
        payload["rerank_id"] = RAGFLOW_RERANK_ID

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(RETRIEVAL_TIMEOUT_SECONDS)
    ) as client:
        resp = await client.post(
            f"{RAGFLOW_BASE_URL}/api/v1/retrieval",
            headers={**_headers(), "Content-Type": "application/json"},
            json=payload,
        )
    resp.raise_for_status()
    body = resp.json()
    if body.get("code") != 0:
        raise RuntimeError(f"Finmozhi KB retrieval failed: {body.get('message')}")

    chunks = body.get("data", {}).get("chunks") or []
    return [
        {
            # RAGFlow names the source document "document_keyword"; there is no
            # per-chunk ordinal in the response, so the rank within this result
            # set stands in for chunk_index (it is only used for logging/tracing).
            "text": chunk.get("content") or "",
            "filename": chunk.get("document_keyword"),
            "similarity": round(chunk.get("similarity") or 0.0, 4),
            "chunk_index": rank,
        }
        for rank, chunk in enumerate(chunks)
    ]


async def delete_document(ragflow_document_id: str) -> None:
    """Best-effort delete of a document from Finmozhi KB. Never raises — a
    RAGFlow-side cleanup failure shouldn't block the user from deleting the
    document from Dograh's own UI (the native, primary action)."""
    if not is_configured():
        return
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
            resp = await client.request(
                "DELETE",
                f"{RAGFLOW_BASE_URL}/api/v1/datasets/{RAGFLOW_DATASET_ID}/documents",
                headers={**_headers(), "Content-Type": "application/json"},
                json={"ids": [ragflow_document_id]},
            )
        resp.raise_for_status()
        body = resp.json()
        if body.get("code") != 0:
            logger.warning(
                f"Finmozhi KB delete for document {ragflow_document_id} returned "
                f"non-zero code: {body.get('message')}"
            )
        else:
            logger.info(f"Deleted document {ragflow_document_id} from Finmozhi KB")
    except Exception as exc:
        logger.warning(
            f"Failed to delete document {ragflow_document_id} from Finmozhi KB "
            f"(Dograh-side delete still succeeded): {exc}"
        )
