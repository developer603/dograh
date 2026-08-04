"""ARQ background task for processing knowledge base documents.

finmozhi patch (2026-07-23): ingestion now hands the file off to Finmozhi KB
(RAGFlow, see infrastructure/ragflow/) instead of doing local pypdf/docx
extraction + OpenAI-embedding + pgvector writes. RAGFlow owns parsing,
chunking, and embedding from here — Dograh's own KnowledgeBaseChunkModel /
pgvector path is no longer written to by this task. The /files page still
shows the same processing/completed/failed states; "completed" here means
"handed off to RAGFlow and parse triggered", not "chunks landed in Dograh's
own DB" (there are none anymore). Revert: restore the previous local
extraction + pgvector version (git history), or the original MPS-based one
before that.

All RAGFlow HTTP calls live in services/finmozhi_kb_client.py (shared with
routes/knowledge_base.py's delete cascade — see that module's docstring for
why, per AGENTS.md's routes-vs-services guidance).
"""

import os
import tempfile

from loguru import logger

from api.db import db_client
from api.services import finmozhi_kb_client
from api.services.storage import storage_fs

# RAGFlow's own default upload cap is 1GB (MAX_CONTENT_LENGTH) and the host
# nginx in front of it allows up to 1024m — mirror that here.
MAX_FILE_SIZE_BYTES = 200 * 1024 * 1024


async def process_knowledge_base_document(
    ctx,
    document_id: int,
    s3_key: str,
    organization_id: int,
    created_by_provider_id: str,
    max_tokens: int = 128,
    retrieval_mode: str = "chunked",
):
    """Process a knowledge base document: download from S3, hand off to RAGFlow.

    Args:
        ctx: ARQ context
        document_id: Database ID of the document
        s3_key: S3 key where the file is stored
        organization_id: Organization ID
        created_by_provider_id: Uploading user's provider ID (unused now; kept
            for call-site compatibility)
        max_tokens: Unused now (RAGFlow's dataset-level chunking config applies
            instead); kept for call-site compatibility
        retrieval_mode: Unused now; kept for call-site compatibility
    """
    logger.info(
        f"Processing knowledge base document: document_id={document_id}, "
        f"s3_key={s3_key}, org={organization_id} -> Finmozhi KB (RAGFlow)"
    )

    temp_file_path = None

    try:
        await db_client.update_document_status(document_id, "processing")

        filename = s3_key.split("/")[-1]
        file_extension = os.path.splitext(filename)[1] or ".bin"

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=file_extension)
        temp_file_path = temp_file.name
        temp_file.close()

        logger.info(f"Downloading file from S3: {s3_key}")
        download_success = await storage_fs.adownload_file(s3_key, temp_file_path)
        if not download_success:
            raise Exception(f"Failed to download file from S3: {s3_key}")
        if not os.path.exists(temp_file_path):
            raise FileNotFoundError(f"Downloaded file not found: {temp_file_path}")

        file_size = os.path.getsize(temp_file_path)
        logger.info(f"Downloaded file size: {file_size} bytes")

        if file_size > MAX_FILE_SIZE_BYTES:
            error_message = (
                f"File size ({file_size / (1024 * 1024):.1f}MB) exceeds the "
                f"maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)}MB."
            )
            logger.warning(f"Document {document_id}: {error_message}")
            await db_client.update_document_status(
                document_id, "failed", error_message=error_message
            )
            return

        file_hash = db_client.compute_file_hash(temp_file_path)
        mime_type = db_client.get_mime_type(temp_file_path)

        document = await db_client.get_document_by_id(document_id)
        if not document:
            raise Exception(f"Document {document_id} not found")

        # Reject duplicates (same hash already ingested for this org).
        existing_doc = await db_client.get_document_by_hash(file_hash, organization_id)
        if existing_doc and existing_doc.id != document_id:
            error_message = (
                f"This file is a duplicate of '{existing_doc.filename}'. "
                f"Please delete the duplicate files and consolidate them into a "
                f"single unique file before uploading."
            )
            logger.warning(
                f"Duplicate document detected: {document_id} is duplicate of "
                f"{existing_doc.id} ({existing_doc.filename})"
            )
            await db_client.update_document_metadata(
                document_id,
                file_size_bytes=file_size,
                file_hash=file_hash,
                mime_type=mime_type,
            )
            await db_client.update_document_status(
                document_id,
                "failed",
                error_message=error_message,
                docling_metadata={
                    "duplicate_of": existing_doc.document_uuid,
                    "duplicate_filename": existing_doc.filename,
                },
            )
            return

        if not finmozhi_kb_client.is_configured():
            raise RuntimeError(
                "RAGFLOW_API_KEY / RAGFLOW_DATASET_ID are not configured — cannot "
                "ingest into Finmozhi KB."
            )

        # Resume support: if a PRIOR attempt on this same document already got as
        # far as uploading to RAGFlow (saved below, right after upload succeeds)
        # but then failed/timed out during parse-wait, don't upload a second copy —
        # just keep waiting on the one that's already there.
        ragflow_document_id = (document.docling_metadata or {}).get("ragflow_document_id")

        if ragflow_document_id:
            logger.info(
                f"Document {document_id} already uploaded to Finmozhi KB as "
                f"{ragflow_document_id} (resuming) — skipping re-upload"
            )
        else:
            await db_client.update_document_metadata(
                document_id,
                file_size_bytes=file_size,
                file_hash=file_hash,
                mime_type=mime_type,
            )
            logger.info(f"Uploading document {document_id} to Finmozhi KB (RAGFlow)")
            ragflow_document_id = await finmozhi_kb_client.upload_and_trigger_parse(
                temp_file_path, filename, mime_type
            )
            # Persist BEFORE waiting — a retry from here on resumes instead of re-uploading.
            await db_client.update_document_status(
                document_id,
                "processing",
                docling_metadata={
                    "converter": "ragflow",
                    "ragflow_dataset_id": finmozhi_kb_client.RAGFLOW_DATASET_ID,
                    "ragflow_document_id": ragflow_document_id,
                },
            )

        try:
            chunk_count = await finmozhi_kb_client.wait_for_parse(ragflow_document_id)
        except finmozhi_kb_client.ParseTimeout as timeout_exc:
            # NOT a failure: RAGFlow is still parsing and will finish on its own.
            # Leave the document in "processing" so /files keeps showing a spinner
            # rather than a red "failed" for a document that is landing correctly,
            # and so the chunk count isn't frozen at 0. ragflow_document_id is
            # already persisted above, so re-running this task resumes the same
            # RAGFlow document instead of uploading a duplicate.
            logger.warning(f"Document {document_id}: {timeout_exc}")
            await db_client.update_document_status(
                document_id,
                "processing",
                docling_metadata={
                    "converter": "ragflow",
                    "ragflow_dataset_id": finmozhi_kb_client.RAGFLOW_DATASET_ID,
                    "ragflow_document_id": ragflow_document_id,
                    "parse_wait_timed_out": True,
                },
            )
            return

        await db_client.update_document_status(
            document_id,
            "completed",
            total_chunks=chunk_count,
            docling_metadata={
                "converter": "ragflow",
                "ragflow_dataset_id": finmozhi_kb_client.RAGFLOW_DATASET_ID,
                "ragflow_document_id": ragflow_document_id,
            },
        )

        logger.info(
            f"Successfully processed document {document_id} via Finmozhi KB "
            f"(ragflow_document_id={ragflow_document_id}, chunks={chunk_count})"
        )

    except Exception as e:
        logger.error(
            f"Error processing knowledge base document {document_id}: {e}",
            exc_info=True,
        )
        await db_client.update_document_status(
            document_id, "failed", error_message=str(e)
        )
        raise

    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
                logger.debug(f"Cleaned up temp file: {temp_file_path}")
            except Exception as e:
                logger.warning(f"Failed to clean up temp file {temp_file_path}: {e}")
