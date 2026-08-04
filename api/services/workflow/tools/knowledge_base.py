"""Knowledge Base retrieval tool for workflow execution.

This module provides retrieval capabilities for pulling relevant information
from the knowledge base during conversations.

Implements OpenTelemetry tracing for observability in Langfuse.

finmozhi patch (2026-07-27): the chunked-document path now retrieves from
Finmozhi KB (RAGFlow) via services/finmozhi_kb_client.retrieve() instead of
embedding the query locally and running a pgvector search over Dograh's own
KnowledgeBaseChunkModel table.

This closes a real gap rather than just swapping backends: the 2026-07-23
ingestion patch moved uploads to RAGFlow, but this tool was never repointed, so
writes went to RAGFlow while reads hit a pgvector table nothing wrote to. Every
retrieval returned zero chunks for any document uploaded after that date. Those
stale rows were deleted 2026-07-27.

Consequences worth knowing:
  * Embeddings are now RAGFlow's concern (bge-m3 via the Brioworkx gateway), so
    the embeddings_* arguments below are inert. They are kept in the signature
    because run_pipeline.py still passes them positionally.
  * Chunk relevance ordering comes from RAGFlow's composite score, optionally
    rerank-backed (see RAGFLOW_RERANK_ID in finmozhi_kb_client).
  * The full_document retrieval mode is UNCHANGED — full_text still lives on
    Dograh's own document rows, so that branch still reads the local DB.

Revert: restore build_embedding_service + search_similar_chunks in
_perform_retrieval from the pre-2026-07-27 copy, and drop the bind-mount for
this file from docker-compose.override.yml.
"""

import json
from typing import Any, Dict, List, Optional

from loguru import logger
from opentelemetry import trace

from api.db import db_client
from api.services import finmozhi_kb_client
from api.services.pipecat.tracing_config import ensure_tracing


async def retrieve_from_knowledge_base(
    query: str,
    organization_id: int,
    document_uuids: Optional[List[str]] = None,
    limit: int = 3,
    embeddings_api_key: Optional[str] = None,
    embeddings_model: Optional[str] = None,
    embeddings_base_url: Optional[str] = None,
    embeddings_provider: Optional[str] = None,
    embeddings_endpoint: Optional[str] = None,
    embeddings_api_version: Optional[str] = None,
    correlation_id: Optional[str] = None,
    tracing_context=None,
) -> Dict[str, Any]:
    """Retrieve relevant information from the knowledge base using vector similarity search.

    Uses OpenAI text-embedding-3-small for embeddings by default. This provides
    high-quality 1536-dimensional embeddings for accurate retrieval.

    This function includes OpenTelemetry tracing for Langfuse observability.

    Args:
        query: The search query to find relevant information
        organization_id: Organization ID for scoping the search
        document_uuids: Optional list of document UUIDs to filter by
        limit: Maximum number of chunks to return (default: 3)
        embeddings_api_key: Optional API key for embedding service
        embeddings_model: Optional model ID for embedding service
        embeddings_base_url: Optional base URL for embedding service
        tracing_context: Optional OpenTelemetry context for tracing

    Returns:
        Dictionary containing:
        - chunks: List of relevant text chunks with metadata
        - query: The original query
        - total_results: Number of results returned
    """
    # Create span for retrieval operation if tracing is enabled
    if ensure_tracing():
        try:
            parent_context = tracing_context

            # Get tracer
            tracer = trace.get_tracer("pipecat")
        except Exception as e:
            logger.debug(f"Failed to setup tracing context: {e}")
            # Fall back to non-traced execution
            return await _perform_retrieval(
                query,
                organization_id,
                document_uuids,
                limit,
                embeddings_api_key,
                embeddings_model,
                embeddings_base_url,
                embeddings_provider,
                embeddings_endpoint,
                embeddings_api_version,
                correlation_id,
            )

        # Create span with parent context
        if parent_context:
            with tracer.start_as_current_span(
                "knowledge_base_retrieval", context=parent_context
            ) as span:
                try:
                    # Mark trace as public for Langfuse
                    span.set_attribute("langfuse.trace.public", True)

                    # Add operation metadata
                    span.set_attribute(
                        "gen_ai.operation.name", "knowledge_base_retrieval"
                    )
                    span.set_attribute("retrieval.query", query)
                    span.set_attribute("retrieval.limit", limit)
                    span.set_attribute("retrieval.organization_id", organization_id)

                    # Add document filter info
                    if document_uuids:
                        span.set_attribute(
                            "retrieval.document_count", len(document_uuids)
                        )
                        span.set_attribute(
                            "retrieval.document_uuids", json.dumps(document_uuids)
                        )

                    # Perform the actual retrieval
                    result = await _perform_retrieval(
                        query,
                        organization_id,
                        document_uuids,
                        limit,
                        embeddings_api_key,
                        embeddings_model,
                        embeddings_base_url,
                        embeddings_provider,
                        embeddings_endpoint,
                        embeddings_api_version,
                        correlation_id,
                    )

                    # Add result metadata to span
                    span.set_attribute(
                        "retrieval.results_count", result["total_results"]
                    )

                    if result.get("error"):
                        span.set_attribute("retrieval.error", result["error"])
                        span.set_status(
                            trace.Status(trace.StatusCode.ERROR, result["error"])
                        )
                    else:
                        # Add similarity scores
                        if result["chunks"]:
                            similarities = [
                                chunk["similarity"] for chunk in result["chunks"]
                            ]
                            span.set_attribute(
                                "retrieval.avg_similarity",
                                round(sum(similarities) / len(similarities), 4),
                            )
                            span.set_attribute(
                                "retrieval.max_similarity", max(similarities)
                            )
                            span.set_attribute(
                                "retrieval.min_similarity", min(similarities)
                            )

                        # Add retrieved documents info
                        filenames = list(
                            set(chunk["filename"] for chunk in result["chunks"])
                        )
                        span.set_attribute(
                            "retrieval.source_files", json.dumps(filenames)
                        )

                        # Add output as JSON for Langfuse
                        output_data = {
                            "query": query,
                            "chunks_retrieved": len(result["chunks"]),
                            "chunks": [
                                {
                                    "text": chunk["text"][:200] + "..."
                                    if len(chunk["text"]) > 200
                                    else chunk["text"],
                                    "filename": chunk["filename"],
                                    "similarity": chunk["similarity"],
                                }
                                for chunk in result["chunks"]
                            ],
                        }
                        span.set_attribute("output", json.dumps(output_data))

                    return result

                except Exception as e:
                    logger.error(f"Error in traced retrieval: {e}")
                    span.record_exception(e)
                    span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
                    raise
        else:
            # No parent context - perform retrieval without tracing
            logger.debug(
                "No parent context available for knowledge base retrieval tracing"
            )
            return await _perform_retrieval(
                query,
                organization_id,
                document_uuids,
                limit,
                embeddings_api_key,
                embeddings_model,
                embeddings_base_url,
                embeddings_provider,
                embeddings_endpoint,
                embeddings_api_version,
                correlation_id,
            )
    else:
        # Tracing is disabled - perform retrieval without tracing
        return await _perform_retrieval(
            query,
            organization_id,
            document_uuids,
            limit,
            embeddings_api_key,
            embeddings_model,
            embeddings_base_url,
            embeddings_provider,
            embeddings_endpoint,
            embeddings_api_version,
            correlation_id,
        )


async def _perform_retrieval(
    query: str,
    organization_id: int,
    document_uuids: Optional[List[str]],
    limit: int,
    embeddings_api_key: Optional[str] = None,
    embeddings_model: Optional[str] = None,
    embeddings_base_url: Optional[str] = None,
    embeddings_provider: Optional[str] = None,
    embeddings_endpoint: Optional[str] = None,
    embeddings_api_version: Optional[str] = None,
    correlation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Internal function to perform the actual retrieval operation.

    Separated from tracing logic for cleaner code organization.
    Handles both chunked (vector search) and full_document (full text) modes.
    """
    try:
        chunks = []

        # Check for full_document mode documents and return their full text
        if document_uuids:
            full_text_docs = await db_client.get_full_text_documents(
                organization_id=organization_id,
                document_uuids=document_uuids,
            )
            for doc in full_text_docs:
                if doc.full_text:
                    chunks.append(
                        {
                            "text": doc.full_text,
                            "filename": doc.filename,
                            "similarity": 1.0,
                            "chunk_index": 0,
                        }
                    )

            # Filter out full_document UUIDs so vector search only hits chunked docs
            full_doc_uuids = {doc.document_uuid for doc in full_text_docs}
            chunked_uuids = [u for u in document_uuids if u not in full_doc_uuids]
        else:
            chunked_uuids = document_uuids

        # Retrieve from Finmozhi KB (RAGFlow) for chunked documents.
        if chunked_uuids is None or len(chunked_uuids) > 0:
            # Dograh's document_uuid is NOT RAGFlow's document id — the RAGFlow id
            # is stashed on the Dograh document row at ingestion time. Translate,
            # and drop any uuid we have no RAGFlow id for (a document that predates
            # the RAGFlow cutover, or whose upload never completed) rather than
            # silently widening the search to the entire dataset, which would leak
            # content from documents this workflow step was not scoped to.
            ragflow_document_ids = None
            if chunked_uuids:
                ragflow_document_ids = []
                for document_uuid in chunked_uuids:
                    document = await db_client.get_document_by_uuid(
                        document_uuid=document_uuid,
                        organization_id=organization_id,
                    )
                    ragflow_id = (
                        (document.docling_metadata or {}).get("ragflow_document_id")
                        if document
                        else None
                    )
                    if ragflow_id:
                        ragflow_document_ids.append(ragflow_id)
                    else:
                        logger.warning(
                            f"Knowledge base document {document_uuid} has no "
                            f"ragflow_document_id — excluding it from retrieval"
                        )

            if chunked_uuids and not ragflow_document_ids:
                logger.warning(
                    "None of the scoped knowledge base documents are present in "
                    "Finmozhi KB — returning no chunks for this step"
                )
            else:
                chunks.extend(
                    await finmozhi_kb_client.retrieve(
                        question=query,
                        limit=limit,
                        ragflow_document_ids=ragflow_document_ids,
                    )
                )

        logger.info(
            f"Knowledge base retrieval: query='{query}', "
            f"results={len(chunks)}, "
            f"document_filter={document_uuids}"
        )

        return {
            "chunks": chunks,
            "query": query,
            "total_results": len(chunks),
        }

    except Exception as e:
        logger.error(f"Error retrieving from knowledge base: {e}")
        return {
            "error": str(e),
            "chunks": [],
            "query": query,
            "total_results": 0,
        }


def get_knowledge_base_tool(
    document_uuids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Get knowledge base retrieval tool definition for LLM function calling.

    Args:
        document_uuids: Optional list of document UUIDs to include in description

    Returns:
        Tool definition compatible with LLM function calling
    """
    # Build description based on whether specific documents are filtered
    if document_uuids and len(document_uuids) > 0:
        description = (
            "Retrieve relevant information from specific documents in the knowledge base. "
            "Use this tool when you need to look up facts, policies, procedures, or any information "
            "that might be stored in the available documents. The search will only look in the "
            f"documents associated with this conversation step ({len(document_uuids)} document(s) available)."
        )
    else:
        description = (
            "Retrieve relevant information from the knowledge base. "
            "Use this tool when you need to look up facts, policies, procedures, or any information "
            "that might be stored in the knowledge base documents."
        )

    return {
        "type": "function",
        "function": {
            "name": "retrieve_from_knowledge_base",
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The search query to find relevant information. "
                            "Be specific and use natural language. "
                            "Example: 'What is the refund policy for canceled orders?'"
                        ),
                    }
                },
                "required": ["query"],
            },
        },
    }
