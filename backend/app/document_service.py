from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .db_models import Document, DocumentChunk
from .graph_store import persist_graph
from .ingestion import ExtractionError, chunk_text, extract_text
from .knowledge_graph import add_document_graph, delete_document_graph
from .retrieval import retriever
from .state import state


def process_document(
    db: Session,
    document_id: str,
    data: bytes,
    password: str | None = None,
) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise LookupError("The queued document record no longer exists.")
    if document.status == "COMPLETED":
        rows = db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
        indexed = [
            {
                "id": chunk.id,
                "document_id": document_id,
                "filename": document.filename,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "owner_id": document.owner_id,
            }
            for chunk in rows
        ]
        retriever.add(indexed)
        state.documents[document_id] = document_to_dict(document)
        state.chunks[:] = [
            chunk for chunk in state.chunks if chunk.get("document_id") != document_id
        ] + indexed
        return document
    document.status = "PROCESSING"
    document.progress = 10
    db.commit()
    try:
        text = extract_text(document.filename, data, password)
        if not text.strip():
            raise ExtractionError("NO_TEXT", "No extractable text found.", "Use OCR or upload a text-searchable document.")
        document.progress = 45
        db.commit()
        pieces = chunk_text(text)
        db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))
        chunks = [
            DocumentChunk(
                id=f"{document_id}-{index}",
                document_id=document_id,
                owner_id=document.owner_id,
                chunk_index=index,
                text=piece,
                metadata_json={"filename": document.filename},
            )
            for index, piece in enumerate(pieces)
        ]
        db.add_all(chunks)
        with state.graph_lock:
            entities = add_document_graph(document_id, document.filename, text)
            persist_graph(db)
            document.extracted_text = text
            document.characters = len(text)
            document.chunk_count = len(pieces)
            document.entity_count = len(entities)
            document.status = "COMPLETED"
            document.progress = 100
            document.error = None
            db.commit()
        indexed = [
            {"id": chunk.id, "document_id": document_id, "filename": document.filename,
             "chunk_index": chunk.chunk_index, "text": chunk.text, "owner_id": document.owner_id}
            for chunk in chunks
        ]
        retriever.add(indexed)
        state.documents[document_id] = document_to_dict(document)
        state.chunks[:] = [
            chunk for chunk in state.chunks if chunk.get("document_id") != document_id
        ]
        state.chunks.extend(indexed)
        return document
    except Exception as exc:
        db.rollback()
        delete_document_graph(document_id)
        failed = db.get(Document, document_id)
        if failed is not None:
            if isinstance(exc, ExtractionError):
                failed.error = {
                    "filename": failed.filename,
                    "error_code": exc.code,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "suggested_action": exc.suggested_action,
                }
            else:
                failed.error = {
                    "filename": failed.filename,
                    "error_code": "PROCESSING_FAILED",
                    "error_type": type(exc).__name__,
                    "error_message": "Document processing failed.",
                    "suggested_action": "Retry the document or verify the parser dependencies.",
                }
            failed.status = "FAILED"
            failed.progress = 100
            db.commit()
            state.documents[document_id] = document_to_dict(failed)
        state.chunks[:] = [
            chunk for chunk in state.chunks if chunk.get("document_id") != document_id
        ]
        raise


def document_to_dict(document: Document) -> dict:
    return {
        "id": document.id,
        "filename": document.filename,
        "size": document.size,
        "characters": document.characters,
        "chunks": document.chunk_count,
        "entities": document.entity_count,
        "status": document.status,
        "progress": document.progress,
        "error": document.error,
    }


def chunks_for_owner(db: Session, owner_id: str | None, document_ids: list[str] | None = None) -> list[dict]:
    statement = select(DocumentChunk, Document.filename).join(Document, Document.id == DocumentChunk.document_id)
    statement = statement.where(DocumentChunk.owner_id == owner_id)
    if document_ids is not None:
        statement = statement.where(DocumentChunk.document_id.in_(document_ids))
    rows = db.execute(statement).all()
    return [
        {"id": chunk.id, "document_id": chunk.document_id, "filename": filename,
         "chunk_index": chunk.chunk_index, "text": chunk.text}
        for chunk, filename in rows
    ]
