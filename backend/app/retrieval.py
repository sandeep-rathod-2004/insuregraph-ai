import logging
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .state import state
from .config import USE_SENTENCE_TRANSFORMERS, CHROMA_PERSIST_DIR

logger = logging.getLogger("insuregraph.retrieval")

_QUERY_INSTRUCTION_TERMS = re.compile(
    r"\b(?:according\s+to|based\s+on|explain(?:s|ed)?|include(?:s|d)?|"
    r"mention(?:ed|s)?|summari[sz](?:e|ed|ing|ation)?|overview|"
    r"in\s+the\s+document)\b",
    flags=re.IGNORECASE,
)


def _query_variants(query, chunks):
    focused = query
    filenames = sorted(
        {str(chunk.get("filename", "")) for chunk in chunks if chunk.get("filename")},
        key=len,
        reverse=True,
    )
    for filename in filenames:
        focused = re.sub(re.escape(filename), " ", focused, flags=re.IGNORECASE)
    focused = _QUERY_INSTRUCTION_TERMS.sub(" ", focused)
    focused = re.sub(r"[\s.,!?;:()]+", " ", focused).strip()
    variants = [query]
    if focused and focused.casefold() != query.casefold():
        variants.append(focused)
    return variants


def _chroma_similarity(distance, space):
    value = max(0.0, float(distance))
    if space == "l2":
        similarity = 1.0 - value / 2.0
    else:
        similarity = 1.0 - value
    return max(0.0, min(1.0, similarity))


class Retriever:
    def __init__(self):
        self.model = None
        self.chroma = None
        self._init_optional()

    def _init_optional(self):
        if USE_SENTENCE_TRANSFORMERS:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception as exc:
                logger.warning("Sentence transformer initialization failed (%s); TF-IDF fallback enabled.", type(exc).__name__)
                self.model = None
        if CHROMA_PERSIST_DIR:
            try:
                import chromadb
                client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
                self.chroma = client.get_or_create_collection(
                    "insuregraph_chunks",
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception as exc:
                logger.warning("Chroma initialization failed (%s); local retrieval fallback enabled.", type(exc).__name__)
                self.chroma = None

    def add(self, chunks):
        if self.chroma:
            try:
                self.chroma.upsert(
                    ids=[chunk["id"] for chunk in chunks],
                    documents=[chunk["text"] for chunk in chunks],
                    metadatas=[{
                        "document_id": chunk["document_id"],
                        "filename": chunk["filename"],
                        "owner_id": chunk.get("owner_id") or "public",
                    } for chunk in chunks],
                )
            except Exception as exc:
                logger.warning("Vector indexing failed (%s); durable chunks remain available for local retrieval.", type(exc).__name__)
        if self.model:
            try:
                missing = [chunk for chunk in chunks if "embedding" not in chunk]
                if missing:
                    embeddings = self.model.encode([chunk["text"] for chunk in missing])
                    for chunk, embedding in zip(missing, embeddings):
                        chunk["embedding"] = embedding.tolist()
            except Exception as exc:
                logger.warning("Dense embedding generation failed (%s); TF-IDF fallback enabled.", type(exc).__name__)
                self.model = None

    def delete_document(self, document_id: str) -> bool:
        if not self.chroma:
            return True
        try:
            self.chroma.delete(where={"document_id": document_id})
            return True
        except Exception as exc:
            # Durable chunk rows remain the source of truth if vector deletion is temporarily unavailable.
            logger.warning("Vector deletion failed (%s); removed document chunks remain excluded by database filters.", type(exc).__name__)
            return False

    def search(self, query, top_k=5, chunks=None, document_ids=None, owner_id=None):
        searchable = list(state.chunks if chunks is None else chunks)
        if document_ids is not None:
            allowed = set(document_ids)
            searchable = [chunk for chunk in searchable if chunk["document_id"] in allowed]
        if not searchable:
            return []
        query_variants = _query_variants(query, searchable)
        scores = [0.0] * len(searchable)
        by_id = {chunk["id"]: index for index, chunk in enumerate(searchable)}

        if self.chroma and owner_id is not None:
            try:
                filters = {"owner_id": owner_id or "public"}
                if document_ids:
                    filters = {"$and": [filters, {"document_id": {"$in": document_ids}}]}
                result = self.chroma.query(
                    query_texts=query_variants,
                    n_results=min(top_k, len(searchable)),
                    where=filters,
                )
                metadata = getattr(self.chroma, "metadata", None) or {}
                space = metadata.get("hnsw:space", "l2")
                for query_index, ids in enumerate(result.get("ids", [])):
                    distances = result.get("distances", [])
                    query_distances = distances[query_index] if query_index < len(distances) else []
                    for result_index, chunk_id in enumerate(ids):
                        chunk_index = by_id.get(chunk_id)
                        if chunk_index is None:
                            continue
                        distance = query_distances[result_index] if result_index < len(query_distances) else 2.0
                        scores[chunk_index] = max(
                            scores[chunk_index],
                            _chroma_similarity(distance, space),
                        )
            except Exception as exc:
                logger.warning("Vector search failed (%s); using local retrieval.", type(exc).__name__)

        if self.model:
            try:
                query_embeddings = self.model.encode(query_variants)
                chunk_embeddings = [chunk.get("embedding") for chunk in searchable]
                missing_indices = [
                    index for index, embedding in enumerate(chunk_embeddings)
                    if embedding is None
                ]
                if missing_indices:
                    missing_embeddings = self.model.encode([
                        searchable[index]["text"] for index in missing_indices
                    ])
                    for index, embedding in zip(missing_indices, missing_embeddings):
                        chunk_embeddings[index] = embedding
                dense_scores = cosine_similarity(query_embeddings, chunk_embeddings).max(axis=0)
                scores = [
                    max(score, max(0.0, min(1.0, float(dense_score))))
                    for score, dense_score in zip(scores, dense_scores)
                ]
            except Exception as exc:
                logger.warning("Dense retrieval failed (%s); continuing with lexical retrieval.", type(exc).__name__)

        corpus = [chunk["text"] for chunk in searchable] + query_variants
        try:
            matrix = TfidfVectorizer(stop_words="english").fit_transform(corpus)
            lexical_scores = cosine_similarity(
                matrix[len(searchable):],
                matrix[:len(searchable)],
            ).max(axis=0)
            scores = [
                max(score, max(0.0, min(1.0, float(lexical_score))))
                for score, lexical_score in zip(scores, lexical_scores)
            ]
        except ValueError:
            pass

        scored = [
            (score, chunk)
            for score, chunk in zip(scores, searchable)
            if score > 0.0
        ]
        scored.sort(key=lambda x:x[0], reverse=True)
        results=[]
        for score,chunk in scored[:top_k]:
            result=dict(chunk)
            result["score"]=round(float(score),4)
            results.append(result)
        return results
retriever = Retriever()
