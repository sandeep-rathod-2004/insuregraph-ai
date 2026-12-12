import logging

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .state import state
from .config import USE_SENTENCE_TRANSFORMERS, CHROMA_PERSIST_DIR

logger = logging.getLogger("insuregraph.retrieval")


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
                self.chroma = client.get_or_create_collection("insuregraph_chunks")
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
                for c in chunks:
                    c["embedding"] = self.model.encode(c["text"]).tolist()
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
        if self.chroma and owner_id is not None:
            try:
                filters = {"owner_id": owner_id or "public"}
                if document_ids:
                    filters = {"$and": [filters, {"document_id": {"$in": document_ids}}]}
                result = self.chroma.query(
                    query_texts=[query],
                    n_results=min(top_k, len(searchable)),
                    where=filters,
                )
                ids = result.get("ids", [[]])[0]
                distances = result.get("distances", [[]])[0]
                by_id = {c["id"]: c for c in searchable}
                results=[]
                for index, chunk_id in enumerate(ids):
                    if chunk_id in by_id:
                        result_chunk=dict(by_id[chunk_id])
                        distance=float(distances[index]) if index < len(distances) else 1.0
                        result_chunk["score"]=max(0.0,min(1.0,1.0-distance))
                        results.append(result_chunk)
                return results
            except Exception as exc:
                logger.warning("Vector search failed (%s); using local retrieval.", type(exc).__name__)
                pass
        if self.model:
            q = self.model.encode([query])[0]
            scored = [(float(cosine_similarity([q],[c["embedding"]])[0][0]), c) for c in searchable if "embedding" in c]
        else:
            corpus = [c["text"] for c in searchable] + [query]
            try:
                matrix = TfidfVectorizer(stop_words="english").fit_transform(corpus)
                sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
                scored = list(zip(sims, searchable))
            except ValueError:
                return []
        scored.sort(key=lambda x:x[0], reverse=True)
        results=[]
        for score,chunk in scored[:top_k]:
            if score > 0:
                result=dict(chunk)
                result["score"]=round(float(score),4)
                results.append(result)
        return results
retriever = Retriever()
