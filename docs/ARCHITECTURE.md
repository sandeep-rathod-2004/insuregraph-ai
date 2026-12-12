# Architecture and concept map

## Request lifecycle
1. Upload endpoint validates size and file extension.
2. Ingestion adapter extracts text from the selected format.
3. Chunker splits text into overlapping passages.
4. Retriever indexes chunks with ChromaDB or local TF-IDF; Sentence Transformers can supply dense embeddings.
5. Extractor identifies structured entities and relationships; Pydantic response models define data contracts.
6. NetworkX graph stores document/entity nodes and links; BFS/DFS explores neighborhood. Optional Neo4j persists mentions.
7. RAG retrieves passages and answers with evidence; Gemini is the default provider and OpenAI is optional. Without credentials the system returns evidence excerpts and labels the mode.
8. Evaluator runs golden examples and calculates keyword precision/recall/F1. Judge score is advisory.

## DSA
- Hash maps: document lookup by ID and chunk lookup.
- Sets: deduplication and metric intersections.
- Arrays/lists: chunk collections and ranked results.
- Graph: nodes/edges and traversal with BFS/DFS.
- Complexity: graph traversal O(V+E); keyword set metrics expected O(n); TF-IDF similarity depends on corpus vocabulary and matrix sparsity.

## Evaluation definitions
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2PR / (P + R)
- Brier score = mean((probability - outcome)^2); not reported until calibrated confidence probabilities and labeled outcomes exist.

## Important boundaries
The included entity extractor is deliberately a baseline heuristic, not production-grade universal NER. The fallback answer is extractive, not a real LLM. LLM-as-a-Judge is subjective and must be calibrated against human labels. Graph co-occurrence edges are marked inferred and must not be interpreted as verified facts.
