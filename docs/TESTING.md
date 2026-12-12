# Testing checklist

1. Start API and open `/docs`.
2. Upload the supplied TXT sample.
3. Upload a PDF, DOCX, PPTX, XLSX, CSV, JSON and Markdown file.
4. Confirm each successful upload increments document/chunk/graph counts.
5. Ask a question whose answer is in the sample; verify source filenames appear.
6. Query graph with `CLM-12345`, then compare BFS and DFS.
7. Run evaluation with `golden_dataset.json` content.
8. Run workflow and inspect retrieve/generate/judge trace.
9. Delete a document and verify it is removed from the document list.
10. Run `pytest -q` from backend.

## Expected caveats
- Image OCR requires Tesseract binary installed separately.
- ChromaDB and Sentence Transformers may need first-run model/database setup.
- Neo4j persistence requires running Neo4j and configuring credentials.
- App state is in-memory except optional vector/graph persistence; restart clears document metadata and NetworkX graph. For production, persist metadata and graph state in durable storage.
