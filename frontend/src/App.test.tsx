import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import App from "./App";

function response(data: unknown, ok = true) {
  return { ok, json: async () => data };
}

describe("InsureGraph workspace", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({ status: "ok" });
      if (url.endsWith("/api/llm/status")) return response({
        provider: "gemini",
        configured: true,
        model: "gemini-3.5-flash-lite",
        status: "configured",
        usage: { requests: 2, prompt_tokens: 4, completion_tokens: 3, total_tokens: 7 }
      });
      if (url.endsWith("/api/documents/upload") && init?.method === "POST") {
        return response({ results: [{ filename: "blocked.zip", status: "FAILED", error_message: "Unsupported format." }] });
      }
      if (url.endsWith("/api/documents")) return response([
        { id: "doc-1", chunks: 4 },
        { id: "doc-2", chunks: 4 },
        { id: "doc-3", chunks: 4 }
      ]);
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/graph")) return response({
        nodes: [
          { id: "CLAIM:CLM-501", label: "CLM-501", type: "CLAIM" },
          { id: "POLICY:POL-501", label: "POL-501", type: "POLICY" },
          ...Array.from({ length: 5 }, (_, index) => ({
            id: `ENTITY:${index}`,
            label: `ENTITY-${index}`,
            type: "ENTITY"
          }))
        ],
        edges: [{
          source: "CLAIM:CLM-501",
          target: "POLICY:POL-501",
          asserted_source: "CLAIM:CLM-501",
          asserted_target: "POLICY:POL-501",
          relation: "LINKED_TO",
          provenance: "extracted",
          document_id: "claim-501",
          evidence_text: "Claim CLM-501 is linked to Policy POL-501.",
          start_char: 0,
          end_char: 42
        }]
      });
      if (url.endsWith("/api/evaluation/run") && init?.method === "POST") return response({
        metrics: {
          examples: 1,
          keyword_precision: 0.5,
          keyword_recall: 1,
          keyword_f1: 0.67,
          extraction_entity_f1: 1,
          relationship_f1: 1,
          retrieval_precision_at_k: 0.2,
          retrieval_recall_at_k: 1,
          mrr: 1,
          semantic_similarity: null,
          llm_judge_faithfulness: null,
          exact_match: null,
          metric_categories: {
            exact_keyword_matching: { status: "calculated", method: "Token overlap." },
            semantic_similarity: { status: "not_configured", method: "Embedding model unavailable." },
            llm_as_a_judge: { status: "not_configured", method: "No live judge configured." }
          }
        },
        results: [{
          question: "Is the claim linked to the policy?",
          answer: "Claim CLM-501 is linked to Policy POL-501.",
          dataset_version: "insurance-core@1.0.0",
          generation_mode: "local_extractive_provider_disabled",
          retrieved_chunks: 1,
          extraction: {
            entities: [{
              name: "CLM-501",
              type: "CLAIM",
              evidence: { text: "Claim CLM-501", source_document_id: "claim-501", source_chunk_id: "chunk-1" }
            }],
            relationships: [{
              source: "CLM-501",
              relation: "LINKED_TO",
              target: "POL-501",
              evidence: { text: "Claim CLM-501 is linked to Policy POL-501.", source_document_id: "claim-501" }
            }]
          },
          retrieved_sources: [{
            chunk_id: "chunk-1",
            document_id: "claim-501",
            filename: "claim.txt",
            chunk_index: 0,
            score: 0.9,
            evidence_preview: "Claim CLM-501 is linked to Policy POL-501."
          }]
        }]
      });
      return response({}, false);
    }));
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it("renders real backend metrics from authenticated workspace data", async () => {
    render(<App />);
    expect(await screen.findByText("12")).toBeTruthy();
    expect(screen.getByText("7")).toBeTruthy();
  });

  it("shows the selected Gemini provider settings", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /Settings/ }));
    expect(await screen.findByText("Gemini · configured")).toBeTruthy();
    expect(screen.getByText(/AI_PROVIDER=gemini, GEMINI_API_KEY and GEMINI_MODEL/)).toBeTruthy();
  });

  it("shows a readable per-file error without displaying undefined", async () => {
    render(<App />);
    const navButton = await screen.findByRole("button", { name: "Documents" });
    fireEvent.click(navButton);
    const input = document.querySelector('input[type="file"]');
    if (!input) throw new Error("Upload input was not rendered.");
    const file = new File(["bad archive"], "blocked.zip", { type: "application/zip" });
    fireEvent.change(input, { target: { files: [file] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload and index" }));
    await waitFor(() => expect(screen.getByText(/blocked\.zip: Unsupported format\./)).toBeTruthy());
    expect(document.body.textContent).not.toContain("undefined");
  });

  it("shows graph relationships with their evidence and provenance", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Knowledge Graph" }));
    expect(await screen.findByText("Claim CLM-501 is linked to Policy POL-501.")).toBeTruthy();
    expect(screen.getByText("Source-extracted")).toBeTruthy();
    expect(screen.getByText(/Source document: claim-501/)).toBeTruthy();
  });

  it("separates calculated metrics from unavailable semantics and renders extraction evidence", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Evaluation" }));
    fireEvent.click(screen.getByRole("button", { name: "Run golden dataset" }));
    expect(await screen.findByText("Embedding model unavailable.")).toBeTruthy();
    expect(screen.getAllByText("not configured").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Claim CLM-501 is linked to Policy POL-501.").length).toBeGreaterThan(1);
    expect(screen.getByText("Extracted facts and source evidence")).toBeTruthy();
    expect(screen.getByText(/chunk chunk-1/)).toBeTruthy();
  });
});
