import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { StrictMode } from "react";
import App, { AssistantErrorBoundary, runWorkspaceRefreshTasks } from "./App";
import vercelConfig from "../vercel.json";

function response(data: unknown, ok = true, status = ok ? 200 : 500) {
  return { ok, status, json: async () => data };
}

function blobResponse(blob: Blob) {
  return { ok: true, status: 200, json: async () => ({}), blob: async () => blob };
}

function installEvaluationHistoryApi(
  historyHandler: (requestNumber: number) => ReturnType<typeof response> | Promise<ReturnType<typeof response>>,
) {
  const historyCalls: Array<{ url: string; init?: RequestInit }> = [];
  const evaluationCalls: Array<{ url: string; init?: RequestInit }> = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/api/health")) return response({
      status: "ok",
      auth_required: true,
      processing_ready: true,
      dependencies: { database: "available", broker: "not_required", worker: "not_required" }
    });
    if (url.endsWith("/api/llm/status")) return response({
      provider: "gemini",
      status: "configured",
      auth_required: true
    });
    if (url.endsWith("/api/documents")) return response([]);
    if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
    if (url.endsWith("/api/evaluation/metrics")) return response({});
    if (url.endsWith("/api/dashboard/activity")) return response([]);
    if (url.endsWith("/api/evaluation/golden")) {
      return response([{ id: "saved-example", question: "Test question" }]);
    }
    if (url.endsWith("/api/evaluation/history")) {
      historyCalls.push({ url, init });
      return historyHandler(historyCalls.length);
    }
    if (
      (url.endsWith("/api/evaluation/run") || url.endsWith("/api/evaluation/run-golden"))
      && init?.method === "POST"
    ) {
      evaluationCalls.push({ url, init });
      const optedIn = new Headers(init?.headers).get("X-Evaluation-Provider-Opt-In") === "true";
      return response({
        metrics: {
          precision: 0.75,
          recall: 0.5,
          f1: 0.6,
          provider_execution: {
            opted_in: optedIn,
            provider_configured: true,
            answer_generation_modes: [
              optedIn ? "mock_provider_answer" : "local_extractive_provider_disabled"
            ],
            structured_extraction_statuses: [
              optedIn ? "completed" : "skipped_opt_in_required_local_heuristic_used"
            ],
            llm_judge_status: optedIn ? "calculated" : "not_run"
          }
        },
        results: []
      });
    }
    return response({});
  }));
  return { historyCalls, evaluationCalls };
}

function stubObjectUrls() {
  const createObjectURL = vi.fn((_blob: Blob) => "blob:document-file");
  const revokeObjectURL = vi.fn((_url: string) => undefined);
  const TestURL = class extends URL {};
  Object.assign(TestURL, { createObjectURL, revokeObjectURL });
  vi.stubGlobal("URL", TestURL);
  return { createObjectURL, revokeObjectURL };
}

function installDocumentApi(
  documents: unknown[],
  fileHandler: (init?: RequestInit) => Promise<unknown>,
) {
  const fileCalls: Array<{ url: string; init?: RequestInit }> = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/api/health")) return response({
      status: "ok",
      auth_required: true,
      processing_ready: true
    });
    if (url.endsWith("/api/llm/status")) return response({
      provider: "gemini",
      status: "configured",
      auth_required: true
    });
    if (url.endsWith("/api/documents")) return response(documents);
    if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
    if (url.endsWith("/api/evaluation/metrics")) return response({});
    if (url.endsWith("/api/evaluation/history")) return response([]);
    if (url.endsWith("/api/evaluation/golden")) return response([]);
    if (url.endsWith("/api/documents/doc-pdf/file") || url.endsWith("/api/documents/doc-text/file")) {
      fileCalls.push({ url, init });
      return fileHandler(init);
    }
    return response({});
  }));
  return fileCalls;
}

function workspaceDocuments() {
  return [
    { id: "doc-1", filename: "policy-1.pdf", chunks: 4, status: "COMPLETED" },
    { id: "doc-2", filename: "policy-2.pdf", chunks: 4, status: "COMPLETED" },
    { id: "doc-3", filename: "policy-3.pdf", chunks: 4, status: "COMPLETED" }
  ];
}

function workspaceGraph() {
  return {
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
  };
}

function overviewDocuments() {
  return [
    { id: "overview-1", filename: "one.pdf", chunks: 13, status: "COMPLETED" },
    { id: "overview-2", filename: "two.pdf", chunks: 12, status: "COMPLETED" },
    { id: "overview-3", filename: "three.pdf", chunks: 14, status: "COMPLETED" },
    { id: "overview-4", filename: "four.pdf", chunks: 12, status: "COMPLETED" }
  ];
}

function overviewGraph(nodeCount: number) {
  return {
    nodes: Array.from({ length: nodeCount }, (_, index) => ({
      id: `OVERVIEW:${index}`,
      label: `Overview ${index}`,
      type: "ENTITY"
    })),
    edges: []
  };
}

function dashboardMetricValue(label: string): string | null {
  const card = Array.from(document.querySelectorAll(".metric-card"))
    .find((item) => item.querySelector("span")?.textContent === label);
  return card?.querySelector("strong")?.textContent || null;
}

describe("InsureGraph workspace", () => {
  beforeEach(() => {
    sessionStorage.clear();
    sessionStorage.setItem("insuregraph.access_token", "test-session-token");
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({
        status: "ok",
        auth_required: true,
        processing_ready: true,
        dependencies: { database: "available", broker: "not_required", worker: "not_required" }
      });
      if (url.endsWith("/api/llm/status")) return response({
        provider: "gemini",
        auth_required: true,
        configured: true,
        model: "gemini-3.5-flash-lite",
        status: "configured",
        usage: { requests: 2, prompt_tokens: 4, completion_tokens: 3, total_tokens: 7 }
      });
      if (url.endsWith("/api/settings")) return response({
        email: "test@example.test",
        preferences: {
          default_answer_mode: "auto",
          default_top_k: 5,
          default_min_score: 0,
        },
      });
      if (url.endsWith("/api/documents/upload") && init?.method === "POST") {
        return response({ results: [{ filename: "blocked.zip", status: "FAILED", error_message: "Unsupported format." }] });
      }
      if (url.endsWith("/api/documents")) return response(workspaceDocuments());
      if (url.endsWith("/api/dashboard/activity")) return response([]);
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/evaluation/history")) return response([]);
      if (url.endsWith("/api/evaluation/golden")) return response([]);
      if (url.endsWith("/api/workflow/history")) return response([]);
      if (url.endsWith("/api/graph")) return response(workspaceGraph());
      if (url.endsWith("/api/evaluation/run") && init?.method === "POST") return response({
        metrics: {
          examples: 1,
          keyword_precision: 0.5,
          keyword_recall: 1,
          keyword_f1: 0.67,
          extraction_entity_f1: 1,
          relationship_f1: 1,
          retrieval_precision_at_k: 0,
          retrieval_recall_at_k: Number.POSITIVE_INFINITY,
          mrr: 1,
          semantic_similarity: null,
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
    vi.useRealTimers();
    sessionStorage.clear();
    window.history.replaceState({}, "", "/");
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("renders real backend metrics from authenticated workspace data", async () => {
    render(<App />);
    expect(await screen.findByText("12")).toBeTruthy();
    expect(screen.getByText("7")).toBeTruthy();
    expect(dashboardMetricValue("Documents")).toBe("3");
    expect(dashboardMetricValue("Indexed chunks")).toBe("12");
    expect(dashboardMetricValue("Graph entities")).toBe("7");
    expect(dashboardMetricValue("Graph relationships")).toBe("1");
    expect(dashboardMetricValue("Evaluation examples")).toBe("—");
    expect(dashboardMetricValue("Evaluations in recent activity")).toBe("0");
    expect(dashboardMetricValue("Latest lexical F1")).toBe("—");
    expect(screen.getByRole("region", { name: "Document intelligence pipeline" })).toBeTruthy();
    const requestUrls = vi.mocked(fetch).mock.calls.map(([input]) => String(input));
    expect(requestUrls.filter((url) => url.endsWith("/api/health"))).toHaveLength(1);
    expect(requestUrls.filter((url) => url.endsWith("/api/llm/status"))).toHaveLength(1);
  });

  it("renders real dashboard document counts and recent activity", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({
        status: "ok",
        auth_required: true,
        processing_ready: true,
      });
      if (url.endsWith("/api/llm/status")) {
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/documents")) {
        return response([
          { id: "doc-completed", filename: "completed.txt", chunks: 2, status: "COMPLETED" },
          { id: "doc-pending", filename: "pending.txt", chunks: 0, status: "PROCESSING" },
          { id: "doc-failed", filename: "failed.txt", chunks: 0, status: "FAILED" },
        ]);
      }
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({ examples: 2 });
      if (url.endsWith("/api/dashboard/activity")) {
        return response([{
          id: "activity-1",
          type: "document",
          title: "completed.txt",
          status: "COMPLETED",
          created_at: "2026-01-01T00:00:00Z",
        }]);
      }
      if (url.endsWith("/api/evaluation/history")) return response([]);
      if (url.endsWith("/api/evaluation/golden")) return response([]);
      return response({});
    }));

    render(<App />);
    expect(await screen.findByText("Processed documents")).toBeTruthy();
    expect(dashboardMetricValue("Processed documents")).toBe("1");
    expect(dashboardMetricValue("Pending documents")).toBe("1");
    expect(dashboardMetricValue("Failed documents")).toBe("1");
    expect(await screen.findByText("completed.txt")).toBeTruthy();
    expect(screen.getByText("COMPLETED")).toBeTruthy();
  });

  it("counts graph entities and relationships separately from document mentions", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) return response({ provider: "gemini", status: "configured", auth_required: true });
      if (url.endsWith("/api/documents")) return response([]);
      if (url.endsWith("/api/graph")) return response({
        nodes: [
          { id: "document:doc-1", label: "policy.pdf", type: "DOCUMENT" },
          { id: "POLICY:POL-1", label: "POL-1", type: "POLICY" },
          { id: "INSURER:Example", label: "Example", type: "INSURER" }
        ],
        edges: [
          { source: "document:doc-1", target: "POLICY:POL-1", relation: "MENTIONS" },
          { source: "POLICY:POL-1", target: "INSURER:Example", relation: "ISSUED_BY" }
        ]
      });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/evaluation/history")) return response([]);
      return response([]);
    }));

    render(<App />);
    await waitFor(() => {
      expect(dashboardMetricValue("Graph entities")).toBe("2");
      expect(dashboardMetricValue("Graph relationships")).toBe("1");
    });
    expect(screen.getByText("2 entities · 1 relationships")).toBeTruthy();
  });

  it("keeps loaded Overview counts when the delayed health response arrives afterward", async () => {
    let resolveHealth!: (value: ReturnType<typeof response>) => void;
    const pendingHealth = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveHealth = resolve;
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return pendingHealth;
      if (url.endsWith("/api/llm/status")) {
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/documents")) return response(overviewDocuments());
      if (url.endsWith("/api/graph")) return response(overviewGraph(5));
      if (url.endsWith("/api/evaluation/metrics")) return response({ examples: 2 });
      return response({});
    }));

    render(<App />);
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeTruthy();
    await waitFor(() => {
      expect(dashboardMetricValue("Documents")).toBe("4");
      expect(dashboardMetricValue("Indexed chunks")).toBe("51");
      expect(dashboardMetricValue("Graph entities")).toBe("5");
    });

    await act(async () => {
      resolveHealth(response({ status: "ok", auth_required: true, processing_ready: true }));
    });

    expect(dashboardMetricValue("Documents")).toBe("4");
    expect(dashboardMetricValue("Indexed chunks")).toBe("51");
    expect(dashboardMetricValue("Graph entities")).toBe("5");
    expect(dashboardMetricValue("Evaluation examples")).toBe("2");
  });

  it("applies document and graph counts when health finishes before dashboard data", async () => {
    let resolveDocuments!: (value: ReturnType<typeof response>) => void;
    let resolveGraph!: (value: ReturnType<typeof response>) => void;
    const pendingDocuments = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveDocuments = resolve;
    });
    const pendingGraph = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveGraph = resolve;
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) {
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/documents")) return pendingDocuments;
      if (url.endsWith("/api/graph")) return pendingGraph;
      if (url.endsWith("/api/evaluation/metrics")) return response({ examples: 3 });
      return response({});
    }));

    render(<App />);
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeTruthy();
    expect(await screen.findByText("Backend connected")).toBeTruthy();
    expect(dashboardMetricValue("Documents")).toBe("0");
    expect(dashboardMetricValue("Indexed chunks")).toBe("0");
    expect(dashboardMetricValue("Graph entities")).toBe("0");

    await act(async () => {
      resolveDocuments(response(overviewDocuments()));
      resolveGraph(response(overviewGraph(5)));
    });

    await waitFor(() => {
      expect(dashboardMetricValue("Documents")).toBe("4");
      expect(dashboardMetricValue("Indexed chunks")).toBe("51");
      expect(dashboardMetricValue("Graph entities")).toBe("5");
    });
    expect(dashboardMetricValue("Evaluation examples")).toBe("3");
  });

  it("filters documents and retries a failed retained source with refreshed status", async () => {
    let documentListCalls = 0;
    const retryCalls: string[] = [];
    const failedDocument = {
      id: "doc-failed",
      filename: "broken-policy.pdf",
      chunks: 0,
      entities: 0,
      status: "FAILED",
      error: { error_message: "Parser failed." }
    };
    const queuedDocument = { ...failedDocument, status: "QUEUED", error: null };
    const healthyDocument = {
      id: "doc-ready",
      filename: "healthy-policy.pdf",
      chunks: 3,
      entities: 2,
      status: "COMPLETED"
    };
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) return response({ provider: "gemini", status: "configured", auth_required: true });
      if (url.endsWith("/api/documents") && init?.method !== "POST") {
        documentListCalls += 1;
        return response(documentListCalls === 1 ? [failedDocument, healthyDocument] : [queuedDocument, healthyDocument]);
      }
      if (url.endsWith("/api/documents/doc-failed/retry") && init?.method === "POST") {
        retryCalls.push(url);
        return response(queuedDocument);
      }
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/evaluation/history")) return response([]);
      if (url.endsWith("/api/dashboard/activity")) return response([]);
      return response({});
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Documents" }));
    fireEvent.change(screen.getByRole("searchbox", { name: "Search documents" }), {
      target: { value: "broken" }
    });
    expect(screen.getByText("broken-policy.pdf")).toBeTruthy();
    expect(screen.queryByText("healthy-policy.pdf")).toBeNull();
    fireEvent.change(screen.getByRole("combobox", { name: "Filter documents by status" }), {
      target: { value: "FAILED" }
    });
    fireEvent.click(screen.getByRole("button", { name: /^Retry$/ }));

    expect(await screen.findByText("Retry queued for broken-policy.pdf.")).toBeTruthy();
    expect(retryCalls).toHaveLength(1);
    expect(documentListCalls).toBe(2);
    fireEvent.change(screen.getByRole("combobox", { name: "Filter documents by status" }), {
      target: { value: "all" }
    });
    expect(document.querySelector(".status-badge.queued")?.textContent).toBe("QUEUED");
  });

  it("confirms document deletion and reports visible success", async () => {
    vi.spyOn(window, "confirm").mockReturnValue(true);
    let deleteCalls = 0;
    let documentCalls = 0;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) return response({ provider: "gemini", status: "configured", auth_required: true });
      if (/\/api\/documents\/[^/]+$/.test(url) && init?.method === "DELETE") {
        deleteCalls += 1;
        return response({ deleted: true });
      }
      if (url.endsWith("/api/documents")) {
        documentCalls += 1;
        return response(documentCalls === 1
          ? [{ id: "doc-delete", filename: "delete-me.pdf", chunks: 2, entities: 1, status: "COMPLETED" }]
          : []);
      }
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/evaluation/history")) return response([]);
      if (url.endsWith("/api/evaluation/golden")) return response([]);
      if (url.endsWith("/api/dashboard/activity")) return response([]);
      return response({});
    }));
    vi.stubGlobal("confirm", vi.fn(() => true));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Documents" }));
    fireEvent.click(await screen.findByRole("button", { name: "Delete delete-me.pdf" }));
    expect(await screen.findByText("delete-me.pdf deleted.", {}, { timeout: 3000 })).toBeTruthy();
    expect(deleteCalls).toBe(1);
  });

  it("keeps Overview counts stable when Refresh runs health and dashboard requests concurrently", async () => {
    let healthCalls = 0;
    let documentCalls = 0;
    let graphCalls = 0;
    let resolveRefreshHealth!: (value: ReturnType<typeof response>) => void;
    let resolveRefreshDocuments!: (value: ReturnType<typeof response>) => void;
    let resolveRefreshGraph!: (value: ReturnType<typeof response>) => void;
    const pendingHealth = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveRefreshHealth = resolve;
    });
    const pendingDocuments = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveRefreshDocuments = resolve;
    });
    const pendingGraph = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveRefreshGraph = resolve;
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        return healthCalls === 1
          ? response({ status: "ok", auth_required: true })
          : pendingHealth;
      }
      if (url.endsWith("/api/llm/status")) {
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/documents")) {
        documentCalls += 1;
        return documentCalls === 1 ? response(overviewDocuments()) : pendingDocuments;
      }
      if (url.endsWith("/api/graph")) {
        graphCalls += 1;
        return graphCalls === 1 ? response(overviewGraph(5)) : pendingGraph;
      }
      if (url.endsWith("/api/evaluation/metrics")) return response({ examples: 1 });
      return response({});
    }));

    render(<App />);
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeTruthy();
    await waitFor(() => {
      expect(dashboardMetricValue("Documents")).toBe("4");
      expect(dashboardMetricValue("Indexed chunks")).toBe("51");
      expect(dashboardMetricValue("Graph entities")).toBe("5");
    });

    fireEvent.click(screen.getByRole("button", { name: "Refresh workspace" }));
    await waitFor(() => {
      expect(healthCalls).toBe(2);
      expect(documentCalls).toBe(2);
      expect(graphCalls).toBe(2);
    });
    expect(dashboardMetricValue("Documents")).toBe("4");
    expect(dashboardMetricValue("Indexed chunks")).toBe("51");
    expect(dashboardMetricValue("Graph entities")).toBe("5");

    await act(async () => {
      resolveRefreshDocuments(response(overviewDocuments().slice(0, 2)));
      resolveRefreshGraph(response(overviewGraph(3)));
    });
    await waitFor(() => {
      expect(dashboardMetricValue("Documents")).toBe("2");
      expect(dashboardMetricValue("Indexed chunks")).toBe("25");
      expect(dashboardMetricValue("Graph entities")).toBe("3");
    });

    await act(async () => {
      resolveRefreshHealth(response({ status: "ok", auth_required: true, processing_ready: true }));
    });
    expect(dashboardMetricValue("Documents")).toBe("2");
    expect(dashboardMetricValue("Indexed chunks")).toBe("25");
    expect(dashboardMetricValue("Graph entities")).toBe("3");
  });

  it("shows zero domain counts for empty documents and graph while keeping evaluation unrun", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) {
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/documents")) return response([]);
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) {
        return response({ message: "Run an evaluation dataset to calculate metrics." });
      }
      return response({});
    }));

    render(<App />);
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeTruthy();
    expect(dashboardMetricValue("Documents")).toBe("0");
    expect(dashboardMetricValue("Indexed chunks")).toBe("0");
    expect(dashboardMetricValue("Graph entities")).toBe("0");
    expect(dashboardMetricValue("Evaluation examples")).toBe("—");

    fireEvent.click(screen.getByRole("button", { name: "Documents" }));
    expect(await screen.findByText("No documents indexed yet.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Knowledge Graph" }));
    expect(await screen.findByText("Upload and process documents to build the graph.")).toBeTruthy();
  });

  it("loads an authenticated PDF preview and exposes the original download", async () => {
    let resolveFile!: (value: unknown) => void;
    const pendingFile = new Promise<unknown>((resolve) => {
      resolveFile = resolve;
    });
    const fileCalls = installDocumentApi([{
      id: "doc-pdf",
      filename: "3rd sem result (1).pdf",
      status: "COMPLETED",
      characters: 30,
      chunks: 2,
      entities: 1
    }], () => pendingFile);
    const { createObjectURL } = stubObjectUrls();

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Documents" }));
    fireEvent.click(await screen.findByRole("button", { name: "Preview 3rd sem result (1).pdf" }));

    expect(await screen.findByText("Loading document preview…")).toBeTruthy();
    await act(async () => {
      resolveFile(blobResponse(new Blob(["%PDF-1.7"], { type: "application/pdf" })));
    });

    expect(await screen.findByTitle("PDF preview: 3rd sem result (1).pdf")).toBeTruthy();
    expect(createObjectURL).toHaveBeenCalledOnce();
    expect(screen.getByRole("link", { name: "Download original" }).getAttribute("download"))
      .toBe("3rd sem result (1).pdf");
    expect(new Headers(fileCalls[0].init?.headers).get("Authorization"))
      .toBe("Bearer test-session-token");
  });

  it("downloads non-PDF source files with the original filename", async () => {
    const fileCalls = installDocumentApi([{
      id: "doc-text",
      filename: "notes.txt",
      status: "COMPLETED",
      chunks: 1
    }], async () => blobResponse(new Blob(["Original notes"], { type: "text/plain" })));
    stubObjectUrls();
    let downloadName = "";
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
      downloadName = this.download;
    });

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Documents" }));
    fireEvent.click(await screen.findByRole("button", { name: "Download notes.txt" }));

    await waitFor(() => expect(downloadName).toBe("notes.txt"));
    expect(fileCalls).toHaveLength(1);
    expect(new Headers(fileCalls[0].init?.headers).get("Authorization"))
      .toBe("Bearer test-session-token");
  });

  it("shows a clear empty-file state for a PDF with no content", async () => {
    installDocumentApi([{
      id: "doc-pdf",
      filename: "empty.pdf",
      status: "COMPLETED"
    }], async () => blobResponse(new Blob([], { type: "application/pdf" })));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Documents" }));
    fireEvent.click(await screen.findByRole("button", { name: "Preview empty.pdf" }));

    expect(await screen.findByText("This document has no file content to preview.")).toBeTruthy();
  });

  it("shows file API errors and lets the user retry a PDF preview", async () => {
    let fileAttempt = 0;
    installDocumentApi([{
      id: "doc-pdf",
      filename: "policy.pdf",
      status: "COMPLETED"
    }], async () => {
      fileAttempt += 1;
      return fileAttempt === 1
        ? response({ detail: "The original document file is unavailable." }, false, 410)
        : blobResponse(new Blob(["%PDF-1.7"], { type: "application/pdf" }));
    });
    stubObjectUrls();

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Documents" }));
    fireEvent.click(await screen.findByRole("button", { name: "Preview policy.pdf" }));

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("The original document file is unavailable.");
    fireEvent.click(screen.getByRole("button", { name: "Retry preview" }));

    expect(await screen.findByTitle("PDF preview: policy.pdf")).toBeTruthy();
    expect(fileAttempt).toBe(2);
  });

  it("shows the selected Gemini provider settings", async () => {
    render(<App />);
    await screen.findByRole("heading", { name: "Overview" });
    fireEvent.click(screen.getByRole("button", { name: /Settings/ }));
    expect(await screen.findByText("Gemini · configured")).toBeTruthy();
    expect(screen.getByText(/AI_PROVIDER=gemini, GEMINI_API_KEY and GEMINI_MODEL/)).toBeTruthy();
  });

  it("shows provider credential validation feedback", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true, processing_ready: true });
      if (url.endsWith("/api/llm/status")) return response({ provider: "gemini", status: "configured", auth_required: true });
      if (url.endsWith("/api/llm/validate") && init?.method === "POST") {
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/settings")) return response({
        email: "test@example.test",
        preferences: { default_answer_mode: "auto", default_top_k: 5, default_min_score: 0 },
      });
      if (url.endsWith("/api/documents")) return response([]);
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/evaluation/history")) return response([]);
      if (url.endsWith("/api/evaluation/golden")) return response([]);
      if (url.endsWith("/api/workflow/history")) return response([]);
      return response({});
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Settings" }));
    fireEvent.click(await screen.findByRole("button", { name: "Validate credentials" }));
    expect(await screen.findByText("Provider credentials validated.")).toBeTruthy();
  });

  it("shows a clear empty workflow history state", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Workflow" }));
    expect(await screen.findByText("No workflow runs yet.")).toBeTruthy();
  });

  it("loads and saves user settings and displays workflow history", async () => {
    let settingsPatch = 0;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        return response({ status: "ok", auth_required: true, processing_ready: true });
      }
      if (url.endsWith("/api/llm/status")) {
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/settings")) {
        if (init?.method === "PATCH") {
          settingsPatch += 1;
          return response({
            email: "updated@example.test",
            preferences: {
              default_answer_mode: "documents",
              default_top_k: 8,
              default_min_score: 0.25,
            },
          });
        }
        return response({
          email: "test@example.test",
          preferences: {
            default_answer_mode: "auto",
            default_top_k: 5,
            default_min_score: 0,
          },
        });
      }
      if (url.endsWith("/api/workflow/history")) {
        return response([{
          id: "workflow-1",
          question: "What is the claim status?",
          status: "COMPLETED",
          trace: [{ stage: "retrieve", status: "completed" }],
          result: {},
          created_at: "2026-01-01T00:00:00Z",
        }]);
      }
      if (url.endsWith("/api/documents")) return response([]);
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/evaluation/history")) return response([]);
      if (url.endsWith("/api/evaluation/golden")) return response([]);
      return response({});
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Settings" }));
    const emailInput = await screen.findByLabelText("Account email");
    await waitFor(() => expect((emailInput as HTMLInputElement).value).toBe("test@example.test"));
    fireEvent.change(emailInput, { target: { value: "updated@example.test" } });
    fireEvent.change(screen.getByLabelText("Default answer mode"), {
      target: { value: "documents" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save settings" }));
    await waitFor(() => expect(settingsPatch).toBe(1));
    expect(screen.getByText("Settings saved.")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Workflow" }));
    expect(await screen.findByText("What is the claim status?")).toBeTruthy();
    expect(screen.getByText("COMPLETED")).toBeTruthy();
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

  it("renders an accessible, filterable graph with selectable node and relationship evidence", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Knowledge Graph" }));

    const graph = await screen.findByRole("group", { name: "Interactive graph visualization" });
    expect(screen.getByRole("button", { name: "Inspect CLAIM CLM-501" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Inspect relationship: CLM-501 LINKED_TO POL-501" })).toBeTruthy();
    expect(graph.querySelector(".graph-edge-hit")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Inspect CLAIM CLM-501" }));
    expect(screen.getByText("ENTITY · CLAIM")).toBeTruthy();
    expect(screen.getByText(/1 connected relationship/)).toBeTruthy();
    expect(screen.getAllByText("Claim CLM-501 is linked to Policy POL-501.").length).toBeGreaterThanOrEqual(2);

    fireEvent.click(screen.getByRole("button", { name: "Inspect relationship: CLM-501 LINKED_TO POL-501" }));
    expect(screen.getByText("CLM-501 → POL-501")).toBeTruthy();

    const originalViewBox = graph.getAttribute("viewBox");
    fireEvent.click(screen.getByRole("button", { name: "Zoom in" }));
    expect(graph.getAttribute("viewBox")).not.toBe(originalViewBox);

    vi.spyOn(graph, "getBoundingClientRect").mockReturnValue({
      x: 0, y: 0, left: 0, top: 0, right: 1000, bottom: 560,
      width: 1000, height: 560, toJSON: () => ({})
    } as DOMRect);
    const graphBackground = graph.querySelector(".graph-canvas-background");
    if (!graphBackground) throw new Error("Graph background was not rendered.");
    const zoomedViewBox = graph.getAttribute("viewBox");
    fireEvent.pointerDown(graphBackground, { clientX: 500, clientY: 280 });
    fireEvent.pointerMove(graph, { clientX: 550, clientY: 310 });
    expect(graph.getAttribute("viewBox")).not.toBe(zoomedViewBox);
    fireEvent.pointerUp(graph);

    fireEvent.change(screen.getByRole("searchbox", { name: "Filter graph nodes" }), {
      target: { value: "POL-501" }
    });
    expect(screen.getByRole("button", { name: "Inspect POLICY POL-501" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Inspect CLAIM CLM-501" })).toBeTruthy();
  });

  it("shows the initial graph before any traversal has been run", async () => {
    let queryCount = 0;
    const originalFetch = vi.mocked(fetch);
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith("/api/graph/query")) queryCount += 1;
      return originalFetch(input, init);
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Knowledge Graph" }));

    expect(await screen.findByRole("button", { name: "Explore ENTITY-0" })).toBeTruthy();
    expect(screen.getByText("Claim CLM-501 is linked to Policy POL-501.")).toBeTruthy();
    expect(queryCount).toBe(0);
  });

  it("uses an accessible entity button to populate and query the graph explorer", async () => {
    let queryBody: unknown;
    const originalFetch = vi.mocked(fetch);
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith("/api/graph/query")) {
        queryBody = JSON.parse(String(init?.body));
        return response({
          nodes: [{ id: "CLAIM:CLM-501", label: "CLM-501", type: "CLAIM" }],
          edges: []
        });
      }
      return originalFetch(input, init);
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Knowledge Graph" }));
    fireEvent.click(await screen.findByRole("button", { name: "Explore CLM-501" }));

    await waitFor(() => expect(queryBody).toEqual({
      entity: "CLM-501",
      depth: 3,
      algorithm: "bfs"
    }));
    expect((screen.getByRole("textbox", { name: "Search an entity" }) as HTMLInputElement).value).toBe("CLM-501");
  });

  it("sends the Explore payload and renders only returned traversal nodes and edges", async () => {
    let queryBody: unknown;
    const originalFetch = vi.mocked(fetch);
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith("/api/graph/query")) {
        queryBody = JSON.parse(String(init?.body));
        return response({
          nodes: [
            { id: "ENTITY:QUERY-ROOT", label: "Query root", type: "ENTITY" },
            { id: "POLICY:QUERY-RELATED", label: "Query related", type: "POLICY" }
          ],
          edges: [{
            source: "ENTITY:QUERY-ROOT",
            target: "POLICY:QUERY-RELATED",
            asserted_source: "ENTITY:QUERY-ROOT",
            asserted_target: "POLICY:QUERY-RELATED",
            relation: "LINKED_TO",
            provenance: "extracted",
            evidence_text: "Returned traversal evidence."
          }]
        });
      }
      return originalFetch(input, init);
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Knowledge Graph" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Search an entity" }), {
      target: { value: "Query root" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Explore" }));

    expect(await screen.findByRole("button", { name: "Explore Query related" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Explore Query root" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Explore ENTITY-0" })).toBeNull();
    expect(screen.getByText("Returned traversal evidence.")).toBeTruthy();
    expect(queryBody).toEqual({ entity: "Query root", depth: 3, algorithm: "bfs" });
  });

  it("keeps the previous traversal visible while updating and replaces it on success", async () => {
    let queryCount = 0;
    let resolveUpdate: (value: ReturnType<typeof response>) => void = () => {};
    const pendingUpdate = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveUpdate = resolve;
    });
    const originalFetch = vi.mocked(fetch);
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith("/api/graph/query")) {
        queryCount += 1;
        if (queryCount === 1) {
          return Promise.resolve(response({
            nodes: [
              { id: "document:prior", label: "prior-source.pdf", type: "DOCUMENT" },
              { id: "ENTITY:prior", label: "Prior entity", type: "ENTITY" }
            ],
            edges: [{
              source: "document:prior",
              target: "ENTITY:prior",
              relation: "MENTIONS",
              evidence_text: "Prior traversal evidence."
            }]
          }));
        }
        return pendingUpdate;
      }
      return originalFetch(input, init);
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Knowledge Graph" }));
    expect(await screen.findByRole("button", { name: "Explore ENTITY-0" })).toBeTruthy();

    fireEvent.change(screen.getByRole("textbox", { name: "Search an entity" }), {
      target: { value: "Prior entity" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Explore" }));
    expect(await screen.findByRole("heading", { name: "Document Mentions" })).toBeTruthy();
    expect(screen.getByText("Prior traversal evidence.")).toBeTruthy();

    fireEvent.change(screen.getByRole("textbox", { name: "Search an entity" }), {
      target: { value: "Next entity" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Explore" }));

    expect(screen.getByText("Updating results…")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Explore Prior entity" })).toBeTruthy();
    expect(screen.getByText("Prior traversal evidence.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Explore ENTITY-0" })).toBeNull();

    await act(async () => {
      resolveUpdate(response({
        nodes: [{ id: "ENTITY:next", label: "Next entity", type: "ENTITY" }],
        edges: []
      }));
      await pendingUpdate;
    });

    expect(await screen.findByRole("button", { name: "Explore Next entity" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Explore Prior entity" })).toBeNull();
    expect(screen.queryByText("Prior traversal evidence.")).toBeNull();
    expect(screen.queryByText("prior-source.pdf")).toBeNull();
  });

  it("preserves the previous traversal and shows an error when an update fails", async () => {
    let queryCount = 0;
    const originalFetch = vi.mocked(fetch);
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith("/api/graph/query")) {
        queryCount += 1;
        if (queryCount === 1) {
          return response({
            nodes: [
              { id: "ENTITY:stable", label: "Stable entity", type: "ENTITY" },
              { id: "POLICY:stable", label: "Stable policy", type: "POLICY" }
            ],
            edges: [{
              source: "ENTITY:stable",
              target: "POLICY:stable",
              relation: "LINKED_TO",
              evidence_text: "Previous result evidence."
            }]
          });
        }
        return response({ detail: "Graph query service unavailable." }, false, 503);
      }
      return originalFetch(input, init);
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Knowledge Graph" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Search an entity" }), {
      target: { value: "Stable entity" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Explore" }));
    expect(await screen.findByText("Previous result evidence.")).toBeTruthy();

    fireEvent.change(screen.getByRole("textbox", { name: "Search an entity" }), {
      target: { value: "Unavailable entity" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Explore" }));

    expect((await screen.findByRole("alert")).textContent).toContain("Graph query service unavailable.");
    expect(screen.getByRole("button", { name: "Explore Stable entity" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Explore Stable policy" })).toBeTruthy();
    expect(screen.getByText("Previous result evidence.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Explore ENTITY-0" })).toBeNull();
  });

  it("shows a MENTIONS-only traversal in Document Mentions, not Identified relationships", async () => {
    const originalFetch = vi.mocked(fetch);
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith("/api/graph/query")) {
        return response({
          nodes: [
            { id: "document:doc-mention", label: "source-report.pdf", type: "DOCUMENT" },
            { id: "UNIVERSITY:EXAMPLE", label: "Example University", type: "UNIVERSITY" }
          ],
          edges: [{
            source: "document:doc-mention",
            target: "UNIVERSITY:EXAMPLE",
            relation: "MENTIONS",
            document_id: "doc-mention",
            evidence_text: "The report names Example University."
          }]
        });
      }
      return originalFetch(input, init);
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Knowledge Graph" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Search an entity" }), {
      target: { value: "Example University" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Explore" }));

    const mentionsHeading = await screen.findByRole("heading", { name: "Document Mentions" });
    const mentionsSection = mentionsHeading.closest("section");
    expect(mentionsSection?.textContent).toContain("source-report.pdf");
    expect(mentionsSection?.textContent).toContain("Example University");
    expect(mentionsSection?.textContent).toContain("The report names Example University.");
    expect(mentionsSection?.textContent).toContain("not asserted or inferred relationships");
    expect(screen.queryByRole("heading", { name: "Identified relationships" })).toBeNull();
    expect(screen.queryByText("Source-extracted")).toBeNull();
  });

  it("keeps document mentions separate from extracted and inferred traversal relationships", async () => {
    const originalFetch = vi.mocked(fetch);
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith("/api/graph/query")) {
        return response({
          nodes: [
            { id: "document:doc-mixed", label: "mixed-source.pdf", type: "DOCUMENT" },
            { id: "ENTITY:ROOT", label: "Root entity", type: "ENTITY" },
            { id: "POLICY:RELATED", label: "Related policy", type: "POLICY" },
            { id: "ENTITY:COOCCURRING", label: "Co-occurring entity", type: "ENTITY" }
          ],
          edges: [
            {
              source: "document:doc-mixed",
              target: "ENTITY:ROOT",
              relation: "MENTIONS",
              document_id: "doc-mixed",
              evidence_text: "Source mention evidence."
            },
            {
              source: "ENTITY:ROOT",
              target: "POLICY:RELATED",
              relation: "LINKED_TO",
              provenance: "extracted",
              evidence_text: "Extracted relationship evidence."
            },
            {
              source: "ENTITY:ROOT",
              target: "ENTITY:COOCCURRING",
              relation: "CO_OCCURS",
              provenance: "inferred",
              inferred: true,
              document_id: "doc-mixed"
            }
          ]
        });
      }
      return originalFetch(input, init);
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Knowledge Graph" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Search an entity" }), {
      target: { value: "Root entity" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Explore" }));

    const mentionsSection = (await screen.findByRole("heading", { name: "Document Mentions" })).closest("section");
    const relationshipsSection = screen.getByRole("heading", { name: "Identified relationships" }).closest("section");
    expect(mentionsSection?.textContent).toContain("mixed-source.pdf");
    expect(mentionsSection?.textContent).toContain("Source mention evidence.");
    expect(mentionsSection?.textContent).not.toContain("LINKED_TO");
    expect(relationshipsSection?.textContent).toContain("Extracted relationship evidence.");
    expect(relationshipsSection?.textContent).toContain("Source-extracted");
    expect(relationshipsSection?.textContent).toContain("Inferred co-occurrence");
    expect(relationshipsSection?.textContent).not.toContain("Source mention evidence.");
  });

  it("shows an empty state when an Explore traversal returns no edges", async () => {
    const originalFetch = vi.mocked(fetch);
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith("/api/graph/query")) {
        return response({ nodes: [], edges: [], message: "No matching entity found." });
      }
      return originalFetch(input, init);
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Knowledge Graph" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Search an entity" }), {
      target: { value: "Unknown entity" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Explore" }));

    expect(await screen.findByRole("heading", { name: "No traversal edges found" })).toBeTruthy();
    expect(screen.getByText("No matching entity found.")).toBeTruthy();
  });

  it("shows validation for a blank graph search without making an API request", async () => {
    const originalFetch = vi.mocked(fetch);
    const graphQueryRequests: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith("/api/graph/query")) {
        graphQueryRequests.push(String(init?.method));
        return response({ nodes: [], edges: [] });
      }
      return originalFetch(input, init);
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Knowledge Graph" }));
    fireEvent.click(screen.getByRole("button", { name: "Explore" }));

    expect((await screen.findByRole("alert")).textContent).toContain("Enter an entity name to explore.");
    expect(graphQueryRequests).toHaveLength(0);
  });

  it("disables graph controls while querying and displays API errors", async () => {
    let resolveQuery: (value: ReturnType<typeof response>) => void = () => {};
    const pendingQuery = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveQuery = resolve;
    });
    const originalFetch = vi.mocked(fetch);
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith("/api/graph/query")) return pendingQuery;
      return originalFetch(input, init);
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Knowledge Graph" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Search an entity" }), {
      target: { value: "CLM-501" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Explore" }));

    const exploringButton = screen.getByRole("button", { name: "Exploring…" }) as HTMLButtonElement;
    expect(exploringButton.disabled).toBe(true);
    expect((screen.getByRole("textbox", { name: "Search an entity" }) as HTMLInputElement).disabled).toBe(true);

    await act(async () => {
      resolveQuery(response({ detail: "Graph query service unavailable." }, false, 503));
      await pendingQuery;
    });
    expect((await screen.findByRole("alert")).textContent).toContain("Graph query service unavailable.");
    expect(screen.getByRole("button", { name: "Explore" }).hasAttribute("disabled")).toBe(false);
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

  it("renders nullable, missing, and non-finite metrics as N/A while preserving zero", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Evaluation" }));
    fireEvent.click(screen.getByRole("button", { name: "Run golden dataset" }));
    await screen.findByText("Exact match");

    const displayedValue = (label: string) => {
      const card = screen.getByText(label).closest(".metric-card");
      const value = card?.querySelector("strong");
      if (!value) throw new Error(`Metric value for "${label}" was not rendered.`);
      return value.textContent;
    };

    expect(displayedValue("Semantic similarity")).toBe("N/A");
    expect(displayedValue("LLM judge faithfulness")).toBe("N/A");
    expect(displayedValue("Exact match")).toBe("N/A");
    expect(displayedValue("Retrieval Recall@K")).toBe("N/A");
    expect(displayedValue("Retrieval Precision@K")).toBe("0");
  });

  it("loads authenticated history records and displays only returned supported metrics", async () => {
    const { historyCalls } = installEvaluationHistoryApi(() => response([
      {
        id: "history-latest",
        metrics: {
          precision: 0.8,
          recall: 0.6,
          f1: 0.685,
          llm_judge_faithfulness: 0.9,
          llm_judge_relevance: null
        },
        methodology: "exact_keyword_matching",
        dataset_name: "Claims baseline",
        dataset_version: "dataset-1@1.0.0",
        created_at: "2025-02-01T10:00:00Z"
      },
      {
        id: "history-partial",
        metrics: { retrieval_precision_at_k: 1 },
        methodology: "retrieval_metrics",
        created_at: "2025-01-31T10:00:00Z"
      }
    ]));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Evaluation" }));

    expect(await screen.findByText("retrieval_metrics")).toBeTruthy();
    const entries = Array.from(document.querySelectorAll(".evaluation-history-entry"));
    expect(entries).toHaveLength(2);
    expect(entries[0].textContent).toContain("exact_keyword_matching");
    expect(entries[0].querySelector("time")?.getAttribute("datetime")).toBe("2025-02-01T10:00:00Z");
    expect(entries[0].textContent).toContain("0.8");
    expect(entries[0].textContent).toContain("0.9");
    expect(entries[0].textContent).toContain("Claims baseline · dataset-1@1.0.0");
    expect(entries[0].querySelectorAll(".evaluation-history-metric")).toHaveLength(4);
    expect(entries[1].querySelectorAll(".evaluation-history-metric")).toHaveLength(0);
    expect(entries[1].textContent).toContain("No precision, recall, F1");
    expect(new Headers(historyCalls[0].init?.headers).get("Authorization"))
      .toBe("Bearer test-session-token");
  });

  it("shows loading before the history request completes", async () => {
    let resolveHistory: (value: ReturnType<typeof response>) => void = () => {};
    const pendingHistory = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveHistory = resolve;
    });
    installEvaluationHistoryApi((requestNumber) =>
      requestNumber === 1 ? pendingHistory : response([])
    );

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Evaluation" }));
    expect(await screen.findByRole("status")).toBeTruthy();

    await act(async () => {
      resolveHistory(response([]));
      await pendingHistory;
    });
    expect(await screen.findByText("No evaluation runs yet.")).toBeTruthy();
  });

  it("shows empty and error states and allows retrying a failed history request", async () => {
    const { historyCalls } = installEvaluationHistoryApi((requestNumber) =>
      requestNumber === 1
        ? response({ detail: "History endpoint unavailable." }, false, 503)
        : response([])
    );

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Evaluation" }));
    expect((await screen.findByRole("alert")).textContent).toContain("History endpoint unavailable.");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("No evaluation runs yet.")).toBeTruthy();
    expect(historyCalls).toHaveLength(2);
  });

  it("refreshes history after both successful evaluation flows", async () => {
    const { historyCalls } = installEvaluationHistoryApi((requestNumber) => {
      if (requestNumber === 1) return response([]);
      const currentRun = {
        id: requestNumber === 2 ? "golden-run" : "saved-run",
        metrics: { precision: 0.75 },
        methodology: requestNumber === 2 ? "golden_run_method" : "saved_run_method",
        created_at: "2025-02-01T10:00:00Z"
      };
      return response(requestNumber === 2 ? [currentRun] : [
        currentRun,
        {
          id: "golden-run",
          metrics: { precision: 0.75 },
          methodology: "exact_keyword_matching",
          created_at: "2025-02-01T09:00:00Z"
        }
      ]);
    });

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Evaluation" }));
    expect(await screen.findByText("No evaluation runs yet.")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Run golden dataset" }));
    expect(await screen.findByText("golden_run_method")).toBeTruthy();

    const savedRunButton = await screen.findByRole("button", { name: "Run saved examples (1)" });
    await waitFor(() => expect((savedRunButton as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(savedRunButton);
    expect(await screen.findByText("saved_run_method")).toBeTruthy();
    expect(historyCalls).toHaveLength(3);
  });

  it("only sends provider opt-in after an explicit one-run checkbox selection", async () => {
    const { evaluationCalls } = installEvaluationHistoryApi(() => response([]));
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Evaluation" }));

    fireEvent.click(screen.getByRole("button", { name: "Run golden dataset" }));
    await screen.findByRole("button", { name: "Run golden dataset" });
    expect(new Headers(evaluationCalls[0].init?.headers).get("X-Evaluation-Provider-Opt-In"))
      .toBeNull();
    expect(screen.getByText(/No provider opt-in was supplied/)).toBeTruthy();

    const optIn = screen.getByRole("checkbox", {
      name: /Allow configured paid LLM providers for the next run/
    }) as HTMLInputElement;
    fireEvent.click(optIn);
    expect(optIn.checked).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "Run saved examples (1)" }));
    await waitFor(() => expect(evaluationCalls).toHaveLength(2));
    expect(new Headers(evaluationCalls[1].init?.headers).get("X-Evaluation-Provider-Opt-In"))
      .toBe("true");
    expect(screen.getByText("Provider opt-in was supplied for this run.")).toBeTruthy();
    await waitFor(() => expect(optIn.checked).toBe(false));
  });

  it("loads and runs a selected first-class golden dataset version", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      calls.push({ url, init });
      if (url.endsWith("/api/health")) {
        return response({ status: "ok", auth_required: true, processing_ready: true });
      }
      if (url.endsWith("/api/llm/status")) {
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/documents")) return response([]);
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/evaluation/golden")) return response([]);
      if (url.endsWith("/api/evaluation/datasets")) {
        return response([{
          id: "dataset-1",
          name: "Claims baseline",
          legacy: false,
          version_count: 1,
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
        }]);
      }
      if (url.endsWith("/api/evaluation/datasets/dataset-1")) {
        return response({
          id: "dataset-1",
          name: "Claims baseline",
          legacy: false,
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
          versions: [{
            version: "1.0.0",
            schema_version: 1,
            status: "published",
            corpus_mode: "explicit",
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
            example_count: 1,
            chunk_count: 1,
          }],
        });
      }
      if (url.endsWith("/api/evaluation/datasets/dataset-1/versions/1.0.0")) {
        return response({
          dataset_id: "dataset-1",
          version: "1.0.0",
          schema_version: 1,
          status: "published",
          corpus_mode: "explicit",
          chunks: [{
            id: "chunk-1",
            document_id: "document-1",
            filename: "claim.txt",
            chunk_index: 0,
            text: "Claim CLM-1 is active.",
          }],
          examples: [{
            id: "example-1",
            question: "What is the claim status?",
            position: 0,
          }],
        });
      }
      if (
        url.endsWith("/api/evaluation/datasets/dataset-1/versions/1.0.0/run")
        && init?.method === "POST"
      ) {
        return response({
          metrics: {
            examples: 1,
            keyword_precision: 1,
            keyword_recall: 1,
            keyword_f1: 1,
          },
          results: [],
        });
      }
      if (url.endsWith("/api/evaluation/history")) return response([]);
      return response({});
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Golden Datasets" }));

    expect(await screen.findByText("Claims baseline")).toBeTruthy();
    expect(await screen.findByText("What is the claim status?")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Run selected version" }));

    await waitFor(() => expect(
      calls.some((call) =>
        call.url.endsWith("/api/evaluation/datasets/dataset-1/versions/1.0.0/run")
        && call.init?.method === "POST"
      )
    ).toBe(true));
    expect(screen.getByText("Dataset version evaluation completed.")).toBeTruthy();
  });

  it("returns an expired-token session to the public authentication screen", async () => {
    sessionStorage.setItem("insuregraph.access_token", "expired-token");
    const calls: Array<{ url: string; headers: Headers }> = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      calls.push({ url, headers: new Headers(init?.headers) });
      if (url.endsWith("/api/health")) {
        return response({ status: "ok", auth_required: true, processing_ready: true });
      }
      if (url.endsWith("/api/llm/status")) {
        return response({ detail: "The bearer token is invalid or expired." }, false, 401);
      }
      return response({ detail: "The bearer token is invalid or expired." }, false, 401);
    }));

    render(<App />);

    expect(await screen.findByText("Your session expired or is invalid. Please sign in again.")).toBeTruthy();
    expect(await screen.findByRole("heading", { name: "Welcome back" })).toBeTruthy();
    expect(screen.queryByRole("navigation")).toBeNull();
    expect(screen.queryByRole("heading", { name: "Overview" })).toBeNull();
    expect(sessionStorage.getItem("insuregraph.access_token")).toBeNull();
    expect(calls[0].url.endsWith("/api/health")).toBe(true);
    expect(calls[0].headers.has("Authorization")).toBe(false);
    expect(calls.find((call) => call.url.endsWith("/api/llm/status"))?.headers.get("Authorization"))
      .toBe("Bearer expired-token");
    expect(calls.some((call) => call.url.endsWith("/api/documents"))).toBe(false);
  });

  it("rejects an invalid JWT before loading protected dashboard data", async () => {
    sessionStorage.setItem("insuregraph.access_token", "invalid-token");
    const calls: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      calls.push(url);
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) {
        return response({ detail: "The bearer token is invalid." }, false, 401);
      }
      return response({});
    }));

    render(<App />);

    expect(await screen.findByRole("heading", { name: "Welcome back" })).toBeTruthy();
    expect(await screen.findByText("Your session expired or is invalid. Please sign in again.")).toBeTruthy();
    expect(sessionStorage.getItem("insuregraph.access_token")).toBeNull();
    expect(calls.some((url) => url.endsWith("/api/documents"))).toBe(false);
  });

  it("restores a valid session while the independent health request is still pending", async () => {
    let resolveHealth!: (value: ReturnType<typeof response>) => void;
    const pendingHealth = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveHealth = resolve;
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return pendingHealth;
      if (url.endsWith("/api/llm/status")) {
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/documents")) return response(workspaceDocuments());
      if (url.endsWith("/api/graph")) return response(workspaceGraph());
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      return response({});
    }));

    render(<App />);
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeTruthy();
    expect(screen.getByText("Backend unavailable")).toBeTruthy();

    await act(async () => {
      resolveHealth(response({ status: "ok", auth_required: true, processing_ready: true }));
    });
    expect(await screen.findByText("Backend connected")).toBeTruthy();
  });

  it("shows login immediately when there is no token, without waiting for health", async () => {
    sessionStorage.clear();
    let resolveHealth!: (value: ReturnType<typeof response>) => void;
    const pendingHealth = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveHealth = resolve;
    });
    const calls: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      calls.push(url);
      if (url.endsWith("/api/health")) return pendingHealth;
      return response({});
    }));

    render(<App />);
    expect(screen.getByRole("heading", { name: "Welcome back" })).toBeTruthy();
    expect(calls.some((url) => url.endsWith("/api/llm/status"))).toBe(false);

    await act(async () => {
      resolveHealth(response({ status: "ok", auth_required: true }));
    });
  });

  it("shows a connection warning after the health request times out", async () => {
    sessionStorage.clear();
    vi.useFakeTimers();
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      if (String(input).endsWith("/api/health")) return new Promise(() => {});
      return Promise.resolve(response({}));
    }));

    render(<App />);
    expect(screen.getByRole("heading", { name: "Welcome back" })).toBeTruthy();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8_000);
    });

    expect(screen.getByRole("alert").textContent).toContain("health check timed out");
    expect(screen.getByRole("button", { name: "Retry connection" })).toBeTruthy();
  });

  it("shows loading and success feedback and prevents duplicate refresh clicks", async () => {
    let healthCalls = 0;
    let documentCalls = 0;
    let resolveManualHealth!: (value: ReturnType<typeof response>) => void;
    const manualHealth = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveManualHealth = resolve;
    });
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        return healthCalls === 1
          ? response({ status: "ok", auth_required: true, processing_ready: true })
          : manualHealth;
      }
      if (url.endsWith("/api/llm/status")) {
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/documents")) {
        documentCalls += 1;
        return response([]);
      }
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/conversations")) return response([]);
      return response({});
    }));

    render(<App />);
    const refreshButton = await screen.findByRole("button", { name: "Refresh workspace" });
    await waitFor(() => expect(documentCalls).toBe(1));
    await screen.findByText("Backend connected");
    expect(refreshButton.getAttribute("title")).toBe("Refresh workspace health and data");

    fireEvent.click(refreshButton);
    expect(screen.getByRole("button", { name: "Refreshing workspace" }).hasAttribute("disabled"))
      .toBe(true);
    expect(screen.getByRole("button", { name: "Refreshing workspace" }).getAttribute("aria-busy"))
      .toBe("true");
    expect(screen.getByRole("button", { name: "Refreshing workspace" }).querySelector(".refresh-spin"))
      .toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Refreshing workspace" }));
    await waitFor(() => expect(healthCalls).toBe(2));
    expect(healthCalls).toBe(2);
    expect(documentCalls).toBe(2);

    await act(async () => {
      resolveManualHealth(response({
        status: "ok",
        auth_required: true,
        processing_ready: true,
      }));
    });
    const successButton = await screen.findByRole("button", {
      name: "Workspace refresh successful",
    });
    expect(successButton.getAttribute("title")).toBe("Workspace refreshed successfully");
    expect(successButton.querySelector(".lucide-circle-check")).toBeTruthy();
    expect(documentCalls).toBe(2);
  });

  it("shows error feedback when the manual health check fails", async () => {
    let healthCalls = 0;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        return healthCalls === 1
          ? response({ status: "ok", auth_required: true, processing_ready: true })
          : response({ status: "unavailable" }, false, 503);
      }
      if (url.endsWith("/api/llm/status")) {
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/documents")) return response([]);
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/conversations")) return response([]);
      return response({});
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Refresh workspace" }));

    const errorButton = await screen.findByRole("button", {
      name: "Workspace refresh failed",
    });
    expect(errorButton.getAttribute("title")).toBe("Workspace refresh failed");
    expect(errorButton.querySelector(".lucide-circle-alert")).toBeTruthy();
    expect(healthCalls).toBe(2);
  });

  it("returns cancelled feedback when a health check is superseded", async () => {
    const result = await runWorkspaceRefreshTasks(
      async () => {},
      async () => "cancelled",
    );

    expect(result.feedback).toBe("idle");
    expect(result.error).toBeUndefined();
  });

  it("returns error feedback and preserves workspace refresh rejection", async () => {
    const failure = new Error("Workspace data refresh failed.");
    const result = await runWorkspaceRefreshTasks(
      async () => {
        throw failure;
      },
      async () => "success",
    );

    expect(result.feedback).toBe("error");
    expect(result.error).toBe(failure);
  });

  it("uses a successful initial health check without scheduling a retry", async () => {
    sessionStorage.clear();
    vi.useFakeTimers();
    let healthCalls = 0;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        return Promise.resolve(response({
          status: "ok",
          auth_required: true,
          processing_ready: true,
        }));
      }
      return Promise.resolve(response({}));
    }));

    render(<App />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });

    expect(screen.queryByRole("alert")).toBeNull();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000);
    });
    expect(healthCalls).toBe(1);
  });

  it("automatically retries once after the initial health timeout succeeds", async () => {
    sessionStorage.clear();
    vi.useFakeTimers();
    let healthCalls = 0;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        return healthCalls === 1
          ? new Promise(() => {})
          : Promise.resolve(response({
            status: "ok",
            auth_required: true,
            processing_ready: true,
          }));
      }
      return Promise.resolve(response({}));
    }));

    render(<App />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8_000);
    });
    expect(screen.getByRole("alert").textContent).toContain("health check timed out");

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_000);
    });

    expect(healthCalls).toBe(2);
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("shows unavailable state after both initial and automatic health attempts fail", async () => {
    sessionStorage.clear();
    vi.useFakeTimers();
    let healthCalls = 0;
    let retrySignal!: AbortSignal;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        if (healthCalls === 2) retrySignal = init?.signal as AbortSignal;
        return new Promise(() => {});
      }
      return Promise.resolve(response({}));
    }));

    render(<App />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8_000);
      await vi.advanceTimersByTimeAsync(1_000);
      await vi.advanceTimersByTimeAsync(19_999);
    });

    expect(healthCalls).toBe(2);
    expect(retrySignal.aborted).toBe(false);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });
    expect(retrySignal.aborted).toBe(true);
    expect(screen.getByRole("alert").textContent).toContain("health check timed out");
    expect(healthCalls).toBe(2);
  });

  it("manual retry supersedes a scheduled automatic health retry", async () => {
    sessionStorage.clear();
    vi.useFakeTimers();
    let healthCalls = 0;
    let initialSignal!: AbortSignal;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        if (healthCalls === 1) initialSignal = init?.signal as AbortSignal;
        return new Promise(() => {});
      }
      return Promise.resolve(response({}));
    }));

    render(<App />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8_000);
    });
    expect(initialSignal.aborted).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Retry connection" }));

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_000);
    });
    expect(healthCalls).toBe(2);
  });

  it("manual refresh supersedes an active initial health request", async () => {
    vi.useFakeTimers();
    let healthCalls = 0;
    let initialSignal!: AbortSignal;
    let resolveInitialHealth!: (value: ReturnType<typeof response>) => void;
    const initialHealth = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveInitialHealth = resolve;
    });
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        if (healthCalls === 1) {
          initialSignal = init?.signal as AbortSignal;
          return initialHealth;
        }
        return Promise.resolve(response({
          status: "ok",
          auth_required: true,
          processing_ready: true,
        }));
      }
      if (url.endsWith("/api/llm/status")) {
        return Promise.resolve(response({
          provider: "gemini",
          status: "configured",
          auth_required: true,
        }));
      }
      if (url.endsWith("/api/documents")) return Promise.resolve(response([]));
      if (url.endsWith("/api/graph")) return Promise.resolve(response({ nodes: [], edges: [] }));
      if (url.endsWith("/api/evaluation/metrics")) return Promise.resolve(response({}));
      return Promise.resolve(response({}));
    }));

    render(<App />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByRole("heading", { name: "Overview" })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Refresh workspace" }));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });

    expect(initialSignal.aborted).toBe(true);
    expect(healthCalls).toBe(2);
    expect(screen.getByText("Backend connected")).toBeTruthy();

    await act(async () => {
      resolveInitialHealth(response({
        status: "unavailable",
        auth_required: true,
        processing_ready: false,
      }));
      await Promise.resolve();
    });
    expect(screen.getByText("Backend connected")).toBeTruthy();
  });

  it("gives a manual refresh request its own timeout", async () => {
    vi.useFakeTimers();
    let healthCalls = 0;
    let latestSignal!: AbortSignal;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        latestSignal = init?.signal as AbortSignal;
        return new Promise(() => {});
      }
      if (url.endsWith("/api/llm/status")) {
        return Promise.resolve(response({
          provider: "gemini",
          status: "configured",
          auth_required: true,
        }));
      }
      if (url.endsWith("/api/documents")) return Promise.resolve(response([]));
      if (url.endsWith("/api/graph")) return Promise.resolve(response({ nodes: [], edges: [] }));
      if (url.endsWith("/api/evaluation/metrics")) return Promise.resolve(response({}));
      return Promise.resolve(response({}));
    }));

    render(<App />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByRole("heading", { name: "Overview" })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Refresh workspace" }));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8_000);
    });

    expect(healthCalls).toBe(2);
    expect(latestSignal.aborted).toBe(true);
    expect(screen.getByText("Backend unavailable")).toBeTruthy();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000);
    });
    expect(healthCalls).toBe(2);
  });

  it("does not let a stale health response overwrite a newer successful result", async () => {
    vi.useFakeTimers();
    let healthCalls = 0;
    let resolveInitialHealth!: (value: ReturnType<typeof response>) => void;
    const initialHealth = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveInitialHealth = resolve;
    });
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        return healthCalls === 1
          ? initialHealth
          : Promise.resolve(response({
            status: "ok",
            auth_required: true,
            processing_ready: true,
          }));
      }
      if (url.endsWith("/api/llm/status")) {
        return Promise.resolve(response({
          provider: "gemini",
          status: "configured",
          auth_required: true,
        }));
      }
      if (url.endsWith("/api/documents")) return Promise.resolve(response([]));
      if (url.endsWith("/api/graph")) return Promise.resolve(response({ nodes: [], edges: [] }));
      if (url.endsWith("/api/evaluation/metrics")) return Promise.resolve(response({}));
      return Promise.resolve(response({}));
    }));

    render(<App />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByRole("heading", { name: "Overview" })).toBeTruthy();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8_000);
    });
    expect(screen.getByText("Backend unavailable")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Refresh workspace" }));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByText("Backend connected")).toBeTruthy();

    await act(async () => {
      resolveInitialHealth(response({
        status: "ok",
        auth_required: true,
        processing_ready: true,
      }));
      await Promise.resolve();
    });
    expect(screen.getByText("Backend connected")).toBeTruthy();
    expect(healthCalls).toBe(2);
  });

  it("cancels a pending automatic health retry on component cleanup", async () => {
    sessionStorage.clear();
    vi.useFakeTimers();
    let healthCalls = 0;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        return new Promise(() => {});
      }
      return Promise.resolve(response({}));
    }));

    const { unmount } = render(<App />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8_000);
    });
    unmount();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_000);
    });
    expect(healthCalls).toBe(1);
  });

  it("aborts an active health request on component cleanup", async () => {
    vi.useFakeTimers();
    let healthSignal!: AbortSignal;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthSignal = init?.signal as AbortSignal;
        return new Promise(() => {});
      }
      return Promise.resolve(response({}));
    }));

    const { unmount } = render(<App />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    unmount();

    expect(healthSignal.aborted).toBe(true);
  });

  it("starts a valid health request after StrictMode effect replay", async () => {
    vi.useFakeTimers();
    let healthCalls = 0;
    let initialSignal!: AbortSignal;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        if (healthCalls === 1) {
          initialSignal = init?.signal as AbortSignal;
          return new Promise(() => {});
        }
        return Promise.resolve(response({
          status: "ok",
          auth_required: true,
          processing_ready: true,
        }));
      }
      if (url.endsWith("/api/llm/status")) {
        return Promise.resolve(response({
          provider: "gemini",
          status: "configured",
          auth_required: true,
        }));
      }
      if (url.endsWith("/api/documents")) return Promise.resolve(response([]));
      if (url.endsWith("/api/graph")) return Promise.resolve(response({ nodes: [], edges: [] }));
      if (url.endsWith("/api/evaluation/metrics")) return Promise.resolve(response({}));
      return Promise.resolve(response({}));
    }));

    render(
      <StrictMode>
        <App />
      </StrictMode>,
    );
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });

    expect(healthCalls).toBe(2);
    expect(initialSignal.aborted).toBe(true);
    expect(screen.getByText("Backend connected")).toBeTruthy();
  });

  it("returns to the login form when session verification times out", async () => {
    vi.useFakeTimers();
    let verificationCalls = 0;
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        return Promise.resolve(response({ status: "ok", auth_required: true }));
      }
      if (url.endsWith("/api/llm/status")) {
        verificationCalls += 1;
        if (verificationCalls === 1) return new Promise(() => {});
        return Promise.resolve(response({
          provider: "gemini",
          status: "configured",
          auth_required: true
        }));
      }
      if (url.endsWith("/api/documents")) return Promise.resolve(response(workspaceDocuments()));
      if (url.endsWith("/api/graph")) return Promise.resolve(response(workspaceGraph()));
      if (url.endsWith("/api/evaluation/metrics")) return Promise.resolve(response({}));
      return Promise.resolve(response({}));
    }));

    render(<App />);
    expect(screen.getByRole("heading", { name: "Verifying your session" })).toBeTruthy();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_000);
    });

    expect(screen.getByRole("heading", { name: "Welcome back" })).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toContain("Session verification timed out");
    const retryButton = screen.getByRole("button", { name: "Retry session verification" });
    await act(async () => {
      fireEvent.click(retryButton);
    });
    expect(screen.getByRole("heading", { name: "Overview" })).toBeTruthy();
    expect(sessionStorage.getItem("insuregraph.access_token")).toBe("test-session-token");
  });

  it("shows a useful warning when the backend health endpoint is unavailable", async () => {
    sessionStorage.clear();
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith("/api/health")) {
        return response({ status: "unavailable", detail: "Database unavailable." }, false, 503);
      }
      return response({});
    }));

    render(<App />);
    expect(screen.getByRole("heading", { name: "Welcome back" })).toBeTruthy();
    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Retry connection" })).toBeTruthy();
  });

  it("restores the requested nested route without showing Overview first", async () => {
    window.history.replaceState({}, "", "/knowledge-graph");
    let resolveHealth!: (value: ReturnType<typeof response>) => void;
    const pendingHealth = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveHealth = resolve;
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return pendingHealth;
      if (url.endsWith("/api/llm/status")) {
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/documents")) return response([]);
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      return response({});
    }));

    render(<App />);
    expect(await screen.findByRole("heading", { name: "Knowledge Graph", level: 1 })).toBeTruthy();
    expect(screen.queryByRole("heading", { name: "Overview", level: 1 })).toBeNull();
    expect(window.location.pathname).toBe("/knowledge-graph");
    await act(async () => {
      resolveHealth(response({ status: "ok", auth_required: true }));
    });
  });

  it("reopens a stored session after inactivity when server verification succeeds", async () => {
    window.history.replaceState({}, "", "/documents");
    let resolveHealth!: (value: ReturnType<typeof response>) => void;
    const pendingHealth = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveHealth = resolve;
    });
    let verificationAuthorization: string | null = null;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return pendingHealth;
      if (url.endsWith("/api/llm/status")) {
        verificationAuthorization = new Headers(init?.headers).get("Authorization");
        return response({ provider: "gemini", status: "configured", auth_required: true });
      }
      if (url.endsWith("/api/documents")) return response(workspaceDocuments());
      if (url.endsWith("/api/graph")) return response(workspaceGraph());
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      return response({});
    }));

    render(<App />);
    expect(await screen.findByRole("heading", { name: "Documents", level: 1 })).toBeTruthy();
    expect(verificationAuthorization).toBe("Bearer test-session-token");
    expect(window.location.pathname).toBe("/documents");
    await act(async () => {
      resolveHealth(response({ status: "ok", auth_required: true }));
    });
  });

  it("keeps a valid session when a dashboard endpoint temporarily fails and allows retry", async () => {
    let graphRequests = 0;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) return response({ provider: "gemini", status: "configured", auth_required: true });
      if (url.endsWith("/api/documents")) return response(workspaceDocuments());
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/graph")) {
        graphRequests += 1;
        return graphRequests === 1
          ? response({ detail: "Temporary server error." }, false, 503)
          : response(workspaceGraph());
      }
      return response({});
    }));

    render(<App />);

    expect(await screen.findByRole("heading", { name: "Overview" })).toBeTruthy();
    expect(await screen.findByText("Could not load the knowledge graph. Select Refresh to retry.")).toBeTruthy();
    expect(sessionStorage.getItem("insuregraph.access_token")).toBe("test-session-token");
    expect(screen.queryByRole("heading", { name: "Welcome back" })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Refresh workspace" }));
    await waitFor(() => expect(graphRequests).toBe(2));
    await waitFor(() => expect(
      screen.queryByText("Could not load the knowledge graph. Select Refresh to retry.")
    ).toBeNull());
    expect(sessionStorage.getItem("insuregraph.access_token")).toBe("test-session-token");
  });

  it("does not apply dashboard initialization responses after logout", async () => {
    let resolveDocuments: (value: ReturnType<typeof response>) => void = () => {};
    const pendingDocuments = new Promise<ReturnType<typeof response>>((resolve) => {
      resolveDocuments = resolve;
    });
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) return response({ provider: "gemini", status: "configured", auth_required: true });
      if (url.endsWith("/api/documents")) return pendingDocuments;
      if (url.endsWith("/api/graph")) return response(workspaceGraph());
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      return response({});
    }));

    render(<App />);
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));
    expect(await screen.findByRole("heading", { name: "Welcome back" })).toBeTruthy();

    resolveDocuments(response(workspaceDocuments()));
    await waitFor(() => expect(screen.queryByRole("navigation")).toBeNull());
    expect(sessionStorage.getItem("insuregraph.access_token")).toBeNull();
    expect(screen.getByText("You have signed out.")).toBeTruthy();
  });

  it("shows the public landing and authentication options immediately, including on a direct path", async () => {
    sessionStorage.clear();
    window.history.pushState({}, "", "/documents");
    const calls: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      calls.push(url);
      if (url.endsWith("/api/health")) return response({
        status: "ok",
        auth_required: true,
        processing_ready: true
      });
      if (url.endsWith("/api/llm/status")) return response({
        provider: "gemini",
        status: "configured",
        auth_required: true
      });
      return response({ detail: "Unexpected protected request." }, false);
    }));

    render(<App />);

    expect(screen.getByRole("heading", { name: /Welcome to a clearer view of your coverage/i })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Login" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Register" })).toBeTruthy();
    const emailInput = screen.getByLabelText("Email address") as HTMLInputElement;
    expect(emailInput.type).toBe("email");
    expect(emailInput.required).toBe(true);
    expect(screen.queryByRole("navigation")).toBeNull();
    expect(screen.queryByRole("heading", { name: "Overview" })).toBeNull();
    await screen.findByRole("heading", { name: "Welcome back" });
    expect(calls).toHaveLength(1);
    expect(calls[0].endsWith("/api/health")).toBe(true);
  });

  it("fails closed when the backend reports authentication is disabled", async () => {
    sessionStorage.clear();
    const calls: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      calls.push(url);
      if (url.endsWith("/api/health")) {
        return response({ status: "ok", auth_required: false, processing_ready: true });
      }
      return response(workspaceDocuments());
    }));

    render(<App />);

    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toContain("Workspace access is blocked");
    expect(screen.queryByRole("navigation")).toBeNull();
    expect(sessionStorage.getItem("insuregraph.access_token")).toBeNull();
    expect(calls).toHaveLength(1);
    expect(calls[0].endsWith("/api/health")).toBe(true);
  });

  it("registers without automatically signing in and enforces the 12-character password minimum", async () => {
    sessionStorage.clear();
    const calls: Array<{ url: string; headers: Headers }> = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const headers = new Headers(init?.headers);
      calls.push({ url, headers });
      if (url.endsWith("/api/health")) return response({
        status: "ok",
        auth_required: true,
        processing_ready: true
      });
      if (url.endsWith("/api/llm/status")) return response({
        provider: "gemini",
        status: "configured",
        auth_required: true
      });
      if (url.endsWith("/api/auth/register")) {
        return response({ access_token: "registration-token", token_type: "bearer" });
      }
      return response({});
    }));

    render(<App />);
    fireEvent.click(screen.getByRole("tab", { name: "Register" }));
    fireEvent.change(screen.getByLabelText("Email address"), { target: { value: "new@example.test" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "short-pass" } });
    expect((screen.getByRole("button", { name: "Create account" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "a-long-test-password-123" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Create account" }));

    expect(await screen.findByText("Account created. Sign in with your new credentials.")).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Login" }).getAttribute("aria-selected")).toBe("true");
    expect(sessionStorage.getItem("insuregraph.access_token")).toBeNull();
    expect(calls.find((call) => call.url.endsWith("/api/auth/register"))?.headers.has("Authorization")).toBe(false);
    expect(calls.some((call) => call.url.endsWith("/api/documents"))).toBe(false);
  });

  it("shows an invalid login error without granting dashboard access", async () => {
    sessionStorage.clear();
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({
        status: "ok",
        auth_required: true,
        processing_ready: true
      });
      if (url.endsWith("/api/auth/login")) {
        return response({ detail: "Email or password is incorrect." }, false, 401);
      }
      return response({ detail: "A valid bearer token is required." }, false, 401);
    }));

    render(<App />);
    fireEvent.change(screen.getByLabelText("Email address"), { target: { value: "unknown@example.test" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "incorrect-password" } });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));

    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toContain("Email or password is incorrect.");
    expect(screen.queryByRole("navigation")).toBeNull();
    expect(sessionStorage.getItem("insuregraph.access_token")).toBeNull();
  });

  it("logs in with a valid token and only then renders the protected dashboard", async () => {
    sessionStorage.clear();
    const calls: Array<{ url: string; headers: Headers }> = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const headers = new Headers(init?.headers);
      calls.push({ url, headers });
      if (url.endsWith("/api/health")) return response({
        status: "degraded",
        auth_required: true,
        processing_ready: false,
        dependencies: { database: "available", broker: "available", worker: "unavailable" }
      });
      if (url.endsWith("/api/auth/login")) {
        return response({ access_token: "login-token", token_type: "bearer" });
      }
      if (url.endsWith("/api/documents")) return response(workspaceDocuments());
      if (url.endsWith("/api/graph")) return response(workspaceGraph());
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/llm/status")) return response({ provider: "gemini", status: "configured", auth_required: true });
      return response({});
    }));

    render(<App />);
    fireEvent.change(screen.getByLabelText("Email address"), { target: { value: "user@example.test" } });
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "correct-test-password" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));

    await waitFor(() => expect(sessionStorage.getItem("insuregraph.access_token")).toBe("login-token"));
    expect(calls.find((call) => call.url.endsWith("/api/auth/login"))?.headers.has("Authorization")).toBe(false);
    expect(calls.find((call) => call.url.endsWith("/api/documents") && call.headers.has("Authorization"))
      ?.headers.get("Authorization")).toBe("Bearer login-token");
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeTruthy();
    expect(await screen.findByText("Backend connected")).toBeTruthy();
    expect(screen.getByText("Background worker unavailable")).toBeTruthy();
    expect(screen.getByRole("navigation")).toBeTruthy();
  });

  it("verifies and preserves an existing session on refresh", async () => {
    sessionStorage.setItem("insuregraph.access_token", "valid-session-token");
    const calls: Array<{ url: string; headers: Headers }> = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      calls.push({ url, headers: new Headers(init?.headers) });
      if (url.endsWith("/api/health")) return response({
        status: "ok",
        auth_required: true,
        processing_ready: true
      });
      if (url.endsWith("/api/llm/status")) return response({
        provider: "gemini",
        status: "configured",
        auth_required: true
      });
      if (url.endsWith("/api/documents")) return response(workspaceDocuments());
      if (url.endsWith("/api/graph")) return response(workspaceGraph());
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      return response({});
    }));

    render(<App />);
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Refresh workspace" }));
    await waitFor(() => expect(
      calls.filter((call) => call.url.endsWith("/api/documents")).length
    ).toBeGreaterThan(1));
    expect(sessionStorage.getItem("insuregraph.access_token")).toBe("valid-session-token");
  });

  it("initializes from a direct section URL and retains it after a refresh-equivalent remount", async () => {
    window.history.replaceState({}, "", "/knowledge-graph");
    const firstRender = render(<App />);
    expect(await screen.findByRole("heading", { name: "Knowledge Graph" })).toBeTruthy();
    expect(window.location.pathname).toBe("/knowledge-graph");

    firstRender.unmount();
    render(<App />);

    expect(await screen.findByRole("heading", { name: "Knowledge Graph" })).toBeTruthy();
    expect(window.location.pathname).toBe("/knowledge-graph");
    expect(sessionStorage.getItem("insuregraph.access_token")).toBe("test-session-token");
  });

  it("rewrites only supported non-root SPA paths to the Vite app shell", () => {
    const spaPaths = [
      "/documents",
      "/ai-assistant",
      "/chat-history",
      "/knowledge-graph",
      "/evaluation",
      "/golden-datasets",
      "/workflow",
      "/settings"
    ];
    expect(vercelConfig.rewrites).toEqual(
      spaPaths.map((source) => ({ source, destination: "/index.html" }))
    );
  });

  it("maps every workspace section to its URL", async () => {
    const sections = [
      ["Overview", "/"],
      ["Documents", "/documents"],
      ["AI Assistant", "/ai-assistant"],
      ["Chat History", "/chat-history"],
      ["Knowledge Graph", "/knowledge-graph"],
      ["Evaluation", "/evaluation"],
      ["Golden Datasets", "/golden-datasets"],
      ["Workflow", "/workflow"],
      ["Settings", "/settings"]
    ] as const;

    render(<App />);
    for (const [section, path] of sections) {
      fireEvent.click(await screen.findByRole("button", { name: section }));
      await waitFor(() => expect(window.location.pathname).toBe(path));
      expect(screen.getByRole("heading", { name: section, level: 1 })).toBeTruthy();
    }
  });

  it("restores sections with browser Back and Forward navigation", async () => {
    render(<App />);
    expect(await screen.findByRole("heading", { name: "Overview", level: 1 })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Documents" }));
    fireEvent.click(screen.getByRole("button", { name: "Knowledge Graph" }));
    expect(window.location.pathname).toBe("/knowledge-graph");

    await act(async () => {
      window.history.back();
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(await screen.findByRole("heading", { name: "Documents", level: 1 })).toBeTruthy();
    expect(window.location.pathname).toBe("/documents");

    await act(async () => {
      window.history.back();
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(await screen.findByRole("heading", { name: "Overview", level: 1 })).toBeTruthy();
    expect(window.location.pathname).toBe("/");

    await act(async () => {
      window.history.forward();
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(await screen.findByRole("heading", { name: "Documents", level: 1 })).toBeTruthy();
    expect(window.location.pathname).toBe("/documents");
  });

  it("returns to the originally requested section after login", async () => {
    sessionStorage.clear();
    window.history.replaceState({}, "", "/evaluation");
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({
        status: "ok",
        auth_required: true,
        processing_ready: true
      });
      if (url.endsWith("/api/auth/login")) {
        return response({ access_token: "redirect-test-token", token_type: "bearer" });
      }
      if (url.endsWith("/api/llm/status")) return response({ provider: "gemini", status: "configured", auth_required: true });
      if (url.endsWith("/api/documents")) return response(workspaceDocuments());
      if (url.endsWith("/api/graph")) return response(workspaceGraph());
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      return response({});
    }));

    render(<App />);
    fireEvent.change(screen.getByLabelText("Email address"), {
      target: { value: "user@example.test" }
    });
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "correct-test-password" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));

    expect(await screen.findByRole("heading", { name: "Evaluation", level: 1 })).toBeTruthy();
    expect(window.location.pathname).toBe("/evaluation");
    expect(sessionStorage.getItem("insuregraph.access_token")).toBe("redirect-test-token");
  });

  it("clears the session and returns to the landing page on logout", async () => {
    sessionStorage.setItem("insuregraph.access_token", "valid-session-token");
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({
        status: "ok",
        auth_required: true,
        processing_ready: true
      });
      if (url.endsWith("/api/llm/status")) return response({
        provider: "gemini",
        status: "configured",
        auth_required: true
      });
      if (url.endsWith("/api/documents")) return response(workspaceDocuments());
      if (url.endsWith("/api/graph")) return response(workspaceGraph());
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      return response({});
    }));

    render(<App />);
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));

    expect(await screen.findByRole("heading", { name: "Welcome back" })).toBeTruthy();
    expect(screen.getByText("You have signed out.")).toBeTruthy();
    expect(sessionStorage.getItem("insuregraph.access_token")).toBeNull();
    expect(screen.queryByRole("navigation")).toBeNull();
  });

  it("keeps Chat History as a searchable library and opens selected conversations in the assistant", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) return response({ provider: "gemini", status: "configured", auth_required: true });
      if (url.endsWith("/api/documents")) return response([]);
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/evaluation/history")) return response([]);
      if (url.endsWith("/api/chat/conversations")) return response([
        {
          id: "claim-chat",
          title: "Claim status",
          created_at: "2025-01-01T00:00:00Z",
          updated_at: "2025-01-02T00:00:00Z",
          message_count: 2,
          preview: "What is the status of claim CLM-501?"
        },
        {
          id: "policy-chat",
          title: "Policy exclusions",
          created_at: "2025-01-03T00:00:00Z",
          updated_at: "2025-01-03T00:00:00Z",
          message_count: 1,
          preview: "Which exclusions apply?"
        }
      ]);
      if (url.endsWith("/api/chat/conversations/claim-chat/messages")) return response([
        { id: "claim-user", role: "user", content: "What is the status of claim CLM-501?" },
        { id: "claim-assistant", role: "assistant", content: "The stored answer says the claim is active." }
      ]);
      if (url.endsWith("/api/dashboard/activity")) return response([]);
      return response({});
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Chat History" }));
    expect(await screen.findByText("What is the status of claim CLM-501?")).toBeTruthy();
    expect(screen.queryByRole("textbox", { name: "Message InsureGraph AI" })).toBeNull();

    fireEvent.change(screen.getByRole("searchbox", { name: "Search conversations" }), {
      target: { value: "CLM-501" }
    });
    expect(screen.getByRole("heading", { name: "Claim status" })).toBeTruthy();
    expect(screen.queryByRole("heading", { name: "Policy exclusions" })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Open conversation" }));
    expect(await screen.findByRole("heading", { name: "AI Assistant" })).toBeTruthy();
    expect(await screen.findByText("The stored answer says the claim is active.")).toBeTruthy();
    expect(screen.getByRole("textbox", { name: "Message InsureGraph AI" })).toBeTruthy();
  });

  it("loads persistent conversations, creates a new chat, and renders generated Markdown answers", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      calls.push({ url, init });
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) return response({ provider: "gemini", status: "configured", auth_required: true });
      if (url.endsWith("/api/documents")) return response([]);
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/chat/conversations") && init?.method === "POST") {
        return response({
          id: "new-conversation",
          title: "New chat",
          created_at: "2025-01-02T00:00:00Z",
          updated_at: "2025-01-02T00:00:00Z",
          message_count: 0
        });
      }
      if (url.endsWith("/api/chat/conversations")) return response([{
        id: "saved-conversation",
        title: "Where is my claim?",
        created_at: "2025-01-01T00:00:00Z",
        updated_at: "2025-01-01T00:00:00Z",
        message_count: 1
      }]);
      if (url.endsWith("/api/chat/conversations/saved-conversation/messages")) return response([
        { id: "old-user", role: "user", content: "Where is my claim?" },
        {
          id: "old-assistant",
          role: "assistant",
          content: "The claim is active.",
          sources: [{ source_id: "S2", filename: "claim-history.pdf", text: "Historical evidence.", score: null }]
        }
      ]);
      if (url.endsWith("/api/chat/conversations/new-conversation/messages")) return response([]);
      if (url.endsWith("/api/chat") && init?.method === "POST") return response({
        id: "turn-1",
        answer: "## Verified answer\n\nThe claim is active.",
        generation_mode: "gemini_cited_answer",
        answer_type: "document_grounded",
        answer_label: "Grounded in uploaded documents",
        sources: [
          { source_id: "S1", filename: "claim.pdf", text: "The claim is active.", score: 0.9 },
          { source_id: "S2", filename: "claim.pdf", text: "Nullable relevance.", score: null },
          { source_id: "S3", filename: "claim.pdf", text: "Missing relevance." },
          { source_id: "S4", filename: "claim.pdf", text: "Invalid relevance.", score: "not-a-number" },
          { source_id: "S5", text: null, score: Number.NaN },
          null,
          { filename: "missing-source-id.pdf", text: "Malformed source." }
        ],
        conversation_id: "new-conversation",
        conversation_title: "What is the claim status?",
        conversation_updated_at: "2025-01-02T00:01:00Z"
      });
      return response({});
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "AI Assistant" }));
    expect((await screen.findAllByText("Where is my claim?")).length).toBeGreaterThan(0);
    expect((await screen.findAllByText("The claim is active.")).length).toBeGreaterThan(0);
    expect(screen.getByText(/relevance N\/A/)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "New Chat" }));
    expect(await screen.findByRole("heading", { name: "New chat" })).toBeTruthy();
    const composer = await screen.findByRole("textbox", { name: "Message InsureGraph AI" });
    fireEvent.change(composer, { target: { value: "What is the claim status?" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => expect(calls.some((call) => call.url.endsWith("/api/chat"))).toBe(true));
    const chatCall = calls.find((call) => call.url.endsWith("/api/chat"));
    expect(chatCall?.init?.headers).toBeTruthy();
    expect(JSON.parse(String(chatCall?.init?.body))).toMatchObject({
      conversation_id: "new-conversation",
      question: "What is the claim status?",
      answer_mode: "auto"
    });
    expect(new Headers(chatCall?.init?.headers).get("Authorization")).toBe("Bearer test-session-token");
    await waitFor(() => expect(screen.getByRole("log").textContent).toContain("Verified answer"));
    expect(screen.getByText("Grounded in uploaded documents")).toBeTruthy();
    expect(screen.getByText("Sources (5)")).toBeTruthy();
    expect(screen.getByText(/relevance 0\.90/)).toBeTruthy();
    expect(screen.getAllByText(/relevance N\/A/).length).toBeGreaterThanOrEqual(4);
    expect(screen.getByText(/Filename unavailable/)).toBeTruthy();
    expect(screen.getByText("Source excerpt unavailable.")).toBeTruthy();
  });

  it("keeps the AI Assistant visible when the chat API omits optional source data", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) return response({ provider: "gemini", status: "configured", auth_required: true });
      if (url.endsWith("/api/documents")) return response([]);
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({ semantic_similarity: null });
      if (url.endsWith("/api/chat/conversations") && init?.method === "POST") {
        return response({
          id: "incomplete-conversation",
          title: "New chat",
          created_at: "2025-01-02T00:00:00Z",
          updated_at: "2025-01-02T00:00:00Z",
          message_count: 0
        });
      }
      if (url.endsWith("/api/chat/conversations")) return response([]);
      if (url.endsWith("/api/chat/conversations/incomplete-conversation/messages")) return response([]);
      if (url.endsWith("/api/chat") && init?.method === "POST") {
        return response({ id: "incomplete-turn", answer: "The answer still renders." });
      }
      return response({});
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "AI Assistant" }));
    fireEvent.click(await screen.findByRole("button", { name: "New Chat" }));
    expect(await screen.findByRole("heading", { name: "New chat" })).toBeTruthy();
    fireEvent.change(screen.getByRole("textbox", { name: "Message InsureGraph AI" }), {
      target: { value: "What is covered?" }
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByText("The answer still renders.")).toBeTruthy();
    expect(screen.queryByText(/Sources \(/)).toBeNull();
    expect(screen.getByRole("navigation")).toBeTruthy();
  });

  it("contains an unexpected assistant render error without blanking the application", () => {
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => {});
    function BrokenAssistant(): null {
      throw new Error("Synthetic rendering failure.");
    }

    try {
      render(
        <AssistantErrorBoundary>
          <BrokenAssistant />
        </AssistantErrorBoundary>
      );
      expect(screen.getByRole("alert").textContent).toContain("could not display this conversation");
      expect(screen.getByRole("button", { name: "Reload AI Assistant" })).toBeTruthy();
    } finally {
      consoleError.mockRestore();
    }
  });

  it("shows a queued upload as successful and pending, not failed", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) return response({
        provider: "gemini",
        status: "configured",
        auth_required: true
      });
      if (url.endsWith("/api/documents/upload") && init?.method === "POST") {
        return response({ results: [{ id: "doc-queued", filename: "policy.pdf", status: "QUEUED", chunks: 0 }] });
      }
      if (url.endsWith("/api/documents")) return response([{
        id: "doc-queued",
        filename: "policy.pdf",
        status: "QUEUED",
        chunks: 0,
        characters: 0,
        entities: 0
      }]);
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      return response({});
    }));
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Documents" }));
    const input = document.querySelector('input[type="file"]');
    if (!input) throw new Error("Upload input was not rendered.");
    fireEvent.change(input, { target: { files: [new File(["policy"], "policy.pdf", { type: "application/pdf" })] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload and index" }));
    expect(await screen.findByText("policy.pdf: uploaded and queued for processing.")).toBeTruthy();
    expect(document.querySelector(".status-badge.queued")?.textContent).toBe("QUEUED");
    expect(screen.queryByText(/processing failed/i)).toBeNull();
  });

  it("labels general AI answers and sends the selected answer mode", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      calls.push({ url, init });
      if (url.endsWith("/api/health")) return response({ status: "ok", auth_required: true });
      if (url.endsWith("/api/llm/status")) return response({ provider: "gemini", status: "configured", auth_required: true });
      if (url.endsWith("/api/documents")) return response([]);
      if (url.endsWith("/api/graph")) return response({ nodes: [], edges: [] });
      if (url.endsWith("/api/evaluation/metrics")) return response({});
      if (url.endsWith("/api/chat/conversations") && init?.method === "POST") {
        return response({
          id: "general-conversation",
          title: "New chat",
          created_at: "2025-01-02T00:00:00Z",
          updated_at: "2025-01-02T00:00:00Z",
          message_count: 0
        });
      }
      if (url.endsWith("/api/chat/conversations")) return response([]);
      if (url.endsWith("/api/chat/conversations/general-conversation/messages")) return response([]);
      if (url.endsWith("/api/chat") && init?.method === "POST") return response({
        id: "general-turn",
        answer: "Paris is the capital of France.",
        generation_mode: "general_ai",
        answer_type: "general_ai",
        answer_label: "General AI — not verified against uploaded documents.",
        sources: [],
        conversation_id: "general-conversation",
        conversation_title: "What is the capital of France?",
        conversation_updated_at: "2025-01-02T00:01:00Z"
      });
      return response({});
    }));

    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "AI Assistant" }));
    fireEvent.click(screen.getByRole("button", { name: "New Chat" }));
    expect(await screen.findByRole("heading", { name: "New chat" })).toBeTruthy();
    fireEvent.change(screen.getByRole("combobox", { name: "Answer mode" }), { target: { value: "general" } });
    const composer = screen.getByRole("textbox", { name: "Message InsureGraph AI" });
    fireEvent.change(composer, { target: { value: "What is the capital of France?" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByText("General AI — not verified against uploaded documents.")).toBeTruthy();
    expect(screen.getByText("Paris is the capital of France.")).toBeTruthy();
    expect(screen.queryByText(/Sources \(/)).toBeNull();
    const chatCall = calls.find((call) => call.url.endsWith("/api/chat"));
    expect(JSON.parse(String(chatCall?.init?.body))).toMatchObject({ answer_mode: "general" });
  });
});
