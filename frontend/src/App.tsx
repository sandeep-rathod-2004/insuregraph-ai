import React, { useEffect, useRef, useState } from "react";
import {
  Activity, AlertCircle, ArrowRight, BrainCircuit, CheckCircle2, ChevronRight,
  Database, FileText, FolderKanban, Network, RefreshCw, Search,
  Settings, ShieldCheck, Trash2, UploadCloud, Workflow, MessageSquare, History,
  Copy, LogOut, Menu, X
} from "lucide-react";

const API = (import.meta.env.VITE_API_URL || "http://localhost:8000") + "/api";
const AUTH_EXPIRED_EVENT = "insuregraph:auth-expired";
const ACCESS_TOKEN_KEY = "insuregraph.access_token";
type AuthMode = "login" | "register";
type AuthState = "checking" | "unauthenticated" | "authenticated";

async function api(path: string, options: RequestInit = {}) {
  const headers = new Headers(options.headers);
  const isPublicEndpoint = ["/health", "/auth/register", "/auth/login"].includes(path);
  const accessToken = isPublicEndpoint ? null : sessionStorage.getItem("insuregraph.access_token");
  if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
  const response = await fetch(API + path, { ...options, headers });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401 && !isPublicEndpoint) {
      const currentToken = sessionStorage.getItem(ACCESS_TOKEN_KEY);
      if (currentToken === accessToken) {
        sessionStorage.removeItem(ACCESS_TOKEN_KEY);
        window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
      }
      throw new Error("Your session expired or is invalid. Sign in again.");
    }
    const detail = data.detail;
    const validationMessages = Array.isArray(detail)
      ? detail
        .map((item) => typeof item?.msg === "string" ? item.msg : "")
        .filter(Boolean)
      : [];
    const message = data.status === "unavailable"
      ? "Backend dependencies unavailable. Check the API, database, and queue health."
      : typeof detail === "string"
      ? detail
      : detail?.error_message || detail?.message || "The request failed.";
    throw new Error(validationMessages.length ? validationMessages.join(" ") : message);
  }
  return data;
}

export default function App() {
  const [tab, setTab] = useState("Overview");
  const [health, setHealth] = useState<any>({ status: "checking" });
  const [authState, setAuthState] = useState<AuthState>(
    () => sessionStorage.getItem(ACCESS_TOKEN_KEY) ? "checking" : "unauthenticated"
  );
  const sessionEpoch = useRef(0);
  const verifiedSessionEpoch = useRef<number | null>(null);
  const initializationRequest = useRef<{ epoch: number; promise: Promise<boolean> } | null>(null);
  const dashboardRequest = useRef<{ epoch: number; promise: Promise<void> } | null>(null);
  const initializationStarted = useRef(false);
  const [authMessage, setAuthMessage] = useState("");
  const [authMessageType, setAuthMessageType] = useState<"info" | "success" | "error">("info");
  const [authBusy, setAuthBusy] = useState(false);
  const [documents, setDocuments] = useState<any[]>([]);
  const [graph, setGraph] = useState<{nodes:any[];edges:any[]}>({ nodes: [], edges: [] });
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [mobileNav, setMobileNav] = useState(false);
  const [files, setFiles] = useState<File[]>([]);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<any>(null);
  const [history, setHistory] = useState<any[]>([]);
  const [entity, setEntity] = useState("");
  const [graphResult, setGraphResult] = useState<any>(null);
  const [evalData, setEvalData] = useState<any>(null);
  const [workflowData, setWorkflowData] = useState<any>(null);
  const [evaluationMetrics, setEvaluationMetrics] = useState<any>(null);
  const [goldenExamples, setGoldenExamples] = useState<any[]>([]);
  const [providerStatus, setProviderStatus] = useState<any>(null);
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authMode, setAuthMode] = useState<AuthMode>("login");
  const authenticated = authState === "authenticated";
  const providerName = providerStatus?.provider === "openai" ? "OpenAI" : "Gemini";
  const providerConfiguration = providerStatus?.provider === "openai"
    ? "Set AI_PROVIDER=openai, OPENAI_API_KEY and OPENAI_MODEL in backend/.env."
    : "Set AI_PROVIDER=gemini, GEMINI_API_KEY and GEMINI_MODEL in backend/.env.";
  const [datasetText, setDatasetText] = useState('{\n  "dataset_id": "insurance-demo",\n  "version": "1.0.0",\n  "schema_version": 1,\n  "chunks": [],\n  "examples": [\n    {\n      "question": "Which claim appears in the source?",\n      "expected_answer": "",\n      "expected_keywords": ["CLM-12345"],\n      "expected_entities": ["CLM-12345"],\n      "expected_extracted_entities": [{"name": "CLM-12345", "type": "CLAIM"}],\n      "expected_relationships": [],\n      "relevant_document_ids": [],\n      "relevant_chunk_ids": [],\n      "extraction_text": "Claim CLM-12345 is active.",\n      "evaluate_extraction": true,\n      "top_k": 5,\n      "min_score": 0.0\n    }\n  ]\n}');

  function clearWorkspaceData() {
    setDocuments([]);
    setGraph({ nodes: [], edges: [] });
    setEvaluationMetrics(null);
    setHistory([]);
    setAnswer(null);
    setGraphResult(null);
    setEvalData(null);
    setWorkflowData(null);
    setGoldenExamples([]);
    setProviderStatus(null);
  }

  function isSessionCurrent(epoch: number, token: string): boolean {
    return sessionEpoch.current === epoch && sessionStorage.getItem(ACCESS_TOKEN_KEY) === token;
  }

  function invalidateSession(message: string, messageType: "info" | "success" | "error" = "error") {
    sessionEpoch.current += 1;
    verifiedSessionEpoch.current = null;
    sessionStorage.removeItem(ACCESS_TOKEN_KEY);
    setAuthState("unauthenticated");
    setAuthMode("login");
    setAuthPassword("");
    clearWorkspaceData();
    setAuthMessage(message);
    setAuthMessageType(messageType);
  }

  useEffect(() => {
    const handleExpiredSession = () => {
      invalidateSession("Your session expired or is invalid. Please sign in again.");
    };
    window.addEventListener(AUTH_EXPIRED_EVENT, handleExpiredSession);
    return () => window.removeEventListener(AUTH_EXPIRED_EVENT, handleExpiredSession);
  }, []);

  async function loadDashboardData(epoch: number, token: string, healthSnapshot: any): Promise<void> {
    if (!isSessionCurrent(epoch, token) || verifiedSessionEpoch.current !== epoch) return;
    if (dashboardRequest.current?.epoch === epoch) return dashboardRequest.current.promise;

    const request = (async () => {
      const [documentsResult, graphResult, metricsResult] = await Promise.allSettled([
        api("/documents"),
        api("/graph"),
        api("/evaluation/metrics")
      ]);
      if (!isSessionCurrent(epoch, token) || verifiedSessionEpoch.current !== epoch) return;

      if (documentsResult.status === "fulfilled") setDocuments(documentsResult.value);
      if (graphResult.status === "fulfilled") setGraph(graphResult.value);
      if (metricsResult.status === "fulfilled") setEvaluationMetrics(metricsResult.value);

      setHealth((currentHealth) => ({
        ...currentHealth,
        ...(documentsResult.status === "fulfilled" ? {
          documents: documentsResult.value.length,
          chunks: documentsResult.value.reduce(
            (total, document) => total + (Number(document.chunks) || 0),
            0
          )
        } : {}),
        ...(graphResult.status === "fulfilled" ? { graph_nodes: graphResult.value.nodes.length } : {})
      }));

      const failures = [
        documentsResult.status === "rejected" ? "documents" : null,
        graphResult.status === "rejected" ? "the knowledge graph" : null,
        metricsResult.status === "rejected" ? "evaluation metrics" : null
      ].filter((failure): failure is string => failure !== null);
      setNotice(failures.length
        ? `Could not load ${failures.join(", ")}. Select Refresh to retry.`
        : healthSnapshot.processing_ready === false
        ? "The API is available, but its background worker is offline. Queued processing will wait for a worker."
        : "");
    })();

    const trackedRequest = request.finally(() => {
      if (dashboardRequest.current?.promise === trackedRequest) dashboardRequest.current = null;
    });
    dashboardRequest.current = { epoch, promise: trackedRequest };
    return trackedRequest;
  }

  async function performInitialization(epoch: number): Promise<boolean> {
    try {
      const nextHealth = await api("/health");
      if (sessionEpoch.current !== epoch) return false;
      setHealth(nextHealth);
      if (nextHealth.auth_required !== true) {
        invalidateSession(nextHealth.auth_required === false
          ? "Authentication is disabled by the server. Workspace access is blocked until it is enabled."
          : "The server did not confirm that authentication is enabled. Workspace access is blocked.");
        return false;
      }
      const accessToken = sessionStorage.getItem(ACCESS_TOKEN_KEY);
      if (!accessToken) {
        clearWorkspaceData();
        setAuthState("unauthenticated");
        return false;
      }
      if (!isSessionCurrent(epoch, accessToken)) return false;

      const nextProviderStatus = await api("/llm/status");
      if (!isSessionCurrent(epoch, accessToken)) return false;
      setProviderStatus(nextProviderStatus);
      verifiedSessionEpoch.current = epoch;
      setAuthState("authenticated");
      setAuthMessage("");
      await loadDashboardData(epoch, accessToken, nextHealth);
      return true;
    } catch (error) {
      if (sessionEpoch.current !== epoch) return false;
      const message = error instanceof Error && /dependencies unavailable/i.test(error.message)
        ? "Backend dependencies are not ready. Check the API, database, and queue health."
        : "The session could not be verified. Check the connection and retry.";
      setAuthMessage(message);
      setAuthMessageType("error");
      return false;
    }
  }

  function initializeSession(epoch = sessionEpoch.current): Promise<boolean> {
    if (initializationRequest.current?.epoch === epoch) return initializationRequest.current.promise;
    const promise = performInitialization(epoch).finally(() => {
      if (initializationRequest.current?.promise === promise) initializationRequest.current = null;
    });
    initializationRequest.current = { epoch, promise };
    return promise;
  }

  async function refresh(): Promise<void> {
    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (!token || verifiedSessionEpoch.current !== epoch) return;
    await loadDashboardData(epoch, token, health);
  }

  useEffect(() => {
    if (initializationStarted.current) return;
    initializationStarted.current = true;
    void initializeSession();
  }, []);

  useEffect(() => {
    const canAccessProtectedData = health.status !== "checking"
      && health.auth_required !== false
      && authenticated;
    if (!canAccessProtectedData) return;
    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (!token || verifiedSessionEpoch.current !== epoch) return;
    const applyIfCurrent = (update: (value: any) => void) => (value: any) => {
      if (isSessionCurrent(epoch, token) && verifiedSessionEpoch.current === epoch) update(value);
    };
    const reportIfCurrent = (error: unknown) => {
      if (isSessionCurrent(epoch, token) && verifiedSessionEpoch.current === epoch) {
        setNotice(error instanceof Error ? error.message : "Could not load workspace data.");
      }
    };
    if (tab === "Chat History") {
      api("/chat/history").then(applyIfCurrent(setHistory)).catch(reportIfCurrent);
    }
    if (tab === "Golden Datasets" || tab === "Evaluation") {
      api("/evaluation/golden").then(applyIfCurrent(setGoldenExamples)).catch(reportIfCurrent);
    }
    if (tab === "Settings") {
      api("/llm/status").then(applyIfCurrent(setProviderStatus)).catch(reportIfCurrent);
    }
  }, [tab, health.status, health.auth_required, authenticated]);

  async function upload() {
    if (!files.length) return;
    setBusy(true);
    setNotice("");
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    try {
      const data = await api("/documents/upload", { method: "POST", body: form });
      const messages = data.results.map((result) =>
        result.status === "COMPLETED"
          ? `Indexed ${result.filename} (${result.chunks} chunks)`
          : `${result.filename}: ${result.error_message || "Processing failed"}`
      );
      setFiles([]);
      await refresh();
      setNotice(messages.join(" • "));
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Upload failed.");
    } finally {
      setBusy(false);
    }
  }

  async function removeDocument(id) {
    try {
      await api("/documents/" + id, { method: "DELETE" });
      await refresh();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Delete failed.");
    }
  }

  async function ask() {
    if (question.trim().length < 2) return;
    setBusy(true);
    try {
      const data = await api("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: 5 })
      });
      setAnswer(data);
      setHistory((items) => [{ question, ...data }, ...items]);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Chat request failed.");
    } finally {
      setBusy(false);
    }
  }

  async function queryGraph() {
    if (!entity.trim()) return;
    try {
      setGraphResult(await api("/graph/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ entity, depth: 3, algorithm: "bfs" })
      }));
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Graph query failed.");
    }
  }

  async function runEvaluation() {
    setBusy(true);
    try {
      const parsed = JSON.parse(datasetText);
      const dataset = Array.isArray(parsed) ? parsed : parsed.examples;
      if (!Array.isArray(dataset) || dataset.length === 0) throw new Error("Provide at least one golden example.");
      const datasetVersion = Array.isArray(parsed)
        ? "unversioned"
        : `${parsed.dataset_id || "golden"}@${parsed.version || "unversioned"}`;
      setEvalData(await api("/evaluation/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset,
          dataset_version: datasetVersion,
          ...(Array.isArray(parsed.chunks) && parsed.chunks.length > 0 ? { chunks: parsed.chunks } : {})
        })
      }));
    } catch (error) {
      setNotice(error instanceof SyntaxError ? "Golden dataset JSON is invalid." : error instanceof Error ? error.message : "Evaluation failed.");
    } finally {
      setBusy(false);
    }
  }

  async function saveGoldenDataset() {
    try {
      const parsed = JSON.parse(datasetText);
      const dataset = Array.isArray(parsed) ? parsed : parsed.examples;
      if (!Array.isArray(dataset) || dataset.length === 0) throw new Error("Provide at least one golden example.");
      const datasetVersion = Array.isArray(parsed)
        ? "unversioned"
        : `${parsed.dataset_id || "golden"}@${parsed.version || "unversioned"}`;
      const saved = await api("/evaluation/golden", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(dataset.map((example) => ({ ...example, dataset_version: datasetVersion })))
      });
      setNotice(`Saved ${saved.created} golden example(s).`);
      setGoldenExamples(await api("/evaluation/golden"));
    } catch (error) {
      setNotice(error instanceof SyntaxError ? "Golden dataset JSON is invalid." : error instanceof Error ? error.message : "Could not save dataset.");
    }
  }

  async function runSavedEvaluation() {
    setBusy(true);
    try {
      const result = await api("/evaluation/run-golden", { method: "POST" });
      setEvalData(result);
      setEvaluationMetrics(result.metrics);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Evaluation failed.");
    } finally {
      setBusy(false);
    }
  }

  async function deleteGoldenExample(id: string) {
    try {
      await api(`/evaluation/golden/${id}`, { method: "DELETE" });
      setGoldenExamples((items) => items.filter((item) => item.id !== id));
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Could not delete the example.");
    }
  }

  async function authenticate(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setAuthBusy(true);
    setAuthMessage("");
    try {
      if (authMode === "register") {
        await api("/auth/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email: authEmail.trim(), password: authPassword })
        });
        setAuthMode("login");
        setAuthPassword("");
        setAuthMessage("Account created. Sign in with your new credentials.");
        setAuthMessageType("success");
        return;
      }

      const result = await api("/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: authEmail.trim(), password: authPassword })
      });
      if (typeof result.access_token !== "string" || !result.access_token) {
        throw new Error("The login response did not contain an access token.");
      }
      const epoch = ++sessionEpoch.current;
      verifiedSessionEpoch.current = null;
      sessionStorage.setItem(ACCESS_TOKEN_KEY, result.access_token);
      setAuthState("checking");
      setAuthPassword("");
      setAuthMessage("Signed in. Verifying your workspace access...");
      setAuthMessageType("info");
      setTab("Overview");
      await initializeSession(epoch);
    } catch (error) {
      setAuthMessage(error instanceof Error ? error.message : "Authentication failed.");
      setAuthMessageType("error");
    } finally {
      setAuthBusy(false);
    }
  }

  function signOut() {
    invalidateSession("You have signed out.", "success");
    setTab("Overview");
    setNotice("");
  }

  async function runWorkflow() {
    if (question.trim().length < 2) return;
    setBusy(true);
    try {
      setWorkflowData(await api("/workflow/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: 5 })
      }));
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Workflow failed.");
    } finally {
      setBusy(false);
    }
  }

  const graphEdges = graphResult?.edges || graph.edges;
  const graphNodeLabels = (graphResult?.nodes || graph.nodes).reduce((labels, node) => {
    labels[node.id] = node.label || node.id;
    return labels;
  }, {} as Record<string, string>);
  const activeEvaluationMetrics = evalData?.metrics || evaluationMetrics;

  const nav: Array<[string, React.ComponentType<any>]> = [
    ["Overview", Activity], ["Documents", FileText], ["AI Assistant", MessageSquare],
    ["Chat History", History], ["Knowledge Graph", Network], ["Evaluation", BrainCircuit],
    ["Golden Datasets", FolderKanban], ["Workflow", Workflow], ["Settings", Settings]
  ];

  if (authState !== "authenticated") {
    return (
      <AuthenticationLanding
        mode={authMode}
        onModeChange={(mode) => {
          setAuthMode(mode);
          setAuthMessage("");
          setAuthPassword("");
        }}
        email={authEmail}
        onEmailChange={setAuthEmail}
        password={authPassword}
        onPasswordChange={setAuthPassword}
        onSubmit={authenticate}
        message={authMessage}
        messageType={authMessageType}
        busy={authBusy}
        checking={authState === "checking"}
        onRetry={() => { void initializeSession(); }}
      />
    );
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileNav ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><BrainCircuit size={21} /></div>
          <div><strong>InsureGraph</strong><span>AI WORKBENCH</span></div>
          <button className="nav-close" onClick={() => setMobileNav(false)}><X size={18} /></button>
        </div>
        <nav>
          <div className="nav-label">WORKSPACE</div>
          {nav.map(([name, Icon]) =>
            <button key={name} className={tab === name ? "nav-item active" : "nav-item"} onClick={() => { setTab(name); setMobileNav(false); }}>
              <Icon size={18} /><span>{name}</span>
            </button>
          )}
        </nav>
        <div className="connection">
          <span className={health.status === "ok" || health.status === "degraded" ? "status-dot online" : "status-dot"} />
          <div>
            <strong>{health.status === "ok" || health.status === "degraded" ? "Backend connected" : "Backend unavailable"}</strong>
            <small>{health.auth_required ? authenticated ? "Authenticated session" : "Sign-in required" : "Workspace"}</small>
            {health.processing_ready === false && <small>Background worker unavailable</small>}
          </div>
        </div>
      </aside>

      <main className="workspace-main">
        <header className="topbar">
          <button className="menu-button" onClick={() => setMobileNav(true)}><Menu size={20} /></button>
          <div><span className="eyebrow">DOCUMENT INTELLIGENCE</span><h1>{tab}</h1></div>
          <div className="topbar-actions">
            <button className="secondary-button" onClick={signOut} aria-label="Sign out"><LogOut size={16} /> Sign out</button>
            <button className="secondary-button" onClick={() => { void refresh(); }} aria-label="Refresh workspace"><RefreshCw size={16} /> Refresh</button>
          </div>
        </header>

        {notice && <div className="notice"><AlertCircle size={17} /><span>{notice}</span><button onClick={() => setNotice("")}><X size={15} /></button></div>}

        {tab === "Overview" && (
          <>
            <section className="hero-card">
              <div>
                <span className="hero-label"><span /> AI ENGINEERING PLATFORM</span>
                <h2>Turn documents into<br /><em>connected knowledge.</em></h2>
                <p>Ingest evidence, retrieve context, explore relationships and evaluate generated answers from one workspace.</p>
                <button className="primary-button" onClick={() => setTab("Documents")}>Explore documents <ChevronRight size={17} /></button>
              </div>
              <div className="mascot" aria-label="AI knowledge illustration">
                <div className="mascot-core"><BrainCircuit size={52} /></div>
                <span className="chip chip-one">RAG</span><span className="chip chip-two">GRAPH</span><span className="chip chip-three">EVAL</span>
              </div>
            </section>
            <div className="metrics-grid">
              <Metric icon={FileText} label="Documents" value={health.documents ?? 0} tone="lavender" />
              <Metric icon={Database} label="Indexed chunks" value={health.chunks ?? 0} tone="blue" />
              <Metric icon={Network} label="Graph nodes" value={health.graph_nodes ?? 0} tone="mint" />
              <Metric icon={Activity} label="Evaluation examples" value={evaluationMetrics?.examples ?? "—"} tone="coral" />
            </div>
            <SectionTitle title="Platform pipeline" subtitle="Live components in the end-to-end workflow" />
            <div className="capability-grid">
              {[
                ["01", "Document ingestion", "Validated parsing, OCR, metadata and individual processing states.", UploadCloud],
                ["02", "Grounded retrieval", "Chunking, embeddings, semantic search and source citations.", Search],
                ["03", "Knowledge graph", "NetworkX entities, traversal and relationship provenance.", Network],
                ["04", "Evaluation lab", "Golden datasets and transparent, labeled metrics.", BrainCircuit]
              ].map((item) => {
                const [number, title, copy, Icon] = item as [string, string, string, React.ComponentType<any>];
                return (
                  <article className="capability-card" key={title}>
                    <div className="capability-icon"><Icon size={20} /></div><span>{number}</span><h3>{title}</h3><p>{copy}</p>
                  </article>
                );
              })}
            </div>
          </>
        )}

        {tab === "Documents" && (
          <>
            <div className="panel">
              <SectionTitle title="Upload knowledge sources" subtitle={`Multiple files · ${documents.length} currently indexed`} />
              <label className="drop-zone">
                <input type="file" multiple onChange={(event) => setFiles(event.target.files ? Array.from(event.target.files) : [])} />
                <UploadCloud size={32} /><strong>Drop files or browse</strong>
                <span>PDF, Office, data, text and supported images</span>
                {files.length > 0 && <b>{files.length} file(s) selected</b>}
              </label>
              <button className="primary-button" disabled={!files.length || busy} onClick={upload}>{busy ? "Processing…" : "Upload and index"}</button>
            </div>
            <div className="panel">
              <SectionTitle title="Document library" subtitle="Processing status and indexed metadata" />
              {documents.length === 0 ? <Empty icon={FileText} text="No documents indexed yet." /> :
                <div className="document-list">{documents.map((document) =>
                  <div className="document-row" key={document.id}>
                    <div className="document-icon"><FileText size={19} /></div>
                    <div className="document-copy"><strong>{document.filename}</strong><span>{document.characters?.toLocaleString() || 0} characters · {document.chunks || 0} chunks · {document.entities || 0} entities</span></div>
                    <span className={`status-badge ${String(document.status).toLowerCase()}`}>{document.status}</span>
                    <button className="icon-button" title="Delete document" onClick={() => removeDocument(document.id)}><Trash2 size={16} /></button>
                  </div>
                )}</div>}
            </div>
          </>
        )}

        {(tab === "AI Assistant" || tab === "Chat History") && (
          <div className="chat-layout">
            {tab === "AI Assistant" && <div className="panel chat-panel">
              <SectionTitle title="Evidence-grounded assistant" subtitle="Answers include retrieved sources and retrieval scores" />
              <textarea value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask a question about your uploaded documents…" />
              <button className="primary-button" disabled={busy || question.trim().length < 2} onClick={ask}>{busy ? "Thinking…" : "Ask InsureGraph"}</button>
              {answer && <Answer answer={answer} />}
            </div>}
            {tab === "Chat History" && <div className="panel">
              <SectionTitle title="Chat history" subtitle="This session only" />
              {history.length === 0 ? <Empty icon={History} text="No questions have been asked yet." /> :
                <div className="history-list">{history.map((item, index) => <article key={index}><strong>{item.question}</strong><p>{item.answer}</p></article>)}</div>}
            </div>}
          </div>
        )}

        {tab === "Knowledge Graph" && (
          <div className="panel">
            <SectionTitle title="Entity relationship explorer" subtitle={`${graph.nodes.length} nodes · ${graph.edges.length} edges`} />
            <div className="search-row"><input value={entity} onChange={(event) => setEntity(event.target.value)} placeholder="Search an entity…" /><button className="primary-button" onClick={queryGraph}>Explore</button></div>
            {graphResult?.message && <p className="notice">{graphResult.message}</p>}
            {graphEdges.filter((edge) => edge.relation && edge.relation !== "MENTIONS").length > 0 &&
              <section className="graph-evidence">
                <h3>Identified relationships</h3>
                <p>Extracted relationships quote source evidence. Co-occurrence links are inferred and are not asserted facts.</p>
                <div className="graph-edge-list">
                  {graphEdges.filter((edge) => edge.relation && edge.relation !== "MENTIONS").slice(0, 30).map((edge, index) =>
                    <article className="graph-edge" key={`${edge.document_id}-${edge.relation}-${index}`}>
                      <strong>{graphNodeLabels[edge.asserted_source || edge.source] || edge.asserted_source || edge.source}</strong>
                      <span className="relationship-label">{edge.relation}</span>
                      <strong>{graphNodeLabels[edge.asserted_target || edge.target] || edge.asserted_target || edge.target}</strong>
                      <span className={`provenance-badge ${edge.provenance === "inferred" || edge.inferred ? "inferred" : "extracted"}`}>
                        {edge.provenance === "inferred" || edge.inferred ? "Inferred co-occurrence" : "Source-extracted"}
                      </span>
                      {edge.evidence_text && <blockquote>{edge.evidence_text}</blockquote>}
                      <small>Source document: {edge.document_id || "not recorded"}
                        {Number.isInteger(edge.start_char) && Number.isInteger(edge.end_char) ? ` · characters ${edge.start_char}–${edge.end_char}` : ""}
                      </small>
                    </article>
                  )}
                </div>
              </section>}
            {graph.nodes.length === 0 ? <Empty icon={Network} text="Upload and process documents to build the graph." /> :
              <div className="node-cloud">{graph.nodes.slice(0, 100).map((node) => <span key={node.id} title={node.type}>{node.label || node.id}<small>{node.type}</small></span>)}</div>}
          </div>
        )}

        {tab === "Evaluation" && (
          <div className="panel">
            <SectionTitle title="LLM evaluation laboratory" subtitle="Metrics are calculated only from submitted datasets and retrieved results" />
            <div className="eval-banner"><BrainCircuit size={28} /><div><h3>Evaluate with evidence</h3><p>Precision, recall and F1 are set-overlap measures, not proof of semantic correctness.</p></div></div>
            <button className="primary-button" disabled={busy} onClick={runEvaluation}>{busy ? "Evaluating…" : "Run golden dataset"}</button>
            <button className="secondary-button saved-evaluation" disabled={busy || goldenExamples.length === 0} onClick={runSavedEvaluation}>Run saved examples ({goldenExamples.length})</button>
            {activeEvaluationMetrics?.metric_categories &&
              <section className="evaluation-status">
                <h3>Calculated metric groups</h3>
                <p>Null or unavailable metrics are not treated as passing results.</p>
                <div className="metric-category-list">
                  {Object.entries(activeEvaluationMetrics.metric_categories).map(([key, category]: [string, any]) =>
                    <article key={key}>
                      <strong>{key.replace(/_/g, " ")}</strong>
                      <span className={`provenance-badge ${category.status === "calculated" ? "extracted" : "inferred"}`}>{category.status.replace(/_/g, " ")}</span>
                      <p>{category.method}</p>
                    </article>
                  )}
                </div>
              </section>}
            {activeEvaluationMetrics && !activeEvaluationMetrics.message && <div className="metrics-grid evaluation-metrics">
              <Metric label="Keyword precision (lexical)" value={activeEvaluationMetrics.keyword_precision} tone="blue" />
              <Metric label="Keyword recall (lexical)" value={activeEvaluationMetrics.keyword_recall} tone="mint" />
              <Metric label="Keyword F1 (lexical)" value={activeEvaluationMetrics.keyword_f1} tone="coral" />
              <Metric label="Extraction entity F1" value={activeEvaluationMetrics.extraction_entity_f1} tone="lavender" />
              <Metric label="Relationship F1" value={activeEvaluationMetrics.relationship_f1} tone="blue" />
              <Metric label="Retrieval Precision@K" value={activeEvaluationMetrics.retrieval_precision_at_k} tone="mint" />
              <Metric label="Retrieval Recall@K" value={activeEvaluationMetrics.retrieval_recall_at_k} tone="coral" />
              <Metric label="MRR" value={activeEvaluationMetrics.mrr} tone="lavender" />
              <Metric label="Semantic similarity" value={activeEvaluationMetrics.semantic_similarity} tone="blue" />
              <Metric label="LLM judge faithfulness" value={activeEvaluationMetrics.llm_judge_faithfulness} tone="mint" />
              <Metric label="Exact match" value={activeEvaluationMetrics.exact_match} tone="coral" />
            </div>}
            {evalData?.results?.map((result, index) =>
              <article className="evaluation-result" key={`${result.question}-${index}`}>
                <h3>{result.question}</h3>
                <p className="evaluation-answer">{result.answer}</p>
                <small>Dataset {result.dataset_version} · {result.generation_mode} · {result.retrieved_chunks} retrieved chunks</small>
                {result.extraction?.entities?.length > 0 && <>
                  <h4>Extracted facts and source evidence</h4>
                  <div className="extracted-fact-list">{result.extraction.entities.map((fact, factIndex) =>
                    <article key={`${fact.type}-${fact.name}-${factIndex}`}>
                      <strong>{fact.name}</strong><span>{fact.type}</span>
                      <blockquote>{fact.evidence?.text || "No evidence quote returned."}</blockquote>
                      <small>{fact.evidence?.source_document_id || "Unknown document"}
                        {fact.evidence?.source_chunk_id ? ` · chunk ${fact.evidence.source_chunk_id}` : ""}
                      </small>
                    </article>
                  )}</div>
                </>}
                {result.extraction?.relationships?.length > 0 && <>
                  <h4>Supported relationships</h4>
                  <ul className="relationship-results">{result.extraction.relationships.map((relation, relationIndex) =>
                    <li key={`${relation.relation}-${relationIndex}`}>
                      <strong>{relation.source} — {relation.relation} → {relation.target}</strong>
                      <blockquote>{relation.evidence?.text || "No evidence quote returned."}</blockquote>
                      <small>{relation.evidence?.source_document_id || "Unknown document"}
                        {relation.evidence?.source_chunk_id ? ` · chunk ${relation.evidence.source_chunk_id}` : ""}
                      </small>
                    </li>
                  )}</ul>
                </>}
                {result.retrieved_sources?.length > 0 && <>
                  <h4>Retrieved sources</h4>
                  <div className="retrieved-source-list">{result.retrieved_sources.map((source, sourceIndex) =>
                    <details key={`${source.chunk_id}-${sourceIndex}`}>
                      <summary>{source.filename || source.document_id} · chunk {source.chunk_index} · score {source.score ?? "—"}</summary>
                      <p>{source.evidence_preview}</p>
                      <small>Document {source.document_id || "unknown"} · chunk ID {source.chunk_id || "not recorded"}</small>
                    </details>
                  )}</div>
                </>}
              </article>
            )}
          </div>
        )}

        {tab === "Golden Datasets" && (
          <div className="panel">
            <SectionTitle title="Golden dataset editor" subtitle="Versioned examples can include extraction labels, source chunks, and relevance judgments" />
            <textarea className="dataset-editor" value={datasetText} onChange={(event) => setDatasetText(event.target.value)} />
            <div className="dataset-actions">
              <button className="primary-button" onClick={saveGoldenDataset}>Save examples</button>
              <button className="secondary-button" onClick={() => setTab("Evaluation")}>Open evaluation</button>
            </div>
            {goldenExamples.length > 0 && <div className="saved-examples">
              <h3>Saved examples ({goldenExamples.length})</h3>
              {goldenExamples.map((example) => <div key={example.id}><span>{example.question}<small>Dataset version: {example.dataset_version || "unversioned"}</small></span><button className="icon-button" title="Delete golden example" onClick={() => deleteGoldenExample(example.id)}><Trash2 size={15} /></button></div>)}
            </div>}
          </div>
        )}

        {tab === "Workflow" && (
          <div className="panel">
            <SectionTitle title="Workflow execution monitor" subtitle="Retrieval → answer generation → advisory judge" />
            <textarea value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Enter a workflow question…" />
            <button className="primary-button" disabled={busy || question.trim().length < 2} onClick={runWorkflow}>{busy ? "Running…" : "Run workflow"}</button>
            {workflowData && <div className="workflow-result">
              <div className="trace">{workflowData.trace?.map((step) => <span key={step.stage}><CheckCircle2 size={15} />{step.stage} · {step.status}</span>)}</div>
              <h3>Answer</h3><p>{workflowData.answer}</p>
              <h3>Advisory judge</h3><p>{workflowData.judge?.reason || "No judge result."}</p>
            </div>}
          </div>
        )}

        {tab === "Settings" && (
          <div className="panel">
            <SectionTitle title="API and provider configuration" subtitle="Configure backend services through environment variables" />
            <div className="settings-grid">
              <article><strong>{providerName} · {providerStatus?.status || "checking"}</strong><p>{providerConfiguration} The API never returns key contents.</p><button className="secondary-button" onClick={() => api("/llm/validate", { method: "POST" }).then(setProviderStatus).catch((error) => setNotice(error.message))}>Validate credentials</button></article>
              <article><strong>Vector backend</strong><p>Set CHROMA_PERSIST_DIR for persistent vector storage. TF-IDF fallback remains available.</p></article>
              <article><strong>Neo4j</strong><p>Set NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD to persist the graph. NetworkX remains the local graph.</p></article>
            </div>
          </div>
        )}

        <footer><strong>INSUREGRAPH AI</strong><span>Transparent, evidence-grounded document intelligence</span></footer>
      </main>
    </div>
  );
}

function Metric({ icon: Icon, label, value, tone = "lavender" }: {icon?: React.ComponentType<any>; label: string; value: any; tone?: string}) {
  return <article className={`metric-card ${tone}`}><div className="metric-icon">{Icon && <Icon size={18} />}</div><div><strong>{value}</strong><span>{label}</span></div></article>;
}

function SectionTitle({ title, subtitle }) {
  return <div className="section-title"><div><h2>{title}</h2><p>{subtitle}</p></div></div>;
}

function Empty({ icon: Icon, text }) {
  return <div className="empty-state"><Icon size={28} /><p>{text}</p></div>;
}

function Answer({ answer }) {
  return <div className="answer-card">
    <div className="answer-heading"><strong>ANSWER</strong><span>{answer.generation_mode}</span></div>
    <p>{answer.answer}</p>
    <h3>Retrieved evidence ({answer.sources?.length || 0})</h3>
    {answer.sources?.map((source, index) =>
      <details key={index}><summary>{source.filename} · chunk {source.chunk_index} · score {source.score ?? "—"}</summary><p>{source.text}</p></details>
    )}
  </div>;
}

type AuthenticationLandingProps = {
  mode: AuthMode;
  onModeChange: (mode: AuthMode) => void;
  email: string;
  onEmailChange: (value: string) => void;
  password: string;
  onPasswordChange: (value: string) => void;
  onSubmit: (event: React.FormEvent<HTMLFormElement>) => void;
  message: string;
  messageType: "info" | "success" | "error";
  busy: boolean;
  checking: boolean;
  onRetry: () => void;
};

function AuthenticationLanding({
  mode,
  onModeChange,
  email,
  onEmailChange,
  password,
  onPasswordChange,
  onSubmit,
  message,
  messageType,
  busy,
  checking,
  onRetry
}: AuthenticationLandingProps) {
  return (
    <div className="auth-page">
      <header className="auth-header">
        <div className="auth-brand">
          <div className="brand-mark"><BrainCircuit size={22} /></div>
          <div>
            <strong>InsureGraph AI</strong>
            <span>DOCUMENT INTELLIGENCE</span>
          </div>
        </div>
        <span className="auth-secure-label"><ShieldCheck size={16} /> Secure workspace</span>
      </header>

      <main className="auth-layout">
        <section className="auth-intro">
          <span className="auth-kicker"><span /> EVIDENCE-GROUNDED INSURANCE INTELLIGENCE</span>
          <h1>Welcome to a clearer view of your coverage.</h1>
          <p>
            Bring policies, claims, and supporting evidence together. Explore
            connected knowledge and get grounded answers in one secure workspace.
          </p>
          <div className="auth-highlights">
            <div><ShieldCheck size={18} /><span>Private, account-protected workspace</span></div>
            <div><Network size={18} /><span>Documents connected to meaningful context</span></div>
            <div><MessageSquare size={18} /><span>Answers you can trace back to evidence</span></div>
          </div>
          <div className="auth-illustration" aria-hidden="true">
            <div className="auth-illustration-core"><BrainCircuit size={58} /></div>
            <span className="auth-node auth-node-one">POLICY</span>
            <span className="auth-node auth-node-two">CLAIM</span>
            <span className="auth-node auth-node-three">EVIDENCE</span>
          </div>
        </section>

        <section className="auth-card" aria-labelledby="auth-title">
          {checking ? (
            <div className="auth-checking">
              <div className="auth-checking-mark"><ShieldCheck size={25} /></div>
              <h2 id="auth-title">Verifying your session</h2>
              <p>Your workspace will open after your session is confirmed.</p>
              {message && <div className={`auth-message ${messageType}`} role="status">{message}</div>}
              <button className="primary-button" type="button" onClick={onRetry}>
                Retry verification <ArrowRight size={16} />
              </button>
            </div>
          ) : (
            <>
              <div className="auth-card-heading">
                <span>YOUR WORKSPACE</span>
                <h2 id="auth-title">{mode === "login" ? "Welcome back" : "Create your account"}</h2>
                <p>{mode === "login" ? "Sign in to continue to InsureGraph AI." : "Start building a connected view of your insurance documents."}</p>
              </div>

              <div className="auth-tabs" role="tablist" aria-label="Authentication options">
                <button
                  type="button"
                  role="tab"
                  aria-selected={mode === "login"}
                  className={mode === "login" ? "active" : ""}
                  onClick={() => onModeChange("login")}
                >
                  Login
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={mode === "register"}
                  className={mode === "register" ? "active" : ""}
                  onClick={() => onModeChange("register")}
                >
                  Register
                </button>
              </div>

              <form className="auth-form" onSubmit={onSubmit}>
                <label htmlFor="auth-email">Email address</label>
                <input
                  id="auth-email"
                  type="email"
                  value={email}
                  onChange={(event) => onEmailChange(event.target.value)}
                  placeholder="you@example.com"
                  autoComplete="email"
                  maxLength={320}
                  required
                />
                <label htmlFor="auth-password">Password</label>
                <input
                  id="auth-password"
                  type="password"
                  value={password}
                  onChange={(event) => onPasswordChange(event.target.value)}
                  placeholder={mode === "register" ? "At least 12 characters" : "Enter your password"}
                  autoComplete={mode === "login" ? "current-password" : "new-password"}
                  minLength={mode === "register" ? 12 : 1}
                  maxLength={256}
                  required
                />
                {mode === "register" && (
                  <small className="auth-field-hint">Use at least 12 characters for your password.</small>
                )}
                {message && <div className={`auth-message ${messageType}`} role={messageType === "error" ? "alert" : "status"}>{message}</div>}
                <button
                  className="primary-button auth-submit"
                  type="submit"
                  disabled={busy || !email.trim() || !password || (mode === "register" && password.length < 12)}
                >
                  {busy ? "Please wait..." : mode === "login" ? "Sign in" : "Create account"}
                  {!busy && <ArrowRight size={17} />}
                </button>
              </form>

              <p className="auth-privacy-note">
                <ShieldCheck size={15} /> Your access token stays in this browser session.
              </p>
            </>
          )}
        </section>
      </main>

      <footer className="auth-footer">
        <span>INSUREGRAPH AI</span>
        <span>Transparent, evidence-grounded document intelligence</span>
      </footer>
    </div>
  );
}
