import React, { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Activity, AlertCircle, ArrowRight, BrainCircuit, CheckCircle2, ChevronRight,
  Database, Download, FileText, FolderKanban, Network, RefreshCw, Search,
  Settings, ShieldCheck, Trash2, UploadCloud, Workflow, MessageSquare, History,
  LogOut, Menu, X, RotateCcw, ZoomIn, ZoomOut
} from "lucide-react";

const API = (import.meta.env.VITE_API_URL || "http://localhost:8000") + "/api";
const AUTH_EXPIRED_EVENT = "insuregraph:auth-expired";
const HEALTH_CHECK_TIMEOUT_MS = 8_000;
const HEALTH_RETRY_DELAY_MS = 1_000;
const HEALTH_RETRY_TIMEOUT_MS = 20_000;
const HEALTH_CHECK_TIMEOUT_MESSAGE = "The backend health check timed out. Check your connection and retry.";
const REFRESH_FEEDBACK_RESET_MS = 1_500;
const AUTH_VERIFICATION_TIMEOUT_MS = 10_000;
const ACCESS_TOKEN_KEY = "insuregraph.access_token";
const SELECTED_CONVERSATION_KEY = "insuregraph.selected_conversation";
type AuthMode = "login" | "register";
type AuthState = "checking" | "unauthenticated" | "authenticated";
type ChatAnswerMode = "auto" | "documents" | "general";
type ChatAnswerType = "document_grounded" | "general_ai" | "insufficient_context" | "legacy_unclassified";
type UserPreferences = {
  default_answer_mode: ChatAnswerMode;
  default_top_k: number;
  default_min_score: number;
};
type WorkflowHistoryRun = {
  id: string;
  question: string;
  status: string;
  trace: Array<{ stage: string; status: string }>;
  result: unknown;
  error?: string | null;
  error_code?: string | null;
  error_type?: string | null;
  created_at: string;
};
type DashboardActivity = {
  id: string;
  type: "document" | "chat" | "evaluation" | "workflow";
  title: string;
  status: string;
  created_at: string;
};
type RefreshFeedback = "idle" | "loading" | "success" | "error";
type HealthCheckOutcome = "success" | "failure" | "cancelled";
type RefreshTaskResult = {
  feedback: RefreshFeedback;
  error?: unknown;
};
const REFRESH_BUTTON_LABELS: Record<RefreshFeedback, string> = {
  idle: "Refresh workspace",
  loading: "Refreshing workspace",
  success: "Workspace refresh successful",
  error: "Workspace refresh failed",
};
const REFRESH_BUTTON_TOOLTIPS: Record<RefreshFeedback, string> = {
  idle: "Refresh workspace health and data",
  loading: "Refreshing workspace...",
  success: "Workspace refreshed successfully",
  error: "Workspace refresh failed",
};

export async function runWorkspaceRefreshTasks(
  workspaceRefresh: () => Promise<void>,
  healthCheck: () => Promise<HealthCheckOutcome>,
): Promise<RefreshTaskResult> {
  const [workspaceResult, healthResult] = await Promise.allSettled([
    Promise.resolve().then(workspaceRefresh),
    Promise.resolve().then(healthCheck),
  ]);
  if (workspaceResult.status === "rejected") {
    return { feedback: "error", error: workspaceResult.reason };
  }
  if (healthResult.status === "rejected") {
    return { feedback: "error", error: healthResult.reason };
  }
  if (healthResult.value === "cancelled") return { feedback: "idle" };
  return {
    feedback: healthResult.value === "success" ? "success" : "error",
  };
}
const SECTION_PATHS = {
  Overview: "/",
  Documents: "/documents",
  "AI Assistant": "/ai-assistant",
  "Chat History": "/chat-history",
  "Knowledge Graph": "/knowledge-graph",
  Evaluation: "/evaluation",
  "Golden Datasets": "/golden-datasets",
  Workflow: "/workflow",
  Settings: "/settings"
} as const;
type WorkspaceSection = keyof typeof SECTION_PATHS;
const PATH_SECTIONS: Record<string, WorkspaceSection> = {
  "/": "Overview",
  "/documents": "Documents",
  "/ai-assistant": "AI Assistant",
  "/chat-history": "Chat History",
  "/knowledge-graph": "Knowledge Graph",
  "/evaluation": "Evaluation",
  "/golden-datasets": "Golden Datasets",
  "/workflow": "Workflow",
  "/settings": "Settings"
};
type GraphNode = { id: string; label?: string; type?: string };
type GraphEdge = {
  source: string;
  target: string;
  asserted_source?: string;
  asserted_target?: string;
  relation?: string;
  provenance?: string;
  inferred?: boolean;
  document_id?: string | null;
  evidence_text?: string;
  start_char?: number;
  end_char?: number;
};
type GraphData = { nodes: GraphNode[]; edges: GraphEdge[]; message?: string };
type GraphViewport = { x: number; y: number; scale: number };
type GraphPanStart = { clientX: number; clientY: number; viewport: GraphViewport };
const GRAPH_CANVAS_WIDTH = 1000;
const GRAPH_CANVAS_HEIGHT = 560;
const GRAPH_MAX_VISIBLE_NODES = 40;
function graphEdgeDirection(
  edge: GraphEdge,
  nodesById: Map<string, GraphNode>,
): { source: string; target: string } | null {
  if (edge.relation === "MENTIONS") {
    const sourceIsDocument = nodesById.get(edge.source)?.type?.toUpperCase() === "DOCUMENT";
    const targetIsDocument = nodesById.get(edge.target)?.type?.toUpperCase() === "DOCUMENT";
    if (sourceIsDocument) return { source: edge.source, target: edge.target };
    if (targetIsDocument) return { source: edge.target, target: edge.source };
  }
  if (edge.asserted_source && edge.asserted_target) {
    return { source: edge.asserted_source, target: edge.asserted_target };
  }
  if (edge.relation && edge.relation !== "CO_OCCURS") {
    return { source: edge.source, target: edge.target };
  }
  return null;
}
type DocumentRecord = {
  id: string;
  filename: string;
  characters?: number;
  chunks?: number;
  entities?: number;
  status: string;
  error?: { error_message?: string } | null;
};
type EvaluationHistoryRun = {
  id: string;
  metrics: Record<string, unknown>;
  methodology: string;
  dataset_id?: string | null;
  dataset_name?: string | null;
  dataset_version?: string | null;
  schema_version?: number | null;
  dataset_version_id?: string | null;
  created_at: string;
};
type GoldenDatasetSummary = {
  id: string;
  name: string;
  legacy: boolean;
  version_count?: number;
  created_at: string;
  updated_at: string;
};
type GoldenDatasetVersionSummary = {
  version: string;
  schema_version: number;
  status: "draft" | "published";
  corpus_mode: "explicit" | "owner";
  published_at?: string | null;
  created_at: string;
  updated_at: string;
  example_count?: number;
  chunk_count?: number;
};
type GoldenDatasetExample = {
  id: string;
  question: string;
  expected_answer?: string;
  expected_keywords?: string[];
  expected_entities?: string[];
  expected_extracted_entities?: Array<{ name: string; type: string }>;
  expected_relationships?: Array<{ source: string; relation: string; target: string }>;
  relevant_document_ids?: string[];
  relevant_chunk_ids?: string[];
  extraction_text?: string | null;
  evaluate_extraction?: boolean;
  dataset_version?: string;
  top_k?: number;
  min_score?: number;
  position?: number;
};
type GoldenDatasetVersionDetail = {
  dataset_id: string;
  version: string;
  schema_version: number;
  status: "draft" | "published";
  corpus_mode: "explicit" | "owner";
  chunks: Array<{ id: string; document_id: string; filename: string; chunk_index: number; text: string }>;
  examples: GoldenDatasetExample[];
};
type ChatConversation = {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
  preview?: string;
};
type ChatConversationMessage = {
  id: string;
  turn_id?: string;
  role: "user" | "assistant";
  content: string;
  created_at?: string;
  generation_mode?: string;
  answer_type?: ChatAnswerType;
  answer_label?: string;
  sources?: Array<{ source_id: string; filename: string; text: string; score?: number | null }>;
  state?: "loading" | "error";
  retryQuestion?: string;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isGraphData(value: unknown): value is GraphData {
  if (
    !isRecord(value)
    || !Array.isArray(value.nodes)
    || !Array.isArray(value.edges)
    || (value.message !== undefined && typeof value.message !== "string")
  ) return false;
  const optionalString = (record: Record<string, unknown>, key: string) =>
    record[key] === undefined || typeof record[key] === "string";
  return value.nodes.every((node) =>
    isRecord(node)
    && typeof node.id === "string"
    && optionalString(node, "label")
    && optionalString(node, "type")
  ) && value.edges.every((edge) =>
    isRecord(edge)
    && typeof edge.source === "string"
    && typeof edge.target === "string"
    && optionalString(edge, "asserted_source")
    && optionalString(edge, "asserted_target")
    && optionalString(edge, "relation")
    && optionalString(edge, "provenance")
    && (edge.document_id === undefined || edge.document_id === null || typeof edge.document_id === "string")
    && optionalString(edge, "evidence_text")
    && (edge.inferred === undefined || typeof edge.inferred === "boolean")
    && (edge.start_char === undefined || typeof edge.start_char === "number")
    && (edge.end_char === undefined || typeof edge.end_char === "number")
  );
}

function normalizeChatSources(value: unknown): NonNullable<ChatConversationMessage["sources"]> {
  if (!Array.isArray(value)) return [];
  return value.flatMap((source): NonNullable<ChatConversationMessage["sources"]> => {
    if (!isRecord(source) || typeof source.source_id !== "string" || !source.source_id.trim()) return [];
    return [{
      source_id: source.source_id,
      filename: typeof source.filename === "string" ? source.filename : "Filename unavailable",
      text: typeof source.text === "string" ? source.text : "Source excerpt unavailable.",
      ...(typeof source.score === "number" || source.score === null ? { score: source.score } : {})
    }];
  });
}

function normalizeChatMessages(value: unknown): ChatConversationMessage[] {
  if (!Array.isArray(value)) throw new Error("The conversation response was incomplete. Refresh and try again.");
  return value.map((message) => {
    if (
      !isRecord(message)
      || (message.role !== "user" && message.role !== "assistant")
      || typeof message.id !== "string"
      || typeof message.content !== "string"
    ) {
      throw new Error("The conversation response was incomplete. Refresh and try again.");
    }
    return {
      id: message.id,
      role: message.role,
      content: message.content,
      ...(typeof message.turn_id === "string" ? { turn_id: message.turn_id } : {}),
      ...(typeof message.created_at === "string" ? { created_at: message.created_at } : {}),
      ...(typeof message.generation_mode === "string" ? { generation_mode: message.generation_mode } : {}),
      ...(message.answer_type === "document_grounded"
        || message.answer_type === "general_ai"
        || message.answer_type === "insufficient_context"
        || message.answer_type === "legacy_unclassified"
        ? { answer_type: message.answer_type }
        : {}),
      ...(typeof message.answer_label === "string" ? { answer_label: message.answer_label } : {}),
      sources: normalizeChatSources(message.sources)
    };
  });
}

function normalizeChatConversations(value: unknown): ChatConversation[] {
  if (!Array.isArray(value)) throw new Error("The conversation list response was incomplete. Refresh and try again.");
  return value.map((conversation) => {
    if (
      !isRecord(conversation)
      || typeof conversation.id !== "string"
      || typeof conversation.title !== "string"
      || typeof conversation.created_at !== "string"
      || typeof conversation.updated_at !== "string"
      || typeof conversation.message_count !== "number"
      || !Number.isFinite(conversation.message_count)
      || conversation.message_count < 0
    ) {
      throw new Error("The conversation list response was incomplete. Refresh and try again.");
    }
    return {
      id: conversation.id,
      title: conversation.title,
      created_at: conversation.created_at,
      updated_at: conversation.updated_at,
      message_count: conversation.message_count,
      preview: typeof conversation.preview === "string" ? conversation.preview : ""
    };
  });
}

function normalizeEvaluationHistory(value: unknown): EvaluationHistoryRun[] {
  if (!Array.isArray(value)) {
    throw new Error("The evaluation history response was incomplete.");
  }
  return value.map((run) => {
    if (
      !isRecord(run)
      || typeof run.id !== "string"
      || !isRecord(run.metrics)
      || typeof run.methodology !== "string"
      || typeof run.created_at !== "string"
    ) {
      throw new Error("The evaluation history response was incomplete.");
    }
    return {
      id: run.id,
      metrics: run.metrics,
      methodology: run.methodology,
      dataset_id: typeof run.dataset_id === "string" ? run.dataset_id : null,
      dataset_name: typeof run.dataset_name === "string" ? run.dataset_name : null,
      dataset_version: typeof run.dataset_version === "string" ? run.dataset_version : null,
      schema_version: typeof run.schema_version === "number" ? run.schema_version : null,
      dataset_version_id:
        typeof run.dataset_version_id === "string" ? run.dataset_version_id : null,
      created_at: run.created_at
    };
  });
}

const EVALUATION_HISTORY_METRICS = [
  { key: "precision", label: "Precision" },
  { key: "recall", label: "Recall" },
  { key: "f1", label: "F1" },
  { key: "llm_judge_faithfulness", label: "Faithfulness (LLM judge)" },
  { key: "llm_judge_relevance", label: "Relevance (LLM judge)" }
] as const;

function formatRelevanceScore(score: unknown): string {
  return typeof score === "number" && Number.isFinite(score) ? score.toFixed(2) : "N/A";
}

export class AssistantErrorBoundary extends React.Component<
  React.PropsWithChildren,
  { hasError: boolean }
> {
  state = { hasError: false };

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="chat-error" role="alert">
          <span>The AI Assistant could not display this conversation.</span>
          <button onClick={() => window.location.reload()}>Reload AI Assistant</button>
        </div>
      );
    }
    return this.props.children;
  }
}

async function apiFetch(path: string, options: RequestInit = {}): Promise<Response> {
  const headers = new Headers(options.headers);
  const isPublicEndpoint = ["/health", "/auth/register", "/auth/login"].includes(path);
  const accessToken = isPublicEndpoint ? null : sessionStorage.getItem("insuregraph.access_token");
  if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
  const response = await fetch(API + path, { ...options, headers });
  if (response.status === 401 && !isPublicEndpoint) {
    const currentToken = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (currentToken === accessToken) {
      sessionStorage.removeItem(ACCESS_TOKEN_KEY);
      window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
    }
    throw new Error("Your session expired or is invalid. Sign in again.");
  }
  return response;
}

function apiErrorMessage(data: any): string {
  const detail = data.detail;
  const validationMessages = Array.isArray(detail)
    ? detail
      .map((item) => typeof item?.msg === "string" ? item.msg : "")
      .filter(Boolean)
    : [];
  return validationMessages.length
    ? validationMessages.join(" ")
    : data.status === "unavailable"
    ? "Backend dependencies unavailable. Check the API, database, and queue health."
    : typeof detail === "string"
    ? detail
    : detail?.error_message || detail?.message || "The request failed.";
}

async function api(path: string, options: RequestInit = {}) {
  const response = await apiFetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(apiErrorMessage(data));
  return data;
}

function withRequestTimeout<T>(
  request: (signal: AbortSignal) => Promise<T>,
  timeoutMs: number,
  timeoutMessage: string,
  controller = new AbortController(),
): Promise<T> {
  let timeoutId: ReturnType<typeof window.setTimeout>;
  const timeout = new Promise<never>((_, reject) => {
    timeoutId = window.setTimeout(() => {
      controller.abort();
      reject(new Error(timeoutMessage));
    }, timeoutMs);
  });
  return Promise.race([
    Promise.resolve().then(() => request(controller.signal)),
    timeout
  ]).finally(() => window.clearTimeout(timeoutId));
}

async function apiBlob(path: string): Promise<Blob> {
  const response = await apiFetch(path);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(apiErrorMessage(data));
  }
  return response.blob();
}

export default function App() {
  const [tab, setTab] = useState<WorkspaceSection>(
    () => PATH_SECTIONS[window.location.pathname] || "Overview"
  );
  const [health, setHealth] = useState<any>({ status: "checking" });
  const [healthError, setHealthError] = useState("");
  const [refreshFeedback, setRefreshFeedback] = useState<RefreshFeedback>("idle");
  const healthRef = useRef<any>({ status: "checking" });
  const [authState, setAuthState] = useState<AuthState>(
    () => sessionStorage.getItem(ACCESS_TOKEN_KEY) ? "checking" : "unauthenticated"
  );
  const sessionEpoch = useRef(0);
  const verifiedSessionEpoch = useRef<number | null>(null);
  const initializationRequest = useRef<{ epoch: number; promise: Promise<boolean> } | null>(null);
  const healthCheckSequence = useRef(0);
  const healthCheckInFlight = useRef<Promise<HealthCheckOutcome> | null>(null);
  const healthAbortController = useRef<AbortController | null>(null);
  const healthRetryTimer = useRef<ReturnType<typeof window.setTimeout> | null>(null);
  const refreshFeedbackTimer = useRef<ReturnType<typeof window.setTimeout> | null>(null);
  const refreshInFlight = useRef(false);
  const refreshSequence = useRef(0);
  const dashboardRequest = useRef<{ epoch: number; promise: Promise<void> } | null>(null);
  const initializationStarted = useRef(false);
  const selectedConversationIdRef = useRef<string | null>(
    sessionStorage.getItem(SELECTED_CONVERSATION_KEY)
  );
  const conversationListRequest = useRef<{ epoch: number; promise: Promise<ChatConversation[]> } | null>(null);
  const conversationMessagesRequest = useRef<{ key: string; promise: Promise<ChatConversationMessage[]> } | null>(null);
  const conversationMutationInFlight = useRef(false);
  const evaluationHistorySequence = useRef(0);
  const conversationListSequence = useRef(0);
  const conversationMessagesSequence = useRef(0);
  const conversationListLoadedEpoch = useRef<number | null>(null);
  const chatRequestSequence = useRef(0);
  const createConversationInFlight = useRef(false);
  const [authMessage, setAuthMessage] = useState("");
  const [authMessageType, setAuthMessageType] = useState<"info" | "success" | "error">("info");
  const [authBusy, setAuthBusy] = useState(false);
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [documentSearch, setDocumentSearch] = useState("");
  const [documentStatusFilter, setDocumentStatusFilter] = useState("all");
  const [retryingDocumentId, setRetryingDocumentId] = useState<string | null>(null);
  const [previewDocument, setPreviewDocument] = useState<DocumentRecord | null>(null);
  const [documentPreviewUrl, setDocumentPreviewUrl] = useState<string | null>(null);
  const [documentPreviewLoading, setDocumentPreviewLoading] = useState(false);
  const [documentPreviewEmpty, setDocumentPreviewEmpty] = useState(false);
  const [documentPreviewError, setDocumentPreviewError] = useState("");
  const [documentFileLoading, setDocumentFileLoading] = useState<string | null>(null);
  const documentFileRequest = useRef(0);
  const documentRetryInFlight = useRef(false);
  const [graph, setGraph] = useState<GraphData>({ nodes: [], edges: [] });
  const [graphQueryLoading, setGraphQueryLoading] = useState(false);
  const [graphQueryError, setGraphQueryError] = useState("");
  const [notice, setNotice] = useState("");
  const [noticeType, setNoticeType] = useState<"success" | "info" | "error">("error");
  const [busy, setBusy] = useState(false);
  const [chatBusy, setChatBusy] = useState(false);
  const [answerMode, setAnswerMode] = useState<ChatAnswerMode>("auto");
  const [chatTopK, setChatTopK] = useState(5);
  const [chatMinScore, setChatMinScore] = useState(0);
  const [mobileNav, setMobileNav] = useState(false);
  const [files, setFiles] = useState<File[]>([]);
  const [question, setQuestion] = useState("");
  const [chatDraft, setChatDraft] = useState("");
  const [chatError, setChatError] = useState("");
  const [conversations, setConversations] = useState<ChatConversation[]>([]);
  const [conversationMessages, setConversationMessages] = useState<ChatConversationMessage[]>([]);
  const [selectedConversationId, setSelectedConversationId] = useState<string | null>(
    () => sessionStorage.getItem(SELECTED_CONVERSATION_KEY)
  );
  const [conversationListLoading, setConversationListLoading] = useState(false);
  const [conversationMessagesLoading, setConversationMessagesLoading] = useState(false);
  const [newConversationBusy, setNewConversationBusy] = useState(false);
  const [renamingConversationId, setRenamingConversationId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [conversationMutationId, setConversationMutationId] = useState<string | null>(null);
  const [chatHistorySearch, setChatHistorySearch] = useState("");
  const [entity, setEntity] = useState("");
  const [graphResult, setGraphResult] = useState<GraphData | null>(null);
  const [graphFilter, setGraphFilter] = useState("");
  const [graphTypeFilter, setGraphTypeFilter] = useState("all");
  const [selectedGraphNodeId, setSelectedGraphNodeId] = useState<string | null>(null);
  const [selectedGraphEdge, setSelectedGraphEdge] = useState<{ edge: GraphEdge; index: number } | null>(null);
  const [graphViewport, setGraphViewport] = useState<GraphViewport>({ x: 0, y: 0, scale: 1 });
  const graphPanStart = useRef<GraphPanStart | null>(null);
  const [evalData, setEvalData] = useState<any>(null);
  const [workflowData, setWorkflowData] = useState<any>(null);
  const [evaluationMetrics, setEvaluationMetrics] = useState<any>(null);
  const [dashboardActivity, setDashboardActivity] = useState<DashboardActivity[]>([]);
  const [dashboardActivityLoading, setDashboardActivityLoading] = useState(false);
  const [dashboardActivityError, setDashboardActivityError] = useState("");
  const [evaluationHistory, setEvaluationHistory] = useState<EvaluationHistoryRun[]>([]);
  const [evaluationHistoryLoading, setEvaluationHistoryLoading] = useState(false);
  const [evaluationHistoryError, setEvaluationHistoryError] = useState("");
  const [providerOptIn, setProviderOptIn] = useState(false);
  const [goldenExamples, setGoldenExamples] = useState<any[]>([]);
  const [goldenDatasets, setGoldenDatasets] = useState<GoldenDatasetSummary[]>([]);
  const [selectedGoldenDatasetId, setSelectedGoldenDatasetId] = useState("");
  const [goldenDatasetName, setGoldenDatasetName] = useState("");
  const [goldenDatasetVersion, setGoldenDatasetVersion] = useState("1.0.0");
  const [goldenDatasetDetail, setGoldenDatasetDetail] = useState<{
    id: string;
    name: string;
    legacy: boolean;
    versions: GoldenDatasetVersionSummary[];
  } | null>(null);
  const [selectedGoldenDatasetVersion, setSelectedGoldenDatasetVersion] = useState("");
  const [goldenDatasetVersionDetail, setGoldenDatasetVersionDetail] =
    useState<GoldenDatasetVersionDetail | null>(null);
  const [editingGoldenExampleId, setEditingGoldenExampleId] = useState("");
  const [providerStatus, setProviderStatus] = useState<any>(null);
  const [providerValidationBusy, setProviderValidationBusy] = useState(false);
  const [settingsEmail, setSettingsEmail] = useState("");
  const [settingsPreferences, setSettingsPreferences] = useState<UserPreferences>({
    default_answer_mode: "auto",
    default_top_k: 5,
    default_min_score: 0,
  });
  const [workflowHistory, setWorkflowHistory] = useState<WorkflowHistoryRun[]>([]);
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authMode, setAuthMode] = useState<AuthMode>("login");
  const authenticated = authState === "authenticated";
  const providerName = providerStatus?.provider === "openai" ? "OpenAI" : "Gemini";
  const providerConfiguration = providerStatus?.provider === "openai"
    ? "Set AI_PROVIDER=openai, OPENAI_API_KEY and OPENAI_MODEL in backend/.env."
    : "Set AI_PROVIDER=gemini, GEMINI_API_KEY and GEMINI_MODEL in backend/.env.";
  const [datasetText, setDatasetText] = useState('{\n  "dataset_id": "insurance-demo",\n  "version": "1.0.0",\n  "schema_version": 1,\n  "chunks": [],\n  "examples": [\n    {\n      "question": "Which claim appears in the source?",\n      "expected_answer": "",\n      "expected_keywords": ["CLM-12345"],\n      "expected_entities": ["CLM-12345"],\n      "expected_extracted_entities": [{"name": "CLM-12345", "type": "CLAIM"}],\n      "expected_relationships": [],\n      "relevant_document_ids": [],\n      "relevant_chunk_ids": [],\n      "extraction_text": "Claim CLM-12345 is active.",\n      "evaluate_extraction": true,\n      "top_k": 5,\n      "min_score": 0.0\n    }\n  ]\n}');

  function showNotice(message: string, type: "success" | "info" | "error" = "error") {
    setNotice(message);
    setNoticeType(type);
  }

  useEffect(() => {
    if (!documentPreviewUrl) return;
    return () => URL.revokeObjectURL(documentPreviewUrl);
  }, [documentPreviewUrl]);

  function closeDocumentPreview() {
    documentFileRequest.current += 1;
    setPreviewDocument(null);
    setDocumentPreviewUrl(null);
    setDocumentPreviewLoading(false);
    setDocumentPreviewEmpty(false);
    setDocumentPreviewError("");
  }

  async function downloadDocument(item: DocumentRecord) {
    const requestId = ++documentFileRequest.current;
    setDocumentFileLoading(item.id);
    try {
      const blob = await apiBlob(`/documents/${encodeURIComponent(item.id)}/file`);
      if (requestId !== documentFileRequest.current) return;
      if (!blob.size) {
        showNotice("This document has no file content to download.");
        return;
      }
      const objectUrl = URL.createObjectURL(blob);
      const anchor = window.document.createElement("a");
      anchor.href = objectUrl;
      anchor.download = item.filename;
      window.document.body.append(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
    } catch (error) {
      if (requestId === documentFileRequest.current) {
        showNotice(error instanceof Error ? error.message : "Could not download this document.");
      }
    } finally {
      if (requestId === documentFileRequest.current) setDocumentFileLoading(null);
    }
  }

  async function openDocument(item: DocumentRecord) {
    if (!item.filename.toLowerCase().endsWith(".pdf")) {
      closeDocumentPreview();
      await downloadDocument(item);
      return;
    }

    const requestId = ++documentFileRequest.current;
    setDocumentFileLoading(null);
    setPreviewDocument(item);
    setDocumentPreviewUrl(null);
    setDocumentPreviewLoading(true);
    setDocumentPreviewEmpty(false);
    setDocumentPreviewError("");
    try {
      const blob = await apiBlob(`/documents/${encodeURIComponent(item.id)}/file`);
      if (requestId !== documentFileRequest.current) return;
      if (!blob.size) {
        setDocumentPreviewEmpty(true);
      } else {
        setDocumentPreviewUrl(URL.createObjectURL(blob));
      }
    } catch (error) {
      if (requestId === documentFileRequest.current) {
        setDocumentPreviewError(error instanceof Error ? error.message : "Could not preview this document.");
      }
    } finally {
      if (requestId === documentFileRequest.current) setDocumentPreviewLoading(false);
    }
  }

  async function retryDocument(item: DocumentRecord) {
    if (documentRetryInFlight.current) return;
    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (!token || verifiedSessionEpoch.current !== epoch) return;
    documentRetryInFlight.current = true;
    setRetryingDocumentId(item.id);
    try {
      const retried = await api(`/documents/${encodeURIComponent(item.id)}/retry`, { method: "POST" });
      if (!isSessionCurrent(epoch, token) || verifiedSessionEpoch.current !== epoch) return;
      if (!isRecord(retried) || typeof retried.status !== "string") {
        throw new Error("The retry response was incomplete. Refresh the document list and check its status.");
      }
      setDocuments((current) => current.map((document) =>
        document.id === item.id ? { ...document, ...retried } : document
      ));
      try {
        const [latestDocuments, latestGraph] = await Promise.all([
          api("/documents"),
          api("/graph"),
        ]);
        if (!Array.isArray(latestDocuments) || !isGraphData(latestGraph)) {
          throw new Error("The refreshed document or graph response was incomplete.");
        }
        if (!isSessionCurrent(epoch, token) || verifiedSessionEpoch.current !== epoch) return;
        setDocuments(latestDocuments);
        setGraph(latestGraph);
      } catch (error) {
        if (!isSessionCurrent(epoch, token) || verifiedSessionEpoch.current !== epoch) return;
        showNotice(
          `Retry returned ${retried.status} for ${item.filename}, but the latest document and graph state could not be refreshed: ${error instanceof Error ? error.message : "unknown error"}`,
          "error",
        );
        return;
      }
      if (retried.status === "FAILED") {
        const retryError = isRecord(retried.error) && typeof retried.error.error_message === "string"
          ? retried.error.error_message
          : `Retry failed for ${item.filename}.`;
        showNotice(
          retryError,
          "error",
        );
      } else if (retried.status === "QUEUED" || retried.status === "PROCESSING") {
        showNotice(`Retry queued for ${item.filename}.`, "success");
      } else if (retried.status === "COMPLETED") {
        showNotice(`${item.filename} was processed successfully.`, "success");
      } else {
        showNotice(`Retry returned status ${retried.status} for ${item.filename}.`, "info");
      }
    } catch (error) {
      if (isSessionCurrent(epoch, token) && verifiedSessionEpoch.current === epoch) {
        showNotice(error instanceof Error ? error.message : `Could not retry ${item.filename}.`, "error");
      }
    } finally {
      documentRetryInFlight.current = false;
      setRetryingDocumentId(null);
    }
  }

  function navigateToSection(section: WorkspaceSection) {
    const path = SECTION_PATHS[section];
    if (window.location.pathname !== path) {
      window.history.pushState({ section }, "", path);
    }
    setTab(section);
  }

  function selectConversation(id: string | null) {
    const changed = selectedConversationIdRef.current !== id;
    selectedConversationIdRef.current = id;
    setSelectedConversationId(id);
    if (id) sessionStorage.setItem(SELECTED_CONVERSATION_KEY, id);
    else sessionStorage.removeItem(SELECTED_CONVERSATION_KEY);
    if (changed) {
      conversationMessagesSequence.current += 1;
      conversationMessagesRequest.current = null;
      setConversationMessages([]);
      setChatError("");
      setConversationMessagesLoading(Boolean(id));
    }
  }

  function clearWorkspaceData() {
    chatRequestSequence.current += 1;
    closeDocumentPreview();
    setDocumentFileLoading(null);
    setDocuments([]);
    setDocumentSearch("");
    setDocumentStatusFilter("all");
    setRetryingDocumentId(null);
    setGraph({ nodes: [], edges: [] });
    setGraphResult(null);
    setGraphFilter("");
    setGraphTypeFilter("all");
    setSelectedGraphNodeId(null);
    setSelectedGraphEdge(null);
    setGraphViewport({ x: 0, y: 0, scale: 1 });
    setEvaluationMetrics(null);
    setDashboardActivity([]);
    setDashboardActivityLoading(false);
    setDashboardActivityError("");
    evaluationHistorySequence.current += 1;
    setEvaluationHistory([]);
    setEvaluationHistoryLoading(false);
    setEvaluationHistoryError("");
    setConversations([]);
    setConversationMessages([]);
    selectConversation(null);
    setConversationListLoading(false);
    setConversationMessagesLoading(false);
    conversationListLoadedEpoch.current = null;
    setChatError("");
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

  useEffect(() => {
    const synchronizeSection = () => {
      const section = PATH_SECTIONS[window.location.pathname];
      if (section) {
        setTab(section);
      } else {
        window.history.replaceState({ section: "Overview" }, "", SECTION_PATHS.Overview);
        setTab("Overview");
      }
      setMobileNav(false);
    };

    if (!PATH_SECTIONS[window.location.pathname]) {
      window.history.replaceState({ section: "Overview" }, "", SECTION_PATHS.Overview);
    }
    window.addEventListener("popstate", synchronizeSection);
    return () => window.removeEventListener("popstate", synchronizeSection);
  }, []);

  async function loadDashboardData(epoch: number, token: string, healthSnapshot: any): Promise<void> {
    if (!isSessionCurrent(epoch, token) || verifiedSessionEpoch.current !== epoch) return;
    if (dashboardRequest.current?.epoch === epoch) return dashboardRequest.current.promise;

    const request = (async () => {
      setDashboardActivityLoading(true);
      setDashboardActivityError("");
      try {
        const [documentsResult, graphResult, metricsResult, activityResult] =
          await Promise.allSettled([
            api("/documents"),
            api("/graph"),
            api("/evaluation/metrics"),
            api("/dashboard/activity"),
          ]);
        if (!isSessionCurrent(epoch, token) || verifiedSessionEpoch.current !== epoch) return;

        if (documentsResult.status === "fulfilled") setDocuments(documentsResult.value);
        if (graphResult.status === "fulfilled") setGraph(graphResult.value);
        if (metricsResult.status === "fulfilled") setEvaluationMetrics(metricsResult.value);
        if (activityResult.status === "fulfilled") {
          if (!Array.isArray(activityResult.value)) {
            setDashboardActivityError("Recent activity response was incomplete.");
          } else {
            setDashboardActivity(activityResult.value.filter((item): item is DashboardActivity =>
              isRecord(item)
              && typeof item.id === "string"
              && (item.type === "document"
                || item.type === "chat"
                || item.type === "evaluation"
                || item.type === "workflow")
              && typeof item.title === "string"
              && typeof item.status === "string"
              && typeof item.created_at === "string"
            ));
          }
        } else {
          setDashboardActivityError(
            activityResult.reason instanceof Error
              ? activityResult.reason.message
              : "Could not load recent activity."
          );
        }

        const failures = [
          documentsResult.status === "rejected" ? "documents" : null,
          graphResult.status === "rejected" ? "the knowledge graph" : null,
          metricsResult.status === "rejected" ? "evaluation metrics" : null,
        ].filter((failure): failure is string => failure !== null);
        if (failures.length) {
          showNotice(`Could not load ${failures.join(", ")}. Select Refresh to retry.`);
        } else if (healthSnapshot.processing_ready === false) {
          showNotice(
            "The API is available, but its background worker is offline. Queued processing will wait for a worker.",
            "info",
          );
        } else {
          setNotice("");
        }
      } finally {
        if (isSessionCurrent(epoch, token)) setDashboardActivityLoading(false);
      }
    })();

    const trackedRequest = request.finally(() => {
      if (dashboardRequest.current?.promise === trackedRequest) dashboardRequest.current = null;
    });
    dashboardRequest.current = { epoch, promise: trackedRequest };
    return trackedRequest;
  }

  async function loadEvaluationHistory(): Promise<void> {
    const requestId = ++evaluationHistorySequence.current;
    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (
      !token
      || !isSessionCurrent(epoch, token)
      || verifiedSessionEpoch.current !== epoch
    ) {
      return;
    }

    setEvaluationHistoryLoading(true);
    setEvaluationHistoryError("");
    try {
      const history = normalizeEvaluationHistory(await api("/evaluation/history"));
      if (
        requestId !== evaluationHistorySequence.current
        || !isSessionCurrent(epoch, token)
        || verifiedSessionEpoch.current !== epoch
      ) {
        return;
      }
      setEvaluationHistory(history);
    } catch (error) {
      if (
        requestId === evaluationHistorySequence.current
        && isSessionCurrent(epoch, token)
        && verifiedSessionEpoch.current === epoch
      ) {
        setEvaluationHistoryError(
          error instanceof Error ? error.message : "Could not load evaluation history."
        );
      }
    } finally {
      if (
        requestId === evaluationHistorySequence.current
        && isSessionCurrent(epoch, token)
      ) {
        setEvaluationHistoryLoading(false);
      }
    }
  }

  async function loadUserSettings(): Promise<void> {
      try {
        const settings = await api("/settings");
        if (
          !isRecord(settings)
          || typeof settings.email !== "string"
          || !isRecord(settings.preferences)
        ) {
          throw new Error("The settings response was incomplete.");
        }
        const preferences = settings.preferences;
        const answerModePreference = preferences.default_answer_mode;
        const topKPreference = preferences.default_top_k;
        const minScorePreference = preferences.default_min_score;
        if (
          (answerModePreference !== "auto"
            && answerModePreference !== "documents"
            && answerModePreference !== "general")
          || typeof topKPreference !== "number"
          || !Number.isFinite(topKPreference)
          || topKPreference < 1
          || topKPreference > 20
          || typeof minScorePreference !== "number"
          || !Number.isFinite(minScorePreference)
          || minScorePreference < 0
          || minScorePreference > 1
        ) {
          throw new Error("The settings response contained invalid preferences.");
        }
        const normalizedPreferences: UserPreferences = {
          default_answer_mode: answerModePreference,
          default_top_k: topKPreference,
          default_min_score: minScorePreference,
        };
        setSettingsEmail(settings.email);
        setSettingsPreferences(normalizedPreferences);
        setAnswerMode(normalizedPreferences.default_answer_mode);
        setChatTopK(normalizedPreferences.default_top_k);
        setChatMinScore(normalizedPreferences.default_min_score);
      } catch (error) {
        showNotice(error instanceof Error ? error.message : "Could not load settings.");
      }
  }

  async function saveUserSettings(): Promise<void> {
      try {
        const settings = await api("/settings", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            email: settingsEmail,
            preferences: settingsPreferences,
          }),
        });
        setSettingsEmail(settings.email);
        setSettingsPreferences(settings.preferences);
        setAnswerMode(settings.preferences.default_answer_mode);
        setChatTopK(settings.preferences.default_top_k);
        setChatMinScore(settings.preferences.default_min_score);
        showNotice("Settings saved.", "success");
      } catch (error) {
        showNotice(error instanceof Error ? error.message : "Could not save settings.");
      }
  }

  async function validateProviderCredentials(): Promise<void> {
    setProviderValidationBusy(true);
    try {
      const status = await api("/llm/validate", { method: "POST" });
      setProviderStatus(status);
      showNotice(
        status?.status === "configured"
          ? "Provider credentials validated."
          : "Provider credentials could not be validated.",
        status?.status === "configured" ? "success" : "error",
      );
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Could not validate provider credentials.");
    } finally {
      setProviderValidationBusy(false);
    }
  }

  async function loadWorkflowHistory(): Promise<void> {
      try {
        const history = await api("/workflow/history");
        if (!Array.isArray(history)) {
          throw new Error("The workflow history response was incomplete.");
        }
        setWorkflowHistory(history.filter((run): run is WorkflowHistoryRun =>
          isRecord(run)
          && typeof run.id === "string"
          && typeof run.question === "string"
          && typeof run.status === "string"
          && Array.isArray(run.trace)
          && typeof run.created_at === "string"
        ));
      } catch (error) {
        showNotice(error instanceof Error ? error.message : "Could not load workflow history.");
    }
  }

  async function loadGoldenDatasets(): Promise<void> {
      try {
        const datasets = await api("/evaluation/datasets");
        setGoldenDatasets(datasets);
        if (
          !datasets.some((dataset: GoldenDatasetSummary) => dataset.id === selectedGoldenDatasetId)
        ) {
          setSelectedGoldenDatasetId(datasets[0]?.id || "");
        }
      } catch (error) {
        showNotice(error instanceof Error ? error.message : "Could not load golden datasets.");
      }
  }

  async function loadGoldenDatasetDetail(datasetId: string): Promise<void> {
      try {
        const detail = await api(`/evaluation/datasets/${datasetId}`);
        setGoldenDatasetDetail(detail);
        if (
          !detail.versions.some(
            (version: GoldenDatasetVersionSummary) =>
              version.version === selectedGoldenDatasetVersion
          )
        ) {
          setSelectedGoldenDatasetVersion(detail.versions[0]?.version || "");
        }
      } catch (error) {
        showNotice(error instanceof Error ? error.message : "Could not load the golden dataset.");
      }
  }

  async function loadGoldenDatasetVersionDetail(
      datasetId: string,
      version: string,
    ): Promise<void> {
      try {
        setGoldenDatasetVersionDetail(
          await api(`/evaluation/datasets/${datasetId}/versions/${encodeURIComponent(version)}`)
        );
      } catch (error) {
        showNotice(error instanceof Error ? error.message : "Could not load the dataset version.");
    }
  }

  useEffect(() => {
    setProviderOptIn(false);
    if (tab !== "Evaluation" || !authenticated) return;
    void loadEvaluationHistory();
    return () => {
      evaluationHistorySequence.current += 1;
    };
  }, [tab, authenticated]);

  useEffect(() => {
    if (!authenticated) return;
    if (tab === "Settings") void loadUserSettings();
    if (tab === "Workflow") void loadWorkflowHistory();
  }, [tab, authenticated]);

  useEffect(() => {
    if (
      tab !== "Golden Datasets"
      || !authenticated
      || !selectedGoldenDatasetId
    ) {
      return;
    }
    void loadGoldenDatasetDetail(selectedGoldenDatasetId);
  }, [tab, authenticated, selectedGoldenDatasetId]);

  useEffect(() => {
    if (
      tab !== "Golden Datasets"
      || !authenticated
      || !selectedGoldenDatasetId
      || !selectedGoldenDatasetVersion
    ) {
      setGoldenDatasetVersionDetail(null);
      return;
    }
    void loadGoldenDatasetVersionDetail(
      selectedGoldenDatasetId,
      selectedGoldenDatasetVersion,
    );
  }, [tab, authenticated, selectedGoldenDatasetId, selectedGoldenDatasetVersion]);

  function clearHealthRetryTimer(): void {
    if (healthRetryTimer.current !== null) {
      window.clearTimeout(healthRetryTimer.current);
      healthRetryTimer.current = null;
    }
  }

  async function performBackendHealthCheck(
    timeoutMs: number,
    allowAutomaticRetry: boolean,
    controller: AbortController,
  ): Promise<HealthCheckOutcome> {
    const sequence = ++healthCheckSequence.current;
    healthRef.current = { ...healthRef.current, status: "checking" };
    setHealth(healthRef.current);
    setHealthError("");
    try {
      const result = await withRequestTimeout(async (signal) => {
        const response = await apiFetch("/health", { signal });
        const data = await response.json().catch(() => ({}));
        return { ok: response.ok, data };
      }, timeoutMs, HEALTH_CHECK_TIMEOUT_MESSAGE, controller);
      if (sequence !== healthCheckSequence.current) return "cancelled";

      const nextHealth = {
        ...result.data,
        status: result.ok ? result.data.status : "unavailable"
      };
      healthRef.current = nextHealth;
      setHealth(nextHealth);
      if (
        nextHealth.processing_ready === false
        && verifiedSessionEpoch.current === sessionEpoch.current
      ) {
        showNotice(
          "The API is available, but its background worker is offline. Queued processing will wait for a worker.",
          "info",
        );
      }
      if (nextHealth.auth_required === false) {
        const message = "Authentication is disabled by the server. Workspace access is blocked until it is enabled.";
        if (sessionStorage.getItem(ACCESS_TOKEN_KEY)) invalidateSession(message);
        else {
          setAuthMessage(message);
          setAuthMessageType("error");
        }
      } else if (result.ok) {
        setHealthError("");
      } else {
        setHealthError(apiErrorMessage(result.data));
      }
      return result.ok ? "success" : "failure";
    } catch (error) {
      const timeoutFailure =
        error instanceof Error
        && error.message === HEALTH_CHECK_TIMEOUT_MESSAGE;
      if (
        sequence !== healthCheckSequence.current
        || (controller.signal.aborted && !timeoutFailure)
      ) {
        return "cancelled";
      }
      healthRef.current = { status: "unavailable", auth_required: null };
      setHealth(healthRef.current);
      setHealthError(error instanceof Error
        ? error.message
        : "The backend health check failed. Check your connection and retry.");
      if (
        allowAutomaticRetry
        && error instanceof Error
        && error.message === HEALTH_CHECK_TIMEOUT_MESSAGE
      ) {
        healthRetryTimer.current = window.setTimeout(() => {
          healthRetryTimer.current = null;
          void checkBackendHealth({ timeoutMs: HEALTH_RETRY_TIMEOUT_MS });
        }, HEALTH_RETRY_DELAY_MS);
      }
      return "failure";
    } finally {
      if (healthAbortController.current === controller) {
        healthAbortController.current = null;
      }
    }
  }

  function checkBackendHealth(
    options: {
      timeoutMs?: number;
      allowAutomaticRetry?: boolean;
      supersede?: boolean;
    } = {},
  ): Promise<HealthCheckOutcome> {
    clearHealthRetryTimer();
    if (options.supersede) {
      healthAbortController.current?.abort();
      healthAbortController.current = null;
      healthCheckInFlight.current = null;
    }
    if (healthCheckInFlight.current) return healthCheckInFlight.current;

    const controller = new AbortController();
    healthAbortController.current = controller;
    const request = performBackendHealthCheck(
      options.timeoutMs ?? HEALTH_CHECK_TIMEOUT_MS,
      options.allowAutomaticRetry ?? false,
      controller,
    );
    const trackedRequest = request.finally(() => {
      if (healthCheckInFlight.current === trackedRequest) {
        healthCheckInFlight.current = null;
      }
    });
    healthCheckInFlight.current = trackedRequest;
    return trackedRequest;
  }

  function clearRefreshFeedbackTimer(): void {
    if (refreshFeedbackTimer.current !== null) {
      window.clearTimeout(refreshFeedbackTimer.current);
      refreshFeedbackTimer.current = null;
    }
  }

  async function refreshWorkspaceAndHealth(): Promise<void> {
    if (refreshInFlight.current) return;
    refreshInFlight.current = true;
    const sequence = ++refreshSequence.current;
    clearRefreshFeedbackTimer();
    setRefreshFeedback("loading");
    try {
      const result = await runWorkspaceRefreshTasks(
        refresh,
        () => checkBackendHealth({ supersede: true }),
      );
      if (sequence !== refreshSequence.current) return;
      if (result.error !== undefined) {
        showNotice(
          result.error instanceof Error
            ? result.error.message
            : "Workspace refresh failed.",
        );
      }
      setRefreshFeedback(result.feedback);
      if (result.feedback === "idle") return;
      refreshFeedbackTimer.current = window.setTimeout(() => {
        if (sequence === refreshSequence.current) setRefreshFeedback("idle");
        refreshFeedbackTimer.current = null;
      }, REFRESH_FEEDBACK_RESET_MS);
    } finally {
      refreshInFlight.current = false;
    }
  }

  async function performInitialization(epoch: number): Promise<boolean> {
    const accessToken = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (!accessToken) {
      if (sessionEpoch.current === epoch) {
        setAuthState("unauthenticated");
      }
      return false;
    }

    setAuthState("checking");
    setAuthMessage("");
    try {
      if (!isSessionCurrent(epoch, accessToken)) return false;

      const nextProviderStatus = await withRequestTimeout(
        (signal) => api("/llm/status", { signal }),
        AUTH_VERIFICATION_TIMEOUT_MS,
        "Session verification timed out. Check your connection and retry.",
      );
      if (!isSessionCurrent(epoch, accessToken)) return false;
      if (nextProviderStatus.auth_required !== true) {
        if (nextProviderStatus.auth_required === false) {
          invalidateSession("Authentication is disabled by the server. Workspace access is blocked until it is enabled.");
        } else {
          setAuthState("unauthenticated");
          setAuthMessage("The server did not confirm that authentication is enabled. Workspace access is blocked.");
          setAuthMessageType("error");
        }
        return false;
      }
      setProviderStatus(nextProviderStatus);
      verifiedSessionEpoch.current = epoch;
      setAuthState("authenticated");
      setAuthMessage("");
      await loadDashboardData(epoch, accessToken, healthRef.current);
      return true;
    } catch (error) {
      if (sessionEpoch.current !== epoch) return false;
      const message = error instanceof Error
        ? error.message
        : "The session could not be verified. Check the connection and retry.";
      setAuthMessage(message);
      setAuthMessageType("error");
      setAuthState("unauthenticated");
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

  function fetchChatConversations(epoch: number, token: string): Promise<ChatConversation[]> {
    if (conversationListRequest.current?.epoch === epoch) return conversationListRequest.current.promise;
    const promise = api("/chat/conversations").then(normalizeChatConversations).finally(() => {
      if (conversationListRequest.current?.promise === promise) conversationListRequest.current = null;
    });
    conversationListRequest.current = { epoch, promise };
    return promise;
  }

  function fetchConversationMessages(
    conversationId: string,
    epoch: number,
  ): Promise<ChatConversationMessage[]> {
    const key = `${epoch}:${conversationId}`;
    if (conversationMessagesRequest.current?.key === key) {
      return conversationMessagesRequest.current.promise;
    }
    const promise = api(`/chat/conversations/${encodeURIComponent(conversationId)}/messages`)
      .then(normalizeChatMessages)
      .finally(() => {
      if (conversationMessagesRequest.current?.promise === promise) {
        conversationMessagesRequest.current = null;
      }
      });
    conversationMessagesRequest.current = { key, promise };
    return promise;
  }

  async function loadConversationList(
    epoch = sessionEpoch.current,
    token = sessionStorage.getItem(ACCESS_TOKEN_KEY) || "",
  ): Promise<void> {
    if (!token || !isSessionCurrent(epoch, token) || verifiedSessionEpoch.current !== epoch) return;
    const sequence = ++conversationListSequence.current;
    setConversationListLoading(true);
    try {
      const nextConversations = await fetchChatConversations(epoch, token);
      if (
        !isSessionCurrent(epoch, token)
        || verifiedSessionEpoch.current !== epoch
        || sequence !== conversationListSequence.current
      ) return;
      setConversations(nextConversations);
      conversationListLoadedEpoch.current = epoch;
      const selectedId = selectedConversationIdRef.current;
      if (!nextConversations.some((conversation) => conversation.id === selectedId)) {
        const savedId = sessionStorage.getItem(SELECTED_CONVERSATION_KEY);
        const nextId = nextConversations.some((conversation) => conversation.id === savedId)
          ? savedId
          : nextConversations[0]?.id || null;
        selectConversation(nextId);
      }
      if (!nextConversations.length) selectConversation(null);
      setChatError("");
    } catch {
      if (isSessionCurrent(epoch, token) && sequence === conversationListSequence.current) {
        setChatError("Could not load your conversations. Select Refresh to retry.");
      }
    } finally {
      if (isSessionCurrent(epoch, token) && sequence === conversationListSequence.current) {
        setConversationListLoading(false);
      }
    }
  }

  async function loadConversationMessages(
    conversationId: string,
    epoch = sessionEpoch.current,
    token = sessionStorage.getItem(ACCESS_TOKEN_KEY) || "",
  ): Promise<void> {
    if (
      !token
      || !isSessionCurrent(epoch, token)
      || verifiedSessionEpoch.current !== epoch
      || selectedConversationIdRef.current !== conversationId
    ) return;
    const sequence = ++conversationMessagesSequence.current;
    setConversationMessagesLoading(true);
    try {
      const messages = await fetchConversationMessages(conversationId, epoch);
      if (
        !isSessionCurrent(epoch, token)
        || verifiedSessionEpoch.current !== epoch
        || selectedConversationIdRef.current !== conversationId
        || sequence !== conversationMessagesSequence.current
      ) return;
      setConversationMessages(messages);
      setChatError("");
    } catch {
      if (
        isSessionCurrent(epoch, token)
        && selectedConversationIdRef.current === conversationId
        && sequence === conversationMessagesSequence.current
      ) {
        setChatError("Could not load this conversation. Select Refresh to retry.");
      }
    } finally {
      if (
        isSessionCurrent(epoch, token)
        && selectedConversationIdRef.current === conversationId
        && sequence === conversationMessagesSequence.current
      ) {
        setConversationMessagesLoading(false);
      }
    }
  }

  async function refreshWorkspaceData(): Promise<void> {
    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (!token || verifiedSessionEpoch.current !== epoch) return;
    await loadDashboardData(epoch, token, health);
  }

  async function refresh(): Promise<void> {
    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (!token || verifiedSessionEpoch.current !== epoch) return;
    await Promise.all([
      loadDashboardData(epoch, token, health),
      loadConversationList(epoch, token),
    ]);
    const activeConversationId = selectedConversationIdRef.current;
    if (activeConversationId) {
      await loadConversationMessages(activeConversationId, epoch, token);
    }
  }

  useEffect(() => {
    void checkBackendHealth({ allowAutomaticRetry: true });
    return () => {
      clearHealthRetryTimer();
      healthAbortController.current?.abort();
      healthAbortController.current = null;
      healthCheckInFlight.current = null;
      healthCheckSequence.current += 1;
      clearRefreshFeedbackTimer();
      refreshSequence.current += 1;
      refreshInFlight.current = false;
    };
  }, []);

  useEffect(() => {
    if (initializationStarted.current) return;
    initializationStarted.current = true;
    void initializeSession();
  }, []);

  useEffect(() => {
    if (!authenticated) return;
    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (token && verifiedSessionEpoch.current === epoch) void loadConversationList(epoch, token);
  }, [authenticated]);

  useEffect(() => {
    if (
      !authenticated
      || conversationListLoadedEpoch.current !== sessionEpoch.current
      || !selectedConversationId
    ) {
      if (!selectedConversationId) {
        setConversationMessages([]);
        setConversationMessagesLoading(false);
      }
      return;
    }
    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (token && verifiedSessionEpoch.current === epoch) {
      void loadConversationMessages(selectedConversationId, epoch, token);
    }
  }, [authenticated, selectedConversationId, conversationListLoading]);

  useEffect(() => {
    if (!authenticated) return;
    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (!token || verifiedSessionEpoch.current !== epoch) return;
    const applyIfCurrent = (update: (value: any) => void) => (value: any) => {
      if (isSessionCurrent(epoch, token) && verifiedSessionEpoch.current === epoch) update(value);
    };
    const reportIfCurrent = (error: unknown) => {
      if (isSessionCurrent(epoch, token) && verifiedSessionEpoch.current === epoch) {
        showNotice(error instanceof Error ? error.message : "Could not load workspace data.");
      }
    };
    if (tab === "Golden Datasets" || tab === "Evaluation") {
      api("/evaluation/golden").then(applyIfCurrent(setGoldenExamples)).catch(reportIfCurrent);
    }
    if (tab === "Golden Datasets") {
      void loadGoldenDatasets();
    }
    if (tab === "Settings") {
      api("/llm/status").then(applyIfCurrent(setProviderStatus)).catch(reportIfCurrent);
    }
  }, [tab, authenticated]);

  async function upload() {
    if (!files.length) return;
    setBusy(true);
    setNotice("");
    setNoticeType("error");
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    try {
      const data = await api("/documents/upload", { method: "POST", body: form });
      const messages = data.results.map((result) => {
        const status = String(result.status || "UNKNOWN").toUpperCase();
        if (status === "COMPLETED") return `${result.filename}: indexed (${result.chunks || 0} chunks).`;
        if (status === "QUEUED") return `${result.filename}: uploaded and queued for processing.`;
        if (status === "PROCESSING") return `${result.filename}: uploaded; processing has started.`;
        if (status === "PENDING") return `${result.filename}: uploaded; waiting for processing.`;
        if (status === "FAILED") {
          return `${result.filename}: ${result.error?.error_message || result.error_message || "Document processing failed."}`;
        }
        return `${result.filename}: uploaded with status ${status.toLowerCase()}.`;
      });
      const statuses = data.results.map((result) => String(result.status || "").toUpperCase());
      setFiles([]);
      await refreshWorkspaceData();
      const noticeType = statuses.includes("FAILED")
        ? "error"
        : statuses.some((status) => ["QUEUED", "PROCESSING", "PENDING"].includes(status))
        ? "info"
        : "success";
      showNotice(messages.join(" • "), noticeType);
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Upload failed.");
    } finally {
      setBusy(false);
    }
  }

  async function removeDocument(document: DocumentRecord) {
    if (!window.confirm(`Delete "${document.filename}" and its indexed data? This cannot be undone.`)) return;
    try {
      await api(`/documents/${encodeURIComponent(document.id)}`, { method: "DELETE" });
      await refreshWorkspaceData();
      showNotice(`${document.filename} deleted.`, "success");
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Delete failed.");
    }
  }

  async function createNewConversation(): Promise<string | null> {
    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (
      !token
      || verifiedSessionEpoch.current !== epoch
      || newConversationBusy
      || createConversationInFlight.current
    ) return null;
    createConversationInFlight.current = true;
    setNewConversationBusy(true);
    setChatError("");
    conversationListSequence.current += 1;
    try {
      const conversation = await api("/chat/conversations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "New chat" })
      });
      if (!isSessionCurrent(epoch, token) || verifiedSessionEpoch.current !== epoch) return null;
      setConversations((items) => [conversation, ...items.filter((item) => item.id !== conversation.id)]);
      selectConversation(conversation.id);
      navigateToSection("AI Assistant");
      return conversation.id;
    } catch (error) {
      if (isSessionCurrent(epoch, token)) {
        setChatError(error instanceof Error ? error.message : "Could not start a new conversation.");
      }
      return null;
    } finally {
      createConversationInFlight.current = false;
      setNewConversationBusy(false);
    }
  }

  async function renameConversation(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const conversationId = renamingConversationId;
    const title = renameDraft.trim();
    if (!conversationId || !title || conversationMutationInFlight.current) return;
    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (!token || verifiedSessionEpoch.current !== epoch) return;
    conversationMutationInFlight.current = true;
    setConversationMutationId(conversationId);
    try {
      const updated = await api(`/chat/conversations/${encodeURIComponent(conversationId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title })
      });
      if (!isSessionCurrent(epoch, token) || verifiedSessionEpoch.current !== epoch) return;
      setConversations((items) => items.map((item) =>
        item.id === conversationId ? { ...item, title: updated.title, updated_at: updated.updated_at } : item
      ));
      setRenamingConversationId(null);
      setRenameDraft("");
      setChatError("");
      showNotice("Conversation renamed.", "success");
    } catch (error) {
      if (isSessionCurrent(epoch, token)) {
        setChatError(error instanceof Error ? error.message : "Could not rename this conversation.");
      }
    } finally {
      conversationMutationInFlight.current = false;
      setConversationMutationId(null);
    }
  }

  async function deleteConversation(conversation: ChatConversation) {
    if (!window.confirm(`Delete "${conversation.title}" and all of its messages? This cannot be undone.`)) return;
    if (conversationMutationInFlight.current) return;
    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (!token || verifiedSessionEpoch.current !== epoch) return;
    conversationMutationInFlight.current = true;
    setConversationMutationId(conversation.id);
    try {
      await api(`/chat/conversations/${encodeURIComponent(conversation.id)}`, { method: "DELETE" });
      if (!isSessionCurrent(epoch, token) || verifiedSessionEpoch.current !== epoch) return;
      const remaining = conversations.filter((item) => item.id !== conversation.id);
      setConversations(remaining);
      if (selectedConversationIdRef.current === conversation.id) {
        selectConversation(remaining[0]?.id || null);
      }
      setChatError("");
      showNotice("Conversation deleted.", "success");
    } catch (error) {
      if (isSessionCurrent(epoch, token)) {
        setChatError(error instanceof Error ? error.message : "Could not delete this conversation.");
      }
    } finally {
      conversationMutationInFlight.current = false;
      setConversationMutationId(null);
    }
  }

  async function ask(questionOverride?: string) {
    const userQuestion = (questionOverride ?? chatDraft).trim();
    if (userQuestion.length < 2 || chatBusy) return;
    let conversationId: string | null = selectedConversationIdRef.current;
    if (!conversationId) {
      conversationId = await createNewConversation();
      if (!conversationId) return;
    }

    const epoch = sessionEpoch.current;
    const token = sessionStorage.getItem(ACCESS_TOKEN_KEY);
    if (!token || verifiedSessionEpoch.current !== epoch) return;
    const requestSequence = ++chatRequestSequence.current;
    conversationMessagesSequence.current += 1;
    conversationMessagesRequest.current = null;
    const userMessageId = `pending-user-${requestSequence}`;
    const assistantMessageId = `pending-assistant-${requestSequence}`;
    setChatBusy(true);
    setChatDraft("");
    setChatError("");
    setConversationMessages((messages) => [
      ...messages,
      {
        id: userMessageId,
        role: "user",
        content: userQuestion,
        created_at: new Date().toISOString()
      },
      {
        id: assistantMessageId,
        role: "assistant",
        content: "",
        state: "loading",
        created_at: new Date().toISOString()
      }
    ]);
    try {
      const data = await api("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: userQuestion,
          conversation_id: conversationId,
          top_k: chatTopK,
          min_score: chatMinScore,
          answer_mode: answerMode
        })
      });
      if (!isRecord(data) || typeof data.id !== "string" || typeof data.answer !== "string") {
        throw new Error("The assistant returned an incomplete response. Please retry.");
      }
      const turnId = data.id;
      const answerContent = data.answer;
      if (!isSessionCurrent(epoch, token) || verifiedSessionEpoch.current !== epoch) return;
      const createdAt = new Date().toISOString();
      setConversations((items) => items.map((item) =>
        item.id === conversationId
          ? {
            ...item,
            title: typeof data.conversation_title === "string" ? data.conversation_title : item.title,
            updated_at: typeof data.conversation_updated_at === "string"
              ? data.conversation_updated_at
              : createdAt,
            message_count: item.message_count + 1,
            preview: userQuestion
          }
          : item
      ));
      if (selectedConversationIdRef.current === conversationId) {
        setConversationMessages((messages) => [
          ...messages.filter((message) => message.id !== userMessageId && message.id !== assistantMessageId),
          {
            id: `${turnId}:user`,
            turn_id: turnId,
            role: "user",
            content: userQuestion,
            created_at: createdAt
          },
          {
            id: `${turnId}:assistant`,
            turn_id: turnId,
            role: "assistant",
            content: answerContent,
            ...(typeof data.generation_mode === "string" ? { generation_mode: data.generation_mode } : {}),
            ...(data.answer_type === "document_grounded"
              || data.answer_type === "general_ai"
              || data.answer_type === "insufficient_context"
              || data.answer_type === "legacy_unclassified"
              ? { answer_type: data.answer_type }
              : {}),
            ...(typeof data.answer_label === "string" ? { answer_label: data.answer_label } : {}),
            sources: normalizeChatSources(data.sources),
            created_at: createdAt
          }
        ]);
      }
    } catch (error) {
      if (
        isSessionCurrent(epoch, token)
        && verifiedSessionEpoch.current === epoch
        && selectedConversationIdRef.current === conversationId
      ) {
        const message = error instanceof Error ? error.message : "The assistant could not generate a response.";
        setChatError(message);
        setConversationMessages((messages) => [
          ...messages.filter((item) => item.id !== assistantMessageId),
          {
            id: assistantMessageId,
            role: "assistant",
            content: "The response could not be generated. Check the error below and retry.",
            state: "error",
            retryQuestion: userQuestion
          }
        ]);
      }
    } finally {
      if (requestSequence === chatRequestSequence.current) setChatBusy(false);
    }
  }

  function handleChatKeyDown(event: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void ask();
    }
  }

  async function queryGraph(searchTerm = entity) {
    const requestedEntity = searchTerm.trim();
    if (!requestedEntity) {
      setGraphQueryError("Enter an entity name to explore.");
      return;
    }
    setGraphQueryError("");
    setSelectedGraphNodeId(null);
    setSelectedGraphEdge(null);
    setGraphQueryLoading(true);
    try {
      setGraphResult(await api("/graph/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ entity: requestedEntity, depth: 3, algorithm: "bfs" })
      }));
    } catch (error) {
      setGraphQueryError(error instanceof Error ? error.message : "Graph query failed.");
    } finally {
      setGraphQueryLoading(false);
    }
  }

  function zoomGraph(factor: number) {
    setGraphViewport((viewport) => {
      const scale = Math.max(0.65, Math.min(2.5, viewport.scale * factor));
      const centerX = viewport.x + GRAPH_CANVAS_WIDTH / viewport.scale / 2;
      const centerY = viewport.y + GRAPH_CANVAS_HEIGHT / viewport.scale / 2;
      return {
        x: centerX - GRAPH_CANVAS_WIDTH / scale / 2,
        y: centerY - GRAPH_CANVAS_HEIGHT / scale / 2,
        scale,
      };
    });
  }

  function resetGraphViewport() {
    setGraphViewport({ x: 0, y: 0, scale: 1 });
  }

  function handleGraphWheel(event: React.WheelEvent<SVGSVGElement>) {
    event.preventDefault();
    const bounds = event.currentTarget.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const factor = event.deltaY < 0 ? 1.12 : 1 / 1.12;
    const cursorX = (event.clientX - bounds.left) / bounds.width;
    const cursorY = (event.clientY - bounds.top) / bounds.height;
    setGraphViewport((viewport) => {
      const scale = Math.max(0.65, Math.min(2.5, viewport.scale * factor));
      const worldX = viewport.x + cursorX * GRAPH_CANVAS_WIDTH / viewport.scale;
      const worldY = viewport.y + cursorY * GRAPH_CANVAS_HEIGHT / viewport.scale;
      return {
        x: worldX - cursorX * GRAPH_CANVAS_WIDTH / scale,
        y: worldY - cursorY * GRAPH_CANVAS_HEIGHT / scale,
        scale,
      };
    });
  }

  function handleGraphPointerDown(event: React.PointerEvent<SVGSVGElement>) {
    if (
      event.target !== event.currentTarget
      && !(event.target instanceof SVGElement && event.target.classList.contains("graph-canvas-background"))
    ) return;
    graphPanStart.current = {
      clientX: event.clientX,
      clientY: event.clientY,
      viewport: graphViewport,
    };
  }

  function handleGraphPointerMove(event: React.PointerEvent<SVGSVGElement>) {
    const pan = graphPanStart.current;
    if (!pan) return;
    const bounds = event.currentTarget.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    setGraphViewport({
      ...pan.viewport,
      x: pan.viewport.x - (event.clientX - pan.clientX) * GRAPH_CANVAS_WIDTH / pan.viewport.scale / bounds.width,
      y: pan.viewport.y - (event.clientY - pan.clientY) * GRAPH_CANVAS_HEIGHT / pan.viewport.scale / bounds.height,
    });
  }

  function stopGraphPan() {
    graphPanStart.current = null;
  }

  async function runEvaluation() {
    const allowProvider = providerOptIn;
    setBusy(true);
    try {
      const parsed = JSON.parse(datasetText);
      const dataset = Array.isArray(parsed) ? parsed : parsed.examples;
      if (!Array.isArray(dataset) || dataset.length === 0) throw new Error("Provide at least one golden example.");
      const datasetVersion = Array.isArray(parsed)
        ? "unversioned"
        : `${parsed.dataset_id || "golden"}@${parsed.version || "unversioned"}`;
      const result = await api("/evaluation/run", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(allowProvider ? { "X-Evaluation-Provider-Opt-In": "true" } : {})
        },
        body: JSON.stringify({
          dataset,
          dataset_version: datasetVersion,
          ...(Array.isArray(parsed.chunks) && parsed.chunks.length > 0 ? { chunks: parsed.chunks } : {})
        })
      });
      setEvalData(result);
      setEvaluationMetrics(result.metrics);
      void loadEvaluationHistory();
      showNotice("Golden dataset evaluation completed.", "success");
    } catch (error) {
      showNotice(error instanceof SyntaxError ? "Golden dataset JSON is invalid." : error instanceof Error ? error.message : "Evaluation failed.");
    } finally {
      setProviderOptIn(false);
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
      showNotice(`Saved ${saved.created} golden example(s).`, "success");
      setGoldenExamples(await api("/evaluation/golden"));
    } catch (error) {
      showNotice(error instanceof SyntaxError ? "Golden dataset JSON is invalid." : error instanceof Error ? error.message : "Could not save dataset.");
    }
  }

  async function createGoldenDataset() {
    const name = goldenDatasetName.trim();
    if (!name) {
      showNotice("Enter a golden dataset name.");
      return;
    }
    try {
      const created = await api("/evaluation/datasets", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      setGoldenDatasetName("");
      setSelectedGoldenDatasetId(created.id);
      await loadGoldenDatasets();
      showNotice(`Created golden dataset ${created.name}.`, "success");
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Could not create the golden dataset.");
    }
  }

  async function renameGoldenDataset() {
    const name = goldenDatasetName.trim();
    if (!selectedGoldenDatasetId || !name) {
      showNotice("Select a dataset and enter a new name.");
      return;
    }
    try {
      await api(`/evaluation/datasets/${selectedGoldenDatasetId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      setGoldenDatasetName("");
      await loadGoldenDatasets();
      await loadGoldenDatasetDetail(selectedGoldenDatasetId);
      showNotice("Golden dataset renamed.", "success");
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Could not rename the golden dataset.");
    }
  }

  async function deleteGoldenDataset() {
    if (!selectedGoldenDatasetId) return;
    if (!window.confirm("Delete this golden dataset and all of its versions and examples? This cannot be undone.")) return;
    try {
      await api(`/evaluation/datasets/${selectedGoldenDatasetId}`, { method: "DELETE" });
      setSelectedGoldenDatasetId("");
      setGoldenDatasetDetail(null);
      setGoldenDatasetVersionDetail(null);
      await loadGoldenDatasets();
      showNotice("Golden dataset deleted.", "success");
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Could not delete the golden dataset.");
    }
  }

  async function createGoldenDatasetVersion() {
    if (!selectedGoldenDatasetId) {
      showNotice("Select a golden dataset first.");
      return;
    }
    try {
      const parsed = JSON.parse(datasetText);
      const examples = Array.isArray(parsed) ? parsed : parsed.examples;
      if (!Array.isArray(examples) || examples.length === 0) {
        throw new Error("Provide at least one golden example.");
      }
      const version = (
        Array.isArray(parsed) ? goldenDatasetVersion : parsed.version || goldenDatasetVersion
      ).trim();
      if (!version) throw new Error("Provide a dataset version.");
      const chunkIds = Array.isArray(parsed?.chunks)
        ? parsed.chunks.map((chunk: any) => chunk?.id).filter((id: unknown): id is string =>
          typeof id === "string" && id.length > 0
        )
        : [];
      const created = await api(
        `/evaluation/datasets/${selectedGoldenDatasetId}/versions`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            version,
            schema_version: Array.isArray(parsed) ? 1 : parsed.schema_version || 1,
            chunk_ids: chunkIds,
            examples,
          }),
        },
      );
      setSelectedGoldenDatasetVersion(created.version);
      await loadGoldenDatasetDetail(selectedGoldenDatasetId);
      await loadGoldenDatasetVersionDetail(selectedGoldenDatasetId, created.version);
      showNotice(`Created dataset version ${created.version}.`, "success");
    } catch (error) {
      showNotice(error instanceof SyntaxError
        ? "Golden dataset JSON is invalid."
        : error instanceof Error ? error.message : "Could not create the dataset version.");
    }
  }

  async function publishGoldenDatasetVersion() {
    if (!selectedGoldenDatasetId || !selectedGoldenDatasetVersion) return;
    try {
      await api(
        `/evaluation/datasets/${selectedGoldenDatasetId}/versions/${encodeURIComponent(
          selectedGoldenDatasetVersion
        )}/publish`,
        { method: "POST" },
      );
      await loadGoldenDatasetDetail(selectedGoldenDatasetId);
      await loadGoldenDatasetVersionDetail(
        selectedGoldenDatasetId,
        selectedGoldenDatasetVersion,
      );
      showNotice("Dataset version published.", "success");
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Could not publish the dataset version.");
    }
  }

  async function deleteGoldenDatasetVersion() {
    if (!selectedGoldenDatasetId || !selectedGoldenDatasetVersion) return;
    if (!window.confirm(`Delete draft version ${selectedGoldenDatasetVersion}? Published versions cannot be deleted.`)) return;
    try {
      await api(
        `/evaluation/datasets/${selectedGoldenDatasetId}/versions/${encodeURIComponent(
          selectedGoldenDatasetVersion
        )}`,
        { method: "DELETE" },
      );
      setSelectedGoldenDatasetVersion("");
      setGoldenDatasetVersionDetail(null);
      await loadGoldenDatasetDetail(selectedGoldenDatasetId);
      showNotice("Dataset version deleted.", "success");
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Could not delete the dataset version.");
    }
  }

  async function saveGoldenDatasetExample() {
    if (!selectedGoldenDatasetId || !selectedGoldenDatasetVersion) {
      showNotice("Select a dataset version first.");
      return;
    }
    try {
      const parsed = JSON.parse(datasetText);
      const example = Array.isArray(parsed)
        ? parsed[0]
        : parsed.examples?.[0] || parsed;
      if (!example || typeof example.question !== "string") {
        throw new Error("Provide a valid golden example.");
      }
      const path = `/evaluation/datasets/${selectedGoldenDatasetId}/versions/${encodeURIComponent(
        selectedGoldenDatasetVersion
      )}/examples${editingGoldenExampleId ? `/${editingGoldenExampleId}` : ""}`;
      await api(path, {
        method: editingGoldenExampleId ? "PATCH" : "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(example),
      });
      setEditingGoldenExampleId("");
      await loadGoldenDatasetVersionDetail(
        selectedGoldenDatasetId,
        selectedGoldenDatasetVersion,
      );
      showNotice(
        editingGoldenExampleId ? "Golden example updated." : "Golden example created.",
        "success",
      );
    } catch (error) {
      showNotice(error instanceof SyntaxError
        ? "Golden example JSON is invalid."
        : error instanceof Error ? error.message : "Could not save the golden example.");
    }
  }

  async function deleteGoldenDatasetExample(exampleId: string) {
    if (!selectedGoldenDatasetId || !selectedGoldenDatasetVersion) return;
    if (!window.confirm("Delete this golden example?")) return;
    try {
      await api(
        `/evaluation/datasets/${selectedGoldenDatasetId}/versions/${encodeURIComponent(
          selectedGoldenDatasetVersion
        )}/examples/${exampleId}`,
        { method: "DELETE" },
      );
      await loadGoldenDatasetVersionDetail(
        selectedGoldenDatasetId,
        selectedGoldenDatasetVersion,
      );
      showNotice("Golden example deleted.", "success");
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Could not delete the golden example.");
    }
  }

  async function runSelectedGoldenDatasetVersion() {
    if (!selectedGoldenDatasetId || !selectedGoldenDatasetVersion) {
      showNotice("Select a golden dataset version first.");
      return;
    }
    const allowProvider = providerOptIn;
    setBusy(true);
    try {
      const result = await api(
        `/evaluation/datasets/${selectedGoldenDatasetId}/versions/${encodeURIComponent(
          selectedGoldenDatasetVersion
        )}/run`,
        {
          method: "POST",
          headers: allowProvider ? { "X-Evaluation-Provider-Opt-In": "true" } : {},
        },
      );
      setEvalData(result);
      setEvaluationMetrics(result.metrics);
      void loadEvaluationHistory();
      showNotice("Dataset version evaluation completed.", "success");
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Evaluation failed.");
    } finally {
      setProviderOptIn(false);
      setBusy(false);
    }
  }

  async function runSavedEvaluation() {
    const allowProvider = providerOptIn;
    setBusy(true);
    try {
      const result = await api("/evaluation/run-golden", {
        method: "POST",
        headers: allowProvider ? { "X-Evaluation-Provider-Opt-In": "true" } : {}
      });
      setEvalData(result);
      setEvaluationMetrics(result.metrics);
      void loadEvaluationHistory();
      showNotice("Saved golden examples evaluation completed.", "success");
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Evaluation failed.");
    } finally {
      setProviderOptIn(false);
      setBusy(false);
    }
  }

  async function deleteGoldenExample(id: string) {
    if (!window.confirm("Delete this legacy golden example?")) return;
    try {
      await api(`/evaluation/golden/${id}`, { method: "DELETE" });
      setGoldenExamples((items) => items.filter((item) => item.id !== id));
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Could not delete the example.");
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
      await loadWorkflowHistory();
      showNotice("Workflow completed.", "success");
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "Workflow failed.");
    } finally {
      setBusy(false);
    }
  }

  const displayedGraph = graphResult || graph;
  const graphEdges = displayedGraph.edges;
  const graphNodesById = new Map(displayedGraph.nodes.map((node) => [node.id, node]));
  const graphMentions = graphEdges
    .filter((edge) => edge.relation === "MENTIONS")
    .map((edge) => {
      const sourceNode = graphNodesById.get(edge.source);
      const targetNode = graphNodesById.get(edge.target);
      const sourceIsDocument = sourceNode?.type?.toUpperCase() === "DOCUMENT";
      const targetIsDocument = targetNode?.type?.toUpperCase() === "DOCUMENT";
      const documentNode = sourceIsDocument ? sourceNode : targetIsDocument ? targetNode : undefined;
      const entityNode = documentNode === sourceNode
        ? targetNode
        : documentNode === targetNode
          ? sourceNode
          : targetNode;

      return {
        edge,
        sourceDocument: documentNode?.label || edge.document_id || documentNode?.id || edge.source,
        extractedEntity: entityNode?.label || entityNode?.id || edge.target
      };
    });
  const identifiedRelationships = graphEdges.filter((edge) => edge.relation && edge.relation !== "MENTIONS");
  const graphNodeLabels = displayedGraph.nodes.reduce((labels, node) => {
    labels[node.id] = node.label || node.id;
    return labels;
  }, {} as Record<string, string>);
  const graphNodeTypes = [...new Set(displayedGraph.nodes.map((node) => node.type || "Entity"))].sort();
  const normalizedGraphFilter = graphFilter.trim().toLocaleLowerCase();
  const graphFilterMatches = displayedGraph.nodes.filter((node) => {
    const typeMatches = graphTypeFilter === "all" || (node.type || "Entity") === graphTypeFilter;
    const textMatches = !normalizedGraphFilter
      || `${node.label || node.id} ${node.id} ${node.type || ""}`.toLocaleLowerCase().includes(normalizedGraphFilter);
    return typeMatches && textMatches;
  });
  const graphFilterMatchIds = new Set(graphFilterMatches.map((node) => node.id));
  const graphContextNodeIds = new Set(graphFilterMatchIds);
  if (normalizedGraphFilter || graphTypeFilter !== "all") {
    for (const edge of displayedGraph.edges) {
      if (graphFilterMatchIds.has(edge.source) || graphFilterMatchIds.has(edge.target)) {
        graphContextNodeIds.add(edge.source);
        graphContextNodeIds.add(edge.target);
      }
    }
  }
  const graphCanvasNodeCandidates = [
    ...graphFilterMatches,
    ...displayedGraph.nodes.filter((node) =>
      graphContextNodeIds.has(node.id) && !graphFilterMatches.some((match) => match.id === node.id)
    ),
  ];
  const graphCanvasNodes = graphCanvasNodeCandidates
    .slice(0, GRAPH_MAX_VISIBLE_NODES);
  const graphCanvasNodeIds = new Set(graphCanvasNodes.map((node) => node.id));
  const graphCanvasRows = Math.ceil(graphCanvasNodes.length / 5);
  const graphCanvasPositions = new Map(graphCanvasNodes.map((node, index) => {
    const row = Math.floor(index / 5);
    const column = index % 5;
    const rowSize = Math.min(5, graphCanvasNodes.length - row * 5);
    return [node.id, {
      x: GRAPH_CANVAS_WIDTH * (column + 1) / (rowSize + 1),
      y: graphCanvasRows <= 1
        ? GRAPH_CANVAS_HEIGHT / 2
        : 45 + row * (GRAPH_CANVAS_HEIGHT - 90) / (graphCanvasRows - 1),
    }];
  }));
  const graphCanvasEdges = displayedGraph.edges
    .map((edge, index) => ({ edge, index }))
    .filter(({ edge }) => graphCanvasNodeIds.has(edge.source) && graphCanvasNodeIds.has(edge.target))
    .slice(0, 250);
  const selectedGraphNode = displayedGraph.nodes.find((node) => node.id === selectedGraphNodeId);
  const selectedGraphNodeEdges = selectedGraphNode
    ? displayedGraph.edges.filter((edge) => edge.source === selectedGraphNode.id || edge.target === selectedGraphNode.id)
    : [];
  const activeSelectedGraphEdge = selectedGraphEdge
    && displayedGraph.edges[selectedGraphEdge.index] === selectedGraphEdge.edge
    ? selectedGraphEdge.edge
    : null;
  const indexedChunkCount = documents.reduce(
    (total, document) => total + (Number(document.chunks) || 0),
    0
  );
  const processedDocumentCount = documents.filter(
    (document) => document.status === "COMPLETED"
  ).length;
  const pendingDocumentCount = documents.filter(
    (document) => ["PENDING", "QUEUED", "PROCESSING"].includes(document.status)
  ).length;
  const failedDocumentCount = documents.filter(
    (document) => document.status === "FAILED"
  ).length;
  const graphEntityCount = graph.nodes.filter((node) => node.type?.toUpperCase() !== "DOCUMENT").length;
  const graphRelationshipCount = graph.edges.filter((edge) => edge.relation !== "MENTIONS").length;
  const latestKeywordF1 = typeof evaluationMetrics?.keyword_f1 === "number"
    ? evaluationMetrics.keyword_f1
    : "—";
  const recentEvaluationActivityCount = dashboardActivity.filter((item) => item.type === "evaluation").length;
  const searchedConversations = conversations.filter((conversation) => {
    const search = chatHistorySearch.trim().toLocaleLowerCase();
    return !search || `${conversation.title} ${conversation.preview || ""}`.toLocaleLowerCase().includes(search);
  });
  const documentStatuses = [...new Set(documents.map((document) => document.status))].sort();
  const filteredDocuments = documents.filter((document) => {
    const search = documentSearch.trim().toLocaleLowerCase();
    const textMatches = !search
      || `${document.filename} ${document.error?.error_message || ""}`.toLocaleLowerCase().includes(search);
    return textMatches && (documentStatusFilter === "all" || document.status === documentStatusFilter);
  });
  const activeEvaluationMetrics = evalData?.metrics || evaluationMetrics;

  const nav: Array<[WorkspaceSection, React.ComponentType<any>]> = [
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
        connectionMessage={healthError}
        canRetryVerification={Boolean(sessionStorage.getItem(ACCESS_TOKEN_KEY))}
        busy={authBusy}
        checking={authState === "checking"}
        onRetry={() => {
          void initializeSession();
          void checkBackendHealth({ supersede: true });
        }}
        onRetryConnection={() => { void checkBackendHealth({ supersede: true }); }}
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
            <button key={name} className={tab === name ? "nav-item active" : "nav-item"} onClick={() => { navigateToSection(name); setMobileNav(false); }}>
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
            {healthError && <small role="status">{healthError}</small>}
          </div>
        </div>
      </aside>

      <main className="workspace-main">
        <header className="topbar">
          <button className="menu-button" onClick={() => setMobileNav(true)}><Menu size={20} /></button>
          <div><span className="eyebrow">DOCUMENT INTELLIGENCE</span><h1>{tab}</h1></div>
          <div className="topbar-actions">
            <button className="secondary-button" onClick={signOut} aria-label="Sign out"><LogOut size={16} /> Sign out</button>
            <button
              className={`secondary-button global-refresh-button refresh-${refreshFeedback}`}
              onClick={() => { void refreshWorkspaceAndHealth(); }}
              aria-label={REFRESH_BUTTON_LABELS[refreshFeedback]}
              aria-busy={refreshFeedback === "loading"}
              title={REFRESH_BUTTON_TOOLTIPS[refreshFeedback]}
              disabled={refreshFeedback === "loading"}
            >
              {refreshFeedback === "success"
                ? <CheckCircle2 size={16} />
                : refreshFeedback === "error"
                  ? <AlertCircle size={16} />
                  : <RefreshCw className={refreshFeedback === "loading" ? "refresh-spin" : ""} size={16} />}
              <span>Refresh</span>
            </button>
          </div>
        </header>

        {notice && <div className={`notice ${noticeType}`} role={noticeType === "error" ? "alert" : "status"}><AlertCircle size={17} /><span>{notice}</span><button onClick={() => setNotice("")}><X size={15} /></button></div>}

        {tab === "Overview" && (
          <>
            <section className="hero-card">
              <div>
                <span className="hero-label"><span /> AI ENGINEERING PLATFORM</span>
                <h2>Turn documents into<br /><em>connected knowledge.</em></h2>
                <p>Ingest evidence, retrieve context, explore relationships and evaluate generated answers from one workspace.</p>
                <button className="primary-button" onClick={() => navigateToSection("Documents")}>Explore documents <ChevronRight size={17} /></button>
              </div>
              <div className="mascot" aria-label="AI knowledge illustration">
                <div className="mascot-core"><BrainCircuit size={52} /></div>
                <span className="chip chip-one">RAG</span><span className="chip chip-two">GRAPH</span><span className="chip chip-three">EVAL</span>
              </div>
            </section>
            <div className="metrics-grid">
              <Metric icon={FileText} label="Documents" value={documents.length} tone="lavender" />
              <Metric icon={CheckCircle2} label="Processed documents" value={processedDocumentCount} tone="mint" />
              <Metric icon={Activity} label="Pending documents" value={pendingDocumentCount} tone="blue" />
              <Metric icon={AlertCircle} label="Failed documents" value={failedDocumentCount} tone="coral" />
              <Metric icon={Database} label="Indexed chunks" value={indexedChunkCount} tone="blue" />
              <Metric icon={Network} label="Graph entities" value={graphEntityCount} tone="mint" />
              <Metric icon={Network} label="Graph relationships" value={graphRelationshipCount} tone="lavender" />
              <Metric icon={Activity} label="Evaluation examples" value={evaluationMetrics?.examples ?? "—"} tone="coral" />
              <Metric icon={History} label="Evaluations in recent activity" value={dashboardActivityError ? "—" : recentEvaluationActivityCount} tone="blue" />
              <Metric icon={BrainCircuit} label="Latest lexical F1" value={latestKeywordF1} tone="mint" />
            </div>
            <section className="pipeline-section" aria-label="Document intelligence pipeline">
              <SectionTitle title="Document intelligence pipeline" subtitle="Live counts from your workspace; an empty stage means no records are available yet" />
              <div className="pipeline-track">
                {[
                  {
                    name: "Documents",
                    detail: `${processedDocumentCount} processed · ${pendingDocumentCount} pending · ${failedDocumentCount} failed`,
                    status: documents.length ? "Records loaded" : "No documents",
                    active: documents.length > 0,
                  },
                  {
                    name: "Chunk index",
                    detail: `${indexedChunkCount} indexed chunks`,
                    status: indexedChunkCount ? "Indexed" : "Awaiting processed documents",
                    active: indexedChunkCount > 0,
                  },
                  {
                    name: "Knowledge graph",
                    detail: `${graphEntityCount} entities · ${graphRelationshipCount} relationships`,
                    status: graphEntityCount ? "Graph available" : "Awaiting extracted entities",
                    active: graphEntityCount > 0,
                  },
                  {
                    name: "Evaluation",
                    detail: dashboardActivityError
                      ? "Evaluation activity unavailable"
                      : `${recentEvaluationActivityCount} evaluation record(s) in recent activity · latest lexical F1 ${latestKeywordF1}`,
                    status: dashboardActivityError
                      ? "Unavailable"
                      : recentEvaluationActivityCount ? "Runs recorded" : "No recent runs",
                    active: recentEvaluationActivityCount > 0,
                  },
                ].map((stage, index) =>
                  <article className={`pipeline-stage${stage.active ? " active" : ""}`} key={stage.name}>
                    <span className="pipeline-step">0{index + 1}</span>
                    <div><h3>{stage.name}</h3><p>{stage.detail}</p><small>{stage.status}</small></div>
                  </article>
                )}
              </div>
            </section>
            <section className="dashboard-activity">
              <SectionTitle title="Recent activity" subtitle="Latest owner-scoped application records" />
              {dashboardActivityLoading && <p role="status">Loading recent activity…</p>}
              {dashboardActivityError && (
                <div className="dashboard-activity-error" role="alert">
                  <p>{dashboardActivityError}</p>
                  <button
                    className="secondary-button"
                    type="button"
                    onClick={() => void refresh()}
                  >
                    Retry
                  </button>
                </div>
              )}
              {!dashboardActivityLoading && !dashboardActivityError && dashboardActivity.length === 0 && (
                <p>No recent activity yet.</p>
              )}
              {!dashboardActivityLoading && dashboardActivity.length > 0 && (
                <div className="dashboard-activity-list">
                  {dashboardActivity.map((item) =>
                    <article key={`${item.type}-${item.id}`}>
                      <strong>{item.type}</strong>
                      <p>{item.title}</p>
                      <span>{item.status}</span>
                      <time dateTime={item.created_at}>
                        {new Date(item.created_at).toLocaleString()}
                      </time>
                    </article>
                  )}
                </div>
              )}
            </section>
            <SectionTitle title="Platform capabilities" subtitle="Implemented components available in this workspace" />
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
              {documents.length === 0 ? <Empty icon={FileText} text="No documents indexed yet." /> : (
                <>
                  <div className="document-filters">
                    <label>
                      Search documents
                      <input
                        type="search"
                        aria-label="Search documents"
                        placeholder="Search filenames and processing errors"
                        value={documentSearch}
                        onChange={(event) => setDocumentSearch(event.target.value)}
                      />
                    </label>
                    <label>
                      Processing status
                      <select
                        aria-label="Filter documents by status"
                        value={documentStatusFilter}
                        onChange={(event) => setDocumentStatusFilter(event.target.value)}
                      >
                        <option value="all">All statuses</option>
                        {documentStatuses.map((status) => <option value={status} key={status}>{status}</option>)}
                      </select>
                    </label>
                  </div>
                  {filteredDocuments.length === 0
                    ? <p className="document-filter-empty" role="status">No documents match these filters.</p>
                    : <div className="document-list">{filteredDocuments.map((document) =>
                      <div className="document-row" key={document.id}>
                        <button
                          className="document-open-button"
                          type="button"
                          disabled={documentFileLoading === document.id}
                          aria-busy={documentFileLoading === document.id}
                          aria-label={`${document.filename.toLowerCase().endsWith(".pdf") ? "Preview" : "Download"} ${document.filename}`}
                          onClick={() => void openDocument(document)}
                        >
                          <div className="document-icon"><FileText size={19} /></div>
                          <div className="document-copy">
                            <strong>{document.filename}</strong>
                            <span>{documentFileLoading === document.id
                              ? "Loading original file…"
                              : `${document.characters?.toLocaleString() || 0} characters · ${document.chunks || 0} chunks · ${document.entities || 0} entities`}
                            </span>
                            {document.status === "FAILED" && document.error?.error_message && <small className="document-status-detail">{document.error.error_message}</small>}
                          </div>
                          <span className={`status-badge ${String(document.status).toLowerCase()}`}>{String(document.status).toLowerCase() === "queued" ? "QUEUED" : document.status}</span>
                        </button>
                        {document.status === "FAILED" && (
                          <button
                            className="secondary-button document-retry-button"
                            type="button"
                            disabled={retryingDocumentId !== null}
                            aria-busy={retryingDocumentId === document.id}
                            onClick={() => void retryDocument(document)}
                          >
                            {retryingDocumentId === document.id ? "Retrying…" : "Retry"}
                          </button>
                        )}
                        <button className="icon-button" type="button" title="Delete document" aria-label={`Delete ${document.filename}`} onClick={() => void removeDocument(document)}><Trash2 size={16} /></button>
                      </div>
                    )}</div>}
                </>
              )}
            </div>
          </>
        )}

        {tab === "Chat History" && (
          <section className="panel chat-history-workspace">
            <SectionTitle title="Conversation history" subtitle="Search and reopen your saved conversations" />
            <div className="chat-history-toolbar">
              <label>
                Search conversations
                <input
                  type="search"
                  aria-label="Search conversations"
                  placeholder="Search titles and questions"
                  value={chatHistorySearch}
                  onChange={(event) => setChatHistorySearch(event.target.value)}
                />
              </label>
              <button
                className="secondary-button"
                type="button"
                disabled={conversationListLoading}
                onClick={() => void loadConversationList()}
              >
                {conversationListLoading ? "Refreshing…" : "Refresh history"}
              </button>
              <button
                className="primary-button"
                type="button"
                disabled={newConversationBusy}
                onClick={() => void createNewConversation()}
              >
                <MessageSquare size={16} /> {newConversationBusy ? "Starting…" : "New conversation"}
              </button>
            </div>
            {chatError && (
              <div className="chat-error" role="alert">
                <AlertCircle size={16} /><span>{chatError}</span>
                <button type="button" onClick={() => void loadConversationList()}>Retry</button>
              </div>
            )}
            {conversationListLoading && conversations.length === 0 && <p role="status">Loading conversation history…</p>}
            {!conversationListLoading && searchedConversations.length === 0 && (
              <div className="empty-state">
                <History size={22} />
                <p>{conversations.length ? "No conversations match your search." : "No conversations yet. Start a new conversation to begin."}</p>
              </div>
            )}
            {searchedConversations.length > 0 && (
              <div className="chat-history-list">
                {searchedConversations.map((conversation) =>
                  <article className="chat-history-item" key={conversation.id}>
                    {renamingConversationId === conversation.id ? (
                      <form className="conversation-rename-form" onSubmit={(event) => void renameConversation(event)}>
                        <input
                          aria-label="Conversation title"
                          value={renameDraft}
                          maxLength={200}
                          autoFocus
                          onChange={(event) => setRenameDraft(event.target.value)}
                          onKeyDown={(event) => { if (event.key === "Escape") setRenamingConversationId(null); }}
                          disabled={conversationMutationId === conversation.id}
                        />
                        <button className="secondary-button" type="submit" disabled={!renameDraft.trim() || conversationMutationId === conversation.id}>
                          {conversationMutationId === conversation.id ? "Saving…" : "Save title"}
                        </button>
                        <button className="secondary-button" type="button" onClick={() => setRenamingConversationId(null)} disabled={conversationMutationId === conversation.id}>Cancel</button>
                      </form>
                    ) : (
                      <>
                        <div className="chat-history-copy">
                          <h3>{conversation.title}</h3>
                          <p>{conversation.preview || "No question preview is available for this conversation."}</p>
                          <small>
                            <time dateTime={conversation.updated_at}>{new Date(conversation.updated_at).toLocaleString()}</time>
                            {" · "}{conversation.message_count} question{conversation.message_count === 1 ? "" : "s"}
                          </small>
                        </div>
                        <div className="chat-history-actions">
                          <button
                            className="primary-button"
                            type="button"
                            onClick={() => {
                              selectConversation(conversation.id);
                              navigateToSection("AI Assistant");
                            }}
                          >
                            Open conversation
                          </button>
                          <button
                            className="secondary-button"
                            type="button"
                            aria-label={`Rename ${conversation.title}`}
                            disabled={conversationMutationId !== null}
                            onClick={() => {
                              setRenamingConversationId(conversation.id);
                              setRenameDraft(conversation.title);
                            }}
                          >
                            Rename
                          </button>
                          <button
                            className="secondary-button"
                            type="button"
                            aria-label={`Delete ${conversation.title}`}
                            aria-busy={conversationMutationId === conversation.id}
                            disabled={conversationMutationId !== null}
                            onClick={() => void deleteConversation(conversation)}
                          >
                            {conversationMutationId === conversation.id
                              ? "Deleting…"
                              : <><Trash2 size={15} /> Delete</>}
                          </button>
                        </div>
                      </>
                    )}
                  </article>
                )}
              </div>
            )}
          </section>
        )}

        {tab === "AI Assistant" && (
          <AssistantErrorBoundary>
          <div className="conversation-shell">
            <aside className="conversation-sidebar">
              <div className="conversation-sidebar-heading">
                <div><strong>Conversations</strong><span>Private to your workspace</span></div>
                <button className="icon-button" disabled={newConversationBusy} onClick={() => void createNewConversation()} title="Start a new chat" aria-label="Start a new chat"><MessageSquare size={17} /></button>
              </div>
              <button className="primary-button new-chat-button" disabled={newConversationBusy} onClick={() => void createNewConversation()}>
                <MessageSquare size={16} /> {newConversationBusy ? "Starting…" : "New Chat"}
              </button>
              {conversationListLoading && conversations.length === 0
                ? <p className="conversation-sidebar-state">Loading conversations…</p>
                : conversations.length === 0
                ? <p className="conversation-sidebar-state">No conversations yet. Start a new chat to ask your first question.</p>
                : <div className="conversation-list">
                  {conversations.map((conversation) =>
                    <div className={`conversation-list-item ${selectedConversationId === conversation.id ? "selected" : ""}`} key={conversation.id}>
                      {renamingConversationId === conversation.id
                        ? <form className="conversation-rename-form" onSubmit={renameConversation}>
                          <input
                            aria-label="Conversation title"
                            value={renameDraft}
                            maxLength={200}
                            autoFocus
                            onChange={(event) => setRenameDraft(event.target.value)}
                            onKeyDown={(event) => { if (event.key === "Escape") setRenamingConversationId(null); }}
                          />
                          <button className="icon-button" type="submit" disabled={!renameDraft.trim()} title="Save title" aria-label="Save title"><CheckCircle2 size={15} /></button>
                          <button className="icon-button" type="button" onClick={() => setRenamingConversationId(null)} title="Cancel rename" aria-label="Cancel rename"><X size={15} /></button>
                        </form>
                        : <>
                          <button className="conversation-select" onClick={() => selectConversation(conversation.id)} title={conversation.title}>
                            <span>{conversation.title}</span>                            <small>{conversation.message_count} turns</small>
                          </button>
                          <div className="conversation-actions">
                            <button className="icon-button" onClick={() => { setRenamingConversationId(conversation.id); setRenameDraft(conversation.title); }} title="Rename conversation" aria-label={`Rename ${conversation.title}`}><span className="rename-glyph">Aa</span></button>
                            <button className="icon-button" onClick={() => void deleteConversation(conversation)} title="Delete conversation" aria-label={`Delete ${conversation.title}`}><Trash2 size={14} /></button>
                          </div>
                        </>}
                    </div>
                  )}
                </div>}
            </aside>
            <section className="conversation-main" aria-label="AI conversation">
              <header className="conversation-header">
                <div>
                  <span className="eyebrow">INSUREGRAPH AI</span>
                  <h2>{conversations.find((item) => item.id === selectedConversationId)?.title || "New conversation"}</h2>
                </div>
                {conversationMessagesLoading && <span className="conversation-loading-label">Loading messages…</span>}
              </header>
              {chatError && <div className="chat-error" role="alert"><AlertCircle size={16} /><span>{chatError}</span><button onClick={() => void refresh()}>Retry</button></div>}
              <div className="conversation-messages" role="log" aria-live="polite" aria-label="Conversation messages">
                {conversationMessagesLoading
                  ? <div className="conversation-empty"><span className="typing-indicator"><i /><i /><i /></span><p>Loading this conversation…</p></div>
                  : conversationMessages.length === 0
                  ? <div className="conversation-empty"><div className="empty-chat-icon"><BrainCircuit size={25} /></div><h3>What would you like to know?</h3><p>Choose Auto, uploaded documents, or general AI. Document-grounded answers include citations; general answers are clearly labeled.</p></div>
                  : conversationMessages.map((message) =>
                    <article className={`chat-message ${message.role}`} key={message.id}>
                      <div className="chat-avatar">{message.role === "user" ? "You" : <BrainCircuit size={16} />}</div>
                      <div className="chat-message-content">
                        <div className="chat-message-label">{message.role === "user" ? "You" : "InsureGraph AI"}</div>
                        {message.state === "loading"
                          ? <div className="typing-indicator" aria-label="Assistant is thinking"><i /><i /><i /></div>
                          : <div className="markdown-content"><ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown></div>}
                        {message.role === "assistant" && !message.state && (() => {
                          const classification = getChatAnswerClassification(message.answer_type, message.generation_mode);
                          return <div className={`answer-source-label ${classification.type}`} role="status">{message.answer_label || classification.label}</div>;
                        })()}
                        {message.state === "error" && message.retryQuestion &&
                          <button className="secondary-button retry-answer" onClick={() => void ask(message.retryQuestion)}><RefreshCw size={14} /> Retry response</button>}
                        {message.role === "assistant" && message.generation_mode && <small className="generation-label">{message.generation_mode.replace(/_/g, " ")}</small>}
                        {message.role === "assistant" && Boolean(message.sources?.length) &&
                          <details className="message-sources">
                            <summary>Sources ({message.sources?.length})</summary>
                            {message.sources?.map((source, index) =>
                              <article key={`${source.source_id}-${index}`}>
                                <strong>{source.source_id} · {source.filename}</strong>
                                <small> · relevance {formatRelevanceScore(source.score)}</small>
                                <p>{source.text}</p>
                              </article>
                            )}
                          </details>}
                      </div>
                    </article>
                  )}
              </div>
              <form className="chat-composer" onSubmit={(event) => { event.preventDefault(); void ask(); }}>
                <label className="answer-mode-control">
                  <span>Answer mode</span>
                  <select
                    aria-label="Answer mode"
                    value={answerMode}
                    onChange={(event) => {
                      const value = event.target.value;
                      if (value === "auto" || value === "documents" || value === "general") setAnswerMode(value);
                    }}
                    disabled={chatBusy}
                  >
                    <option value="auto">Auto</option>
                    <option value="documents">Uploaded documents only</option>
                    <option value="general">General AI</option>
                  </select>
                </label>
                <textarea
                  value={chatDraft}
                  onChange={(event) => setChatDraft(event.target.value)}
                  onKeyDown={handleChatKeyDown}
                  placeholder="Message InsureGraph AI…"
                  aria-label="Message InsureGraph AI"
                  rows={2}
                  disabled={chatBusy}
                />
                <button className="primary-button" type="submit" disabled={chatBusy || chatDraft.trim().length < 2} aria-label="Send message">
                  {chatBusy ? <span className="typing-indicator"><i /><i /><i /></span> : <ArrowRight size={18} />}
                  <span>{chatBusy ? "Thinking…" : "Send"}</span>
                </button>
                <small>General AI is not verified against uploaded documents. Verify document answers against their cited sources.</small>
              </form>
            </section>
          </div>
          </AssistantErrorBoundary>
        )}

        {tab === "Knowledge Graph" && (
          <div className="panel" aria-busy={graphQueryLoading}>
            <SectionTitle title="Entity relationship explorer" subtitle={`${displayedGraph.nodes.length} nodes · ${displayedGraph.edges.length} edges`} />
            <form className="search-row" onSubmit={(event) => { event.preventDefault(); void queryGraph(); }}>
              <input
                aria-label="Search an entity"
                value={entity}
                onChange={(event) => {
                  setEntity(event.target.value);
                  setGraphQueryError("");
                }}
                placeholder="Search an entity…"
                disabled={graphQueryLoading}
              />
              <button className="primary-button" type="submit" disabled={graphQueryLoading}>
                {graphQueryLoading ? "Exploring…" : "Explore"}
              </button>
            </form>
            {graphQueryLoading &&
              <p role="status">{graphResult ? "Updating results…" : "Searching the knowledge graph…"}</p>}
            {graphQueryError && <p className="notice error" role="alert">{graphQueryError}</p>}
            {graphResult && graphEdges.length === 0 && (
              <section className="graph-evidence" role="status">
                <h3>No traversal edges found</h3>
                <p>{graphResult.message || "No document mentions or relationships were returned. Try exploring a different entity."}</p>
              </section>
            )}
            {graphResult?.message && graphEdges.length > 0 && <p className="notice" role="status">{graphResult.message}</p>}
            {displayedGraph.nodes.length > 0 && (
              <section className="graph-visualization" aria-label="Interactive knowledge graph">
                <div className="graph-toolbar">
                  <label>
                    Filter graph
                    <input
                      type="search"
                      aria-label="Filter graph nodes"
                      value={graphFilter}
                      onChange={(event) => {
                        setGraphFilter(event.target.value);
                        setSelectedGraphNodeId(null);
                        setSelectedGraphEdge(null);
                      }}
                      placeholder="Filter by entity, document, or ID"
                    />
                  </label>
                  <label>
                    Entity type
                    <select
                      aria-label="Filter graph by entity type"
                      value={graphTypeFilter}
                      onChange={(event) => {
                        setGraphTypeFilter(event.target.value);
                        setSelectedGraphNodeId(null);
                        setSelectedGraphEdge(null);
                      }}
                    >
                      <option value="all">All types</option>
                      {graphNodeTypes.map((type) => <option value={type} key={type}>{type}</option>)}
                    </select>
                  </label>
                  <div className="graph-zoom-controls" role="group" aria-label="Graph zoom controls">
                    <button className="secondary-button" type="button" onClick={() => zoomGraph(1.2)} aria-label="Zoom in"><ZoomIn size={16} /></button>
                    <button className="secondary-button" type="button" onClick={() => zoomGraph(1 / 1.2)} aria-label="Zoom out"><ZoomOut size={16} /></button>
                    <button className="secondary-button" type="button" onClick={resetGraphViewport} aria-label="Reset graph view"><RotateCcw size={15} /></button>
                  </div>
                </div>
                <p className="graph-canvas-help">Select a node or relationship for evidence. Drag the background to pan; use the mouse wheel or controls to zoom.</p>
                {graphCanvasNodes.length === 0 ? (
                  <p className="graph-filter-empty" role="status">No graph nodes match these filters.</p>
                ) : (
                  <div className="graph-canvas-wrap">
                    <svg
                      className="graph-canvas"
                      viewBox={`${graphViewport.x} ${graphViewport.y} ${GRAPH_CANVAS_WIDTH / graphViewport.scale} ${GRAPH_CANVAS_HEIGHT / graphViewport.scale}`}
                      role="group"
                      aria-label="Interactive graph visualization"
                      onWheel={handleGraphWheel}
                      onPointerDown={handleGraphPointerDown}
                      onPointerMove={handleGraphPointerMove}
                      onPointerUp={stopGraphPan}
                      onPointerCancel={stopGraphPan}
                      onPointerLeave={stopGraphPan}
                    >
                      <defs>
                        <marker id="graph-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                          <path d="M 0 0 L 10 5 L 0 10 z" className="graph-arrowhead" />
                        </marker>
                      </defs>
                      <rect className="graph-canvas-background" x="0" y="0" width={GRAPH_CANVAS_WIDTH} height={GRAPH_CANVAS_HEIGHT} />
                      {graphCanvasEdges.map(({ edge, index }) => {
                        const direction = graphEdgeDirection(edge, graphNodesById);
                        const sourceId = direction?.source || edge.source;
                        const targetId = direction?.target || edge.target;
                        const source = graphCanvasPositions.get(sourceId);
                        const target = graphCanvasPositions.get(targetId);
                        if (!source || !target) return null;
                        const relation = edge.relation || "RELATED";
                        const selected = selectedGraphEdge?.index === index;
                        const label = `${graphNodeLabels[sourceId] || sourceId} ${relation} ${graphNodeLabels[targetId] || targetId}`;
                        const midpointX = (source.x + target.x) / 2;
                        const midpointY = (source.y + target.y) / 2;
                        return (
                          <g
                            className={`graph-edge-visual${selected ? " selected" : ""}${edge.provenance === "inferred" || edge.inferred ? " inferred" : ""}`}
                            key={`${edge.source}-${edge.target}-${relation}-${edge.document_id || ""}-${index}`}
                            role="button"
                            tabIndex={0}
                            aria-label={`Inspect relationship: ${label}`}
                            aria-pressed={selected}
                            onClick={() => {
                              setSelectedGraphNodeId(null);
                              setSelectedGraphEdge({ edge, index });
                            }}
                            onKeyDown={(event) => {
                              if (event.key === "Enter" || event.key === " ") {
                                event.preventDefault();
                                setSelectedGraphNodeId(null);
                                setSelectedGraphEdge({ edge, index });
                              }
                            }}
                          >
                            <title>{label}{edge.evidence_text ? ` · ${edge.evidence_text}` : ""}</title>
                            <path
                              className="graph-edge-hit"
                              d={`M ${source.x} ${source.y} Q ${midpointX} ${midpointY} ${target.x} ${target.y}`}
                            />
                            <path
                              d={`M ${source.x} ${source.y} Q ${midpointX} ${midpointY} ${target.x} ${target.y}`}
                              markerEnd={direction ? "url(#graph-arrow)" : undefined}
                            />
                            <text x={midpointX} y={midpointY - 7}>{relation}</text>
                          </g>
                        );
                      })}
                      {graphCanvasNodes.map((node) => {
                        const point = graphCanvasPositions.get(node.id);
                        if (!point) return null;
                        const label = node.label || node.id;
                        const shortLabel = label.length > 22 ? `${label.slice(0, 21)}…` : label;
                        const typeClass = (node.type || "entity").toLocaleLowerCase().replace(/[^a-z0-9_-]/g, "");
                        const selected = selectedGraphNodeId === node.id;
                        return (
                          <g
                            className={`graph-node-visual graph-node-${typeClass}${selected ? " selected" : ""}`}
                            key={node.id}
                            transform={`translate(${point.x} ${point.y})`}
                            role="button"
                            tabIndex={0}
                            aria-label={`Inspect ${node.type || "entity"} ${label}`}
                            aria-pressed={selected}
                            onClick={() => {
                              setSelectedGraphNodeId(node.id);
                              setSelectedGraphEdge(null);
                            }}
                            onKeyDown={(event) => {
                              if (event.key === "Enter" || event.key === " ") {
                                event.preventDefault();
                                setSelectedGraphNodeId(node.id);
                                setSelectedGraphEdge(null);
                              }
                            }}
                          >
                            <title>{label} · {node.type || "Entity"}</title>
                            <rect x="-76" y="-25" width="152" height="50" rx="12" />
                            <text className="graph-node-label" y="-2">{shortLabel}</text>
                            <text className="graph-node-type" y="14">{node.type || "Entity"}</text>
                          </g>
                        );
                      })}
                    </svg>
                  </div>
                )}
                {displayedGraph.nodes.length > GRAPH_MAX_VISIBLE_NODES && (
                  <p className="graph-canvas-help">Showing {graphCanvasNodes.length} of {displayedGraph.nodes.length} nodes to keep the graph responsive. Filter to inspect a smaller set.</p>
                )}
                {selectedGraphNode && (
                  <aside className="graph-detail-panel" aria-live="polite">
                    <div className="graph-detail-heading">
                      <div><span>ENTITY · {selectedGraphNode.type || "Entity"}</span><h3>{selectedGraphNode.label || selectedGraphNode.id}</h3></div>
                      <button className="secondary-button" type="button" disabled={graphQueryLoading} onClick={() => void queryGraph(selectedGraphNode.label || selectedGraphNode.id)}>Explore from node</button>
                    </div>
                    <p className="graph-detail-id">{selectedGraphNode.id} · {selectedGraphNodeEdges.length} connected relationship(s)</p>
                    {selectedGraphNodeEdges.length > 0 ? (
                      <div className="graph-evidence-list">
                        {selectedGraphNodeEdges.slice(0, 6).map((edge, index) => {
                          const relatedId = edge.source === selectedGraphNode.id ? edge.target : edge.source;
                          const docId = edge.document_id || "";
                          const docNode = displayedGraph.nodes.find((node) => node.id === `document:${docId}`);
                          return (
                            <article key={`${edge.relation}-${relatedId}-${docId}-${index}`}>
                              <strong>{edge.relation || "RELATED"} · {graphNodeLabels[relatedId] || relatedId}</strong>
                              <small>Source: {docNode?.label || docId || "not recorded"} · {edge.provenance || (edge.inferred ? "inferred" : "extracted")}</small>
                              {edge.evidence_text && <blockquote>{edge.evidence_text}</blockquote>}
                            </article>
                          );
                        })}
                      </div>
                    ) : <p>No relationship provenance is available for this entity.</p>}
                  </aside>
                )}
                {activeSelectedGraphEdge && (
                  <aside className="graph-detail-panel" aria-live="polite">
                    {(() => {
                      const direction = graphEdgeDirection(activeSelectedGraphEdge, graphNodesById);
                      const sourceId = direction?.source || activeSelectedGraphEdge.source;
                      const targetId = direction?.target || activeSelectedGraphEdge.target;
                      const documentId = activeSelectedGraphEdge.document_id;
                      const documentNode = documentId
                        ? displayedGraph.nodes.find((node) => node.id === `document:${documentId}`)
                        : undefined;
                      return <>
                        <div className="graph-detail-heading">
                          <div><span>RELATIONSHIP · {activeSelectedGraphEdge.provenance || (activeSelectedGraphEdge.inferred ? "inferred" : "extracted")}</span><h3>{activeSelectedGraphEdge.relation || "RELATED"}</h3></div>
                          <button className="secondary-button" type="button" onClick={() => setSelectedGraphEdge(null)}>Close details</button>
                        </div>
                        <p className="graph-detail-endpoints">{graphNodeLabels[sourceId] || sourceId} {direction ? "→" : "—"} {graphNodeLabels[targetId] || targetId}</p>
                        <p className="graph-detail-id">Source document: {documentNode?.label || documentId || "not recorded"}</p>
                        {activeSelectedGraphEdge.evidence_text
                          ? <blockquote>{activeSelectedGraphEdge.evidence_text}</blockquote>
                          : <p>No source evidence text is recorded for this relationship.</p>}
                        {Number.isInteger(activeSelectedGraphEdge.start_char) && Number.isInteger(activeSelectedGraphEdge.end_char) &&
                          <small>Evidence characters {activeSelectedGraphEdge.start_char}–{activeSelectedGraphEdge.end_char}</small>}
                      </>;
                    })()}
                  </aside>
                )}
              </section>
            )}
            {graphMentions.length > 0 &&
              <section className="graph-evidence">
                <h3>Document Mentions</h3>
                <p>These links show entities mentioned in source documents; they are not asserted or inferred relationships.</p>
                {graphMentions.length > 30 && <p>Showing the first 30 of {graphMentions.length} document mentions.</p>}
                <div className="graph-edge-list">
                  {graphMentions.slice(0, 30).map(({ edge, sourceDocument, extractedEntity }, index) =>
                    <article className="graph-edge" key={`${edge.document_id}-${edge.source}-${edge.target}-${index}`}>
                      <small>Source document</small>
                      <strong>{sourceDocument}</strong>
                      <span className="relationship-label">MENTIONS</span>
                      <small>Extracted entity</small>
                      <strong>{extractedEntity}</strong>
                      {edge.evidence_text && <blockquote>{edge.evidence_text}</blockquote>}
                      {edge.document_id && <small>Document ID: {edge.document_id}</small>}
                      {Number.isInteger(edge.start_char) && Number.isInteger(edge.end_char) &&
                        <small>Evidence characters {edge.start_char}–{edge.end_char}</small>}
                    </article>
                  )}
                </div>
              </section>}
            {identifiedRelationships.length > 0 &&
              <section className="graph-evidence">
                <h3>Identified relationships</h3>
                <p>Extracted relationships quote source evidence. Co-occurrence links are inferred and are not asserted facts.</p>
                <div className="graph-edge-list">
                  {identifiedRelationships.slice(0, 30).map((edge, index) =>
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
            {displayedGraph.nodes.length === 0
              ? !graphResult && <Empty icon={Network} text="Upload and process documents to build the graph." />
              : <div className="node-cloud">{displayedGraph.nodes.slice(0, 100).map((node) =>
                <button
                  type="button"
                  key={node.id}
                  title={node.type || "Entity"}
                  aria-label={`Explore ${node.label || node.id}`}
                  disabled={graphQueryLoading}
                  onClick={() => {
                    const selectedEntity = node.label || node.id;
                    setEntity(selectedEntity);
                    void queryGraph(selectedEntity);
                  }}
                >
                  {node.label || node.id}<small>{node.type || "Entity"}</small>
                </button>
              )}</div>}
          </div>
        )}

        {tab === "Evaluation" && (
          <div className="panel">
            <SectionTitle title="LLM evaluation laboratory" subtitle="Metrics are calculated only from submitted datasets and retrieved results" />
            <div className="eval-banner"><BrainCircuit size={28} /><div><h3>Evaluate with evidence</h3><p>Precision, recall and F1 are set-overlap measures, not proof of semantic correctness.</p></div></div>
            <label className="evaluation-provider-opt-in">
              <input
                type="checkbox"
                checked={providerOptIn}
                disabled={busy}
                onChange={(event) => setProviderOptIn(event.target.checked)}
              />
              <span>
                <strong>Allow configured paid LLM providers for the next run</strong>
                <small>Off by default. When enabled, answer generation, requested extraction, and judging may incur provider costs. Offline metrics and local processing remain available.</small>
              </span>
            </label>
            <button className="primary-button" disabled={busy} onClick={runEvaluation}>{busy ? "Evaluating…" : "Run golden dataset"}</button>
            <button className="secondary-button saved-evaluation" disabled={busy || goldenExamples.length === 0} onClick={runSavedEvaluation}>Run saved examples ({goldenExamples.length})</button>
            {activeEvaluationMetrics?.provider_execution && (
              <section className="evaluation-status provider-execution-status">
                <h3>Provider execution status</h3>
                <p>
                  {!activeEvaluationMetrics.provider_execution.opted_in
                    ? "No provider opt-in was supplied; provider-dependent calls were skipped."
                    : activeEvaluationMetrics.provider_execution.provider_configured
                    ? "Provider opt-in was supplied for this run."
                    : "Provider opt-in was supplied, but no provider is configured; local processing was used where available."}
                </p>
                <dl>
                  <div>
                    <dt>Answer generation</dt>
                    <dd>{(activeEvaluationMetrics.provider_execution.answer_generation_modes || [])
                      .map((mode: string) => mode.replace(/_/g, " ")).join(", ") || "not reported"}</dd>
                  </div>
                  <div>
                    <dt>Structured extraction provider</dt>
                    <dd>{(activeEvaluationMetrics.provider_execution.structured_extraction_statuses || [])
                      .map((status: string) => status.replace(/_/g, " ")).join(", ") || "not reported"}</dd>
                  </div>
                  <div>
                    <dt>LLM judge</dt>
                    <dd>{String(activeEvaluationMetrics.provider_execution.llm_judge_status || "not reported")
                      .replace(/_/g, " ")}</dd>
                  </div>
                </dl>
              </section>
            )}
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
            <section className="evaluation-history" aria-labelledby="evaluation-history-title">
              <div className="evaluation-history-header">
                <div>
                  <h3 id="evaluation-history-title"><History size={17} aria-hidden="true" />Evaluation History</h3>
                  <p>Recent evaluation runs for your account.</p>
                </div>
                <button
                  className="secondary-button"
                  type="button"
                  onClick={() => void loadEvaluationHistory()}
                  disabled={evaluationHistoryLoading}
                >
                  {evaluationHistoryLoading ? "Refreshing…" : "Refresh history"}
                </button>
              </div>
              {evaluationHistoryLoading && (
                <p className="evaluation-history-status" role="status">Loading evaluation history…</p>
              )}
              {evaluationHistoryError && (
                <div className="evaluation-history-error" role="alert">
                  <p>{evaluationHistoryError}</p>
                  <button
                    className="secondary-button"
                    type="button"
                    onClick={() => void loadEvaluationHistory()}
                    disabled={evaluationHistoryLoading}
                  >
                    Try again
                  </button>
                </div>
              )}
              {!evaluationHistoryLoading && !evaluationHistoryError && evaluationHistory.length === 0 && (
                <p className="evaluation-history-empty">No evaluation runs yet.</p>
              )}
              {evaluationHistory.length > 0 && (
                <div className="evaluation-history-list">
                  {evaluationHistory.map((run) => {
                    const parsedDate = new Date(run.created_at);
                    const dateLabel = Number.isNaN(parsedDate.getTime())
                      ? run.created_at
                      : parsedDate.toLocaleString();
                    const metrics = EVALUATION_HISTORY_METRICS.flatMap(({ key, label }) => {
                      const value = run.metrics[key];
                      return typeof value === "number" && Number.isFinite(value)
                        ? [{ key, label, value: value.toLocaleString(undefined, { maximumFractionDigits: 4 }) }]
                        : [];
                    });
                    return (
                      <article className="evaluation-history-entry" key={run.id}>
                        <div className="evaluation-history-run-header">
                          <time dateTime={run.created_at}>{dateLabel}</time>
                          <span>{run.methodology}</span>
                        </div>
                        {(run.dataset_name || run.dataset_id || run.dataset_version) && (
                          <p className="evaluation-history-no-metrics">
                            {run.dataset_name || run.dataset_id}
                            {run.dataset_version ? ` · ${run.dataset_version}` : ""}
                          </p>
                        )}
                        {metrics.length > 0 ? (
                          <dl className="evaluation-history-metrics">
                            {metrics.map((metric) => (
                              <div className="evaluation-history-metric" key={metric.key}>
                                <dt>{metric.label}</dt>
                                <dd>{metric.value}</dd>
                              </div>
                            ))}
                          </dl>
                        ) : (
                          <p className="evaluation-history-no-metrics">
                            No precision, recall, F1, faithfulness, or relevance metrics were returned.
                          </p>
                        )}
                      </article>
                    );
                  })}
                </div>
              )}
            </section>
          </div>
        )}

        {tab === "Golden Datasets" && (
          <div className="panel">
            <SectionTitle title="Golden dataset manager" subtitle="Create datasets, publish immutable versions, and evaluate a selected version" />
            <div className="dataset-actions">
              <input
                value={goldenDatasetName}
                onChange={(event) => setGoldenDatasetName(event.target.value)}
                placeholder="Golden dataset name"
              />
              <button className="primary-button" onClick={createGoldenDataset}>Create dataset</button>
              <button className="secondary-button" disabled={!selectedGoldenDatasetId} onClick={renameGoldenDataset}>Rename selected</button>
              <button className="secondary-button" disabled={!selectedGoldenDatasetId} onClick={deleteGoldenDataset}>Delete selected</button>
            </div>
            {goldenDatasets.length > 0 && <div className="saved-examples">
              <h3>Datasets ({goldenDatasets.length})</h3>
              {goldenDatasets.map((dataset) =>
                <div key={dataset.id}>
                  <button
                    className="secondary-button"
                    onClick={() => setSelectedGoldenDatasetId(dataset.id)}
                  >
                    {dataset.name}{dataset.legacy ? " (legacy)" : ""}
                  </button>
                  <small>{dataset.version_count || 0} version(s)</small>
                </div>
              )}
            </div>}
            {goldenDatasetDetail && <div className="saved-examples">
              <h3>{goldenDatasetDetail.name} versions</h3>
              {goldenDatasetDetail.versions.map((version) =>
                <div key={version.version}>
                  <button
                    className="secondary-button"
                    onClick={() => setSelectedGoldenDatasetVersion(version.version)}
                  >
                    {version.version} · {version.status}
                  </button>
                  <small>{version.example_count || 0} example(s), {version.chunk_count || 0} chunk(s)</small>
                </div>
              )}
            </div>}
            <div className="dataset-actions">
              <input
                value={goldenDatasetVersion}
                onChange={(event) => setGoldenDatasetVersion(event.target.value)}
                placeholder="Dataset version"
              />
              <button className="primary-button" disabled={!selectedGoldenDatasetId} onClick={createGoldenDatasetVersion}>Create version</button>
              <button className="secondary-button" disabled={!selectedGoldenDatasetVersion} onClick={publishGoldenDatasetVersion}>Publish version</button>
              <button className="secondary-button" disabled={!selectedGoldenDatasetVersion} onClick={deleteGoldenDatasetVersion}>Delete draft version</button>
              <button className="primary-button" disabled={busy || !selectedGoldenDatasetVersion} onClick={runSelectedGoldenDatasetVersion}>Run selected version</button>
            </div>
            <textarea className="dataset-editor" value={datasetText} onChange={(event) => setDatasetText(event.target.value)} />
            <div className="dataset-actions">
              <button className="primary-button" disabled={!selectedGoldenDatasetVersion} onClick={saveGoldenDatasetExample}>
                {editingGoldenExampleId ? "Update example" : "Create example"}
              </button>
              <button className="secondary-button" onClick={saveGoldenDataset}>Save legacy examples</button>
              <button className="secondary-button" onClick={() => navigateToSection("Evaluation")}>Open evaluation</button>
            </div>
            {goldenDatasetVersionDetail && <div className="saved-examples">
              <h3>Version {goldenDatasetVersionDetail.version} · {goldenDatasetVersionDetail.status} · {goldenDatasetVersionDetail.corpus_mode}</h3>
              {goldenDatasetVersionDetail.chunks.length > 0 && (
                <div className="dataset-chunks">
                  <h4>Corpus chunks ({goldenDatasetVersionDetail.chunks.length})</h4>
                  {goldenDatasetVersionDetail.chunks.slice(0, 20).map((chunk) =>
                    <article key={chunk.id}>
                      <strong>{chunk.filename} · chunk {chunk.chunk_index}</strong>
                      <p>{chunk.text.length > 180 ? `${chunk.text.slice(0, 180)}…` : chunk.text}</p>
                    </article>
                  )}
                  {goldenDatasetVersionDetail.chunks.length > 20 &&
                    <small>Showing 20 of {goldenDatasetVersionDetail.chunks.length} corpus chunks.</small>}
                </div>
              )}
              <h3>Examples ({goldenDatasetVersionDetail.examples.length})</h3>
              {goldenDatasetVersionDetail.examples.map((example) =>
                <div key={example.id}>
                  <span>{example.question}<small>Position: {example.position ?? 0}</small></span>
                  <div>
                    <button
                      className="icon-button"
                      title="Edit golden example"
                      onClick={() => {
                        setEditingGoldenExampleId(example.id);
                        setDatasetText(JSON.stringify(example, null, 2));
                      }}
                    >
                      Edit
                    </button>
                    <button
                      className="icon-button"
                      title="Delete golden example"
                      onClick={() => void deleteGoldenDatasetExample(example.id)}
                    >
                      <Trash2 size={15} />
                    </button>
                  </div>
                </div>
              )}
            </div>}
            {goldenExamples.length > 0 && <div className="saved-examples">
              <h3>Legacy saved examples ({goldenExamples.length})</h3>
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
              <div className="trace">{workflowData.trace?.map((step) =>
                <span className={String(step.status).toLowerCase() === "failed" ? "failed" : "completed"} key={step.stage}>
                  {String(step.status).toLowerCase() === "failed" ? <AlertCircle size={15} /> : <CheckCircle2 size={15} />}
                  {step.stage} · {step.status}
                </span>
              )}</div>
              <h3>Answer</h3><p>{workflowData.answer}</p>
              <h3>Advisory judge</h3><p>{workflowData.judge?.reason || "No judge result."}</p>
            </div>}
            <div className="workflow-history">
              <div className="workflow-history-header">
                <h3>Recent workflow runs</h3>
                <button className="secondary-button" type="button" onClick={() => void loadWorkflowHistory()}>Refresh history</button>
              </div>
              {workflowHistory.length === 0
                ? <p className="workflow-history-empty">No workflow runs yet.</p>
                : workflowHistory.map((run) =>
                <article key={run.id}>
                  <strong>{run.status}</strong>
                  <p>{run.question}</p>
                  <small>{new Date(run.created_at).toLocaleString()}</small>
                  {run.error && <p>{run.error}</p>}
                </article>
              )}
            </div>
          </div>
        )}

        {tab === "Settings" && (
          <div className="panel">
            <SectionTitle title="API and provider configuration" subtitle="Configure backend services through environment variables" />
            <div className="settings-form">
              <label>
                Account email
                <input
                  type="email"
                  value={settingsEmail}
                  onChange={(event) => setSettingsEmail(event.target.value)}
                />
              </label>
              <label>
                Default answer mode
                <select
                  value={settingsPreferences.default_answer_mode}
                  onChange={(event) => {
                    const value = event.target.value;
                    if (value === "auto" || value === "documents" || value === "general") {
                      setSettingsPreferences((preferences) => ({
                        ...preferences,
                        default_answer_mode: value,
                      }));
                    }
                  }}
                >
                  <option value="auto">Automatic</option>
                  <option value="documents">Documents only</option>
                  <option value="general">General knowledge</option>
                </select>
              </label>
              <label>
                Default retrieval count
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={settingsPreferences.default_top_k}
                  onChange={(event) => setSettingsPreferences((preferences) => ({
                    ...preferences,
                    default_top_k: Number(event.target.value),
                  }))}
                />
              </label>
              <label>
                Minimum relevance score
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={settingsPreferences.default_min_score}
                  onChange={(event) => setSettingsPreferences((preferences) => ({
                    ...preferences,
                    default_min_score: Number(event.target.value),
                  }))}
                />
              </label>
              <button className="primary-button" onClick={() => void saveUserSettings()}>
                Save settings
              </button>
            </div>
            <div className="settings-grid">
              <article><strong>{providerName} · {providerStatus?.status || "checking"}</strong><p>{providerConfiguration} The API never returns key contents.</p><button className="secondary-button" disabled={providerValidationBusy} onClick={() => void validateProviderCredentials()}>{providerValidationBusy ? "Validating…" : "Validate credentials"}</button></article>
              <article><strong>Vector backend</strong><p>Set CHROMA_PERSIST_DIR for persistent vector storage. TF-IDF fallback remains available.</p></article>
              <article><strong>Neo4j</strong><p>Set NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD to persist the graph. NetworkX remains the local graph.</p></article>
            </div>
          </div>
        )}

        {previewDocument && (
          <div className="document-preview-backdrop">
            <section
              className="document-preview-dialog"
              role="dialog"
              aria-modal="true"
              aria-labelledby="document-preview-title"
            >
              <header className="document-preview-header">
                <div>
                  <span>DOCUMENT PREVIEW</span>
                  <h2 id="document-preview-title">{previewDocument.filename}</h2>
                </div>
                <button
                  className="icon-button"
                  type="button"
                  aria-label="Close document preview"
                  onClick={closeDocumentPreview}
                >
                  <X size={18} />
                </button>
              </header>
              <div className="document-preview-content">
                {documentPreviewLoading ? (
                  <p role="status">Loading document preview…</p>
                ) : documentPreviewError ? (
                  <div className="document-preview-error" role="alert">
                    <p>{documentPreviewError}</p>
                    <button className="secondary-button" type="button" onClick={() => void openDocument(previewDocument)}>
                      Retry preview
                    </button>
                  </div>
                ) : documentPreviewEmpty ? (
                  <div className="empty-state" role="status">
                    <FileText size={28} />
                    <p>This document has no file content to preview.</p>
                  </div>
                ) : documentPreviewUrl ? (
                  <iframe
                    title={`PDF preview: ${previewDocument.filename}`}
                    src={documentPreviewUrl}
                    className="document-pdf-frame"
                  />
                ) : (
                  <p role="status">Preparing document preview…</p>
                )}
              </div>
              <footer className="document-preview-footer">
                {documentPreviewUrl && (
                  <a
                    className="secondary-button"
                    href={documentPreviewUrl}
                    download={previewDocument.filename}
                  >
                    <Download size={15} /> Download original
                  </a>
                )}
                <button className="secondary-button" type="button" onClick={closeDocumentPreview}>Close</button>
              </footer>
            </section>
          </div>
        )}

        <footer><strong>INSUREGRAPH AI</strong><span>Transparent, evidence-grounded document intelligence</span></footer>
      </main>
    </div>
  );
}

function getChatAnswerClassification(
  answerType?: ChatAnswerType,
  generationMode?: string
): { type: ChatAnswerType; label: string } {
  const resolvedType = answerType || (
    generationMode === "general_ai"
      ? "general_ai"
      : generationMode === "insufficient_context"
      ? "insufficient_context"
      : generationMode?.endsWith("_cited_answer")
      ? "document_grounded"
      : "legacy_unclassified"
  );
  const labels: Record<ChatAnswerType, string> = {
    document_grounded: "Grounded in uploaded documents",
    general_ai: "General AI — not verified against uploaded documents.",
    insufficient_context: "Uploaded documents do not contain sufficient evidence.",
    legacy_unclassified: "Earlier answer — source status unavailable."
  };
  return { type: resolvedType, label: labels[resolvedType] };
}

function Metric({ icon: Icon, label, value, tone = "lavender" }: {icon?: React.ComponentType<any>; label: string; value: React.ReactNode; tone?: string}) {
  const displayValue = value == null || (typeof value === "number" && !Number.isFinite(value))
    ? "N/A"
    : value;
  return <article className={`metric-card ${tone}`}><div className="metric-icon">{Icon && <Icon size={18} />}</div><div><strong>{displayValue}</strong><span>{label}</span></div></article>;
}

function SectionTitle({ title, subtitle }) {
  return <div className="section-title"><div><h2>{title}</h2><p>{subtitle}</p></div></div>;
}

function Empty({ icon: Icon, text }) {
  return <div className="empty-state"><Icon size={28} /><p>{text}</p></div>;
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
  connectionMessage: string;
  canRetryVerification: boolean;
  busy: boolean;
  checking: boolean;
  onRetry: () => void;
  onRetryConnection: () => void;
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
  connectionMessage,
  canRetryVerification,
  busy,
  checking,
  onRetry,
  onRetryConnection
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
          {connectionMessage && (
            <div className="auth-message error" role="alert">
              <span>{connectionMessage}</span>
              <button className="secondary-button" type="button" onClick={onRetryConnection}>
                Retry connection
              </button>
            </div>
          )}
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
                {canRetryVerification && message && (
                  <button className="secondary-button" type="button" onClick={onRetry}>
                    Retry session verification
                  </button>
                )}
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
