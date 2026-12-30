import type {
  EvaluationExperimentsResponse,
  EvaluationFoldsResponse,
  EvaluationSummaryResponse,
  ExplanationResponse,
  HealthResponse,
  RecommendationLimit,
  RecommendationsResponse,
  UserRatingsResponse,
  UserSummaryResponse,
} from "./types";

const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";

export function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_BASE_URL?.trim();
  if (configured === "/" || configured === "same-origin") {
    return "";
  }
  if (configured && configured.length > 0) {
    return configured.replace(/\/+$/, "");
  }
  if (
    typeof window !== "undefined" &&
    window.location.hostname !== "localhost" &&
    window.location.hostname !== "127.0.0.1"
  ) {
    return "";
  }
  return DEFAULT_API_BASE_URL;
}

export class ApiClientError extends Error {
  readonly status: number | null;
  readonly isNetworkError: boolean;

  constructor(message: string, status: number | null, isNetworkError = false) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.isNetworkError = isNetworkError;
  }
}

async function fetchJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const url = `${getApiBaseUrl()}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ApiClientError(
      "Tidak dapat terhubung ke server API LAYAR. Pastikan backend FastAPI berjalan di http://127.0.0.1:8000.",
      null,
      true
    );
  }

  if (!response.ok) {
    let detail = `Permintaan gagal dengan kode ${response.status}.`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (typeof payload.detail === "string" && payload.detail.trim().length > 0) {
        detail = payload.detail;
      }
    } catch {
      // Ignore JSON parse errors on error payloads
    }
    throw new ApiClientError(detail, response.status, false);
  }

  return (await response.json()) as T;
}

export function fetchRecommendations(
  userId: number,
  limit: RecommendationLimit,
  signal?: AbortSignal
): Promise<RecommendationsResponse> {
  return fetchJson<RecommendationsResponse>(
    `/api/v1/users/${encodeURIComponent(String(userId))}/recommendations?limit=${limit}`,
    signal
  );
}

export function fetchExplanation(
  userId: number,
  movieId: number,
  signal?: AbortSignal
): Promise<ExplanationResponse> {
  return fetchJson<ExplanationResponse>(
    `/api/v1/users/${encodeURIComponent(String(userId))}/explain/${encodeURIComponent(String(movieId))}`,
    signal
  );
}

export function fetchUserSummary(
  userId: number,
  signal?: AbortSignal
): Promise<UserSummaryResponse> {
  return fetchJson<UserSummaryResponse>(
    `/api/v1/users/${encodeURIComponent(String(userId))}`,
    signal
  );
}

export function fetchUserRatings(
  userId: number,
  signal?: AbortSignal
): Promise<UserRatingsResponse> {
  return fetchJson<UserRatingsResponse>(
    `/api/v1/users/${encodeURIComponent(String(userId))}/ratings`,
    signal
  );
}

export function fetchEvaluationSummary(
  signal?: AbortSignal
): Promise<EvaluationSummaryResponse> {
  return fetchJson<EvaluationSummaryResponse>("/api/v1/evaluation", signal);
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return fetchJson<HealthResponse>("/health", signal);
}

export function fetchEvaluationFolds(
  signal?: AbortSignal
): Promise<EvaluationFoldsResponse> {
  return fetchJson<EvaluationFoldsResponse>("/api/v1/evaluation/folds", signal);
}

export function fetchEvaluationExperiments(
  signal?: AbortSignal
): Promise<EvaluationExperimentsResponse> {
  return fetchJson<EvaluationExperimentsResponse>(
    "/api/v1/evaluation/experiments",
    signal
  );
}

export function formatScoreId(value: number, digits = 4): string {
  return value.toLocaleString("id-ID", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function formatPercentId(value: number, digits = 2): string {
  return `${(value * 100).toLocaleString("id-ID", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}%`;
}

export function formatIntegerId(value: number): string {
  return value.toLocaleString("id-ID");
}
