import React from "react";
import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EvaluationView } from "../EvaluationView";
import { LayarApp } from "../LayarApp";

const MOCK_EVAL_SUMMARY = {
  available: true,
  message: null,
  generated_at: "2026-12-17T12:42:32Z",
  implementation_note: "Reimplementasi penuh",
  config: { lambda_reg: 100.0, seed: 42 },
  cleaning_stats: null,
  total_evaluated_user_fold_pairs: 4704,
  ease_beats_most_popular_all_folds: true,
  models: {
    ease: {
      precision_at_10: { mean: 0.2572, std: 0.0031, min: 0.2535, max: 0.2621 },
      recall_at_10: { mean: 0.284, std: 0.0061, min: 0.2751, max: 0.2899 },
      ndcg_at_10: { mean: 0.3644, std: 0.0035, min: 0.3597, max: 0.3683 },
      hit_rate_at_10: { mean: 0.8627, std: 0.0104, min: 0.8514, max: 0.8746 },
    },
    most_popular: {
      precision_at_10: { mean: 0.1344, std: 0.0033, min: 0.1296, max: 0.1376 },
      recall_at_10: { mean: 0.1253, std: 0.0039, min: 0.1214, max: 0.1319 },
      ndcg_at_10: { mean: 0.1759, std: 0.0043, min: 0.1714, max: 0.1803 },
      hit_rate_at_10: { mean: 0.6288, std: 0.0103, min: 0.6168, max: 0.6451 },
    },
  },
  deltas_ease_minus_most_popular: { hit_rate_at_10: 0.2338 },
  history_buckets: [],
  pdf_reproduction_status: "MATCH",
};

const MOCK_FOLDS = { available: true, message: null, top_k: 10, folds: [] };

function jsonRes(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Active model metadata reporting (Phase 04B)", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("shows neutral loading state and then 'Parameter model belum tersedia' on /health failure (never guesses lambda 100)", async () => {
    let rejectHealth!: (err: Error) => void;
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      if (String(input).endsWith("/health")) {
        return new Promise<Response>((_, reject) => {
          rejectHealth = reject;
        });
      }
      return Promise.reject(new Error(`Unexpected URL: ${String(input)}`));
    });

    render(<LayarApp />);
    expect(screen.getByText(/Memuat parameter model aktif/i)).toBeInTheDocument();
    expect(screen.queryByText(/λ = 100/)).not.toBeInTheDocument();

    rejectHealth(new TypeError("Failed to fetch"));
    await waitFor(() => {
      expect(screen.getByText(/Parameter model belum tersedia/i)).toBeInTheDocument();
    });
    expect(screen.queryByText(/λ = 100/)).not.toBeInTheDocument();
  });

  it("reports lambda 100 and lambda 200 accurately from /health", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonRes({
        status: "ok",
        data_mode: "local",
        artifacts_loaded: true,
        evaluation_loaded: true,
        lambda_reg: 100,
      })
    );
    const { unmount } = render(<LayarApp />);
    await waitFor(() => {
      expect(screen.getByText(/λ = 100 · mode local/i)).toBeInTheDocument();
    });
    unmount();

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonRes({
        status: "ok",
        data_mode: "local",
        artifacts_loaded: true,
        evaluation_loaded: true,
        lambda_reg: 200,
      })
    );
    render(<LayarApp />);
    await waitFor(() => {
      expect(screen.getByText(/λ = 200 · mode local/i)).toBeInTheDocument();
    });
  });

  it("shows missing metadata label and explicit mismatch warning in EvaluationView", async () => {
    // 1. Missing metadata -> shows PARAMETER MODEL BELUM TERSEDIA (no guessed lambda 100)
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.endsWith("/api/v1/evaluation")) return Promise.resolve(jsonRes(MOCK_EVAL_SUMMARY));
      if (url.endsWith("/api/v1/evaluation/folds")) return Promise.resolve(jsonRes(MOCK_FOLDS));
      if (url.endsWith("/api/v1/evaluation/experiments")) {
        return Promise.resolve(jsonRes({ available: false, active_model: null }));
      }
      if (url.endsWith("/health")) return Promise.reject(new TypeError("offline"));
      return Promise.reject(new Error(`Unexpected ${url}`));
    });

    const { unmount } = render(<EvaluationView />);
    await waitFor(() => {
      expect(screen.getByText(/PARAMETER MODEL BELUM TERSEDIA/i)).toBeInTheDocument();
    });
    unmount();

    // 2. Mismatch between /health (lambda=200) and /experiments (lambda=100) -> explicit alert warning
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.endsWith("/api/v1/evaluation")) return Promise.resolve(jsonRes(MOCK_EVAL_SUMMARY));
      if (url.endsWith("/api/v1/evaluation/folds")) return Promise.resolve(jsonRes(MOCK_FOLDS));
      if (url.endsWith("/api/v1/evaluation/experiments")) {
        return Promise.resolve(
          jsonRes({
            available: true,
            active_model: { lambda_reg: 100, positive_threshold: 4 },
          })
        );
      }
      if (url.endsWith("/health")) {
        return Promise.resolve(jsonRes({ status: "ok", data_mode: "local", lambda_reg: 200 }));
      }
      return Promise.reject(new Error(`Unexpected ${url}`));
    });

    render(<EvaluationView />);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/sumber metadata model aktif tidak konsisten/i);
    });
  });
});
