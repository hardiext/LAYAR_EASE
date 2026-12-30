"use client";

import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertCircle, CheckCircle2, RefreshCw } from "lucide-react";
import {
  ApiClientError,
  fetchEvaluationExperiments,
  fetchEvaluationFolds,
  fetchEvaluationSummary,
  fetchHealth,
  formatIntegerId,
  formatPercentId,
  formatScoreId,
} from "@/lib/api";
import type {
  EvaluationExperimentsResponse,
  EvaluationFoldsResponse,
  EvaluationSummaryResponse,
  HealthResponse,
} from "@/lib/types";

type EvalSubTab = "baseline" | "multi_k" | "nested_cv" | "threshold";

export function EvaluationView() {
  const [subTab, setSubTab] = useState<EvalSubTab>("baseline");
  const [summary, setSummary] = useState<EvaluationSummaryResponse | null>(null);
  const [foldsData, setFoldsData] = useState<EvaluationFoldsResponse | null>(null);
  const [experiments, setExperiments] = useState<EvaluationExperimentsResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadNonce, setReloadNonce] = useState<number>(0);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    setHealth(null);
    setExperiments(null);

    Promise.all([
      fetchEvaluationSummary(controller.signal),
      fetchEvaluationFolds(controller.signal),
      fetchEvaluationExperiments(controller.signal).catch(() => null),
      fetchHealth(controller.signal).catch(() => null),
    ])
      .then(([sumRes, foldsRes, expRes, healthRes]) => {
        if (controller.signal.aborted) return;
        setSummary(sumRes);
        setFoldsData(foldsRes);
        setExperiments(expRes);
        setHealth(healthRes);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        if (err instanceof ApiClientError) {
          setError(err.message);
        } else {
          setError("Gagal memuat data evaluasi dari API lokal.");
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, [reloadNonce]);

  if (loading) {
    return (
      <section
        aria-label="Memuat hasil evaluasi"
        className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-10"
      >
        <div className="h-9 w-80 animate-pulse rounded-xl bg-[#141414]" />
        <div className="h-24 w-full animate-pulse rounded-2xl bg-[#141414]" />
        <div className="h-72 w-full animate-pulse rounded-2xl bg-[#141414]" />
      </section>
    );
  }

  if (error) {
    return (
      <section className="mx-auto max-w-4xl px-4 py-12 sm:px-6 lg:px-10">
        <div className="rounded-2xl border border-white/15 bg-[#141414] p-6">
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-white" />
            <div>
              <h1 className="text-2xl font-semibold text-white">
                Data evaluasi tidak dapat dimuat
              </h1>
              <p className="mt-2 text-sm leading-relaxed text-neutral-400">{error}</p>
              <button
                type="button"
                onClick={() => setReloadNonce((n) => n + 1)}
                className="mt-4 inline-flex items-center gap-2 rounded-full bg-white px-4 py-2 text-xs font-semibold text-black hover:bg-neutral-200"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span>Coba lagi</span>
              </button>
            </div>
          </div>
        </div>
      </section>
    );
  }

  if (!summary || !summary.available || !summary.models) {
    return (
      <section className="mx-auto max-w-4xl px-4 py-12 sm:px-6 lg:px-10">
        <div className="rounded-2xl border border-white/10 bg-[#121212] p-7">
          <p className="text-xs font-medium tracking-[0.18em] text-neutral-400 uppercase">
            Evaluasi 5-Fold · MovieLens 100K
          </p>
          <h1 className="mt-2 text-3xl font-semibold text-white">Evaluasi belum dijalankan</h1>
          <p className="mt-3 text-sm leading-relaxed text-neutral-400">
            {summary?.message ??
              "Berkas hasil/ringkasan.json belum tersedia. Jalankan skrip evaluasi untuk menghasilkan angka aktual dari 5-fold cross-validation."}
          </p>
          <pre className="mt-4 overflow-x-auto rounded-xl bg-black p-3.5 text-xs text-neutral-200">
            <code>.venv\Scripts\python.exe -m ml.evaluate</code>
          </pre>
        </div>
      </section>
    );
  }

  const ease = summary.models.ease;
  const pop = summary.models.most_popular;
  const folds = foldsData?.folds ?? [];

  const avgHitsEase = ease.precision_at_10.mean * 10;
  const avgHitsPop = pop.precision_at_10.mean * 10;
  const hitRateDiffPts = (ease.hit_rate_at_10.mean - pop.hit_rate_at_10.mean) * 100;

  const chartData = [
    {
      metric: "Precision@10",
      EASE: Number(ease.precision_at_10.mean.toFixed(4)),
      MostPopular: Number(pop.precision_at_10.mean.toFixed(4)),
    },
    {
      metric: "Recall@10",
      EASE: Number(ease.recall_at_10.mean.toFixed(4)),
      MostPopular: Number(pop.recall_at_10.mean.toFixed(4)),
    },
    {
      metric: "nDCG@10",
      EASE: Number(ease.ndcg_at_10.mean.toFixed(4)),
      MostPopular: Number(pop.ndcg_at_10.mean.toFixed(4)),
    },
    {
      metric: "Hit Rate@10",
      EASE: Number(ease.hit_rate_at_10.mean.toFixed(4)),
      MostPopular: Number(pop.hit_rate_at_10.mean.toFixed(4)),
    },
  ];

  return (
    <section
      aria-label="Laporan Evaluasi 5-Fold Top-10"
      className="mx-auto max-w-7xl space-y-10 px-4 py-6 sm:px-6 sm:py-8 lg:px-10"
    >
      {/* Monochrome Editorial Header */}
      <header className="space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-medium tracking-[0.16em] text-neutral-500 uppercase">
          <span>LAYAR / EVALUASI AKADEMIK 5-FOLD (BASELINE HISTORIS λ = 100 · SEED 42)</span>
          <span>
            {(() => {
              const hLam =
                typeof health?.lambda_reg === "number" && Number.isFinite(health.lambda_reg)
                  ? health.lambda_reg
                  : null;
              const eLam =
                typeof experiments?.active_model?.lambda_reg === "number" &&
                Number.isFinite(experiments.active_model.lambda_reg)
                  ? experiments.active_model.lambda_reg
                  : null;
              const resolvedLam = hLam ?? eLam;
              const resolvedThresh = experiments?.active_model?.positive_threshold ?? null;
              if (resolvedLam === null) {
                return "PARAMETER MODEL BELUM TERSEDIA";
              }
              return `MODEL AKTIF API: λ = ${resolvedLam}${resolvedThresh !== null ? ` · AMBANG ≥ ${resolvedThresh}` : ""}`;
            })()}
          </span>
        </div>

        {typeof health?.lambda_reg === "number" &&
          typeof experiments?.active_model?.lambda_reg === "number" &&
          health.lambda_reg !== experiments.active_model.lambda_reg && (
            <div
              role="alert"
              className="rounded-xl border border-amber-400/40 bg-amber-950/40 px-4 py-3 text-xs text-amber-200"
            >
              Peringatan: sumber metadata model aktif tidak konsisten (/health melaporkan λ ={" "}
              {health.lambda_reg}, sedangkan /evaluation/experiments melaporkan λ ={" "}
              {experiments.active_model.lambda_reg}). Muat ulang halaman atau periksa konfigurasi
              server API.
            </div>
          )}

        {/* Sub-view Switcher inside existing Evaluasi tab */}
        <div
          role="tablist"
          aria-label="Bagian evaluasi akademik"
          className="flex flex-wrap gap-2"
        >
          {(
            [
              { id: "baseline", label: "Baseline Asli (@10)" },
              { id: "multi_k", label: "Multi-K (5/10/20)" },
              { id: "nested_cv", label: "Nested CV & Tuning" },
              { id: "threshold", label: "Sensitivitas Threshold" },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={subTab === item.id}
              onClick={() => setSubTab(item.id)}
              className={`rounded-full px-3.5 py-1.5 text-xs font-medium transition ${
                subTab === item.id
                  ? "bg-white text-black"
                  : "border border-white/10 bg-[#141414] text-neutral-300 hover:bg-[#1c1c1c]"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">
              Hasil pengujian Top-10: EASE dibanding MostPopular
            </h1>
            <p className="mt-2 max-w-3xl text-sm leading-relaxed text-neutral-400">
              Seluruh angka dibaca langsung dari berkas eksperimen lokal{" "}
              <code className="rounded bg-[#161616] px-1.5 py-0.5 text-xs text-neutral-200">
                hasil/ringkasan.json
              </code>
              . Pilihan 5, 10, atau 20 film di halaman Temukan tidak mengubah evaluasi Top-10 ini.
            </p>
          </div>

          {summary.pdf_reproduction_status && (
            <span className="rounded-full bg-white px-3.5 py-1 text-xs font-semibold text-black">
              Reproduksi acuan: {summary.pdf_reproduction_status}
            </span>
          )}
        </div>

        {/* Summary Finding Strip */}
        <div className="flex items-start gap-3 rounded-2xl bg-[#121212] p-5">
          <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-white" />
          <div className="space-y-1">
            <p className="text-sm font-semibold text-white">Ringkasan temuan utama</p>
            <p className="text-sm leading-relaxed text-neutral-300">
              Pada daftar berisi 10 film, <strong className="text-white">EASE</strong> menemukan
              rata-rata <strong className="text-white">{formatScoreId(avgHitsEase, 2)}</strong> film
              relevan dalam data uji, sedangkan <strong className="text-white">MostPopular</strong>{" "}
              menemukan <strong className="text-white">{formatScoreId(avgHitsPop, 2)}</strong> film
              pada kondisi dan kandidat yang identik. Selisih Hit Rate@10 mencapai{" "}
              <strong className="text-white">{formatScoreId(hitRateDiffPts, 2)} poin persentase</strong>.
            </p>
          </div>
        </div>
      </header>

      {/* Borderless Monochrome Metric Strip */}
      <div className="grid grid-cols-2 gap-6 border-y border-white/[0.08] py-6 lg:grid-cols-4">
        {[
          {
            label: "Precision@10",
            easeVal: ease.precision_at_10,
            popVal: pop.precision_at_10,
            note: "Proporsi daftar yang relevan",
          },
          {
            label: "Recall@10",
            easeVal: ease.recall_at_10,
            popVal: pop.recall_at_10,
            note: "Bagian positif uji yang ditemukan",
          },
          {
            label: "nDCG@10",
            easeVal: ease.ndcg_at_10,
            popVal: pop.ndcg_at_10,
            note: "Kualitas urutan peringkat atas",
          },
          {
            label: "Hit Rate@10",
            easeVal: ease.hit_rate_at_10,
            popVal: pop.hit_rate_at_10,
            note: "Pengguna dengan ≥ 1 hit",
          },
        ].map((card) => (
          <div key={card.label}>
            <p className="text-[11px] font-medium tracking-[0.14em] text-neutral-500 uppercase">
              {card.label}
            </p>
            <p className="mt-2 text-3xl font-semibold tabular-nums text-white">
              {formatScoreId(card.easeVal.mean, 4)}
            </p>
            <p className="mt-1 text-xs text-neutral-400 tabular-nums">
              SD sampel: ±{formatScoreId(card.easeVal.std, 4)}
            </p>
            <p className="mt-2 text-xs text-neutral-500 tabular-nums">
              MostPopular:{" "}
              <span className="font-medium text-neutral-300">
                {formatScoreId(card.popVal.mean, 4)}
              </span>
            </p>
            <p className="mt-1 text-[11px] text-neutral-500">{card.note}</p>
          </div>
        ))}
      </div>

      {/* Monochrome Comparison Chart */}
      <div className="space-y-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-white">
            Perbandingan rata-rata 5-fold
          </h2>
          <p className="mt-1 text-xs text-neutral-400">
            Skala 0–1 · lebih tinggi lebih baik · dihitung pada kandidat di luar riwayat latih
          </p>
        </div>

        <div className="h-[300px] w-full rounded-2xl bg-[#101010] p-4 sm:p-5">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 16, left: -12, bottom: 4 }}>
              <CartesianGrid
                strokeDasharray="3 3"
                stroke="rgba(255,255,255,0.06)"
                vertical={false}
              />
              <XAxis
                dataKey="metric"
                tick={{ fill: "#D4D4D4", fontSize: 12 }}
                axisLine={{ stroke: "rgba(255,255,255,0.12)" }}
                tickLine={false}
              />
              <YAxis
                domain={[0, 1]}
                tick={{ fill: "#737373", fontSize: 12 }}
                axisLine={false}
                tickLine={false}
              />
              <Tooltip
                formatter={(value: number) => formatScoreId(Number(value), 4)}
                contentStyle={{
                  backgroundColor: "#141414",
                  border: "1px solid rgba(255,255,255,0.14)",
                  borderRadius: "12px",
                  color: "#FFFFFF",
                  fontSize: "12px",
                }}
              />
              <Legend
                wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }}
                formatter={(value: string) => (
                  <span style={{ color: "#E5E5E5" }}>{value}</span>
                )}
              />
              <Bar dataKey="EASE" name="EASE (λ = 100)" fill="#FFFFFF" radius={[5, 5, 0, 0]} />
              <Bar dataKey="MostPopular" name="MostPopular" fill="#6B6B6B" radius={[5, 5, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* 5-Fold Table */}
      <div className="space-y-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-white">
            Hasil EASE pada setiap fold
          </h2>
          <p className="mt-1 text-xs text-neutral-400">
            Setiap pasangan pengguna-film bersih diuji tepat satu kali. Pengguna tanpa film positif
            di data uji dikeluarkan pada putaran tersebut.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[640px] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-white/15 text-[11px] font-semibold tracking-[0.08em] text-neutral-400 uppercase">
                <th className="px-3.5 py-3">Fold</th>
                <th className="px-3.5 py-3 text-right">Rating Uji</th>
                <th className="px-3.5 py-3 text-right">Positif Uji</th>
                <th className="px-3.5 py-3 text-right">Pengguna</th>
                <th className="px-3.5 py-3 text-right">Precision@10</th>
                <th className="px-3.5 py-3 text-right">Recall@10</th>
                <th className="px-3.5 py-3 text-right">nDCG@10</th>
                <th className="px-3.5 py-3 text-right">Hit Rate@10</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06] tabular-nums">
              {folds.map((f) => (
                <tr key={f.fold} className="hover:bg-white/[0.02]">
                  <td className="px-3.5 py-3 font-medium text-white">{f.fold}</td>
                  <td className="px-3.5 py-3 text-right text-neutral-300">
                    {formatIntegerId(f.test_ratings)}
                  </td>
                  <td className="px-3.5 py-3 text-right text-neutral-300">
                    {formatIntegerId(f.test_positives)}
                  </td>
                  <td className="px-3.5 py-3 text-right text-neutral-300">
                    {formatIntegerId(f.evaluated_users)}
                  </td>
                  <td className="px-3.5 py-3 text-right text-white">
                    {formatScoreId(f.ease_precision_at_10, 4)}
                  </td>
                  <td className="px-3.5 py-3 text-right text-white">
                    {formatScoreId(f.ease_recall_at_10, 4)}
                  </td>
                  <td className="px-3.5 py-3 text-right text-white">
                    {formatScoreId(f.ease_ndcg_at_10, 4)}
                  </td>
                  <td className="px-3.5 py-3 text-right text-white">
                    {formatScoreId(f.ease_hit_rate_at_10, 4)}
                  </td>
                </tr>
              ))}
              <tr className="bg-[#141414] font-semibold text-white">
                <td className="px-3.5 py-3" colSpan={4}>
                  Rata-rata 5 fold (berbobot sama)
                </td>
                <td className="px-3.5 py-3 text-right">
                  {formatScoreId(ease.precision_at_10.mean, 4)}
                </td>
                <td className="px-3.5 py-3 text-right">
                  {formatScoreId(ease.recall_at_10.mean, 4)}
                </td>
                <td className="px-3.5 py-3 text-right">
                  {formatScoreId(ease.ndcg_at_10.mean, 4)}
                </td>
                <td className="px-3.5 py-3 text-right">
                  {formatScoreId(ease.hit_rate_at_10.mean, 4)}
                </td>
              </tr>
              <tr className="text-neutral-400">
                <td className="px-3.5 py-3" colSpan={4}>
                  Simpangan baku sampel (ddof = 1)
                </td>
                <td className="px-3.5 py-3 text-right">
                  {formatScoreId(ease.precision_at_10.std, 4)}
                </td>
                <td className="px-3.5 py-3 text-right">
                  {formatScoreId(ease.recall_at_10.std, 4)}
                </td>
                <td className="px-3.5 py-3 text-right">
                  {formatScoreId(ease.ndcg_at_10.std, 4)}
                </td>
                <td className="px-3.5 py-3 text-right">
                  {formatScoreId(ease.hit_rate_at_10.std, 4)}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* History Length Buckets + Plain-Indonesian Guide */}
      <div className="grid grid-cols-1 gap-10 border-t border-white/[0.08] pt-8 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <h2 className="text-xl font-semibold tracking-tight text-white">
            Pengaruh panjang riwayat
          </h2>
          <p className="mt-1 text-xs text-neutral-400">
            Mengelompokkan {formatIntegerId(summary.total_evaluated_user_fold_pairs ?? 0)} pasangan
            pengguna-fold berdasarkan jumlah film positif dalam data latih (berbobot sama).
          </p>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[420px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-white/15 text-[11px] font-semibold tracking-[0.08em] text-neutral-400 uppercase">
                  <th className="py-2.5 pr-3">Film positif latih</th>
                  <th className="px-3 py-2.5 text-right">Pasangan</th>
                  <th className="px-3 py-2.5 text-right">Precision@10</th>
                  <th className="px-3 py-2.5 text-right">Recall@10</th>
                  <th className="py-2.5 pl-3 text-right">Hit Rate@10</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.06] tabular-nums">
                {summary.history_buckets.map((bucket) => (
                  <tr key={bucket.bucket} className="hover:bg-white/[0.02]">
                    <td className="py-3 pr-3 font-medium text-white">{bucket.label}</td>
                    <td className="px-3 py-3 text-right text-neutral-300">
                      {formatIntegerId(bucket.pairs)}
                    </td>
                    <td className="px-3 py-3 text-right text-white">
                      {formatPercentId(bucket.ease_precision_at_10, 2)}
                    </td>
                    <td className="px-3 py-3 text-right text-white">
                      {formatPercentId(bucket.ease_recall_at_10, 2)}
                    </td>
                    <td className="py-3 pl-3 text-right font-semibold text-white">
                      {formatPercentId(bucket.ease_hit_rate_at_10, 2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="lg:col-span-5">
          <h2 className="text-xl font-semibold tracking-tight text-white">Cara membaca metrik</h2>
          <dl className="mt-4 space-y-4 text-xs leading-relaxed text-neutral-400">
            <div>
              <dt className="font-semibold text-white">Bedanya Hit Rate@10 dengan Precision@10</dt>
              <dd className="mt-1">
                <strong className="text-neutral-200">
                  Hit Rate@10 ({formatPercentId(ease.hit_rate_at_10.mean, 2)})
                </strong>{" "}
                menunjukkan proporsi pengguna yang mendapat <em>minimal satu</em> film relevan di 10
                besar.{" "}
                <strong className="text-neutral-200">
                  Precision@10 ({formatPercentId(ease.precision_at_10.mean, 2)})
                </strong>{" "}
                mengukur berapa bagian dari 10 film yang relevan.
              </dd>
            </div>
            <div>
              <dt className="font-semibold text-white">
                Mengapa Precision naik saat Recall turun?
              </dt>
              <dd className="mt-1">
                Pengguna dengan riwayat panjang memiliki lebih banyak film positif di data uji,
                sehingga daftar 10 film lebih mudah mencocokkan banyak judul (Precision naik),
                tetapi secara matematis hanya bisa mencakup sebagian kecil dari seluruh film positif
                uji (Recall turun).
              </dd>
            </div>
            <div>
              <dt className="font-semibold text-white">nDCG@10</dt>
              <dd className="mt-1">
                Memberi bobot lebih tinggi jika film relevan muncul di peringkat teratas (#1–#3)
                dibanding posisi bawah (#8–#10) menggunakan diskonto logaritmik.
              </dd>
            </div>
          </dl>
        </div>
      </div>

      {/* Additional Experiment Sub-Views (read directly from /api/v1/evaluation/experiments) */}
      {subTab === "multi_k" && (
        <div className="space-y-4 rounded-2xl border border-white/[0.08] bg-[#111111] p-6">
          <h2 className="text-xl font-semibold text-white">
            Perbandingan Multi-K (K = 5, 10, 20) — MostPopular, Item-KNN, dan EASE
          </h2>
          {experiments?.phase02?.available && experiments.phase02.summary ? (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[680px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-white/10 text-[10px] tracking-wider text-neutral-400 uppercase">
                    <th className="py-2.5 pr-3">K</th>
                    <th className="py-2.5 pr-3">Algoritma</th>
                    <th className="py-2.5 pr-3 text-right">Precision@K (±SD)</th>
                    <th className="py-2.5 pr-3 text-right">Recall@K (±SD)</th>
                    <th className="py-2.5 pr-3 text-right">nDCG@K (±SD)</th>
                    <th className="py-2.5 text-right">Hit Rate@K (±SD)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06] tabular-nums">
                  {experiments.phase02.summary.map((row, idx) => (
                    <tr key={`${row.algorithm}-${row.k}-${idx}`}>
                      <td className="py-2.5 pr-3 font-medium text-white">{row.k}</td>
                      <td className="py-2.5 pr-3 text-neutral-200">{row.algorithm_label}</td>
                      <td className="py-2.5 pr-3 text-right text-neutral-200">
                        {formatScoreId(Number(row.precision_mean), 4)} (±
                        {formatScoreId(Number(row.precision_std), 4)})
                      </td>
                      <td className="py-2.5 pr-3 text-right text-neutral-200">
                        {formatScoreId(Number(row.recall_mean), 4)} (±
                        {formatScoreId(Number(row.recall_std), 4)})
                      </td>
                      <td className="py-2.5 pr-3 text-right font-semibold text-white">
                        {formatScoreId(Number(row.ndcg_mean), 4)} (±
                        {formatScoreId(Number(row.ndcg_std), 4)})
                      </td>
                      <td className="py-2.5 text-right text-neutral-200">
                        {formatScoreId(Number(row.hit_rate_mean), 4)} (±
                        {formatScoreId(Number(row.hit_rate_std), 4)})
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-sm text-neutral-400">
              {experiments?.phase02?.message ??
                "Data eksperimen Multi-K belum tersedia. Jalankan `uv run python -m ml.experiments`."}
            </p>
          )}
        </div>
      )}

      {subTab === "nested_cv" && (
        <div className="space-y-5 rounded-2xl border border-white/[0.08] bg-[#111111] p-6">
          <div>
            <h2 className="text-xl font-semibold text-white">
              Nested Cross-Validation (5×3) &amp; Seleksi Hiperparameter
            </h2>
            <p className="mt-1 text-xs text-neutral-400">
              Hiperparameter dipilih murni dari rata-rata nDCG@10 validasi internal 3-fold tanpa
              menyentuh data uji luar. Skor Nested CV adalah estimasi evaluasi, bukan skor langsung
              model demo 100% data.
            </p>
          </div>
          {experiments?.phase03?.available && experiments.phase03.comparison_summary ? (
            <>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[680px] border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-white/10 text-[10px] tracking-wider text-neutral-400 uppercase">
                      <th className="py-2.5 pr-3">Konfigurasi (Uji Luar @10)</th>
                      <th className="py-2.5 pr-3 text-right">Precision@10</th>
                      <th className="py-2.5 pr-3 text-right">Recall@10</th>
                      <th className="py-2.5 pr-3 text-right">nDCG@10</th>
                      <th className="py-2.5 text-right">Hit Rate@10</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.06] tabular-nums">
                    {experiments.phase03.comparison_summary
                      .filter((r) => Number(r.k) === 10)
                      .map((row) => (
                        <tr key={row.configuration}>
                          <td className="py-2.5 pr-3 font-medium text-white">
                            {row.configuration_label}
                          </td>
                          <td className="py-2.5 pr-3 text-right text-neutral-200">
                            {formatScoreId(Number(row.precision_mean), 4)} (±
                            {formatScoreId(Number(row.precision_std), 4)})
                          </td>
                          <td className="py-2.5 pr-3 text-right text-neutral-200">
                            {formatScoreId(Number(row.recall_mean), 4)} (±
                            {formatScoreId(Number(row.recall_std), 4)})
                          </td>
                          <td className="py-2.5 pr-3 text-right font-semibold text-white">
                            {formatScoreId(Number(row.ndcg_mean), 4)} (±
                            {formatScoreId(Number(row.ndcg_std), 4)})
                          </td>
                          <td className="py-2.5 text-right text-neutral-200">
                            {formatScoreId(Number(row.hit_rate_mean), 4)} (±
                            {formatScoreId(Number(row.hit_rate_std), 4)})
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
              {experiments.final_model_selection && (
                <div className="rounded-xl border border-white/10 bg-[#171717] p-4 text-xs text-neutral-300">
                  <p className="font-semibold text-white">
                    Seleksi Model Demonstrasi Akhir ({experiments.final_model_selection.model_identifier})
                  </p>
                  <p className="mt-1">
                    CV internal 5-fold pada seluruh data pengembangan (
                    {formatIntegerId(experiments.final_model_selection.training_interaction_count)}{" "}
                    interaksi) memilih{" "}
                    <strong className="text-white">
                      λ = {experiments.final_model_selection.selected_lambda}
                    </strong>{" "}
                    (nDCG@10 validasi{" "}
                    {formatScoreId(experiments.final_model_selection.best_validation_ndcg_at_10, 4)}
                    ). Baseline historis λ ={" "}
                    {experiments.final_model_selection.historical_baseline_lambda} tetap tersedia
                    secara terpisah.
                  </p>
                </div>
              )}
            </>
          ) : (
            <p className="text-sm text-neutral-400">
              {experiments?.phase03?.message ??
                "Data Nested CV belum tersedia. Jalankan `uv run python -m ml.tuning`."}
            </p>
          )}
        </div>
      )}

      {subTab === "threshold" && (
        <div className="space-y-4 rounded-2xl border border-white/[0.08] bg-[#111111] p-6">
          <div>
            <h2 className="text-xl font-semibold text-white">
              Sensitivitas Ambang Rating Positif (≥ 3, ≥ 4, ≥ 5 · K = 10)
            </h2>
            <p className="mt-1 text-xs text-neutral-400">
              Mengubah ambang rating mengubah definisi relevansi dan cakupan pengguna yang layak
              dievaluasi. Rating ≥ 4 dipertahankan sebagai definisi operasional utama preferensi
              positif.
            </p>
          </div>
          {experiments?.phase03?.available && experiments.phase03.threshold_sensitivity ? (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[700px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-white/10 text-[10px] tracking-wider text-neutral-400 uppercase">
                    <th className="py-2.5 pr-3">Ambang</th>
                    <th className="py-2.5 pr-3">Algoritma</th>
                    <th className="py-2.5 pr-3 text-right">Pengguna/Fold (Eksklusi)</th>
                    <th className="py-2.5 pr-3 text-right">Precision@10</th>
                    <th className="py-2.5 pr-3 text-right">Recall@10</th>
                    <th className="py-2.5 pr-3 text-right">nDCG@10</th>
                    <th className="py-2.5 text-right">Hit Rate@10</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06] tabular-nums">
                  {experiments.phase03.threshold_sensitivity.map((row, idx) => (
                    <tr key={`${row.threshold}-${row.algorithm}-${idx}`}>
                      <td className="py-2.5 pr-3 font-medium text-white">≥ {row.threshold}</td>
                      <td className="py-2.5 pr-3 text-neutral-200">{row.algorithm_label}</td>
                      <td className="py-2.5 pr-3 text-right text-neutral-300">
                        {formatScoreId(Number(row.evaluated_users_mean), 1)} (
                        {formatScoreId(Number(row.excluded_users_mean), 1)})
                      </td>
                      <td className="py-2.5 pr-3 text-right text-neutral-200">
                        {formatScoreId(Number(row.precision_mean), 4)}
                      </td>
                      <td className="py-2.5 pr-3 text-right text-neutral-200">
                        {formatScoreId(Number(row.recall_mean), 4)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-semibold text-white">
                        {formatScoreId(Number(row.ndcg_mean), 4)}
                      </td>
                      <td className="py-2.5 text-right text-neutral-200">
                        {formatScoreId(Number(row.hit_rate_mean), 4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-sm text-neutral-400">
              Data sensitivitas ambang belum tersedia. Jalankan `uv run python -m ml.tuning`.
            </p>
          )}
        </div>
      )}
    </section>
  );
}
