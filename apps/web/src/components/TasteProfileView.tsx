"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, ArrowRight, Info, RefreshCw, Sparkles, Users } from "lucide-react";
import {
  ApiClientError,
  fetchUserRatings,
  fetchUserSummary,
  formatIntegerId,
  formatPercentId,
  formatScoreId,
} from "@/lib/api";
import type { UserRatingsResponse, UserSummaryResponse } from "@/lib/types";

const QUICK_IDS = [1, 42, 685, 943] as const;
const TOTAL_CATALOG_MOVIES = 1663;

interface TasteProfileViewProps {
  activeUserId: number;
  onChangeUserId: (uid: number) => void;
}

export function TasteProfileView({
  activeUserId,
  onChangeUserId,
}: TasteProfileViewProps) {
  const [inputVal, setInputVal] = useState<string>(String(activeUserId));
  const [summary, setSummary] = useState<UserSummaryResponse | null>(null);
  const [ratingsData, setRatingsData] = useState<UserRatingsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadNonce, setReloadNonce] = useState<number>(0);

  const reqSeqRef = useRef<number>(0);

  useEffect(() => {
    setInputVal(String(activeUserId));
  }, [activeUserId]);

  useEffect(() => {
    const controller = new AbortController();
    const seq = ++reqSeqRef.current;

    setLoading(true);
    setError(null);

    Promise.all([
      fetchUserSummary(activeUserId, controller.signal),
      fetchUserRatings(activeUserId, controller.signal),
    ])
      .then(([sumRes, ratRes]) => {
        if (seq !== reqSeqRef.current) return;
        setSummary(sumRes);
        setRatingsData(ratRes);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (seq !== reqSeqRef.current) return;
        setSummary(null);
        setRatingsData(null);
        setError(
          err instanceof ApiClientError
            ? err.message
            : "Gagal memuat profil selera pengguna."
        );
      })
      .finally(() => {
        if (seq === reqSeqRef.current) {
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, [activeUserId, reloadNonce]);

  const ratingChartData = useMemo(() => {
    if (!summary) return [];
    return [1, 2, 3, 4, 5].map((star) => ({
      rating: `Rating ${star}`,
      jumlah: summary.rating_distribution[String(star)] ?? 0,
      isPositive: star >= 4,
    }));
  }, [summary]);

  const genreStats = useMemo(() => {
    if (!ratingsData) return [];
    const map = new Map<
      string,
      { genre: string; positiveCount: number; totalCount: number; ratingSum: number }
    >();
    for (const r of ratingsData.ratings) {
      for (const g of r.genres_id) {
        const entry = map.get(g) ?? {
          genre: g,
          positiveCount: 0,
          totalCount: 0,
          ratingSum: 0,
        };
        entry.totalCount += 1;
        entry.ratingSum += r.rating;
        if (r.is_positive) entry.positiveCount += 1;
        map.set(g, entry);
      }
    }
    return Array.from(map.values())
      .map((e) => ({
        ...e,
        avgRating: e.totalCount > 0 ? e.ratingSum / e.totalCount : 0,
      }))
      .sort(
        (a, b) =>
          b.positiveCount - a.positiveCount ||
          b.totalCount - a.totalCount ||
          a.genre.localeCompare(b.genre, "id")
      )
      .slice(0, 8);
  }, [ratingsData]);

  const decadeStats = useMemo(() => {
    if (!ratingsData) return [];
    const map = new Map<number, { decade: number; total: number; positive: number }>();
    for (const r of ratingsData.ratings) {
      if (r.year === null) continue;
      const dec = Math.floor(r.year / 10) * 10;
      const entry = map.get(dec) ?? { decade: dec, total: 0, positive: 0 };
      entry.total += 1;
      if (r.is_positive) entry.positive += 1;
      map.set(dec, entry);
    }
    return Array.from(map.values()).sort((a, b) => a.decade - b.decade);
  }, [ratingsData]);

  const avgUserRating = useMemo(() => {
    if (!ratingsData || ratingsData.ratings.length === 0) return 0;
    const sum = ratingsData.ratings.reduce((acc, r) => acc + r.rating, 0);
    return sum / ratingsData.ratings.length;
  }, [ratingsData]);

  const handleSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const trimmed = inputVal.trim();
    if (!/^\d+$/.test(trimmed)) {
      setError("Masukkan ID pengguna berupa angka bulat yang valid (1–943).");
      return;
    }
    const parsed = Number.parseInt(trimmed, 10);
    if (parsed <= 0) {
      setError("ID pengguna harus lebih besar dari 0.");
      return;
    }
    if (parsed === activeUserId) {
      setReloadNonce((n) => n + 1);
    } else {
      onChangeUserId(parsed);
    }
  };

  return (
    <section
      aria-labelledby="profil-heading"
      className="mx-auto max-w-7xl space-y-8 px-4 py-6 sm:px-6 sm:py-8 lg:px-10"
    >
      {/* Borderless Header */}
      <div className="space-y-4">
        <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-xl">
            <p className="text-[11px] font-medium tracking-[0.16em] text-neutral-500 uppercase">
              Profil Selera · Ringkasan Data Aktual
            </p>
            <h1
              id="profil-heading"
              className="mt-1 text-2xl font-semibold tracking-tight text-white sm:text-3xl"
            >
              Ringkasan riwayat Pengguna #{activeUserId}
            </h1>
            <p className="mt-1.5 text-sm text-neutral-400">
              Seluruh angka dihitung langsung dari riwayat rating MovieLens 100K pengguna tanpa
              label kepribadian rekaan.
            </p>
          </div>

          <form
            onSubmit={handleSubmit}
            noValidate
            className="flex flex-col gap-3 sm:flex-row sm:items-end"
          >
            <div className="w-full sm:w-48">
              <label
                htmlFor="profil-user-id"
                className="block text-[11px] font-medium tracking-wider text-neutral-400 uppercase"
              >
                ID Pengguna (1–943)
              </label>
              <input
                id="profil-user-id"
                type="text"
                inputMode="numeric"
                value={inputVal}
                onChange={(e) => setInputVal(e.target.value)}
                className="mt-1.5 h-[42px] w-full rounded-full border border-white/10 bg-[#141414] px-4 text-sm font-medium text-white"
              />
            </div>
            <button
              type="submit"
              className="inline-flex h-[42px] items-center justify-center gap-2 whitespace-nowrap rounded-full bg-white px-5 text-sm font-semibold text-black transition-colors hover:bg-neutral-200"
            >
              <span>Lihat profil</span>
              <ArrowRight className="h-4 w-4 shrink-0" />
            </button>
          </form>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-neutral-500">ID contoh:</span>
          {QUICK_IDS.map((uid) => (
            <button
              key={uid}
              type="button"
              onClick={() => onChangeUserId(uid)}
              className={`rounded-full px-3 py-1 font-medium tabular-nums transition-colors ${
                activeUserId === uid
                  ? "bg-white text-black"
                  : "bg-[#161616] text-neutral-300 hover:bg-[#242424] hover:text-white"
              }`}
            >
              ID {uid}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-2xl border border-white/15 bg-[#141414] p-5 text-sm text-neutral-200"
        >
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-white" />
          <div>
            <p className="font-semibold text-white">Gagal memuat profil selera</p>
            <p className="mt-1 text-neutral-300">{error}</p>
            <button
              type="button"
              onClick={() => setReloadNonce((n) => n + 1)}
              className="mt-3 inline-flex items-center gap-1.5 rounded-full bg-white px-4 py-1.5 text-xs font-semibold text-black hover:bg-neutral-200"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>Coba lagi</span>
            </button>
          </div>
        </div>
      )}

      {loading && (
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="h-24 animate-pulse rounded-2xl bg-[#141414]" />
          ))}
        </div>
      )}

      {!loading && !error && summary && ratingsData && (
        <>
          {/* Clean Horizontal Metric Strip (Minimal Borders, Zero SaaS Card Clutter) */}
          <div className="grid grid-cols-2 gap-6 border-y border-white/[0.08] py-6 lg:grid-cols-4">
            <div>
              <p className="text-[11px] tracking-[0.14em] text-neutral-500 uppercase">
                Total film dinilai
              </p>
              <p className="mt-1.5 text-3xl font-semibold tabular-nums text-white">
                {formatIntegerId(summary.rated_count)}
              </p>
              <p className="mt-1 text-xs text-neutral-400">
                {formatPercentId(summary.rated_count / TOTAL_CATALOG_MOVIES, 1)} dari 1.663 katalog
              </p>
            </div>

            <div>
              <p className="text-[11px] tracking-[0.14em] text-neutral-500 uppercase">
                Sinyal positif (4–5)
              </p>
              <p className="mt-1.5 text-3xl font-semibold tabular-nums text-white">
                {formatIntegerId(summary.positive_count)}
              </p>
              <p className="mt-1 text-xs text-neutral-400">
                {summary.rated_count > 0
                  ? `${formatPercentId(summary.positive_count / summary.rated_count, 1)} dari riwayat pengguna`
                  : "Belum ada rating"}
              </p>
            </div>

            <div>
              <p className="text-[11px] tracking-[0.14em] text-neutral-500 uppercase">
                Rata-rata rating
              </p>
              <p className="mt-1.5 text-3xl font-semibold tabular-nums text-white">
                {formatScoreId(avgUserRating, 2)}
              </p>
              <p className="mt-1 text-xs text-neutral-400">
                {formatIntegerId(summary.non_positive_count)} film bernilai 1–3 (disaring)
              </p>
            </div>

            <div>
              <p className="text-[11px] tracking-[0.14em] text-neutral-500 uppercase">
                Sumber peringkat aktif
              </p>
              <p className="mt-2 flex items-center gap-2 text-lg font-semibold text-white">
                {summary.recommendation_source === "ease" ? (
                  <Sparkles className="h-4 w-4 shrink-0 text-white" />
                ) : (
                  <Users className="h-4 w-4 shrink-0 text-neutral-300" />
                )}
                <span>{summary.recommendation_source_label}</span>
              </p>
              <p className="mt-1 text-xs text-neutral-400">
                {formatIntegerId(summary.available_candidates)} kandidat belum dinilai
              </p>
            </div>
          </div>

          <div className="flex items-start gap-3 rounded-2xl bg-[#121212] px-4 py-3.5 text-xs leading-relaxed text-neutral-400">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-white" />
            <p>
              Ringkasan genre dan dekade di bawah hanya menggambarkan isi riwayat rating pengguna #
              {activeUserId}. Model <strong className="text-white">EASE</strong> tetap murni{" "}
              <em>collaborative filtering</em> dari matriks interaksi biner rating 4–5 tanpa
              menggunakan genre, tahun rilis, atau demografi sebagai fitur.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-10 lg:grid-cols-12">
            {/* Rating Distribution 1-5 */}
            <div className="lg:col-span-5">
              <h2 className="text-lg font-semibold tracking-tight text-white">
                Distribusi rating 1–5
              </h2>
              <p className="mt-1 text-xs text-neutral-400">
                Putih menandakan sinyal positif EASE (4–5); abu-abu menyaring film di matriks{" "}
                <code className="text-neutral-200">Seen</code>.
              </p>
              <div className="mt-5 h-[240px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={ratingChartData}
                    margin={{ top: 8, right: 8, left: -18, bottom: 0 }}
                  >
                    <CartesianGrid
                      strokeDasharray="3 3"
                      stroke="rgba(255,255,255,0.06)"
                      vertical={false}
                    />
                    <XAxis
                      dataKey="rating"
                      tick={{ fill: "#A3A3A3", fontSize: 11 }}
                      axisLine={{ stroke: "rgba(255,255,255,0.12)" }}
                      tickLine={false}
                    />
                    <YAxis
                      allowDecimals={false}
                      tick={{ fill: "#737373", fontSize: 11 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#141414",
                        border: "1px solid rgba(255,255,255,0.14)",
                        borderRadius: "12px",
                        color: "#FFFFFF",
                        fontSize: "12px",
                      }}
                    />
                    <Bar dataKey="jumlah" name="Jumlah film" radius={[6, 6, 0, 0]}>
                      {ratingChartData.map((entry) => (
                        <Cell
                          key={entry.rating}
                          fill={entry.isPositive ? "#FFFFFF" : "#404040"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Genre Traceable Breakdown */}
            <div className="lg:col-span-7">
              <h2 className="text-lg font-semibold tracking-tight text-white">
                Genre dalam riwayat penilaian
              </h2>
              <p className="mt-1 text-xs text-neutral-400">
                Satu film dapat memiliki beberapa genre. Diurutkan menurut jumlah film bernilai 4–5.
              </p>

              {summary.positive_count === 0 && (
                <div className="mt-3 rounded-xl bg-[#161616] px-3.5 py-2.5 text-xs text-neutral-300">
                  Pengguna #{activeUserId} belum memiliki rating 4–5; tabel menampilkan seluruh film
                  yang dinilai 1–3.
                </div>
              )}

              <div className="mt-4 overflow-x-auto">
                <table className="w-full min-w-[380px] border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-white/10 text-[11px] font-semibold tracking-[0.1em] text-neutral-500 uppercase">
                      <th className="py-2.5 pr-3">Genre</th>
                      <th className="px-3 py-2.5 text-right">Positif (4–5)</th>
                      <th className="px-3 py-2.5 text-right">Total dinilai</th>
                      <th className="py-2.5 pl-3 text-right">Rata-rata rating</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.06] tabular-nums">
                    {genreStats.map((row) => (
                      <tr key={row.genre} className="hover:bg-white/[0.02]">
                        <td className="py-2.5 pr-3 font-medium text-white">{row.genre}</td>
                        <td className="px-3 py-2.5 text-right font-semibold text-white">
                          {formatIntegerId(row.positiveCount)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-neutral-400">
                          {formatIntegerId(row.totalCount)}
                        </td>
                        <td className="py-2.5 pl-3 text-right text-neutral-200">
                          {formatScoreId(row.avgRating, 2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Decade Distribution */}
          {decadeStats.length > 0 && (
            <div className="border-t border-white/[0.07] pt-7">
              <h2 className="text-lg font-semibold tracking-tight text-white">
                Sebaran dekade rilis
              </h2>
              <p className="mt-1 text-xs text-neutral-400">
                Dihitung dari tahun rilis film yang ada di riwayat MovieLens pengguna #{activeUserId}.
              </p>
              <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
                {decadeStats.map((d) => (
                  <div key={d.decade} className="rounded-2xl bg-[#121212] p-3.5">
                    <p className="text-xs font-medium text-neutral-400 tabular-nums">
                      {d.decade}-an
                    </p>
                    <p className="mt-1 text-xl font-semibold tabular-nums text-white">
                      {formatIntegerId(d.total)} film
                    </p>
                    <p className="mt-0.5 text-[11px] text-neutral-500 tabular-nums">
                      {formatIntegerId(d.positive)} positif (4–5)
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
