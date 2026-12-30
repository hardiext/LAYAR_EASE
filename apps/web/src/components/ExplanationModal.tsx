"use client";

import React, { useEffect, useRef } from "react";
import { ExternalLink, Film, Info, TrendingUp, Users, X } from "lucide-react";
import { formatIntegerId, formatScoreId } from "@/lib/api";
import type { ExplanationResponse, RecommendationItem } from "@/lib/types";
import { PosterArtwork } from "./PosterArtwork";

interface ExplanationModalProps {
  isOpen: boolean;
  userId: number;
  movie: RecommendationItem | null;
  explanation: ExplanationResponse | null;
  loading: boolean;
  error: string | null;
  activeLambda?: number | null;
  healthStatus?: "loading" | "ready" | "error";
  onClose: () => void;
  onRetry: () => void;
}

export function ExplanationModal({
  isOpen,
  userId,
  movie,
  explanation,
  loading,
  error,
  activeLambda = null,
  healthStatus = "error",
  onClose,
  onRetry,
}: ExplanationModalProps) {
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    closeButtonRef.current?.focus();

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen || !movie) {
    return null;
  }

  const maxContrib =
    explanation && explanation.top_positive_contributors.length > 0
      ? Math.max(
          ...explanation.top_positive_contributors.map((c) => c.contribution),
          0.0001
        )
      : 1;

  return (
    <div
      className="fixed inset-0 z-50 flex items-end justify-center bg-black/80 p-0 backdrop-blur-sm sm:items-center sm:p-6"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="explanation-dialog-title"
        className="max-h-[94vh] w-full max-w-xl overflow-y-auto rounded-t-3xl border border-white/10 bg-[#111111] p-4 text-white shadow-2xl sm:rounded-3xl sm:p-5"
      >
        <div className="flex items-start justify-between gap-4 border-b border-white/[0.08] pb-3">
          <div className="flex min-w-0 items-start gap-3.5">
            <PosterArtwork
              movieId={movie.movie_id}
              title={movie.title}
              year={movie.year}
              primaryGenre={movie.genres_id[0]}
              variant="thumb"
              posterUrl={movie.metadata?.poster_url ?? null}
            />
            <div className="min-w-0">
              <p className="text-[11px] font-medium tracking-[0.16em] text-neutral-400 uppercase">
                Kenapa film ini? · Pengguna #{userId}
              </p>
              <h2
                id="explanation-dialog-title"
                className="mt-1 text-2xl font-semibold tracking-tight text-white break-words sm:text-3xl"
              >
                {movie.title}
              </h2>
              <p className="mt-1 text-xs text-neutral-400 break-words">
                {movie.year ?? "Tahun tidak diketahui"}
                {movie.genres_id.length > 0 ? ` · ${movie.genres_id.join(" · ")}` : ""}
                {` · ID film ${movie.movie_id}`}
              </p>
              {movie.raw_title &&
                movie.raw_title !== `${movie.title} (${movie.year ?? ""})` && (
                  <p className="mt-0.5 text-[11px] text-neutral-500 break-words">
                    Judul katalog asli: {movie.raw_title}
                  </p>
                )}
            </div>
          </div>

          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            aria-label="Tutup rincian alasan rekomendasi"
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[#1C1C1C] text-neutral-300 transition-colors hover:bg-white hover:text-black"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-3 space-y-3">
          {/* Score / Popularity summary */}
          <div className="grid grid-cols-2 gap-4 rounded-2xl bg-[#181818] px-4 py-3">
            <div>
              <p className="text-[11px] tracking-[0.12em] text-neutral-400 uppercase">
                {movie.source === "ease" ? "Skor EASE" : "Disukai oleh"}
              </p>
              <p className="mt-1 text-2xl font-semibold tabular-nums text-white">
                {movie.source === "ease"
                  ? formatScoreId(movie.score, 4)
                  : `${formatIntegerId(movie.popularity_count)} pengguna`}
              </p>
              <p className="mt-0.5 text-[11px] text-neutral-500">
                {movie.source === "ease"
                  ? "Nilai urutan model, bukan persentase"
                  : "Jumlah pengguna dengan rating 4–5"}
              </p>
            </div>
            <div className="border-l border-white/[0.08] pl-4">
              <p className="text-[11px] tracking-[0.12em] text-neutral-400 uppercase">
                Sumber peringkat
              </p>
              <p className="mt-1 text-sm font-semibold text-white">
                {movie.source === "ease"
                  ? healthStatus === "loading"
                    ? "EASE (memuat parameter...)"
                    : activeLambda !== null
                      ? `EASE (λ = ${activeLambda})`
                      : "EASE (parameter belum tersedia)"
                  : "Berdasarkan popularitas"}
              </p>
              <p className="mt-1 text-[11px] text-neutral-400">
                Peringkat #{movie.rank} · {formatIntegerId(movie.popularity_count)} penyuka di katalog
              </p>
            </div>
          </div>

          {movie.metadata && movie.metadata.match_status === "verified" && (
            <div className="space-y-1.5 rounded-2xl bg-[#161616] px-3.5 py-2.5 text-xs leading-relaxed text-neutral-300">
              {movie.metadata.overview && (
                <p className="line-clamp-2">{movie.metadata.overview}</p>
              )}
              <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5 text-[11px] text-neutral-500">
                <span className="min-w-0 flex-1">{movie.metadata.attribution}</span>
                {movie.metadata.trailer_url && (
                  <a
                    href={movie.metadata.trailer_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex shrink-0 items-center gap-1 rounded-full bg-white px-3 py-1 text-[11px] font-semibold text-black transition-colors hover:bg-neutral-200"
                  >
                    <span>Tonton trailer</span>
                    <ExternalLink className="h-3 w-3" />
                  </a>
                )}
              </div>
            </div>
          )}

          {loading && (
            <div className="space-y-2.5 rounded-2xl bg-[#161616] p-4" aria-live="polite">
              <div className="h-4 w-2/3 animate-pulse rounded bg-[#262626]" />
              <div className="h-11 w-full animate-pulse rounded-xl bg-[#202020]" />
              <div className="h-11 w-full animate-pulse rounded-xl bg-[#202020]" />
            </div>
          )}

          {!loading && error && (
            <div
              role="alert"
              className="rounded-2xl border border-white/15 bg-[#1B1B1B] p-4 text-sm text-neutral-200"
            >
              <p>{error}</p>
              <button
                type="button"
                onClick={onRetry}
                className="mt-3 rounded-full bg-white px-4 py-1.5 text-xs font-semibold text-black hover:bg-neutral-200"
              >
                Muat ulang penjelasan
              </button>
            </div>
          )}

          {!loading && !error && explanation && (
            <>
              <div className="rounded-2xl bg-[#161616] px-3.5 py-2.5 text-xs leading-relaxed text-neutral-200 sm:text-sm">
                <div className="flex items-start gap-2.5">
                  <Info className="mt-0.5 h-4 w-4 shrink-0 text-neutral-400" />
                  <p>{explanation.summary_text}</p>
                </div>
              </div>

              {explanation.source === "most_popular" ? (
                <div className="rounded-2xl bg-[#161616] p-4 text-sm text-neutral-300">
                  <div className="flex items-center gap-2 font-medium text-white">
                    <Users className="h-4 w-4 text-neutral-300" />
                    <span>Fallback popularitas tanpa klaim personalisasi</span>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-neutral-400">
                    Karena pengguna #{userId} belum memberikan rating 4 atau 5 pada film mana pun,
                    model tidak memakai matriks bobot antarfilm EASE. Film tetap disaring dari seluruh
                    riwayat yang pernah dinilai pengguna.
                  </p>
                </div>
              ) : (
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="flex items-center gap-2 text-xs font-semibold tracking-[0.12em] text-neutral-300 uppercase">
                      <TrendingUp className="h-3.5 w-3.5 text-white" />
                      <span>Kontribusi positif terbesar dari riwayatmu</span>
                    </h3>
                    <span className="text-[11px] text-neutral-500">Maks. 3 film</span>
                  </div>

                  {explanation.top_positive_contributors.length === 0 ? (
                    <div className="rounded-2xl bg-[#161616] p-4 text-xs leading-relaxed text-neutral-400">
                      Tidak ada film dalam riwayat positif pengguna #{userId} yang memberi kontribusi
                      positif untuk judul ini. Skor berasal dari akumulasi bobot nol atau negatif.
                    </div>
                  ) : (
                    <ul className="space-y-1.5">
                      {explanation.top_positive_contributors.map((contrib, index) => {
                        const pct = Math.max(
                          8,
                          Math.min(100, Math.round((contrib.contribution / maxContrib) * 100))
                        );
                        return (
                          <li
                            key={contrib.movie_id}
                            className="rounded-xl bg-[#161616] px-3.5 py-2"
                          >
                            <div className="flex items-baseline justify-between gap-3">
                              <div className="min-w-0">
                                <p className="flex items-center gap-2 text-sm font-medium text-white break-words">
                                  <Film className="h-3.5 w-3.5 shrink-0 text-neutral-400" />
                                  <span className="break-words">
                                    {index + 1}. {contrib.title}
                                  </span>
                                </p>
                                <p className="mt-0.5 pl-5.5 text-[11px] text-neutral-400">
                                  {contrib.year ?? "—"}
                                  {contrib.genres_id.length > 0
                                    ? ` · ${contrib.genres_id.join(" · ")}`
                                    : ""}
                                </p>
                              </div>
                              <span className="shrink-0 font-mono text-xs font-semibold text-white tabular-nums">
                                +{formatScoreId(contrib.contribution, 4)}
                              </span>
                            </div>
                            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                              <div
                                className="h-full rounded-full bg-white"
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                          </li>
                        );
                      })}
                    </ul>
                  )}

                  {/* Signed sum audit */}
                  <div className="rounded-xl border border-white/[0.06] bg-[#0D0D0D] px-3.5 py-2.5 text-xs text-neutral-400">
                    <p className="font-medium text-neutral-200">Rincian jumlah kontribusi bertanda</p>
                    <div className="mt-2 grid grid-cols-3 gap-2 tabular-nums">
                      <div>
                        <span className="block text-[10px] text-neutral-500 uppercase">
                          Positif ({explanation.positive_contributor_count})
                        </span>
                        <span className="font-medium text-white">
                          +{formatScoreId(explanation.positive_contribution_sum, 4)}
                        </span>
                      </div>
                      <div>
                        <span className="block text-[10px] text-neutral-500 uppercase">
                          Negatif ({explanation.negative_contributor_count})
                        </span>
                        <span className="font-medium text-neutral-300">
                          {formatScoreId(explanation.negative_contribution_sum, 4)}
                        </span>
                      </div>
                      <div>
                        <span className="block text-[10px] text-neutral-500 uppercase">
                          Total = Skor
                        </span>
                        <span className="font-semibold text-white">
                          {formatScoreId(explanation.total_signed_contribution_sum, 4)}
                        </span>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}
        </div>

        <div className="mt-3 flex justify-end border-t border-white/[0.08] pt-3">
          <button
            type="button"
            onClick={onClose}
            className="rounded-full bg-[#1E1E1E] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-white hover:text-black"
          >
            Tutup (Esc)
          </button>
        </div>
      </div>
    </div>
  );
}
