"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, ArrowRight, Filter, RefreshCw, Star } from "lucide-react";
import { ApiClientError, fetchUserRatings, formatIntegerId } from "@/lib/api";
import type { UserRatingsResponse } from "@/lib/types";
import { PosterArtwork } from "./PosterArtwork";

type RatingFilter = "all" | "positive" | "non_positive" | "5" | "4" | "3" | "2" | "1";
type SortOption = "rating_desc" | "rating_asc" | "newest" | "title_asc" | "year_desc";

const PAGE_SIZE = 30;
const QUICK_IDS = [1, 42, 685, 943] as const;

interface HistoryViewProps {
  activeUserId: number;
  onChangeUserId: (uid: number) => void;
}

function formatUnixDateId(ts: number): string {
  if (!ts) return "—";
  try {
    return new Date(ts * 1000).toLocaleDateString("id-ID", {
      day: "numeric",
      month: "short",
      year: "numeric",
    });
  } catch {
    return "—";
  }
}

export function HistoryView({ activeUserId, onChangeUserId }: HistoryViewProps) {
  const [inputVal, setInputVal] = useState<string>(String(activeUserId));
  const [data, setData] = useState<UserRatingsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [genreFilter, setGenreFilter] = useState<string>("all");
  const [ratingFilter, setRatingFilter] = useState<RatingFilter>("all");
  const [sortBy, setSortBy] = useState<SortOption>("rating_desc");
  const [visibleCount, setVisibleCount] = useState<number>(PAGE_SIZE);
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
    setGenreFilter("all");
    setRatingFilter("all");
    setVisibleCount(PAGE_SIZE);

    fetchUserRatings(activeUserId, controller.signal)
      .then((res) => {
        if (seq !== reqSeqRef.current) return;
        setData(res);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (seq !== reqSeqRef.current) return;
        setData(null);
        setError(
          err instanceof ApiClientError
            ? err.message
            : "Gagal memuat riwayat rating pengguna."
        );
      })
      .finally(() => {
        if (seq === reqSeqRef.current) {
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, [activeUserId, reloadNonce]);

  const availableGenres = useMemo(() => {
    if (!data) return [];
    const set = new Set<string>();
    for (const r of data.ratings) {
      for (const g of r.genres_id) {
        set.add(g);
      }
    }
    return Array.from(set).sort((a, b) => a.localeCompare(b, "id"));
  }, [data]);

  const filteredRatings = useMemo(() => {
    if (!data) return [];
    const list = data.ratings.filter((item) => {
      if (genreFilter !== "all" && !item.genres_id.includes(genreFilter)) {
        return false;
      }
      if (ratingFilter === "positive" && !item.is_positive) return false;
      if (ratingFilter === "non_positive" && item.is_positive) return false;
      if (
        ratingFilter !== "all" &&
        ratingFilter !== "positive" &&
        ratingFilter !== "non_positive" &&
        String(item.rating) !== ratingFilter
      ) {
        return false;
      }
      return true;
    });

    const sorted = [...list];
    sorted.sort((a, b) => {
      switch (sortBy) {
        case "rating_asc":
          return a.rating - b.rating || b.timestamp - a.timestamp || a.movie_id - b.movie_id;
        case "newest":
          return b.timestamp - a.timestamp || b.rating - a.rating || a.movie_id - b.movie_id;
        case "title_asc":
          return a.title.localeCompare(b.title, "id") || a.movie_id - b.movie_id;
        case "year_desc":
          return (b.year ?? 0) - (a.year ?? 0) || b.rating - a.rating || a.movie_id - b.movie_id;
        case "rating_desc":
        default:
          return b.rating - a.rating || b.timestamp - a.timestamp || a.movie_id - b.movie_id;
      }
    });
    return sorted;
  }, [data, genreFilter, ratingFilter, sortBy]);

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

  const visibleRows = filteredRatings.slice(0, visibleCount);

  return (
    <section
      aria-labelledby="riwayat-heading"
      className="mx-auto max-w-7xl space-y-7 px-4 py-6 sm:px-6 sm:py-8 lg:px-10"
    >
      {/* Borderless Header + User ID selector */}
      <div className="space-y-4">
        <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-xl">
            <p className="text-[11px] font-medium tracking-[0.16em] text-neutral-500 uppercase">
              Riwayat Penilaian · MovieLens 100K
            </p>
            <h1
              id="riwayat-heading"
              className="mt-1 text-2xl font-semibold tracking-tight text-white sm:text-3xl"
            >
              Riwayat film Pengguna #{activeUserId}
            </h1>
            <p className="mt-1.5 text-sm text-neutral-400">
              Seluruh film berikut disaring dari rekomendasi (matriks{" "}
              <code className="text-neutral-200">Seen</code>). Hanya rating 4–5 yang menjadi sinyal
              positif untuk model EASE.
            </p>
          </div>

          <form
            onSubmit={handleSubmit}
            noValidate
            className="flex flex-col gap-3 sm:flex-row sm:items-end"
          >
            <div className="w-full sm:w-48">
              <label
                htmlFor="riwayat-user-id"
                className="block text-[11px] font-medium tracking-wider text-neutral-400 uppercase"
              >
                ID Pengguna (1–943)
              </label>
              <input
                id="riwayat-user-id"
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
              <span>Muat riwayat</span>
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
            <p className="font-semibold text-white">Gagal memuat riwayat</p>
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
        <div className="space-y-3" aria-label="Memuat riwayat film">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="h-16 animate-pulse rounded-2xl bg-[#141414]" />
          ))}
        </div>
      )}

      {!loading && !error && data && (
        <>
          {/* Minimalist Filter Strip */}
          <div className="space-y-3.5 border-y border-white/[0.07] py-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2 text-xs text-neutral-300">
                <Filter className="h-3.5 w-3.5 text-neutral-400" />
                <span>
                  Menampilkan <strong className="text-white">{formatIntegerId(filteredRatings.length)}</strong>{" "}
                  dari <strong className="text-white">{formatIntegerId(data.total_ratings)}</strong>{" "}
                  film dinilai ·{" "}
                  <span className="text-white">{formatIntegerId(data.positive_count)} positif (4–5)</span>{" "}
                  ·{" "}
                  <span className="text-neutral-400">
                    {formatIntegerId(data.total_ratings - data.positive_count)} rendah (1–3)
                  </span>
                </span>
              </div>

              {(genreFilter !== "all" || ratingFilter !== "all" || sortBy !== "rating_desc") && (
                <button
                  type="button"
                  onClick={() => {
                    setGenreFilter("all");
                    setRatingFilter("all");
                    setSortBy("rating_desc");
                  }}
                  className="text-xs font-medium text-white underline underline-offset-4 hover:text-neutral-300"
                >
                  Reset filter
                </button>
              )}
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <label
                  htmlFor="filter-genre"
                  className="block text-[11px] tracking-wider text-neutral-400 uppercase"
                >
                  Filter Genre
                </label>
                <select
                  id="filter-genre"
                  value={genreFilter}
                  onChange={(e) => {
                    setGenreFilter(e.target.value);
                    setVisibleCount(PAGE_SIZE);
                  }}
                  className="mt-1 h-[40px] w-full rounded-xl border border-white/10 bg-[#141414] px-3 text-sm text-white"
                >
                  <option value="all">Semua genre ({availableGenres.length})</option>
                  {availableGenres.map((g) => (
                    <option key={g} value={g}>
                      {g}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="filter-rating"
                  className="block text-[11px] tracking-wider text-neutral-400 uppercase"
                >
                  Filter Rating
                </label>
                <select
                  id="filter-rating"
                  value={ratingFilter}
                  onChange={(e) => {
                    setRatingFilter(e.target.value as RatingFilter);
                    setVisibleCount(PAGE_SIZE);
                  }}
                  className="mt-1 h-[40px] w-full rounded-xl border border-white/10 bg-[#141414] px-3 text-sm text-white"
                >
                  <option value="all">Semua rating (1–5)</option>
                  <option value="positive">Positif · Sinyal EASE (4–5)</option>
                  <option value="non_positive">Rendah · Hanya penyaring (1–3)</option>
                  <option value="5">Rating 5</option>
                  <option value="4">Rating 4</option>
                  <option value="3">Rating 3</option>
                  <option value="2">Rating 2</option>
                  <option value="1">Rating 1</option>
                </select>
              </div>

              <div>
                <label
                  htmlFor="sort-history"
                  className="block text-[11px] tracking-wider text-neutral-400 uppercase"
                >
                  Urutkan
                </label>
                <select
                  id="sort-history"
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as SortOption)}
                  className="mt-1 h-[40px] w-full rounded-xl border border-white/10 bg-[#141414] px-3 text-sm text-white"
                >
                  <option value="rating_desc">Rating tertinggi</option>
                  <option value="rating_asc">Rating terendah</option>
                  <option value="newest">Terbaru dinilai</option>
                  <option value="title_asc">Judul A–Z</option>
                  <option value="year_desc">Tahun rilis terbaru</option>
                </select>
              </div>
            </div>
          </div>

          {filteredRatings.length === 0 ? (
            <div className="rounded-3xl bg-[#111111] p-10 text-center">
              <p className="text-lg font-semibold text-white">
                Tidak ada film yang cocok dengan filter
              </p>
              <p className="mt-1.5 text-sm text-neutral-400">
                Ubah pilihan genre atau rating di atas untuk melihat kembali riwayat pengguna #
                {activeUserId}.
              </p>
            </div>
          ) : (
            <>
              <ul className="divide-y divide-white/[0.06]">
                {visibleRows.map((item) => (
                  <li
                    key={item.movie_id}
                    className="flex items-center justify-between gap-4 py-3.5 transition-colors hover:bg-white/[0.02] sm:px-2"
                  >
                    <div className="flex min-w-0 flex-1 items-center gap-3.5">
                      <PosterArtwork
                        movieId={item.movie_id}
                        title={item.title}
                        year={item.year}
                        primaryGenre={item.genres_id[0]}
                        variant="thumb"
                        posterUrl={item.metadata?.poster_url ?? null}
                      />
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-baseline gap-2">
                          <h2 className="text-base font-medium text-white break-words">
                            {item.title}
                          </h2>
                          <span className="text-xs text-neutral-500 tabular-nums">
                            {item.year ?? "—"} · ID {item.movie_id}
                          </span>
                        </div>
                        <p className="mt-0.5 text-xs text-neutral-400 break-words">
                          {item.genres_id.length > 0 ? item.genres_id.join(" · ") : "Tanpa genre"} ·{" "}
                          Dinilai {formatUnixDateId(item.timestamp)}
                        </p>
                      </div>
                    </div>

                    <div className="flex shrink-0 items-center gap-2.5">
                      <span
                        className={`hidden rounded-full px-2.5 py-0.5 text-[11px] font-medium sm:inline-block ${
                          item.is_positive
                            ? "bg-white/12 text-white"
                            : "bg-[#161616] text-neutral-500"
                        }`}
                      >
                        {item.is_positive ? "Sinyal EASE" : "Penyaring Seen"}
                      </span>
                      <span className="inline-flex min-w-[52px] items-center justify-center gap-1 rounded-full bg-[#161616] px-3 py-1 text-xs font-semibold tabular-nums text-white">
                        <Star
                          className={`h-3 w-3 ${
                            item.is_positive
                              ? "fill-white text-white"
                              : "text-neutral-500"
                          }`}
                        />
                        <span>{item.rating}</span>
                      </span>
                    </div>
                  </li>
                ))}
              </ul>

              {visibleCount < filteredRatings.length && (
                <div className="flex justify-center pt-2">
                  <button
                    type="button"
                    onClick={() => setVisibleCount((prev) => prev + PAGE_SIZE)}
                    className="rounded-full bg-[#161616] px-5 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-white hover:text-black"
                  >
                    Tampilkan lebih banyak ({formatIntegerId(filteredRatings.length - visibleCount)}{" "}
                    tersisa)
                  </button>
                </div>
              )}
            </>
          )}
        </>
      )}
    </section>
  );
}
