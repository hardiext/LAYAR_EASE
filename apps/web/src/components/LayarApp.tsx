"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { MotionConfig, motion } from "motion/react";
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Clock,
  Film,
  Info,
  RefreshCw,
  Search,
  Sparkles,
  UserCheck,
  Users,
} from "lucide-react";
import {
  ApiClientError,
  fetchExplanation,
  fetchHealth,
  fetchRecommendations,
  formatIntegerId,
  formatScoreId,
} from "@/lib/api";
import type {
  ExplanationResponse,
  RecommendationItem,
  RecommendationLimit,
  RecommendationsResponse,
} from "@/lib/types";
import { EvaluationView } from "./EvaluationView";
import { ExplanationModal } from "./ExplanationModal";
import { HistoryView } from "./HistoryView";
import { MovieShelf } from "./MovieShelf";
import { PosterArtwork } from "./PosterArtwork";
import { TasteProfileView } from "./TasteProfileView";

const EXAMPLE_USERS = [
  { id: 1, label: "ID 1" },
  { id: 42, label: "ID 42" },
  { id: 685, label: "ID 685" },
  { id: 943, label: "ID 943" },
] as const;

const LIMIT_OPTIONS: RecommendationLimit[] = [5, 10, 20];

type ActiveTab = "temukan" | "riwayat" | "profil" | "evaluasi";

export function LayarApp() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("temukan");
  const [userIdInput, setUserIdInput] = useState<string>("1");
  const [limit, setLimit] = useState<RecommendationLimit>(10);

  const [activeUserId, setActiveUserId] = useState<number | null>(null);
  const [healthState, setHealthState] = useState<{
    status: "loading" | "ready" | "error";
    lambdaReg: number | null;
    dataMode: string | null;
  }>({ status: "loading", lambdaReg: null, dataMode: null });
  const [data, setData] = useState<RecommendationsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<{ message: string; isNetwork: boolean } | null>(null);

  const [selectedMovie, setSelectedMovie] = useState<RecommendationItem | null>(null);
  const [explanation, setExplanation] = useState<ExplanationResponse | null>(null);
  const [explLoading, setExplLoading] = useState<boolean>(false);
  const [explError, setExplError] = useState<string | null>(null);

  const recRequestSeqRef = useRef<number>(0);
  const recAbortRef = useRef<AbortController | null>(null);
  const explRequestSeqRef = useRef<number>(0);
  const explAbortRef = useRef<AbortController | null>(null);
  const modalTriggerRef = useRef<HTMLElement | null>(null);

  const closeModal = useCallback(() => {
    explAbortRef.current?.abort();
    setSelectedMovie(null);
    setExplanation(null);
    setExplError(null);
    setExplLoading(false);
    const trigger = modalTriggerRef.current;
    if (trigger) {
      window.setTimeout(() => {
        trigger.focus();
      }, 0);
    }
  }, []);

  const loadRecommendations = useCallback(
    async (parsedUserId: number, requestedLimit: RecommendationLimit) => {
      recAbortRef.current?.abort();
      explAbortRef.current?.abort();
      setSelectedMovie(null);
      setExplanation(null);
      setExplError(null);

      const controller = new AbortController();
      recAbortRef.current = controller;
      const requestSeq = ++recRequestSeqRef.current;

      setActiveUserId(parsedUserId);
      setLoading(true);
      setError(null);
      setData((prev) => (prev && prev.user_id === parsedUserId ? prev : null));

      try {
        const res = await fetchRecommendations(
          parsedUserId,
          requestedLimit,
          controller.signal
        );
        if (requestSeq !== recRequestSeqRef.current) {
          return;
        }
        setData(res);
        setError(null);
      } catch (err: unknown) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        if (requestSeq !== recRequestSeqRef.current) {
          return;
        }
        setData(null);
        if (err instanceof ApiClientError) {
          setError({ message: err.message, isNetwork: err.isNetworkError });
        } else {
          setError({
            message: "Terjadi kesalahan tak terduga saat memuat rekomendasi.",
            isNetwork: false,
          });
        }
      } finally {
        if (requestSeq === recRequestSeqRef.current) {
          setLoading(false);
        }
      }
    },
    []
  );

  const loadExplanation = useCallback(async (uid: number, movie: RecommendationItem) => {
    explAbortRef.current?.abort();
    const controller = new AbortController();
    explAbortRef.current = controller;
    const seq = ++explRequestSeqRef.current;

    setSelectedMovie(movie);
    setExplanation(null);
    setExplError(null);
    setExplLoading(true);

    try {
      const res = await fetchExplanation(uid, movie.movie_id, controller.signal);
      if (seq !== explRequestSeqRef.current) {
        return;
      }
      setExplanation(res);
    } catch (err: unknown) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      if (seq !== explRequestSeqRef.current) {
        return;
      }
      if (err instanceof ApiClientError) {
        setExplError(err.message);
      } else {
        setExplError("Gagal memuat penjelasan rekomendasi.");
      }
    } finally {
      if (seq === explRequestSeqRef.current) {
        setExplLoading(false);
      }
    }
  }, []);

  const openMovieExplanation = useCallback(
    (movie: RecommendationItem, triggerEl: HTMLElement | null) => {
      if (!data) return;
      modalTriggerRef.current = triggerEl;
      void loadExplanation(data.user_id, movie);
    },
    [data, loadExplanation]
  );

  useEffect(() => {
    const controller = new AbortController();
    setHealthState({ status: "loading", lambdaReg: null, dataMode: null });
    fetchHealth(controller.signal)
      .then((h) => {
        if (controller.signal.aborted) return;
        const parsedLambda =
          typeof h.lambda_reg === "number" && Number.isFinite(h.lambda_reg)
            ? h.lambda_reg
            : null;
        setHealthState({
          status: parsedLambda !== null ? "ready" : "error",
          lambdaReg: parsedLambda,
          dataMode: h.data_mode || null,
        });
      })
      .catch(() => {
        if (controller.signal.aborted) return;
        setHealthState({ status: "error", lambdaReg: null, dataMode: null });
      });
    return () => {
      controller.abort();
      recAbortRef.current?.abort();
      explAbortRef.current?.abort();
    };
  }, []);

  const handleSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const trimmed = userIdInput.trim();
    if (!/^\d+$/.test(trimmed)) {
      recAbortRef.current?.abort();
      recRequestSeqRef.current += 1;
      setLoading(false);
      setData(null);
      setActiveUserId(null);
      setError({
        message: "Masukkan ID pengguna berupa angka bulat yang valid (1–943).",
        isNetwork: false,
      });
      return;
    }
    const uid = Number.parseInt(trimmed, 10);
    if (!Number.isSafeInteger(uid) || uid <= 0) {
      recAbortRef.current?.abort();
      recRequestSeqRef.current += 1;
      setLoading(false);
      setData(null);
      setActiveUserId(null);
      setError({
        message: "ID pengguna harus berupa bilangan bulat positif antara 1 hingga 943.",
        isNetwork: false,
      });
      return;
    }
    void loadRecommendations(uid, limit);
  };

  const handleSelectExample = (uid: number) => {
    setUserIdInput(String(uid));
    void loadRecommendations(uid, limit);
  };

  const handleSelectLimit = (nextLimit: RecommendationLimit) => {
    setLimit(nextLimit);
    if (activeUserId !== null && !error) {
      void loadRecommendations(activeUserId, nextLimit);
    }
  };

  const handleSyncUserFromSecondaryTab = useCallback((uid: number) => {
    setUserIdInput(String(uid));
    setActiveUserId(uid);
  }, []);

  const heroMovie = data && data.items.length > 0 ? data.items[0] ?? null : null;
  const remainingMovies = data && data.items.length > 1 ? data.items.slice(1) : [];
  const primaryRowMovies = remainingMovies.slice(0, 9);
  const secondaryRowMovies = remainingMovies.slice(9);
  const effectiveUserId = activeUserId ?? 1;

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen bg-[#080808] text-white">
        {/* Monochrome Pill Navigation Bar */}
        <header className="sticky top-0 z-30 border-b border-white/[0.06] bg-[#080808]/92 backdrop-blur-md">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6 lg:px-10">
            <div className="flex items-center gap-2.5 min-w-0">
              <div
                aria-hidden="true"
                className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-white text-black"
              >
                <Film className="h-4 w-4" />
              </div>
              <div className="min-w-0">
                <span className="block text-base font-semibold tracking-[0.14em] text-white uppercase">
                  LAYAR
                </span>
                <span className="hidden text-[10px] tracking-[0.16em] text-neutral-500 uppercase sm:block">
                  EASE · MovieLens 100K
                </span>
              </div>
            </div>

            <nav
              aria-label="Navigasi utama"
              className="flex max-w-full items-center gap-1.5 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
            >
              <button
                type="button"
                onClick={() => setActiveTab("temukan")}
                aria-current={activeTab === "temukan" ? "page" : undefined}
                className={`midnight-pill shrink-0 whitespace-nowrap px-3 py-1.5 text-xs sm:px-4 sm:py-2 ${
                  activeTab === "temukan" ? "midnight-pill-active" : "midnight-pill-idle"
                }`}
              >
                <Search className="h-3.5 w-3.5 shrink-0" />
                <span>Temukan</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("riwayat")}
                aria-current={activeTab === "riwayat" ? "page" : undefined}
                className={`midnight-pill shrink-0 whitespace-nowrap px-3 py-1.5 text-xs sm:px-4 sm:py-2 ${
                  activeTab === "riwayat" ? "midnight-pill-active" : "midnight-pill-idle"
                }`}
              >
                <Clock className="h-3.5 w-3.5 shrink-0" />
                <span>Riwayat</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("profil")}
                aria-current={activeTab === "profil" ? "page" : undefined}
                className={`midnight-pill shrink-0 whitespace-nowrap px-3 py-1.5 text-xs sm:px-4 sm:py-2 ${
                  activeTab === "profil" ? "midnight-pill-active" : "midnight-pill-idle"
                }`}
              >
                <UserCheck className="h-3.5 w-3.5 shrink-0" />
                <span>Profil Selera</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("evaluasi")}
                aria-current={activeTab === "evaluasi" ? "page" : undefined}
                className={`midnight-pill shrink-0 whitespace-nowrap px-3 py-1.5 text-xs sm:px-4 sm:py-2 ${
                  activeTab === "evaluasi" ? "midnight-pill-active" : "midnight-pill-idle"
                }`}
              >
                <BarChart3 className="h-3.5 w-3.5 shrink-0" />
                <span>Evaluasi</span>
              </button>
            </nav>

            <div className="hidden items-center gap-2 lg:flex">
              <span className="rounded-full bg-[#161616] px-3.5 py-1.5 text-xs font-medium text-neutral-300 tabular-nums">
                {activeUserId !== null ? `Pengguna #${activeUserId}` : "MovieLens 100K"}
              </span>
            </div>
          </div>
        </header>

        {activeTab === "evaluasi" ? (
          <main id="main-content">
            <EvaluationView />
          </main>
        ) : activeTab === "riwayat" ? (
          <main id="main-content">
            <HistoryView
              activeUserId={effectiveUserId}
              onChangeUserId={handleSyncUserFromSecondaryTab}
            />
          </main>
        ) : activeTab === "profil" ? (
          <main id="main-content">
            <TasteProfileView
              activeUserId={effectiveUserId}
              onChangeUserId={handleSyncUserFromSecondaryTab}
            />
          </main>
        ) : (
          <main
            id="main-content"
            className="mx-auto max-w-7xl space-y-8 px-4 py-6 sm:px-6 sm:py-8 lg:px-10"
          >
            {/* Minimalist Borderless Discovery Strip */}
            <section aria-labelledby="temukan-heading" className="space-y-4">
              <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
                <div className="max-w-lg">
                  <h1
                    id="temukan-heading"
                    className="text-2xl font-semibold tracking-tight text-white sm:text-3xl"
                  >
                    Temukan film pilihanmu
                  </h1>
                  <p className="mt-1 text-sm text-neutral-400">
                    Masukkan ID pengguna MovieLens (1–943) untuk menyusun daftar film yang belum
                    pernah dinilai.
                  </p>
                </div>

                <form
                  onSubmit={handleSubmit}
                  noValidate
                  className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-end"
                >
                  <div className="w-full sm:w-44">
                    <label
                      htmlFor="user-id-input"
                      className="block text-[11px] font-medium tracking-wider text-neutral-400 uppercase"
                    >
                      ID Pengguna (1–943)
                    </label>
                    <input
                      id="user-id-input"
                      name="userId"
                      type="text"
                      inputMode="numeric"
                      autoComplete="off"
                      value={userIdInput}
                      onChange={(e) => setUserIdInput(e.target.value)}
                      placeholder="1, 42, 685"
                      className="mt-1.5 h-[42px] w-full rounded-full border border-white/10 bg-[#141414] px-4 text-sm font-medium text-white placeholder-neutral-500 transition-colors focus:border-white/40"
                    />
                  </div>

                  <div>
                    <span className="block text-[11px] font-medium tracking-wider text-neutral-400 uppercase">
                      Jumlah film
                    </span>
                    <div
                      role="group"
                      aria-label="Pilih jumlah rekomendasi film"
                      className="mt-1.5 inline-flex h-[42px] items-center gap-1 rounded-full bg-[#141414] p-1"
                    >
                      {LIMIT_OPTIONS.map((opt) => (
                        <button
                          key={opt}
                          type="button"
                          onClick={() => handleSelectLimit(opt)}
                          aria-pressed={limit === opt}
                          className={`h-full min-w-[44px] rounded-full px-3 text-xs font-semibold transition-colors ${
                            limit === opt
                              ? "bg-white text-black"
                              : "text-neutral-400 hover:text-white"
                          }`}
                        >
                          {opt}
                        </button>
                      ))}
                    </div>
                  </div>

                  <button
                    type="submit"
                    className="inline-flex h-[42px] items-center justify-center gap-2 whitespace-nowrap rounded-full bg-white px-5 text-sm font-semibold text-black transition-colors hover:bg-neutral-200"
                  >
                    <span>Tampilkan film</span>
                    {loading ? (
                      <RefreshCw className="h-4 w-4 shrink-0 animate-spin" aria-hidden="true" />
                    ) : (
                      <ArrowRight className="h-4 w-4 shrink-0" aria-hidden="true" />
                    )}
                  </button>
                </form>
              </div>

              {/* Minimalist Example User Chips */}
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="text-neutral-500">Coba ID aktual:</span>
                {EXAMPLE_USERS.map((example) => (
                  <button
                    key={example.id}
                    type="button"
                    onClick={() => handleSelectExample(example.id)}
                    className={`rounded-full px-3 py-1 font-medium tabular-nums transition-colors ${
                      activeUserId === example.id
                        ? "bg-white text-black"
                        : "bg-[#161616] text-neutral-300 hover:bg-[#242424] hover:text-white"
                    }`}
                  >
                    {example.label}
                  </button>
                ))}
              </div>
            </section>

            {/* Error State */}
            {error && (
              <section
                role="alert"
                aria-live="assertive"
                className="rounded-2xl border border-white/15 bg-[#141414] p-5 text-neutral-200"
              >
                <div className="flex items-start gap-3">
                  <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-white" />
                  <div className="min-w-0 flex-1">
                    <h2 className="text-sm font-semibold text-white">
                      {error.isNetwork
                        ? "API lokal tidak dapat dijangkau"
                        : "Permintaan tidak dapat diproses"}
                    </h2>
                    <p className="mt-1 text-sm leading-relaxed text-neutral-300 break-words">
                      {error.message}
                    </p>
                    {error.isNetwork && (
                      <p className="mt-2 text-xs text-neutral-400">
                        Jalankan backend lokal dengan{" "}
                        <code className="rounded bg-black px-1.5 py-0.5 text-neutral-200">
                          .venv\Scripts\uvicorn.exe apps.api.main:app --port 8000
                        </code>{" "}
                        lalu tekan Coba lagi.
                      </p>
                    )}
                    {activeUserId !== null && (
                      <button
                        type="button"
                        onClick={() => void loadRecommendations(activeUserId, limit)}
                        className="mt-3 inline-flex items-center gap-1.5 rounded-full bg-white px-4 py-1.5 text-xs font-semibold text-black hover:bg-neutral-200"
                      >
                        <RefreshCw className="h-3.5 w-3.5" />
                        <span>Coba lagi</span>
                      </button>
                    )}
                  </div>
                </div>
              </section>
            )}

            {/* Loading Skeleton */}
            {loading && !data && (
              <section aria-label="Memuat rekomendasi" aria-live="polite" className="space-y-7">
                <div className="h-[300px] w-full animate-pulse rounded-3xl bg-[#141414]" />
                <div className="flex gap-4 overflow-hidden">
                  {[1, 2, 3, 4, 5].map((i) => (
                    <div
                      key={i}
                      className="aspect-[2/3] w-[180px] shrink-0 animate-pulse rounded-2xl bg-[#141414]"
                    />
                  ))}
                </div>
              </section>
            )}

            {/* Initial Idle State */}
            {!loading && !data && !error && (
              <section className="rounded-3xl border border-white/[0.06] bg-[#101010] px-6 py-12 text-center">
                <p className="text-xl font-semibold tracking-tight text-white sm:text-2xl">
                  Pilih ID pengguna untuk mulai menjelajahi katalog
                </p>
                <p className="mx-auto mt-2 max-w-lg text-sm text-neutral-400">
                  Tekan <strong className="text-white">Tampilkan film</strong> atau pilih salah satu
                  ID contoh aktual di atas. Klik poster film mana pun untuk membuka rincian kontribusi
                  riwayatnya.
                </p>
              </section>
            )}

            {/* Active Recommendation Experience */}
            {data && (
              <section
                aria-label={`Hasil rekomendasi untuk pengguna ${data.user_id}`}
                aria-busy={loading}
                className="space-y-8"
              >
                {/* Clean Borderless Context Strip */}
                <div className="flex flex-wrap items-center justify-between gap-3 border-y border-white/[0.07] py-3.5">
                  <div className="flex flex-wrap items-center gap-2.5 text-sm">
                    <span className="font-semibold text-white tabular-nums">
                      Pengguna #{data.user_id}
                    </span>
                    <span className="inline-flex items-center gap-1.5 rounded-full bg-[#1A1A1A] px-3 py-0.5 text-xs font-medium text-neutral-200">
                      {data.source === "ease" ? (
                        <Sparkles className="h-3 w-3 text-white" />
                      ) : (
                        <Users className="h-3 w-3 text-neutral-300" />
                      )}
                      <span>{data.source_label}</span>
                    </span>
                    <span className="text-neutral-400">
                      Menampilkan <strong className="text-neutral-200">{data.returned_count} film</strong>{" "}
                      · {formatIntegerId(data.seen_count)} dinilai disaring ·{" "}
                      {formatIntegerId(data.positive_count)} positif (4–5)
                    </span>
                  </div>

                  <p className="text-xs text-neutral-500">
                    {data.source === "ease"
                      ? "Skor EASE dipakai untuk mengurutkan, bukan persentase."
                      : "Diurutkan berdasarkan jumlah pengguna yang menyukai."}
                  </p>
                </div>

                {/* Fallback / Partial-candidate Notice */}
                {data.notice && (
                  <div
                    role="status"
                    className="flex items-start gap-3 rounded-2xl border border-white/10 bg-[#141414] px-4 py-3.5 text-sm text-neutral-300"
                  >
                    <Info className="mt-0.5 h-4 w-4 shrink-0 text-white" />
                    <p className="leading-relaxed">{data.notice}</p>
                  </div>
                )}

                {data.items.length === 0 ? (
                  <div className="rounded-3xl bg-[#121212] p-8 text-center">
                    <p className="text-xl font-semibold text-white">
                      Semua film katalog sudah dinilai
                    </p>
                    <p className="mt-2 text-sm text-neutral-400">
                      Pengguna #{data.user_id} telah menilai seluruh film yang tersedia di katalog.
                    </p>
                  </div>
                ) : (
                  <>
                    {/* Featured Hero (#01 Recommendation — counted ONCE, never duplicated in shelf) */}
                    {heroMovie && (
                      <motion.article
                        key={`hero-${data.user_id}-${heroMovie.movie_id}`}
                        initial={{ opacity: 0.78, y: 4 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.18 }}
                        aria-label={`Rekomendasi utama peringkat 1: ${heroMovie.title}`}
                        className="relative overflow-hidden rounded-3xl border border-white/[0.08] bg-[#111111]"
                      >
                        {heroMovie.metadata?.backdrop_url && (
                          <div
                            aria-hidden="true"
                            className="pointer-events-none absolute inset-0 bg-cover bg-center opacity-22"
                            style={{
                              backgroundImage: `url(${heroMovie.metadata.backdrop_url})`,
                            }}
                          />
                        )}
                        <div
                          aria-hidden="true"
                          className="pointer-events-none absolute inset-0 bg-gradient-to-r from-[#0B0B0B] via-[#0B0B0B]/85 to-[#0B0B0B]/55"
                        />

                        <div className="relative z-10 flex flex-col items-start gap-6 p-5 sm:p-7 md:flex-row md:items-center md:gap-8 lg:p-8">
                          <div className="mx-auto md:mx-0">
                            <PosterArtwork
                              movieId={heroMovie.movie_id}
                              title={heroMovie.title}
                              year={heroMovie.year}
                              primaryGenre={heroMovie.genres_id[0]}
                              rank={heroMovie.rank}
                              variant="hero"
                              posterUrl={heroMovie.metadata?.poster_url ?? null}
                            />
                          </div>

                          <div className="min-w-0 flex-1 space-y-4">
                            <div className="flex flex-wrap items-center gap-2 text-xs text-neutral-400">
                              <span className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-semibold text-black">
                                Pilihan Utama #01
                              </span>
                              <span className="tabular-nums">
                                {heroMovie.year ?? "Tahun tidak diketahui"}
                              </span>
                              {heroMovie.genres_id.length > 0 && (
                                <>
                                  <span>·</span>
                                  <span>{heroMovie.genres_id.join(" · ")}</span>
                                </>
                              )}
                            </div>

                            <h2 className="text-3xl font-semibold tracking-tight text-white break-words sm:text-4xl lg:text-5xl">
                              {heroMovie.title}
                            </h2>

                            {heroMovie.metadata?.overview && (
                              <p className="line-clamp-3 max-w-2xl text-sm leading-relaxed text-neutral-300">
                                {heroMovie.metadata.overview}
                              </p>
                            )}

                            <div className="flex flex-wrap items-center gap-6 pt-2">
                              <div>
                                <span className="block text-[11px] tracking-[0.14em] text-neutral-400 uppercase">
                                  {heroMovie.source === "ease"
                                    ? "Skor urutan EASE"
                                    : "Pengguna yang menyukai"}
                                </span>
                                <span className="mt-0.5 block text-2xl font-semibold tabular-nums text-white">
                                  {heroMovie.source === "ease"
                                    ? formatScoreId(heroMovie.score, 4)
                                    : `${formatIntegerId(heroMovie.popularity_count)} pengguna`}
                                </span>
                              </div>

                              <button
                                type="button"
                                onClick={(e) => openMovieExplanation(heroMovie, e.currentTarget)}
                                className="inline-flex items-center gap-2 rounded-full bg-white px-5 py-2.5 text-sm font-semibold text-black transition-colors hover:bg-neutral-200"
                              >
                                <span>Kenapa film ini?</span>
                                <ArrowRight className="h-4 w-4" />
                              </button>
                            </div>
                          </div>
                        </div>
                      </motion.article>
                    )}

                    {/* Interactive Horizontal Portrait Movie Collection #1 */}
                    <MovieShelf
                      title="Rekomendasi untukmu"
                      subtitle={`Peringkat #2–#${1 + primaryRowMovies.length} · Geser atau klik poster untuk melihat alasan rekomendasi`}
                      userId={data.user_id}
                      startRank={2}
                      items={primaryRowMovies}
                      onSelectMovie={openMovieExplanation}
                    />

                    {/* Second Horizontal Portrait Collection when limit === 20 */}
                    {secondaryRowMovies.length > 0 && (
                      <MovieShelf
                        title="Eksplorasi lanjutan"
                        subtitle={`Peringkat #${2 + primaryRowMovies.length}–#${data.items.length} · Pilihan berikutnya untuk Pengguna #${data.user_id}`}
                        userId={data.user_id}
                        startRank={2 + primaryRowMovies.length}
                        items={secondaryRowMovies}
                        onSelectMovie={openMovieExplanation}
                      />
                    )}
                  </>
                )}
              </section>
            )}
          </main>
        )}

        <footer className="mt-14 border-t border-white/[0.06] bg-[#080808] px-4 py-6 text-xs text-neutral-500 sm:px-6 lg:px-10">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2">
            <span>
              {healthState.status === "loading"
                ? "LAYAR · Memuat parameter model aktif..."
                : healthState.status === "ready" && healthState.lambdaReg !== null
                  ? `LAYAR · Rekomendasi Film berbasis EASE (λ = ${healthState.lambdaReg}${healthState.dataMode ? ` · mode ${healthState.dataMode}` : ""})`
                  : "LAYAR · Parameter model belum tersedia"}
            </span>
            <span>Dataset MovieLens 100K (943 pengguna · 1.663 film kanonik)</span>
          </div>
        </footer>

        <ExplanationModal
          isOpen={selectedMovie !== null}
          userId={data?.user_id ?? activeUserId ?? 0}
          movie={selectedMovie}
          explanation={explanation}
          loading={explLoading}
          error={explError}
          activeLambda={healthState.lambdaReg}
          healthStatus={healthState.status}
          onClose={closeModal}
          onRetry={() => {
            if (selectedMovie && data) {
              void loadExplanation(data.user_id, selectedMovie);
            }
          }}
        />
      </div>
    </MotionConfig>
  );
}
