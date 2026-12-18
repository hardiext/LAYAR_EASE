"use client";

import React, { useRef } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { formatIntegerId, formatScoreId } from "@/lib/api";
import type { RecommendationItem } from "@/lib/types";
import { PosterArtwork } from "./PosterArtwork";

interface MovieShelfProps {
  title: string;
  subtitle?: string;
  userId: number;
  startRank: number;
  items: RecommendationItem[];
  onSelectMovie: (movie: RecommendationItem, trigger: HTMLElement | null) => void;
}

export function MovieShelf({
  title,
  subtitle,
  userId,
  startRank,
  items,
  onSelectMovie,
}: MovieShelfProps) {
  const railRef = useRef<HTMLOListElement | null>(null);

  if (items.length === 0) {
    return null;
  }

  const scrollRail = (direction: "prev" | "next") => {
    const el = railRef.current;
    if (!el) return;
    const distance = Math.max(260, Math.round(el.clientWidth * 0.78));
    el.scrollBy({
      left: direction === "next" ? distance : -distance,
      behavior: "smooth",
    });
  };

  return (
    <section aria-label={title} className="space-y-3.5">
      <div className="flex items-end justify-between gap-4">
        <div className="min-w-0">
          <h2 className="text-lg font-semibold tracking-tight text-white sm:text-xl">
            {title}
          </h2>
          {subtitle && (
            <p className="mt-0.5 text-xs text-neutral-400">{subtitle}</p>
          )}
        </div>

        <div className="hidden items-center gap-1.5 sm:flex">
          <button
            type="button"
            onClick={() => scrollRail("prev")}
            aria-label={`Geser kiri ${title}`}
            className="flex h-8 w-8 items-center justify-center rounded-full bg-[#161616] text-neutral-300 transition-colors hover:bg-[#262626] hover:text-white"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => scrollRail("next")}
            aria-label={`Geser kanan ${title}`}
            className="flex h-8 w-8 items-center justify-center rounded-full bg-[#161616] text-neutral-300 transition-colors hover:bg-[#262626] hover:text-white"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      <ol ref={railRef} start={startRank} className="midnight-rail">
        {items.map((item) => (
          <li
            key={`${userId}-${item.movie_id}`}
            className="w-[152px] shrink-0 snap-start sm:w-[178px] lg:w-[196px]"
          >
            <button
              type="button"
              onClick={(e) => onSelectMovie(item, e.currentTarget)}
              className="group flex w-full flex-col text-left focus-visible:rounded-2xl"
            >
              <PosterArtwork
                movieId={item.movie_id}
                title={item.title}
                year={item.year}
                primaryGenre={item.genres_id[0]}
                rank={item.rank}
                variant="portrait"
                posterUrl={item.metadata?.poster_url ?? null}
              />

              <div className="mt-2.5 min-w-0 space-y-0.5 px-0.5">
                <h3 className="line-clamp-1 text-sm font-medium text-neutral-100 transition-colors group-hover:text-white">
                  {item.title}
                </h3>
                <div className="flex items-center justify-between gap-2 text-xs text-neutral-400 tabular-nums">
                  <span className="truncate">
                    {item.year ?? "—"}
                    {item.genres_id[0] ? ` · ${item.genres_id[0]}` : ""}
                  </span>
                  <span className="shrink-0 font-medium text-neutral-200">
                    {item.source === "ease"
                      ? formatScoreId(item.score, 4)
                      : `${formatIntegerId(item.popularity_count)}`}
                  </span>
                </div>
              </div>
            </button>
          </li>
        ))}
      </ol>
    </section>
  );
}
