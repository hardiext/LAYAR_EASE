"use client";

import React from "react";

interface PosterArtworkProps {
  movieId: number;
  title: string;
  year: number | null;
  primaryGenre?: string;
  rank?: number;
  variant?: "hero" | "portrait" | "thumb";
  posterUrl?: string | null;
}

const MONOCHROME_GRADIENTS = [
  "linear-gradient(155deg, #242424 0%, #121212 58%, #0a0a0a 100%)",
  "linear-gradient(165deg, #1f1f1f 0%, #101010 62%, #080808 100%)",
  "linear-gradient(145deg, #282828 0%, #141414 55%, #090909 100%)",
] as const;

export function PosterArtwork({
  movieId,
  title,
  year,
  primaryGenre,
  rank,
  variant = "portrait",
  posterUrl = null,
}: PosterArtworkProps) {
  const [imgFailed, setImgFailed] = React.useState(false);

  React.useEffect(() => {
    setImgFailed(false);
  }, [posterUrl, movieId]);

  const bgGradient =
    MONOCHROME_GRADIENTS[Math.abs(movieId) % MONOCHROME_GRADIENTS.length] ??
    MONOCHROME_GRADIENTS[0];
  const formattedRank =
    typeof rank === "number" ? String(rank).padStart(2, "0") : null;

  if (variant === "thumb") {
    return (
      <div
        className="relative aspect-[2/3] w-11 shrink-0 overflow-hidden rounded-lg border border-white/10 bg-[#141414]"
        style={posterUrl && !imgFailed ? undefined : { background: bgGradient }}
      >
        {posterUrl && !imgFailed ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={posterUrl}
            alt={`Poster ${title}`}
            onError={() => setImgFailed(true)}
            className="h-full w-full object-cover"
          />
        ) : (
          <div className="flex h-full w-full flex-col justify-between p-1.5 text-[8px] text-neutral-400">
            <span className="tabular-nums">{year ?? "—"}</span>
            <span className="line-clamp-2 font-medium leading-tight text-neutral-200">
              {title}
            </span>
          </div>
        )}
      </div>
    );
  }

  const sizeClasses =
    variant === "hero"
      ? "aspect-[2/3] w-[180px] sm:w-[215px] md:w-[232px] shrink-0"
      : "aspect-[2/3] w-full";

  if (posterUrl && !imgFailed) {
    return (
      <div
        className={`midnight-poster-frame border border-white/10 ${sizeClasses}`}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={posterUrl}
          alt={`Poster ${title}`}
          onError={() => setImgFailed(true)}
          className="midnight-poster-img h-full w-full object-cover"
        />
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-0 bottom-0 h-20 bg-gradient-to-t from-black/75 via-black/25 to-transparent"
        />
        {formattedRank && (
          <span className="absolute top-2.5 left-2.5 rounded-full bg-black/75 px-2.5 py-0.5 text-[11px] font-semibold tracking-wider text-white tabular-nums backdrop-blur-md">
            #{formattedRank}
          </span>
        )}
      </div>
    );
  }

  return (
    <div
      aria-hidden="true"
      className={`midnight-poster-frame flex flex-col justify-between border border-white/10 p-4 select-none ${sizeClasses}`}
      style={{ background: bgGradient }}
    >
      <div className="flex items-center justify-between text-[11px] font-medium tracking-[0.16em] text-neutral-400 uppercase tabular-nums">
        <span>{formattedRank ? `#${formattedRank}` : "LAYAR"}</span>
        <span>{year ?? "—"}</span>
      </div>

      <div className="space-y-1.5">
        {primaryGenre && (
          <p className="text-[10px] font-medium tracking-[0.18em] text-neutral-400 uppercase">
            {primaryGenre}
          </p>
        )}
        <p
          className={`font-semibold tracking-tight text-white break-words ${
            variant === "hero"
              ? "line-clamp-4 text-xl leading-snug"
              : "line-clamp-4 text-base leading-snug"
          }`}
        >
          {title}
        </p>
        <p className="pt-1 text-[10px] tracking-[0.14em] text-neutral-500 uppercase tabular-nums">
          MovieLens · #{movieId}
        </p>
      </div>
    </div>
  );
}
