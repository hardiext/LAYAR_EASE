import React from "react";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LayarApp } from "../LayarApp";
import type { ExplanationResponse, RecommendationsResponse } from "@/lib/types";

function makeRecResponse(
  userId: number,
  source: "ease" | "most_popular",
  titles: string[],
  limit: number,
  availableCandidates = 1000
): RecommendationsResponse {
  const count = Math.min(limit, titles.length, availableCandidates);
  return {
    user_id: userId,
    source,
    source_label: source === "ease" ? "EASE" : "Berdasarkan popularitas",
    limit_requested: limit,
    returned_count: count,
    available_candidates: availableCandidates,
    seen_count: source === "ease" ? 180 : 20,
    positive_count: source === "ease" ? 115 : 0,
    notice:
      source === "most_popular"
        ? `Pengguna #${userId} belum memiliki film dengan rating 4 atau 5.`
        : availableCandidates < limit
          ? `Hanya tersedia ${availableCandidates} kandidat film yang belum dinilai (diminta ${limit} film).`
          : null,
    items: titles.slice(0, count).map((title, idx) => ({
      rank: idx + 1,
      movie_id: userId * 100 + idx + 1,
      title,
      raw_title: `${title} (1996)`,
      year: 1996,
      genres: ["Drama"],
      genres_id: ["Drama"],
      score: source === "ease" ? 0.65 - idx * 0.05 : 501 - idx * 20,
      popularity_count: 501 - idx * 20,
      source,
    })),
  };
}

function makeExplanation(userId: number, movieId: number, title: string): ExplanationResponse {
  return {
    user_id: userId,
    movie_id: movieId,
    movie_title: title,
    source: "ease",
    raw_score: 0.6285,
    popularity_count: 240,
    total_signed_contribution_sum: 0.6285,
    positive_contribution_sum: 1.1624,
    negative_contribution_sum: -0.5339,
    positive_contributor_count: 68,
    negative_contributor_count: 47,
    top_positive_contributors: [
      {
        movie_id: 282,
        title: "A Time to Kill",
        raw_title: "Time to Kill, A (1996)",
        year: 1996,
        genres: ["Drama"],
        genres_id: ["Drama"],
        contribution: 0.075,
      },
    ],
    summary_text: "Kontribusi positif terbesar berasal dari A Time to Kill (+0.0750).",
  };
}

describe("LayarApp Stage D interactions", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("handles rapid sequence 1 -> 42 -> 685 -> invalid -> 1 with delayed first response and lets latest win", async () => {
    const user = userEvent.setup();
    let resolveSlowFirstUser1!: (value: Response) => void;
    let user1CallCount = 0;

    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.includes("/users/1/recommendations")) {
        user1CallCount += 1;
        const limitMatch = /limit=(\d+)/.exec(url);
        const limit = Number(limitMatch?.[1] ?? "10");
        const payload = makeRecResponse(
          1,
          "ease",
          [
            "Schindler's List",
            "One Flew Over the Cuckoo's Nest",
            "Trainspotting",
            "Leaving Las Vegas",
            "E.T. the Extra-Terrestrial",
            "Movie 6",
            "Movie 7",
            "Movie 8",
            "Movie 9",
            "Movie 10",
          ],
          limit
        );
        // Intentionally delay the VERY FIRST request for user 1 to simulate out-of-order response!
        if (user1CallCount === 1) {
          return new Promise<Response>((resolve) => {
            resolveSlowFirstUser1 = resolve;
          });
        }
        return Promise.resolve(
          new Response(JSON.stringify(payload), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }

      if (url.includes("/users/42/recommendations")) {
        const payload = makeRecResponse(
          42,
          "ease",
          ["The Rock", "Mrs. Doubtfire", "Braveheart", "Pretty Woman", "Crimson Tide"],
          10
        );
        return Promise.resolve(
          new Response(JSON.stringify(payload), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }

      if (url.includes("/users/685/recommendations")) {
        const payload = makeRecResponse(
          685,
          "most_popular",
          ["Star Wars", "Fargo", "Return of the Jedi", "The Godfather", "Raiders of the Lost Ark"],
          10
        );
        return Promise.resolve(
          new Response(JSON.stringify(payload), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }

      if (url.includes("/users/9999/recommendations")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({ detail: "ID pengguna 9999 tidak ditemukan dalam dataset MovieLens 100K." }),
            { status: 404, headers: { "Content-Type": "application/json" } }
          )
        );
      }

      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    render(<LayarApp />);

    // 1. Trigger ID 1 (slow response pending)
    await user.click(screen.getByRole("button", { name: /Tampilkan film/i }));

    // 2. Immediately switch to ID 42 before ID 1 resolves
    const input = screen.getByLabelText(/ID Pengguna/i);
    await user.clear(input);
    await user.type(input, "42");
    await user.click(screen.getByRole("button", { name: /Tampilkan film/i }));

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "The Rock" })).toBeInTheDocument();
    });

    // Now resolve the stale delayed ID 1 response -> MUST BE IGNORED!
    resolveSlowFirstUser1(
      new Response(
        JSON.stringify(
          makeRecResponse(1, "ease", ["Schindler's List", "One Flew Over the Cuckoo's Nest"], 10)
        ),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    );

    // Wait a tick and confirm User 42's result is still shown (stale ID 1 did NOT overwrite!)
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "The Rock" })).toBeInTheDocument();
    });
    expect(screen.queryByRole("heading", { name: "Schindler's List" })).not.toBeInTheDocument();

    // 3. Switch to ID 685 (MostPopular fallback)
    await user.clear(input);
    await user.type(input, "685");
    await user.click(screen.getByRole("button", { name: /Tampilkan film/i }));

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Star Wars" })).toBeInTheDocument();
      expect(screen.getByText(/Berdasarkan popularitas/i)).toBeInTheDocument();
    });
    expect(screen.queryByRole("heading", { name: "The Rock" })).not.toBeInTheDocument();

    // 4. Switch to invalid ID 9999 -> clears old results & shows error
    await user.clear(input);
    await user.type(input, "9999");
    await user.click(screen.getByRole("button", { name: /Tampilkan film/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/9999 tidak ditemukan/i);
    });
    expect(screen.queryByRole("heading", { name: "Star Wars" })).not.toBeInTheDocument();

    // 5. Return to ID 1 -> fresh response succeeds and hero is counted ONCE (not duplicated in grid)
    await user.clear(input);
    await user.type(input, "1");
    await user.click(screen.getByRole("button", { name: /Tampilkan film/i }));

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Schindler's List" })).toBeInTheDocument();
    });
    const listItems = screen.getAllByRole("listitem");
    // 10 items total = 1 hero + 9 list items (no duplicate #1)
    expect(listItems).toHaveLength(9);
    expect(fetchMock).toHaveBeenCalled();
  });

  it("opens and closes explanation dialog with keyboard, restores focus, and handles partial candidates & offline errors", async () => {
    const user = userEvent.setup();

    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.includes("/users/42/recommendations")) {
        const limit = Number(/limit=(\d+)/.exec(url)?.[1] ?? "10");
        const payload = makeRecResponse(
          42,
          "ease",
          [
            "The Rock with an Exceptionally Long Festival Title That Must Wrap Cleanly Without Horizontal Overflow",
            "Mrs. Doubtfire",
            "Braveheart",
          ],
          limit,
          3
        );
        return Promise.resolve(
          new Response(JSON.stringify(payload), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }
      if (url.includes("/users/42/explain/")) {
        return Promise.resolve(
          new Response(
            JSON.stringify(makeExplanation(42, 4201, "The Rock")),
            { status: 200, headers: { "Content-Type": "application/json" } }
          )
        );
      }
      return Promise.reject(new TypeError("Failed to fetch"));
    });

    render(<LayarApp />);
    const input = screen.getByLabelText(/ID Pengguna/i);
    await user.clear(input);
    await user.type(input, "42");
    await user.click(screen.getByRole("button", { name: /Tampilkan film/i }));

    // Partial candidates notice shown (only 3 available out of 10 requested)
    await waitFor(() => {
      expect(screen.getByText(/Hanya tersedia 3 kandidat/i)).toBeInTheDocument();
    });

    // Open explanation modal via Hero "Kenapa film ini?" button & verify content
    const heroArticle = screen.getByRole("article", {
      name: /Rekomendasi utama peringkat 1/i,
    });
    const triggerBtn = within(heroArticle).getByRole("button", {
      name: /Kenapa film ini\?/i,
    });
    await user.click(triggerBtn);

    const dialog = await screen.findByRole("dialog");
    await waitFor(() => {
      expect(within(dialog).getAllByText(/A Time to Kill/i).length).toBeGreaterThanOrEqual(1);
    });

    // Close with Escape keyboard shortcut and verify focus returns to trigger button
    await user.keyboard("{Escape}");
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    await waitFor(() => {
      expect(document.activeElement).toBe(triggerBtn);
    });

    // Trigger offline API error on unknown user fetch rejection
    await user.clear(input);
    await user.type(input, "77");
    await user.click(screen.getByRole("button", { name: /Tampilkan film/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Tidak dapat terhubung ke server API/i);
    });
  });

  it("navigates to Riwayat with genre/rating filters and Profil Selera with traceable data", async () => {
    const user = userEvent.setup();

    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.endsWith("/users/1/ratings")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              user_id: 1,
              total_ratings: 2,
              positive_count: 1,
              ratings: [
                {
                  movie_id: 50,
                  title: "Star Wars",
                  raw_title: "Star Wars (1977)",
                  year: 1977,
                  genres: ["Action", "Sci-Fi"],
                  genres_id: ["Aksi", "Fiksi Ilmiah"],
                  rating: 5,
                  is_positive: true,
                  timestamp: 874965758,
                },
                {
                  movie_id: 10,
                  title: "Richard III",
                  raw_title: "Richard III (1995)",
                  year: 1995,
                  genres: ["Drama"],
                  genres_id: ["Drama"],
                  rating: 2,
                  is_positive: false,
                  timestamp: 875693118,
                },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          )
        );
      }
      if (url.endsWith("/users/1")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              user_id: 1,
              rated_count: 2,
              positive_count: 1,
              non_positive_count: 1,
              available_candidates: 1661,
              recommendation_source: "ease",
              recommendation_source_label: "EASE",
              rating_distribution: { "1": 0, "2": 1, "3": 0, "4": 0, "5": 1 },
              top_genres: [{ genre: "Aksi", count: 1 }],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          )
        );
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    render(<LayarApp />);

    // Open Riwayat tab
    await user.click(screen.getByRole("button", { name: "Riwayat" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Star Wars" })).toBeInTheDocument();
      expect(screen.getByRole("heading", { name: "Richard III" })).toBeInTheDocument();
    });

    // Filter to positive ratings only -> Richard III (rating 2) disappears
    await user.selectOptions(screen.getByLabelText(/Filter Rating/i), "positive");
    expect(screen.getByRole("heading", { name: "Star Wars" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Richard III" })).not.toBeInTheDocument();

    // Open Profil Selera tab -> displays traceable stats & genre table
    await user.click(screen.getByRole("button", { name: "Profil Selera" }));
    await waitFor(() => {
      expect(screen.getByText(/Distribusi rating 1–5/i)).toBeInTheDocument();
      expect(screen.getByText(/Sebaran dekade rilis/i)).toBeInTheDocument();
    });
  });
});
