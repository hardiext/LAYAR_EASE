-- LAYAR Supabase PostgreSQL Schema & RLS Migration
-- Target: MovieLens 100K clean catalog, EASE artifacts metadata, 5-fold evaluation, and optional TMDB cache.
-- Note: Deliberately omits unnecessary MovieLens user demographic fields (age/gender/occupation/zip).

begin;

-- 1. Users (minimal, non-demographic profile summary)
create table if not exists public.users (
    user_id integer primary key check (user_id > 0),
    rated_count integer not null default 0 check (rated_count >= 0),
    positive_count integer not null default 0 check (positive_count >= 0),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- 2. Canonical Movies (after unknown removal & deterministic (title, year) deduplication)
create table if not exists public.movies (
    movie_id integer primary key check (movie_id > 0),
    title text not null,
    raw_title text not null,
    year integer check (year is null or (year >= 1888 and year <= 2100)),
    release_date text not null default '',
    imdb_url text not null default '',
    popularity_count integer not null default 0 check (popularity_count >= 0),
    merged_original_ids integer[] not null default '{}',
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create index if not exists idx_movies_popularity_desc on public.movies (popularity_count desc, movie_id asc);
create index if not exists idx_movies_year on public.movies (year);

-- 3. Cleaned Deduplicated Ratings
create table if not exists public.ratings (
    user_id integer not null references public.users (user_id) on delete cascade,
    movie_id integer not null references public.movies (movie_id) on delete cascade,
    rating smallint not null check (rating between 1 and 5),
    timestamp bigint not null check (timestamp >= 0),
    original_item_id integer not null check (original_item_id > 0),
    primary key (user_id, movie_id)
);

create index if not exists idx_ratings_user_rating on public.ratings (user_id, rating desc, timestamp desc);
create index if not exists idx_ratings_movie_positive on public.ratings (movie_id) where rating >= 4;

-- 4. Genres
create table if not exists public.genres (
    genre_id integer primary key check (genre_id >= 0),
    name text not null unique,
    label_id text not null
);

-- 5. Movie-Genre Join Table
create table if not exists public.movie_genres (
    movie_id integer not null references public.movies (movie_id) on delete cascade,
    genre_id integer not null references public.genres (genre_id) on delete cascade,
    primary key (movie_id, genre_id)
);

create index if not exists idx_movie_genres_genre_id on public.movie_genres (genre_id);

-- 6. Optional TMDB Metadata Cache (never used as EASE model features)
create table if not exists public.movie_metadata (
    movie_id integer primary key references public.movies (movie_id) on delete cascade,
    tmdb_id integer unique,
    match_status text not null default 'unmatched'
        check (match_status in ('verified', 'ambiguous', 'not_found', 'unmatched')),
    poster_path text,
    backdrop_path text,
    overview text,
    trailer_url text,
    tmdb_title text,
    tmdb_release_year integer,
    attribution text not null default 'Data poster & sinopsis berasal dari TMDB. Produk ini menggunakan TMDB API namun tidak didukung atau disertifikasi oleh TMDB.',
    fetched_at timestamptz not null default now()
);

create index if not exists idx_movie_metadata_status on public.movie_metadata (match_status);

-- 7. Model Versions (integrity manifest registry)
create table if not exists public.model_versions (
    version_id text primary key,
    schema_version text not null,
    lambda_reg double precision not null check (lambda_reg > 0),
    n_users integer not null check (n_users > 0),
    n_items integer not null check (n_items > 0),
    n_clean_ratings integer not null check (n_clean_ratings > 0),
    n_positive_ratings integer not null check (n_positive_ratings >= 0),
    input_hashes jsonb not null default '{}'::jsonb,
    artifact_hashes jsonb not null default '{}'::jsonb,
    id_order_hashes jsonb not null default '{}'::jsonb,
    dependencies jsonb not null default '{}'::jsonb,
    is_active boolean not null default false,
    created_at timestamptz not null default now()
);

create unique index if not exists idx_model_versions_single_active
    on public.model_versions (is_active) where is_active = true;

-- 8. Evaluation Results (5-fold summary)
create table if not exists public.evaluation_results (
    eval_id text primary key,
    model_version_id text references public.model_versions (version_id) on delete set null,
    seed integer not null,
    n_folds integer not null check (n_folds >= 2),
    top_k integer not null check (top_k > 0),
    lambda_reg double precision not null check (lambda_reg > 0),
    total_evaluated_user_fold_pairs integer not null check (total_evaluated_user_fold_pairs >= 0),
    ease_beats_most_popular_all_folds boolean not null default false,
    pdf_reproduction_status text not null check (pdf_reproduction_status in ('MATCH', 'DIFF')),
    ease_metrics jsonb not null,
    most_popular_metrics jsonb not null,
    deltas_ease_minus_most_popular jsonb not null,
    history_buckets jsonb not null,
    summary_json jsonb not null,
    is_latest boolean not null default false,
    created_at timestamptz not null default now()
);

create unique index if not exists idx_evaluation_results_single_latest
    on public.evaluation_results (is_latest) where is_latest = true;

-- 9. Per-Fold Evaluation Metrics
create table if not exists public.fold_results (
    eval_id text not null references public.evaluation_results (eval_id) on delete cascade,
    fold integer not null check (fold >= 1),
    train_ratings integer not null check (train_ratings >= 0),
    test_ratings integer not null check (test_ratings >= 0),
    test_positives integer not null check (test_positives >= 0),
    evaluated_users integer not null check (evaluated_users >= 0),
    excluded_users integer not null check (excluded_users >= 0),
    ease_precision_at_10 double precision not null,
    ease_recall_at_10 double precision not null,
    ease_ndcg_at_10 double precision not null,
    ease_hit_rate_at_10 double precision not null,
    most_popular_precision_at_10 double precision not null,
    most_popular_recall_at_10 double precision not null,
    most_popular_ndcg_at_10 double precision not null,
    most_popular_hit_rate_at_10 double precision not null,
    primary key (eval_id, fold)
);

-- Enable Row Level Security (RLS) on all tables.
-- Backend holds private service_role key; anon/authenticated roles have read-only access
-- strictly to public catalog and evaluation tables, with zero direct write access.
alter table public.users enable row level security;
alter table public.movies enable row level security;
alter table public.ratings enable row level security;
alter table public.genres enable row level security;
alter table public.movie_genres enable row level security;
alter table public.movie_metadata enable row level security;
alter table public.model_versions enable row level security;
alter table public.evaluation_results enable row level security;
alter table public.fold_results enable row level security;

-- Public read-only policies for non-sensitive catalog and academic evaluation tables
drop policy if exists "public_read_movies" on public.movies;
create policy "public_read_movies" on public.movies
    for select to anon, authenticated using (true);

drop policy if exists "public_read_genres" on public.genres;
create policy "public_read_genres" on public.genres
    for select to anon, authenticated using (true);

drop policy if exists "public_read_movie_genres" on public.movie_genres;
create policy "public_read_movie_genres" on public.movie_genres
    for select to anon, authenticated using (true);

drop policy if exists "public_read_movie_metadata" on public.movie_metadata;
create policy "public_read_movie_metadata" on public.movie_metadata
    for select to anon, authenticated using (true);

drop policy if exists "public_read_model_versions" on public.model_versions;
create policy "public_read_model_versions" on public.model_versions
    for select to anon, authenticated using (true);

drop policy if exists "public_read_evaluation_results" on public.evaluation_results;
create policy "public_read_evaluation_results" on public.evaluation_results
    for select to anon, authenticated using (true);

drop policy if exists "public_read_fold_results" on public.fold_results;
create policy "public_read_fold_results" on public.fold_results
    for select to anon, authenticated using (true);

-- Note: public.users and public.ratings have RLS enabled with NO anon/authenticated policy,
-- restricting direct access strictly to the backend service_role client.

commit;
