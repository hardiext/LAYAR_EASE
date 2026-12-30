"""Typed Pydantic v2 response contracts for LAYAR FastAPI endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    data_mode: str
    artifacts_loaded: bool
    evaluation_loaded: bool
    model_version: str | None = None
    n_users: int | None = None
    n_movies: int | None = None
    lambda_reg: float | None = None
    error: str | None = None


class MovieMetadataSchema(BaseModel):
    tmdb_id: int | None = None
    match_status: str = "verified"
    poster_url: str | None = None
    backdrop_url: str | None = None
    overview: str | None = None
    trailer_url: str | None = None
    attribution: str


class MovieSummary(BaseModel):
    movie_id: int
    title: str
    raw_title: str
    year: int | None
    genres: list[str]
    genres_id: list[str]
    imdb_url: str = ""
    release_date: str = ""
    popularity_count: int = 0
    merged_original_ids: list[int] = Field(default_factory=list)
    metadata: MovieMetadataSchema | None = None


class UserSummaryResponse(BaseModel):
    user_id: int
    rated_count: int
    positive_count: int
    non_positive_count: int
    available_candidates: int
    recommendation_source: str
    recommendation_source_label: str
    rating_distribution: dict[str, int]
    top_genres: list[dict[str, int | str]]


class UserRatingItem(BaseModel):
    movie_id: int
    title: str
    raw_title: str
    year: int | None
    genres: list[str]
    genres_id: list[str]
    rating: int
    is_positive: bool
    timestamp: int
    metadata: MovieMetadataSchema | None = None


class UserRatingsResponse(BaseModel):
    user_id: int
    total_ratings: int
    positive_count: int
    ratings: list[UserRatingItem]


class RecommendationItemSchema(BaseModel):
    rank: int
    movie_id: int
    title: str
    raw_title: str
    year: int | None
    genres: list[str]
    genres_id: list[str]
    score: float
    popularity_count: int
    source: str
    metadata: MovieMetadataSchema | None = None


class RecommendationsResponse(BaseModel):
    user_id: int
    source: str
    source_label: str
    limit_requested: int
    returned_count: int
    available_candidates: int
    seen_count: int
    positive_count: int
    notice: str | None = None
    items: list[RecommendationItemSchema]


class ContributorItemSchema(BaseModel):
    movie_id: int
    title: str
    raw_title: str
    year: int | None
    genres: list[str]
    genres_id: list[str]
    contribution: float


class ExplanationResponse(BaseModel):
    user_id: int
    movie_id: int
    movie_title: str
    source: str
    raw_score: float
    popularity_count: int
    total_signed_contribution_sum: float
    positive_contribution_sum: float
    negative_contribution_sum: float
    positive_contributor_count: int
    negative_contributor_count: int
    top_positive_contributors: list[ContributorItemSchema]
    summary_text: str


class MetricAggregate(BaseModel):
    mean: float
    std: float
    min: float
    max: float


class ModelMetricsBundle(BaseModel):
    precision_at_10: MetricAggregate
    recall_at_10: MetricAggregate
    ndcg_at_10: MetricAggregate
    hit_rate_at_10: MetricAggregate


class FoldResultItem(BaseModel):
    fold: int
    train_ratings: int
    test_ratings: int
    test_positives: int
    evaluated_users: int
    excluded_users: int
    ease_precision_at_10: float
    ease_recall_at_10: float
    ease_ndcg_at_10: float
    ease_hit_rate_at_10: float
    most_popular_precision_at_10: float
    most_popular_recall_at_10: float
    most_popular_ndcg_at_10: float
    most_popular_hit_rate_at_10: float


class HistoryBucketItem(BaseModel):
    bucket: str
    label: str
    pairs: int
    ease_precision_at_10: float
    ease_recall_at_10: float
    ease_ndcg_at_10: float
    ease_hit_rate_at_10: float
    most_popular_precision_at_10: float
    most_popular_recall_at_10: float
    most_popular_ndcg_at_10: float
    most_popular_hit_rate_at_10: float


class EvaluationSummaryResponse(BaseModel):
    available: bool
    message: str | None = None
    generated_at: str | None = None
    implementation_note: str | None = None
    config: dict | None = None
    cleaning_stats: dict | None = None
    total_evaluated_user_fold_pairs: int | None = None
    ease_beats_most_popular_all_folds: bool | None = None
    models: dict[str, ModelMetricsBundle] | None = None
    deltas_ease_minus_most_popular: dict[str, float] | None = None
    history_buckets: list[HistoryBucketItem] = Field(default_factory=list)
    pdf_reproduction_status: str | None = None


class EvaluationFoldsResponse(BaseModel):
    available: bool
    message: str | None = None
    top_k: int = 10
    folds: list[FoldResultItem] = Field(default_factory=list)


class EvaluationExperimentsResponse(BaseModel):
    available: bool
    message: str | None = None
    active_model: dict | None = None
    phase02: dict | None = None
    phase03: dict | None = None
    final_model_selection: dict | None = None
