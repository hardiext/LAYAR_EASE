export type RecommendationSource = "ease" | "most_popular";
export type RecommendationLimit = 5 | 10 | 20;

export interface HealthResponse {
  status: string;
  data_mode: string;
  artifacts_loaded: boolean;
  evaluation_loaded: boolean;
  model_version: string | null;
  n_users: number | null;
  n_movies: number | null;
  lambda_reg: number | null;
  error: string | null;
}

export interface MovieMetadata {
  tmdb_id: number | null;
  match_status: string;
  poster_url: string | null;
  backdrop_url: string | null;
  overview: string | null;
  trailer_url: string | null;
  attribution: string;
}

export interface RecommendationItem {
  rank: number;
  movie_id: number;
  title: string;
  raw_title: string;
  year: number | null;
  genres: string[];
  genres_id: string[];
  score: number;
  popularity_count: number;
  source: RecommendationSource;
  metadata?: MovieMetadata | null;
}

export interface UserSummaryResponse {
  user_id: number;
  rated_count: number;
  positive_count: number;
  non_positive_count: number;
  available_candidates: number;
  recommendation_source: RecommendationSource;
  recommendation_source_label: string;
  rating_distribution: Record<string, number>;
  top_genres: Array<{ genre: string; count: number }>;
}

export interface UserRatingItem {
  movie_id: number;
  title: string;
  raw_title: string;
  year: number | null;
  genres: string[];
  genres_id: string[];
  rating: number;
  is_positive: boolean;
  timestamp: number;
  metadata?: MovieMetadata | null;
}

export interface UserRatingsResponse {
  user_id: number;
  total_ratings: number;
  positive_count: number;
  ratings: UserRatingItem[];
}

export interface RecommendationsResponse {
  user_id: number;
  source: RecommendationSource;
  source_label: string;
  limit_requested: number;
  returned_count: number;
  available_candidates: number;
  seen_count: number;
  positive_count: number;
  notice: string | null;
  items: RecommendationItem[];
}

export interface ContributorItem {
  movie_id: number;
  title: string;
  raw_title: string;
  year: number | null;
  genres: string[];
  genres_id: string[];
  contribution: number;
}

export interface ExplanationResponse {
  user_id: number;
  movie_id: number;
  movie_title: string;
  source: RecommendationSource;
  raw_score: number;
  popularity_count: number;
  total_signed_contribution_sum: number;
  positive_contribution_sum: number;
  negative_contribution_sum: number;
  positive_contributor_count: number;
  negative_contributor_count: number;
  top_positive_contributors: ContributorItem[];
  summary_text: string;
}

export interface MetricAggregate {
  mean: number;
  std: number;
  min: number;
  max: number;
}

export interface ModelMetricsBundle {
  precision_at_10: MetricAggregate;
  recall_at_10: MetricAggregate;
  ndcg_at_10: MetricAggregate;
  hit_rate_at_10: MetricAggregate;
}

export interface FoldResultItem {
  fold: number;
  train_ratings: number;
  test_ratings: number;
  test_positives: number;
  evaluated_users: number;
  excluded_users: number;
  ease_precision_at_10: number;
  ease_recall_at_10: number;
  ease_ndcg_at_10: number;
  ease_hit_rate_at_10: number;
  most_popular_precision_at_10: number;
  most_popular_recall_at_10: number;
  most_popular_ndcg_at_10: number;
  most_popular_hit_rate_at_10: number;
}

export interface HistoryBucketItem {
  bucket: string;
  label: string;
  pairs: number;
  ease_precision_at_10: number;
  ease_recall_at_10: number;
  ease_ndcg_at_10: number;
  ease_hit_rate_at_10: number;
  most_popular_precision_at_10: number;
  most_popular_recall_at_10: number;
  most_popular_ndcg_at_10: number;
  most_popular_hit_rate_at_10: number;
}

export interface EvaluationSummaryResponse {
  available: boolean;
  message: string | null;
  generated_at: string | null;
  implementation_note: string | null;
  config: Record<string, unknown> | null;
  cleaning_stats: Record<string, unknown> | null;
  total_evaluated_user_fold_pairs: number | null;
  ease_beats_most_popular_all_folds: boolean | null;
  models: {
    ease: ModelMetricsBundle;
    most_popular: ModelMetricsBundle;
  } | null;
  deltas_ease_minus_most_popular: Record<string, number> | null;
  history_buckets: HistoryBucketItem[];
  pdf_reproduction_status: string | null;
}

export interface EvaluationFoldsResponse {
  available: boolean;
  message: string | null;
  top_k: number;
  folds: FoldResultItem[];
}

export interface EvaluationExperimentsResponse {
  available: boolean;
  message: string | null;
  active_model: {
    data_mode: string;
    artifacts_loaded: boolean;
    lambda_reg: number | null;
    positive_threshold: number | null;
    n_users: number | null;
    n_movies: number | null;
  } | null;
  phase02: {
    available: boolean;
    message?: string;
    summary?: Array<Record<string, string>>;
  } | null;
  phase03: {
    available: boolean;
    message?: string;
    selected_parameters?: Array<Record<string, string>>;
    comparison_summary?: Array<Record<string, string>>;
    threshold_sensitivity?: Array<Record<string, string>>;
    threshold_common_users?: Array<Record<string, string>>;
  } | null;
  final_model_selection: {
    model_identifier: string;
    selected_lambda: number;
    historical_baseline_lambda: number;
    positive_threshold: number;
    training_interaction_count: number;
    best_validation_ndcg_at_10: number;
    selection_protocol?: {
      method?: string;
      note?: string;
    };
  } | null;
}
