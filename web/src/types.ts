export interface HealthData {
  status: string
  configured: boolean
  model_loaded: boolean
  database_loaded: boolean
  mode: string
  error?: string | null
}

export interface SystemInfo {
  project_name: string
  system_version: string
  mode: string
  access_url: string
  device: string
  model_loaded: boolean
  database_loaded: boolean
  database_status: string
  embedding_dim: number
  max_upload_bytes: number
  checkpoint_sha256?: string | null
  checkpoint_sha256_prefix?: string | null
  checkpoint_format_version?: number | null
  extractor_version?: string | null
}

export interface AnalyzeData {
  face_count: number
  det_score: number
  bbox: number[]
  landmarks: number[][]
  aligned_image_base64: string
  aligned_image_mime: string
  embedding_dim: number
  embedding_norm: number
  checkpoint_sha256_prefix: string
  checkpoint_format_version: number
  extractor_version: string
}

export interface IdentityInfo {
  identity_id: string
  name: string
  sample_count: number
}

export interface IdentityList {
  identities: IdentityInfo[]
  count: number
}

export interface RegisterData {
  identity_id: string
  feature_id: string
  det_score: number
  embedding_dim: number
  embedding_norm: number
}

export interface VerifyData {
  similarity: number
  threshold: number
  is_match: boolean
  checkpoint_sha256: string
  checkpoint_sha256_prefix: string
  checkpoint_format_version: number
  extractor_version: string
}

export interface SearchMatch {
  identity_id: string
  identity_name: string
  score: number
  sample_count: number
}

export interface SearchData {
  status: string
  threshold: number
  top_k: number
  matches: SearchMatch[]
  best_match: SearchMatch | null
  total_features: number
  compatible_features: number
  skipped_incompatible: number
  skip_reasons: string[]
  checkpoint_sha256: string
  checkpoint_sha256_prefix: string
  checkpoint_format_version: number
  extractor_version: string
  elapsed_ms: number
}

export interface StatsData {
  identity_count: number
  feature_count: number
  embedding_dim: number
  normalization: string
  database_ready: boolean
  checkpoint_sha256_prefix?: string | null
  checkpoint_format_version?: number | null
  extractor_version?: string | null
}

export interface RecognitionSettings {
  one_to_one_threshold: number
  default_one_to_one_threshold: number
  path?: string
}

export interface BatchRegisterData {
  identity_id: string
  name: string
  feature_ids: string[]
  sample_count: number
  det_scores: number[]
  embedding_dims: number[]
  embedding_norms: number[]
}

export interface CandidateSearchData {
  display_min_score: number
  max_candidates: number
  matches: SearchMatch[]
  total_features: number
  compatible_features: number
  skipped_incompatible: number
  skip_reasons: string[]
  checkpoint_sha256: string
  checkpoint_sha256_prefix: string
  checkpoint_format_version: number
  extractor_version: string
  elapsed_ms: number
}

export interface DemoImage {
  name: string
  path: string
  url: string
}

export interface DemoGroup {
  id: string
  name: string
  images: DemoImage[]
}

export interface DemoManifest {
  source: string
  identities: DemoGroup[]
  unknown?: DemoGroup | null
}
