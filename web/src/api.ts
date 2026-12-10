import type {
  AnalyzeData,
  BatchRegisterData,
  CandidateSearchData,
  DemoManifest,
  HealthData,
  IdentityList,
  RecognitionSettings,
  RegisterData,
  SearchData,
  StatsData,
  SystemInfo,
  VerifyData,
} from './types'

const API_BASE = '/api'
const TOKEN_KEY = 'arcface_api_token'

export class ApiError extends Error {
  code: string
  status: number

  constructor(message: string, code = 'HTTP_ERROR', status = 0) {
    super(message)
    this.name = 'ApiError'
    this.code = code
    this.status = status
  }
}

export function getToken(): string {
  return localStorage.getItem(TOKEN_KEY) ?? ''
}

export function setToken(token: string): void {
  if (token.trim()) {
    localStorage.setItem(TOKEN_KEY, token.trim())
  } else {
    localStorage.removeItem(TOKEN_KEY)
  }
}

export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message
  if (error instanceof Error) return error.message
  return String(error)
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers)
  const token = getToken()
  if (token) headers.set('Authorization', `Bearer ${token}`)
  const response = await fetch(`${API_BASE}${path}`, { ...options, headers })
  let body: any = null
  try {
    body = await response.json()
  } catch {
    body = null
  }
  if (!response.ok || body?.success === false) {
    const code = body?.error?.code ?? 'HTTP_ERROR'
    const message =
      body?.error?.message ??
      (response.status === 401
        ? '未授权，请在“设置”页填写访问令牌'
        : `请求失败（HTTP ${response.status}）`)
    throw new ApiError(message, code, response.status)
  }
  return body.data as T
}

export function health(): Promise<HealthData> {
  return request('/health')
}

export function systemInfo(): Promise<SystemInfo> {
  return request('/system/info')
}

export function featureStats(): Promise<StatsData> {
  return request('/feature-store/stats')
}

export function analyzeImage(file: File): Promise<AnalyzeData> {
  const form = new FormData()
  form.append('file', file)
  return request('/images/analyze', { method: 'POST', body: form })
}

export function listIdentities(): Promise<IdentityList> {
  return request('/identities')
}

export function createIdentity(name: string): Promise<{ identity_id: string; name: string }> {
  return request('/identities', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  })
}

export function registerFace(identityId: string, file: File): Promise<RegisterData> {
  const form = new FormData()
  form.append('file', file)
  return request(`/identities/${encodeURIComponent(identityId)}/register`, {
    method: 'POST',
    body: form,
  })
}

export function registerIdentityWithFaces(
  name: string,
  files: File[],
): Promise<BatchRegisterData> {
  const form = new FormData()
  form.append('name', name)
  for (const file of files) form.append('files', file)
  return request('/identities/register', { method: 'POST', body: form })
}

export function deleteIdentity(identityId: string): Promise<{ identity_id: string; deleted: boolean }> {
  return request(`/identities/${encodeURIComponent(identityId)}`, { method: 'DELETE' })
}

export function getRecognitionSettings(): Promise<RecognitionSettings> {
  return request('/settings/recognition')
}

export function saveRecognitionSettings(threshold: number): Promise<RecognitionSettings> {
  return request('/settings/recognition', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ threshold }),
  })
}

export function verifyImages(
  imageA: File,
  imageB: File,
  threshold: number,
): Promise<VerifyData> {
  const form = new FormData()
  form.append('image_a', imageA)
  form.append('image_b', imageB)
  form.append('threshold', String(threshold))
  return request('/recognition/verify', { method: 'POST', body: form })
}

export function searchImage(
  file: File,
  topK: number,
  threshold: number,
  skipIncompatible: boolean,
): Promise<SearchData> {
  const form = new FormData()
  form.append('image', file)
  form.append('top_k', String(topK))
  form.append('threshold', String(threshold))
  form.append('skip_incompatible', String(skipIncompatible))
  return request('/recognition/search', { method: 'POST', body: form })
}

export function searchCandidates(file: File): Promise<CandidateSearchData> {
  const form = new FormData()
  form.append('image', file)
  return request('/recognition/candidates', { method: 'POST', body: form })
}

export function demoManifest(): Promise<DemoManifest> {
  return request('/demo/manifest')
}

async function authorizedFetch(url: string): Promise<Response> {
  const headers = new Headers()
  const token = getToken()
  if (token) headers.set('Authorization', `Bearer ${token}`)
  const response = await fetch(url, { headers })
  if (!response.ok) {
    let body: any = null
    try {
      body = await response.json()
    } catch {
      body = null
    }
    throw new ApiError(
      body?.error?.message ?? `资源获取失败（HTTP ${response.status}）`,
      body?.error?.code ?? 'HTTP_ERROR',
      response.status,
    )
  }
  return response
}

export async function fetchAsFile(url: string, name: string): Promise<File> {
  const response = await authorizedFetch(url)
  const blob = await response.blob()
  return new File([blob], name, { type: blob.type || 'image/jpeg' })
}

export async function fetchAsObjectUrl(url: string): Promise<string> {
  const response = await authorizedFetch(url)
  const blob = await response.blob()
  return URL.createObjectURL(blob)
}
