// All talking to the backend happens in this file, so the address lives in one place.
// In development it is http://localhost:8000; when deployed, set VITE_API_BASE_URL (see .env.example).
const BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '')

async function request(path, options) {
  const response = await fetch(`${BASE_URL}${path}`, options)
  if (!response.ok) {
    // The backend sends errors as { detail: "..." }; show that text when it is there.
    let message = `Request failed (${response.status})`
    try {
      const body = await response.json()
      const detail = body.detail
      if (typeof detail === 'string') {
        message = detail
      } else if (detail && Array.isArray(detail.failed) && detail.failed.length > 0) {
        // e.g. { message: 'No URLs could be ingested.', failed: [{ url, reason }] }
        message = detail.failed.map((item) => item.reason).join(' ')
      } else if (detail && detail.message) {
        message = detail.message
      }
    } catch {
      // the body was not JSON; keep the generic message
    }
    throw new Error(message)
  }
  return response.json()
}

// { chunks: 3204, sources: [...], documents: [{ source, source_type: 'pdf' | 'url' }] }
export function getStats() {
  return request('/stats')
}

// Sends a PDF file. The backend answers at once with { job_id } and processes the file in the background.
// Do not set Content-Type here: the browser adds the right one (with a boundary) for FormData.
export function uploadPdf(file) {
  const form = new FormData()
  form.append('file', file)
  return request('/upload', { method: 'POST', body: form })
}

// Progress of a background upload:
// { status: 'queued' | 'running' | 'done' | 'failed', progress: { stage, chunks_done, chunks_total }, result, error }
export function getUploadJob(jobId) {
  return request(`/upload/${encodeURIComponent(jobId)}`)
}

// Removes one document (all of its chunks) from the backend.
// encodeURIComponent makes sure characters like ? & # in a web address do not break the request.
export function deleteDocument(source) {
  return request(`/documents?source=${encodeURIComponent(source)}`, { method: 'DELETE' })
}

// Downloads the page, splits it into chunks and stores it. Takes a few seconds.
// Returns { ingested: [url], failed: [{ url, reason }], chunks: 263 }
export function ingestUrl(url) {
  return request('/ingest', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ urls: [url] }),
  })
}
