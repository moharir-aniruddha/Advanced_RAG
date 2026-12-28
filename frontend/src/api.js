// All talking to the backend happens in this file, so the address lives in one place.
// In development it is http://localhost:8000; when deployed, set VITE_API_BASE_URL (see .env.example).
const BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '')

// The access key unlocks uploading, adding web pages and deleting (and removes the chat limits).
// It is kept in this browser only (localStorage) and sent with every request in the X-Access-Key header.
const KEY_STORAGE = 'accessKey'

export function getAccessKey() {
  try {
    return localStorage.getItem(KEY_STORAGE) || ''
  } catch {
    return '' // storage can be blocked (for example in some private windows)
  }
}

export function setAccessKey(key) {
  try {
    if (key) localStorage.setItem(KEY_STORAGE, key)
    else localStorage.removeItem(KEY_STORAGE)
  } catch {
    // nothing to do: the key just will not be remembered
  }
}

// The headers that carry the key, or none when there is no key.
function keyHeader(key = getAccessKey()) {
  return key ? { 'X-Access-Key': key } : {}
}

// Turns a failed response into a readable Error.
// The backend sends errors as { detail: "..." }; show that text when it is there.
async function errorFrom(response) {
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
  const error = new Error(message)
  error.status = response.status // lets the app react to "403 = key missing or wrong"
  return error
}

async function request(path, options) {
  const response = await fetch(`${BASE_URL}${path}`, {
    ...options,
    headers: { ...options?.headers, ...keyHeader() },
  })
  if (!response.ok) throw await errorFrom(response)
  return response.json()
}

// Asks a question and receives the answer piece by piece.
// onToken(text) is called for every piece as it arrives. signal (optional) cancels the request;
// cancelling throws an AbortError. Resolves with the final result
// { answer, sources, citations, timings } once the whole answer is complete.
export async function streamChat(sessionId, query, onToken, signal) {
  const response = await fetch(`${BASE_URL}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...keyHeader() },
    body: JSON.stringify({ session_id: sessionId, query }),
    signal, // lets the caller cancel the request (Stop button)
  })
  if (!response.ok) throw await errorFrom(response)

  // The backend sends one JSON object per line. Network pieces can end in the middle of a line,
  // so we keep the unfinished part in "buffer" until the rest arrives.
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let result = null

  function handleLine(line) {
    if (!line.trim()) return
    const event = JSON.parse(line)
    if (event.type === 'token') onToken(event.text)
    else if (event.type === 'error') throw new Error(event.message)
    else if (event.type === 'done') result = event
  }

  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() // the last piece may be an unfinished line
    lines.forEach(handleLine)
  }
  handleLine(buffer)

  if (!result) throw new Error('The answer was cut off. Please try again.')
  return result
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

// Asks the backend whether a key is needed and whether the given key is right.
// Returns { key_required: boolean, unlocked: boolean }.
export async function checkAccess(key) {
  const response = await fetch(`${BASE_URL}/auth/check`, { headers: keyHeader(key) })
  if (!response.ok) throw await errorFrom(response)
  return response.json()
}
