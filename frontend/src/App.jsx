import { useEffect, useRef, useState } from 'react'
import './App.css'
import Answer from './Answer'
import useAccess from './useAccess'
import { deleteDocument, getStats, getUploadJob, ingestUrl, streamChat, uploadPdf } from './api'

// Must match the backend limit (MAX_UPLOAD_BYTES = 10 MB). The backend checks too; this just answers faster.
const MAX_UPLOAD_MB = 10

// What to show for each step the backend reports while it processes a PDF.
const STAGE_LABELS = {
  queued: 'Waiting in line...',
  checking: 'Checking the file...',
  extracting: 'Reading the PDF...',
  chunking: 'Splitting into pieces...',
  storing: 'Saving',
  finalizing: 'Finishing...',
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

// Example questions shown on the empty screen. Clicking one fills the message box.
const EXAMPLES = [
  'What is this document about?',
  'Summarize the key points',
  'Explain it in simple words',
]

function App() {
  // The access key: whether upload / add URL / delete are locked, and the unlock window.
  const access = useAccess()
  const refreshAccess = access.refresh

  // "messages" is the list of chat bubbles; "draft" is the text typed in the message box.
  const [messages, setMessages] = useState([])
  const [draft, setDraft] = useState('')
  // Documents stored in the backend, and whether we can reach it: 'loading' | 'online' | 'offline'.
  const [documents, setDocuments] = useState([])
  const [connection, setConnection] = useState('loading')

  // "Add URL" form: whether it is open, what is typed, whether a request is running, and any error.
  const [urlFormOpen, setUrlFormOpen] = useState(false)
  const [urlDraft, setUrlDraft] = useState('')
  const [urlBusy, setUrlBusy] = useState(false)
  const [urlError, setUrlError] = useState('')

  // PDF upload: "upload" is null when idle, otherwise { filename, label, percent } (percent is null while unknown).
  const fileInput = useRef(null)
  const [upload, setUpload] = useState(null)
  const [uploadError, setUploadError] = useState('')
  const [uploadNote, setUploadNote] = useState('')

  async function onFileChosen(event) {
    const file = event.target.files[0]
    // Reset the input so choosing the same file again later still triggers this function.
    event.target.value = ''
    if (!file) return

    setUploadError('')
    setUploadNote('')
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setUploadError('Please choose a PDF file.')
      return
    }
    if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
      setUploadError(`This file is larger than the ${MAX_UPLOAD_MB} MB limit.`)
      return
    }

    setUpload({ filename: file.name, label: 'Uploading...', percent: null })
    try {
      const { job_id: jobId } = await uploadPdf(file)
      // Ask the backend how it is going once per second until it says done or failed.
      let job
      do {
        await sleep(1000)
        job = await getUploadJob(jobId)
        const { stage, chunks_done: done, chunks_total: total } = job.progress
        const label = stage === 'storing' && total > 0
          ? `Saving ${done} / ${total}`
          : STAGE_LABELS[stage] || 'Working...'
        setUpload({ filename: file.name, label, percent: stage === 'storing' && total > 0 ? (done / total) * 100 : null })
      } while (job.status === 'queued' || job.status === 'running')

      if (job.status === 'failed') throw new Error(job.error || 'Upload failed.')
      if (job.result && job.result.skipped) {
        setUploadNote('This exact file was already added, so nothing changed.')
      }
      loadDocuments()
    } catch (error) {
      access.handleAuthError(error)
      setUploadError(error.message)
    } finally {
      setUpload(null)
    }
  }

  // Delete flow: "pendingDelete" is the document the confirmation window is asking about ('' = window closed);
  // "deletingSource" is the document being deleted right now.
  const [pendingDelete, setPendingDelete] = useState('')
  const [deletingSource, setDeletingSource] = useState('')
  const [deleteError, setDeleteError] = useState('')

  async function confirmDelete() {
    const source = pendingDelete
    setDeletingSource(source)
    setDeleteError('')
    try {
      await deleteDocument(source)
      setPendingDelete('')
      loadDocuments()
    } catch (error) {
      access.handleAuthError(error)
      setPendingDelete('')
      setDeleteError(error.message)
    } finally {
      setDeletingSource('')
    }
  }

  // Pressing Escape closes the confirmation window (unless a delete is already running).
  useEffect(() => {
    if (!pendingDelete) return undefined
    function onEscape(event) {
      if (event.key === 'Escape' && !deletingSource) setPendingDelete('')
    }
    window.addEventListener('keydown', onEscape)
    return () => window.removeEventListener('keydown', onEscape)
  }, [pendingDelete, deletingSource])

  function closeUrlForm() {
    setUrlFormOpen(false)
    setUrlDraft('')
    setUrlError('')
  }

  async function addUrl(event) {
    event.preventDefault()
    const url = urlDraft.trim()
    if (!/^https?:\/\//i.test(url)) {
      setUrlError('The address must start with http:// or https://')
      return
    }
    setUrlBusy(true)
    setUrlError('')
    try {
      await ingestUrl(url)
      closeUrlForm()
      loadDocuments()
    } catch (error) {
      access.handleAuthError(error)
      setUrlError(error.message)
    } finally {
      setUrlBusy(false)
    }
  }

  function showStats(stats) {
    setDocuments(stats.documents)
    setConnection('online')
  }

  function showOffline() {
    setConnection('offline')
  }

  // Used by the "Retry" button.
  function loadDocuments() {
    setConnection('loading')
    getStats().then(showStats).catch(showOffline)
  }

  // Runs once when the page opens.
  useEffect(() => {
    getStats().then(showStats).catch(showOffline)
    refreshAccess()
  }, [refreshAccess])

  // Chat: "answering" is true from sending a question until its answer is complete.
  const [answering, setAnswering] = useState(false)
  // Identifies the conversation, so the backend can remember earlier questions. "New chat" makes a fresh one.
  const [sessionId, setSessionId] = useState(() => crypto.randomUUID())
  const bottomRef = useRef(null)
  // The controller that can cancel the answer being received (used by the Stop button).
  const abortRef = useRef(null)
  // Counts conversations, so a late reply from an old conversation can never write into a new one.
  const chatNumber = useRef(0)

  // Keep the newest text in view while the answer grows.
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ block: 'end' })
  }, [messages])

  // Changes the last message (the answer being written) without touching the others.
  function updateLastMessage(change) {
    setMessages((current) => {
      if (current.length === 0) return current
      const last = current[current.length - 1]
      return [...current.slice(0, -1), { ...last, ...change(last) }]
    })
  }

  async function send() {
    const text = draft.trim()
    if (!text || answering) return
    const myChat = chatNumber.current
    const controller = new AbortController()
    abortRef.current = controller
    // Only touches the screen if the user has not started a new chat in the meantime.
    const update = (change) => {
      if (chatNumber.current === myChat) updateLastMessage(change)
    }

    setMessages((current) => [
      ...current,
      { role: 'user', text },
      { role: 'assistant', text: '', pending: true },
    ])
    setDraft('')
    setAnswering(true)
    try {
      // Every piece that arrives is added to the end of the answer bubble.
      const result = await streamChat(sessionId, text, (piece) =>
        update((last) => ({ text: last.text + piece })), controller.signal,
      )
      // The final text from the backend replaces the pieces, so it is always exactly right.
      update(() => ({ text: result.answer, citations: result.citations, pending: false }))
    } catch (error) {
      if (error.name === 'AbortError') {
        // The user pressed Stop: keep what was written so far.
        update(() => ({ pending: false, stopped: true }))
      } else {
        update(() => ({ text: error.message, pending: false, failed: true }))
      }
    } finally {
      if (chatNumber.current === myChat) setAnswering(false)
    }
  }

  function stop() {
    abortRef.current?.abort()
  }

  function newChat() {
    abortRef.current?.abort() // cancel an answer that is still arriving
    chatNumber.current += 1
    setMessages([])
    setDraft('')
    setAnswering(false)
    setSessionId(crypto.randomUUID())
  }

  function onKeyDown(event) {
    // Enter sends the message; Shift+Enter makes a new line.
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      send()
    }
  }

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-logo">R</div>
          <div>
            <div className="brand-name">Advanced RAG</div>
            <div className="brand-tag">Ask your documents</div>
          </div>
        </div>

        <div className="actions">
          {/* The real file picker is hidden; the button below opens it. */}
          <input ref={fileInput} type="file" accept=".pdf,application/pdf" hidden onChange={onFileChosen} />
          <button
            className="btn primary"
            onClick={() => fileInput.current.click()}
            disabled={upload !== null || access.locked}
            title={access.locked ? 'Unlock to upload' : undefined}
          >
            ＋ Upload PDF
          </button>
          <button
            className="btn"
            onClick={() => setUrlFormOpen(!urlFormOpen)}
            disabled={access.locked}
            title={access.locked ? 'Unlock to add a web page' : undefined}
          >
            🔗 Add URL
          </button>
        </div>

        {access.notice && access.locked && <div className="form-error">{access.notice}</div>}
        {access.locked && (
          <div className="access-box">
            <span>🔒 View-only. Uploading, adding pages and deleting need an access key.</span>
            <button className="link" onClick={access.openDialog}>Unlock</button>
          </div>
        )}
        {access.unlocked && (
          <div className="access-box unlocked">
            {access.isGuest ? (
              <span>
                🔓 Guest access for {access.guestName}, until{' '}
                {access.guestUntil.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })}.
                Deleting is for the owner only.
              </span>
            ) : (
              <span>🔓 All features unlocked</span>
            )}
            <button className="link" onClick={access.lock}>Lock</button>
          </div>
        )}

        {upload && (
          <div className="upload-progress">
            <div className="upload-name" title={upload.filename}>{upload.filename}</div>
            <div className="bar">
              <div
                className={`bar-fill ${upload.percent === null ? 'unknown' : ''}`}
                style={upload.percent === null ? undefined : { width: `${upload.percent}%` }}
              />
            </div>
            <div className="upload-label">{upload.label}</div>
          </div>
        )}
        {uploadError && <div className="form-error">{uploadError}</div>}
        {uploadNote && <div className="form-note">{uploadNote}</div>}

        {urlFormOpen && (
          <form className="url-form" onSubmit={addUrl}>
            <input
              type="url"
              autoFocus
              value={urlDraft}
              placeholder="https://example.com/article"
              onChange={(event) => setUrlDraft(event.target.value)}
              disabled={urlBusy}
            />
            {urlError && <div className="form-error">{urlError}</div>}
            <div className="form-buttons">
              <button type="submit" className="btn primary" disabled={urlBusy || !urlDraft.trim()}>
                {urlBusy ? 'Adding... (can take 30s)' : 'Add'}
              </button>
              <button type="button" className="btn" onClick={closeUrlForm} disabled={urlBusy}>
                Cancel
              </button>
            </div>
          </form>
        )}

        <div>
          <h2 className="section-title">Documents ({documents.length})</h2>
          {documents.length === 0 ? (
            <div className="empty-docs">
              {connection === 'offline'
                ? 'Cannot reach the backend. Is it running?'
                : 'No documents yet. Upload a PDF or add a URL to get started.'}
            </div>
          ) : (
            <ul className="doc-list">
              {documents.map((doc) => (
                <li key={doc.source} className="doc" title={doc.source}>
                  <span className="doc-icon">{doc.source_type === 'pdf' ? '📄' : '🔗'}</span>
                  <span className="doc-name">{doc.source}</span>
                  {access.canDelete && <button
                    className="doc-delete"
                    onClick={() => setPendingDelete(doc.source)}
                    aria-label={`Remove ${doc.source}`}
                    title="Remove this document"
                  >
                    ✕
                  </button>}
                </li>
              ))}
            </ul>
          )}
          {deleteError && <div className="form-error">{deleteError}</div>}
        </div>

        <div className={`status ${connection}`}>
          <span className="dot" />
          {connection === 'online' && 'Backend connected'}
          {connection === 'offline' && (
            <>
              Backend offline <button className="link" onClick={loadDocuments}>Retry</button>
            </>
          )}
          {connection === 'loading' && 'Connecting...'}
        </div>
      </aside>

      <main className="chat">
        <header className="chat-header">
          <span>Chat</span>
          <button className="btn small" onClick={newChat} disabled={messages.length === 0}>
            ＋ New chat
          </button>
        </header>

        <div className="messages">
          <div className="messages-inner">
            {messages.length === 0 ? (
              <div className="welcome">
                <h1>What would you like to know?</h1>
                <p>Answers come only from the documents you add, with the source for every claim.</p>
                <div className="chips">
                  {EXAMPLES.map((example) => (
                    <button key={example} className="chip" onClick={() => setDraft(example)}>
                      {example}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((message, index) => (
                <div key={index} className={`bubble ${message.role} ${message.failed ? 'failed' : ''}`}>
                  {message.pending && message.text === '' ? (
                    <span className="thinking">Thinking<span className="dots" /></span>
                  ) : message.role === 'assistant' && !message.failed ? (
                    <>
                      <Answer message={message} />
                      {message.stopped && <div className="stopped-note">Answer stopped</div>}
                    </>
                  ) : (
                    message.text
                  )}
                </div>
              ))
            )}
            <div ref={bottomRef} />
          </div>
        </div>

        <div className="composer">
          <div className="composer-inner">
            <textarea
              rows={1}
              value={draft}
              placeholder="Ask a question about your documents..."
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={onKeyDown}
            />
            {answering ? (
              <button className="send stop" onClick={stop} aria-label="Stop" title="Stop answering">
                ■
              </button>
            ) : (
              <button className="send" onClick={send} disabled={!draft.trim()} aria-label="Send">
                ↑
              </button>
            )}
          </div>
        </div>
      </main>

      {access.dialogOpen && (
        <div className="modal-backdrop" onClick={access.closeDialog}>
          {/* stopPropagation: clicking inside the window must not count as clicking the dark background */}
          <form
            className="modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="unlock-title"
            onClick={(event) => event.stopPropagation()}
            onSubmit={access.submit}
          >
            <h3 id="unlock-title">Unlock all features</h3>
            <p>Enter the access key to upload documents, add web pages and delete documents.</p>
            <input
              className="modal-input"
              type="password"
              autoFocus
              autoComplete="off"
              value={access.keyDraft}
              placeholder="Access key"
              onChange={(event) => access.setKeyDraft(event.target.value)}
              disabled={access.busy}
            />
            {access.error && <div className="form-error">{access.error}</div>}
            <div className="modal-buttons">
              <button type="button" className="btn" onClick={access.closeDialog} disabled={access.busy}>
                Cancel
              </button>
              <button type="submit" className="btn primary" disabled={access.busy || !access.keyDraft.trim()}>
                {access.busy ? 'Checking...' : 'Unlock'}
              </button>
            </div>
          </form>
        </div>
      )}

      {pendingDelete && (
        <div
          className="modal-backdrop"
          onClick={() => !deletingSource && setPendingDelete('')}
        >
          {/* stopPropagation: clicking inside the window must not count as clicking the dark background */}
          <div
            className="modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="delete-title"
            onClick={(event) => event.stopPropagation()}
          >
            <h3 id="delete-title">Remove this document?</h3>
            <p>Its content will no longer be used to answer questions. This cannot be undone.</p>
            <div className="modal-source">{pendingDelete}</div>
            <div className="modal-buttons">
              <button className="btn" onClick={() => setPendingDelete('')} disabled={deletingSource !== ''}>
                Cancel
              </button>
              <button className="btn danger" onClick={confirmDelete} disabled={deletingSource !== ''} autoFocus>
                {deletingSource ? 'Removing...' : 'Remove'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
