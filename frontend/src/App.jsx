import { useState } from 'react'
import './App.css'

// Example questions shown on the empty screen. Clicking one fills the message box.
const EXAMPLES = [
  'What is this document about?',
  'Summarize the key points',
  'Explain it in simple words',
]

function App() {
  // "messages" is the list of chat bubbles; "draft" is the text typed in the message box.
  const [messages, setMessages] = useState([])
  const [draft, setDraft] = useState('')

  function send() {
    const text = draft.trim()
    if (!text) return
    setMessages([
      ...messages,
      { role: 'user', text },
      // Placeholder: the real answer will come from the backend in a later step.
      { role: 'assistant', text: '(The backend is not connected yet. That comes in a later step.)' },
    ])
    setDraft('')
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
          <button className="btn primary">＋ Upload PDF</button>
          <button className="btn">🔗 Add URL</button>
        </div>

        <div>
          <h2 className="section-title">Documents</h2>
          <div className="empty-docs">No documents yet. Upload a PDF or add a URL to get started.</div>
        </div>
      </aside>

      <main className="chat">
        <header className="chat-header">Chat</header>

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
                <div key={index} className={`bubble ${message.role}`}>
                  {message.text}
                </div>
              ))
            )}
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
            <button className="send" onClick={send} disabled={!draft.trim()} aria-label="Send">
              ↑
            </button>
          </div>
        </div>
      </main>
    </div>
  )
}

export default App
