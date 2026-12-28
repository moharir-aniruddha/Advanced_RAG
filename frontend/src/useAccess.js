import { useCallback, useState } from 'react'
import { checkAccess, getAccessKey, setAccessKey } from './api'

// What to tell the user when the backend refuses a code. "reason" comes from /auth/check.
const REFUSALS = {
  expired: 'That code has expired. Ask the owner for a new one.',
  blocked: 'That code has been switched off by the owner.',
}

// Everything about the access key in one place: is the app locked, the unlock window, remembering the key.
export default function useAccess() {
  // null until the backend has answered, then
  // { key_required, unlocked, level ('owner' | 'guest' | 'none'), name, expires_at, reason }.
  const [state, setState] = useState(null)
  // Shown when a key saved in this browser stopped working, so the user knows why the site locked.
  const [notice, setNotice] = useState('')
  const [dialogOpen, setDialogOpen] = useState(false)
  const [keyDraft, setKeyDraft] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  // Asks the backend about the key saved in this browser.
  // useCallback keeps the same function between renders, so it can safely be used in an effect.
  const refresh = useCallback(() => {
    const saved = getAccessKey()
    checkAccess(saved)
      .then((result) => {
        // A saved key that is no longer accepted (expired, switched off, or the owner changed it) is forgotten.
        if (result.key_required && !result.unlocked) {
          setAccessKey('')
          if (saved) setNotice(REFUSALS[result.reason] || 'Your saved access key no longer works. Please unlock again.')
        }
        setState(result)
      })
      .catch(() => {
        // The backend is unreachable or blocked us; the rest of the app shows that on its own.
      })
  }, [])

  function openDialog() {
    setKeyDraft('')
    setError('')
    setDialogOpen(true)
  }

  function closeDialog() {
    if (!busy) setDialogOpen(false)
  }

  async function submit(event) {
    event.preventDefault()
    const key = keyDraft.trim()
    if (!key) return
    setBusy(true)
    setError('')
    try {
      const result = await checkAccess(key)
      if (result.unlocked) {
        setAccessKey(key)
        setState(result)
        setNotice('')
        setDialogOpen(false)
      } else {
        setError(REFUSALS[result.reason] || 'That key is not correct.')
      }
    } catch (failure) {
      setError(failure.message)
    } finally {
      setBusy(false)
    }
  }

  // "Lock" button: forget the key in this browser.
  function lock() {
    setAccessKey('')
    refresh()
  }

  // Call this with any error from a protected action: after a 403, ask the backend again.
  // refresh() forgets the saved key only if it really stopped working (a guest who tried an
  // owner-only action keeps the code).
  function handleAuthError(failure) {
    if (failure.status === 403) refresh()
  }

  const required = state !== null && state.key_required
  const unlocked = required && state.unlocked
  const isGuest = unlocked && state.level === 'guest'
  return {
    required,
    locked: required && !state.unlocked,
    unlocked,
    isGuest,
    // Without a key requirement (local development) everything is allowed, as before.
    canDelete: !required || (unlocked && !isGuest),
    guestName: isGuest ? state.name : '',
    guestUntil: isGuest ? new Date(state.expires_at * 1000) : null,
    notice,
    dialogOpen,
    keyDraft,
    setKeyDraft,
    error,
    busy,
    refresh,
    openDialog,
    closeDialog,
    submit,
    lock,
    handleAuthError,
  }
}
