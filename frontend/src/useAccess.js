import { useCallback, useState } from 'react'
import { checkAccess, getAccessKey, setAccessKey } from './api'

// Everything about the access key in one place: is the app locked, the unlock window, remembering the key.
export default function useAccess() {
  // null until the backend has answered, then { key_required, unlocked }.
  const [state, setState] = useState(null)
  const [dialogOpen, setDialogOpen] = useState(false)
  const [keyDraft, setKeyDraft] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  // Asks the backend about the key saved in this browser.
  // useCallback keeps the same function between renders, so it can safely be used in an effect.
  const refresh = useCallback(() => {
    checkAccess(getAccessKey())
      .then((result) => {
        // A saved key that is no longer right (the owner changed it) is forgotten.
        if (result.key_required && !result.unlocked) setAccessKey('')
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
        setDialogOpen(false)
      } else {
        setError('That key is not correct.')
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

  // Call this with any error from a protected action: a 403 means the saved key stopped working.
  function handleAuthError(failure) {
    if (failure.status === 403) {
      setAccessKey('')
      refresh()
    }
  }

  const required = state !== null && state.key_required
  return {
    required,
    locked: required && !state.unlocked,
    unlocked: required && state.unlocked,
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
