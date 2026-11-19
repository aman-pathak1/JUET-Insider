
// API Client — JUET Chatbot Backend

const BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

// UUID fallback for HTTP environments where crypto.randomUUID is unavailable
function generateRequestId() {
  if (globalThis.crypto?.randomUUID) {
    return globalThis.crypto.randomUUID()
  }

  return `${Date.now()}-${Math.random().toString(36).slice(2)}`
}

async function request(method, path, body = null) {
  const opts = {
    method,
    headers: { 'Content-Type': 'application/json' },
  }

  if (body) opts.body = JSON.stringify(body)

  const res = await fetch(`${BASE_URL}${path}`, opts)

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail || 'API Error')
  }

  if (res.status === 204 || res.headers.get('content-length') === '0') return {}

  return res.json()
}

// ---- User ----
export const registerUser = (userId) =>
  request('POST', '/users/anonymous', { user_id: userId })

// ---- Conversations ----
export const createConversation = (userId, title = 'New chat') =>
  request('POST', '/conversations', { user_id: userId, title })

export const listConversations = (userId) =>
  request('GET', `/users/${userId}/conversations`)

export const getMessages = (userId, threadId) =>
  request('GET', `/users/${userId}/conversations/${threadId}`)

export const getThreadState = (userId, threadId) =>
  request('GET', `/users/${userId}/conversations/${threadId}/state`)

export const deleteConversation = (userId, threadId) =>
  request('DELETE', `/users/${userId}/conversations/${threadId}`)

export const renameConversation = (userId, threadId, title) =>
  request('PATCH', `/users/${userId}/conversations/${threadId}`, {
    user_id: userId,
    title,
  })

// ---- Memory ----
export const getUserMemory = (userId) =>
  request('GET', `/users/${userId}/memory`)

export const deleteUserMemory = (userId, key = null) => {
  const qs = key ? `?key=${encodeURIComponent(key)}` : ''
  return request('DELETE', `/users/${userId}/memory${qs}`)
}

// ---- Chat Cancel ----
export const cancelGeneration = (userId, threadId) =>
  request('POST', '/chat/cancel', { user_id: userId, thread_id: threadId })

// ---- SSE Streaming ----
export function streamChat(
  { question, userId, threadId, semester, audience },
  onToken,
  onSources,
  onDone,
  onError
) {
  const body = JSON.stringify({
    question,
    user_id: userId,
    thread_id: threadId,
    request_id: generateRequestId(),
    semester: semester || null,
    audience: audience || null,
  })

  const ctrl = new AbortController()

  fetch(`${BASE_URL}/chat/stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
      'Cache-Control': 'no-cache',
    },
    body,
    signal: ctrl.signal,
  })
    .then(async (res) => {
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }))
        onError(err.detail || 'Stream failed')
        return
      }

      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop()

        for (const line of lines) {
          if (!line.startsWith('data:')) continue

          try {
            const event = JSON.parse(line.slice(5).trim())

            if (event.event === 'token') onToken(event.token || '')
            else if (event.event === 'sources') onSources(event.sources || [])
            else if (event.event === 'done') onDone()
            else if (event.event === 'error') onError(event.message || 'Error')
            else if (event.event === 'cancelled') onDone()
          } catch {}
        }
      }
    })
    .catch((err) => {
      if (err.name !== 'AbortError') onError(err.message)
    })

  return () => ctrl.abort()
}
