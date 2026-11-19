
import { useState, useEffect, useCallback, useRef } from 'react'
import {
  registerUser, createConversation, listConversations,
  getMessages, getThreadState, deleteConversation,
  renameConversation, cancelGeneration, streamChat,
} from '../api/client'

const USER_ID_KEY = 'juet_user_id'

function generateUserId() {
  if (globalThis.crypto?.randomUUID) {
    return globalThis.crypto.randomUUID()
  }

  return `${Date.now()}-${Math.random().toString(36).slice(2)}`
}

function getOrCreateUserId() {
  let id = localStorage.getItem(USER_ID_KEY)

  if (!id) {
    id = generateUserId()
    localStorage.setItem(USER_ID_KEY, id)
  }

  return id
}

export function useChat() {
  const [userId] = useState(getOrCreateUserId)
  const [conversations, setConversations] = useState([])
  const [activeThreadId, setActiveThreadId] = useState(null)
  const [messages, setMessages] = useState([])
  const [isStreaming, setIsStreaming] = useState(false)
  const [streamingText, setStreamingText] = useState('')
  const [sources, setSources] = useState([])
  const [error, setError] = useState(null)
  const [isLoading, setIsLoading] = useState(true)
  const [semester, setSemester] = useState('')
  const [audience, setAudience] = useState('')
  const cancelRef = useRef(null)

  // Initialize: register user and load conversations
  useEffect(() => {
    async function init() {
      try {
        await registerUser(userId)
        const result = await listConversations(userId)
        const convos = result.conversations || []
        setConversations(convos)

        if (convos.length > 0) {
          await loadConversation(convos[0].thread_id)
        } else {
          await startNewConversation()
        }
      } catch (err) {
        setError('Cannot connect to JUET API. Backend running hai?')
      } finally {
        setIsLoading(false)
      }
    }

    init()
  }, [userId])

  const refreshConversations = useCallback(async () => {
    const result = await listConversations(userId)
    setConversations(result.conversations || [])
  }, [userId])

  const loadConversation = useCallback(async (threadId) => {
    setActiveThreadId(threadId)
    setStreamingText('')
    setSources([])
    setError(null)

    const result = await getMessages(userId, threadId)
    setMessages(result.messages || [])
  }, [userId])

  const startNewConversation = useCallback(async () => {
    const convo = await createConversation(userId)
    setActiveThreadId(convo.thread_id)
    setMessages([])
    setStreamingText('')
    setSources([])
    setError(null)

    await refreshConversations()
    return convo.thread_id
  }, [userId, refreshConversations])

  const deleteConvo = useCallback(async (threadId) => {
    await deleteConversation(userId, threadId)

    if (threadId === activeThreadId) {
      await startNewConversation()
    } else {
      await refreshConversations()
    }
  }, [userId, activeThreadId, startNewConversation, refreshConversations])

  const renameConvo = useCallback(async (threadId, title) => {
    await renameConversation(userId, threadId, title)
    await refreshConversations()
  }, [userId, refreshConversations])

  const sendMessage = useCallback(async (question) => {
    if (!question.trim() || isStreaming) return
    if (!activeThreadId) return

    // Optimistic: add user message immediately
    setMessages((prev) => [...prev, { role: 'user', content: question }])
    setIsStreaming(true)
    setStreamingText('')
    setSources([])
    setError(null)

    const cancel = streamChat(
      { question, userId, threadId: activeThreadId, semester, audience },
      (token) => setStreamingText((prev) => prev + token),
      (srcs) => setSources(srcs),
      async () => {
        // Done — reload messages from server for persistence
        setIsStreaming(false)
        const result = await getMessages(userId, activeThreadId)
        setMessages(result.messages || [])
        setStreamingText('')
        await refreshConversations()
      },
      (errMsg) => {
        setIsStreaming(false)
        setStreamingText('')
        setError(errMsg)
      },
    )

    cancelRef.current = cancel
  }, [userId, activeThreadId, isStreaming, semester, audience, refreshConversations])

  const cancelStream = useCallback(async () => {
    if (cancelRef.current) cancelRef.current()
    await cancelGeneration(userId, activeThreadId)
    setIsStreaming(false)
    setStreamingText('')
  }, [userId, activeThreadId])

  return {
    userId,
    conversations,
    activeThreadId,
    messages,
    isStreaming,
    streamingText,
    sources,
    error,
    isLoading,
    semester,
    setSemester,
    audience,
    setAudience,
    loadConversation,
    startNewConversation,
    deleteConvo,
    renameConvo,
    sendMessage,
    cancelStream,
    setError,
  }
}
