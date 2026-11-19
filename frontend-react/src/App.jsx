import { useState } from 'react'
import { useChat } from './hooks/useChat'
import Sidebar from './components/Sidebar'
import ChatWindow from './components/ChatWindow'

function LoadingScreen() {
  return (
    <div className="flex items-center justify-center h-screen bg-gray-50">
      <div className="text-center">
        <div className="w-14 h-14 rounded-2xl bg-juet-primary flex items-center justify-center mx-auto mb-4 shadow-lg">
          <span className="text-white text-2xl font-bold">J</span>
        </div>
        <p className="text-gray-600 text-sm">JUET Assistant starting...</p>
        <div className="flex justify-center gap-1 mt-3">
          <span className="typing-dot" />
          <span className="typing-dot" />
          <span className="typing-dot" />
        </div>
      </div>
    </div>
  )
}

function ErrorScreen({ message }) {
  return (
    <div className="flex items-center justify-center h-screen bg-gray-50">
      <div className="text-center max-w-md px-6">
        <div className="text-5xl mb-4">⚠️</div>
        <h2 className="text-lg font-semibold text-gray-800 mb-2">Connection Failed</h2>
        <p className="text-gray-500 text-sm mb-4">{message}</p>
        <div className="bg-gray-900 text-green-400 rounded-xl px-4 py-3 text-xs text-left font-mono">
          <p className="text-gray-400 mb-1"># Terminal 1 — Backend start karo:</p>
          <p>.venv\Scripts\python.exe -m uvicorn api.main:app --reload</p>
        </div>
        <button
          onClick={() => window.location.reload()}
          className="mt-4 px-6 py-2 bg-juet-primary text-white rounded-lg text-sm hover:bg-blue-700 transition"
        >
          Retry
        </button>
      </div>
    </div>
  )
}

export default function App() {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const {
    conversations, activeThreadId,
    messages, isStreaming, streamingText, sources, error, isLoading,
    semester, setSemester, audience, setAudience,
    loadConversation, startNewConversation, deleteConvo, renameConvo,
    sendMessage, cancelStream, setError,
  } = useChat()

  if (isLoading) return <LoadingScreen />
  if (error && messages.length === 0 && conversations.length === 0) return <ErrorScreen message={error} />

  return (
    <div className="flex h-screen overflow-hidden bg-gray-50">
      {/* Sidebar */}
      <Sidebar
        conversations={conversations}
        activeThreadId={activeThreadId}
        onSelect={loadConversation}
        onNewChat={startNewConversation}
        onDelete={deleteConvo}
        onRename={renameConvo}
        collapsed={sidebarCollapsed}
        setCollapsed={setSidebarCollapsed}
      />

      {/* Main Chat */}
      <main className="flex-1 flex flex-col min-w-0 overflow-hidden">
        {/* Top bar */}
        <header className="flex items-center justify-between px-6 py-3 bg-white border-b border-gray-200 shrink-0">
          <div>
            <h1 className="text-base font-semibold text-gray-900">JUET Assistant</h1>
            <p className="text-xs text-gray-400">
              {isStreaming ? (
                <span className="text-blue-500 font-medium">● Generating...</span>
              ) : (
                'Ask anything about JUET Guna'
              )}
            </p>
          </div>
          <div className="flex items-center gap-2">
            {error && (
              <button
                onClick={() => setError(null)}
                className="text-xs text-red-500 hover:text-red-700 bg-red-50 px-3 py-1 rounded-full"
              >
                ✕ {error.length > 40 ? error.slice(0, 40) + '…' : error}
              </button>
            )}
            <span className="text-xs text-gray-400 bg-green-50 text-green-600 px-2 py-1 rounded-full font-medium">
              ● Online
            </span>
          </div>
        </header>

        {/* Chat */}
        <ChatWindow
          messages={messages}
          isStreaming={isStreaming}
          streamingText={streamingText}
          sources={sources}
          error={!isLoading && error && messages.length > 0 ? error : null}
          onSend={sendMessage}
          onCancel={cancelStream}
          semester={semester}
          setSemester={setSemester}
          audience={audience}
          setAudience={setAudience}
        />
      </main>
    </div>
  )
}
