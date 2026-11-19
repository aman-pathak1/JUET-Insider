import { useEffect, useRef } from 'react'
import MessageBubble from './MessageBubble'
import ChatInput from './ChatInput'

const WELCOME = {
  role: 'assistant',
  content: `**JUET Assistant mein aapka swagat hai! 👋**

Main JUET Guna ke baare mein aapki madad karne ke liye yahaan hoon:
- 🎓 **Admissions** — Eligibility, fees, process
- 📚 **Academics** — Courses, syllabus, exams
- 💼 **Placements** — Companies, packages, stats
- 🏠 **Campus** — Hostels, facilities, clubs
- 📅 **Academic Calendar** — Dates, holidays

Kuch bhi poochho — Hindi, Hinglish, ya English mein!`,
}

export default function ChatWindow({
  messages, isStreaming, streamingText, sources, error,
  onSend, onCancel, semester, setSemester, audience, setAudience,
}) {
  const bottomRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, streamingText])

  const displayMessages = messages.length === 0 ? [WELCOME] : messages

  return (
    <div className="flex flex-col flex-1 min-h-0">
      {/* Messages area */}
      <div className="flex-1 overflow-y-auto px-4 py-6">
        <div className="max-w-3xl mx-auto space-y-4">
          {displayMessages.map((msg, i) => (
            <MessageBubble key={i} msg={msg} />
          ))}

          {/* Streaming response */}
          {isStreaming && (
            <MessageBubble
              msg={{ role: 'assistant', content: streamingText }}
              isStreaming={!streamingText}
              sources={[]}
            />
          )}

          {/* Sources (shown after streaming completes) */}
          {!isStreaming && sources.length > 0 && messages.length > 0 && (
            <div className="flex flex-wrap gap-1.5 pl-10 animate-fade-in">
              {sources.slice(0, 5).map((s, i) => (
                <span key={i} className="text-xs bg-blue-50 text-blue-600 border border-blue-100 rounded-full px-2 py-0.5">
                  📄 {s.section || s.document || 'Source'}
                </span>
              ))}
            </div>
          )}

          {/* Error */}
          {error && (
            <div className="bg-red-50 border border-red-200 text-red-700 rounded-xl px-4 py-3 text-sm animate-fade-in">
              ⚠️ {error}
            </div>
          )}

          <div ref={bottomRef} />
        </div>
      </div>

      {/* Input */}
      <ChatInput
        onSend={onSend}
        onCancel={onCancel}
        isStreaming={isStreaming}
        semester={semester}
        setSemester={setSemester}
        audience={audience}
        setAudience={setAudience}
      />
    </div>
  )
}
