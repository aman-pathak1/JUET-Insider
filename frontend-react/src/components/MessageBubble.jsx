import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

function TypingDots() {
  return (
    <div className="flex items-center gap-1 px-1 py-1">
      <span className="typing-dot" />
      <span className="typing-dot" />
      <span className="typing-dot" />
    </div>
  )
}

function SourceTag({ source }) {
  return (
    <span className="inline-flex items-center gap-1 text-xs bg-blue-50 text-blue-600 border border-blue-100 rounded-full px-2 py-0.5 font-medium">
      📄 {source.section || source.document || 'Source'}
    </span>
  )
}

export default function MessageBubble({ msg, isStreaming = false, sources = [] }) {
  const isUser = msg.role === 'user'

  if (isUser) {
    return (
      <div className="flex justify-end animate-fade-in">
        <div className="msg-user">
          <p className="text-sm leading-relaxed whitespace-pre-wrap">{msg.content}</p>
        </div>
      </div>
    )
  }

  return (
    <div className="flex justify-start animate-fade-in">
      <div className="flex gap-3 max-w-[85%]">
        {/* Avatar */}
        <div className="w-7 h-7 rounded-full bg-juet-primary flex items-center justify-center text-white text-xs font-bold shrink-0 mt-1">
          J
        </div>

        <div className="flex flex-col gap-2">
          <div className="msg-assistant">
            {isStreaming && !msg.content ? (
              <TypingDots />
            ) : (
              <div className="prose-chat text-sm">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                  {msg.content || ''}
                </ReactMarkdown>
              </div>
            )}
          </div>

          {/* Sources */}
          {sources.length > 0 && !isStreaming && (
            <div className="flex flex-wrap gap-1.5 pl-1">
              {sources.slice(0, 4).map((s, i) => (
                <SourceTag key={i} source={s} />
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
