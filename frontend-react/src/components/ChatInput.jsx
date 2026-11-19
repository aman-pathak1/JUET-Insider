import { Send, Square, SlidersHorizontal } from 'lucide-react'
import { useState, useRef, useEffect } from 'react'

export default function ChatInput({
  onSend, onCancel, isStreaming,
  semester, setSemester, audience, setAudience,
}) {
  const [text, setText] = useState('')
  const [showFilters, setShowFilters] = useState(false)
  const textareaRef = useRef(null)

  useEffect(() => {
    const ta = textareaRef.current
    if (!ta) return
    ta.style.height = 'auto'
    ta.style.height = Math.min(ta.scrollHeight, 160) + 'px'
  }, [text])

  const handleSend = () => {
    if (!text.trim() || isStreaming) return
    onSend(text.trim())
    setText('')
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSend() }
  }

  const hasFilter = semester || audience

  return (
    <div className="border-t border-gray-200 bg-white px-4 py-3">
      {showFilters && (
        <div className="flex gap-3 mb-3 animate-fade-in">
          <div className="flex-1">
            <label className="text-xs font-medium text-gray-500 mb-1 block">Semester</label>
            <select value={semester} onChange={(e) => setSemester(e.target.value)}
              className="w-full text-sm border border-gray-200 rounded-lg px-3 py-1.5 bg-white focus:outline-none focus:ring-2 focus:ring-juet-primary">
              <option value="">All Semesters</option>
              <option value="odd">Odd Semester</option>
              <option value="even">Even Semester</option>
            </select>
          </div>
          <div className="flex-1">
            <label className="text-xs font-medium text-gray-500 mb-1 block">Audience</label>
            <select value={audience} onChange={(e) => setAudience(e.target.value)}
              className="w-full text-sm border border-gray-200 rounded-lg px-3 py-1.5 bg-white focus:outline-none focus:ring-2 focus:ring-juet-primary">
              <option value="">Everyone</option>
              <option value="students">Students</option>
              <option value="faculty">Faculty & Staff</option>
            </select>
          </div>
        </div>
      )}

      <div className="flex items-end gap-2">
        <button
          onClick={() => setShowFilters(!showFilters)}
          title="Filter options"
          className={`p-2.5 rounded-xl border transition-colors shrink-0 ${
            showFilters || hasFilter
              ? 'bg-blue-50 border-juet-primary text-juet-primary'
              : 'border-gray-200 text-gray-400 hover:border-gray-300 hover:text-gray-600'
          }`}
        >
          <SlidersHorizontal className="w-5 h-5" />
        </button>

        <div className="flex-1 relative flex items-end bg-gray-50 border border-gray-200 rounded-2xl focus-within:border-juet-primary focus-within:ring-2 focus-within:ring-juet-primary/20 transition-all">
          <textarea
            ref={textareaRef}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="JUET ke baare mein kuch bhi poochho..."
            rows={1}
            disabled={isStreaming}
            className="flex-1 resize-none bg-transparent px-4 py-3 text-sm text-gray-900 placeholder-gray-400 outline-none max-h-40 disabled:opacity-50"
          />
        </div>

        {isStreaming ? (
          <button onClick={onCancel}
            className="p-2.5 rounded-xl bg-red-500 hover:bg-red-600 text-white transition-colors shrink-0"
            title="Stop generating">
            <Square className="w-5 h-5" />
          </button>
        ) : (
          <button onClick={handleSend} disabled={!text.trim()}
            className="p-2.5 rounded-xl bg-juet-primary hover:bg-blue-700 text-white transition-colors shrink-0 disabled:opacity-40 disabled:cursor-not-allowed"
            title="Send (Enter)">
            <Send className="w-5 h-5" />
          </button>
        )}
      </div>

      <p className="text-xs text-gray-400 text-center mt-2">
        Enter to send · Shift+Enter for new line
      </p>
    </div>
  )
}
