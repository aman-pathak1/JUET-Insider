import { useState } from 'react'
import {
  Plus, Trash2, Pencil, Check, X,
  MessageSquare, ChevronLeft, ChevronRight,
} from 'lucide-react'

function timeAgo(dateStr) {
  if (!dateStr) return ''
  const diff = Date.now() - new Date(dateStr).getTime()
  const mins = Math.floor(diff / 60000)
  if (mins < 1) return 'Just now'
  if (mins < 60) return `${mins}m ago`
  const hrs = Math.floor(mins / 60)
  if (hrs < 24) return `${hrs}h ago`
  return `${Math.floor(hrs / 24)}d ago`
}

function ConvoItem({ convo, isActive, onSelect, onDelete, onRename }) {
  const [editing, setEditing] = useState(false)
  const [title, setTitle] = useState(convo.title)

  const handleRename = async () => {
    if (title.trim() && title !== convo.title) await onRename(convo.thread_id, title.trim())
    setEditing(false)
  }

  return (
    <div
      className={`group relative flex items-center gap-2 px-3 py-2.5 rounded-xl cursor-pointer transition-all ${
        isActive ? 'bg-juet-primary text-white shadow-sm' : 'hover:bg-gray-100 text-gray-700'
      }`}
      onClick={() => !editing && onSelect(convo.thread_id)}
    >
      <MessageSquare className={`w-4 h-4 shrink-0 ${isActive ? 'text-blue-100' : 'text-gray-400'}`} />

      {editing ? (
        <div className="flex-1 flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
          <input
            autoFocus
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter') handleRename(); if (e.key === 'Escape') setEditing(false) }}
            className="flex-1 text-sm bg-white text-gray-900 rounded px-2 py-0.5 border border-blue-300 outline-none"
          />
          <button onClick={handleRename} className="text-green-600 hover:text-green-700"><Check className="w-4 h-4" /></button>
          <button onClick={() => setEditing(false)} className="text-red-500 hover:text-red-600"><X className="w-4 h-4" /></button>
        </div>
      ) : (
        <>
          <div className="flex-1 min-w-0">
            <p className="text-sm font-medium truncate">{convo.title || 'New chat'}</p>
            <p className={`text-xs truncate mt-0.5 ${isActive ? 'text-blue-200' : 'text-gray-400'}`}>
              {timeAgo(convo.updated_at)}
            </p>
          </div>
          <div className="hidden group-hover:flex items-center gap-1">
            <button
              onClick={(e) => { e.stopPropagation(); setEditing(true) }}
              className={`p-1 rounded hover:bg-black/10 transition ${isActive ? 'text-blue-100' : 'text-gray-400'}`}
            >
              <Pencil className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={(e) => { e.stopPropagation(); onDelete(convo.thread_id) }}
              className="p-1 rounded hover:bg-red-100 text-red-400 hover:text-red-600 transition"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </>
      )}
    </div>
  )
}

export default function Sidebar({
  conversations, activeThreadId, onSelect, onNewChat, onDelete, onRename, collapsed, setCollapsed,
}) {
  return (
    <aside className={`flex flex-col bg-white border-r border-gray-200 transition-all duration-300 ${collapsed ? 'w-14' : 'w-72'} shrink-0 h-full`}>
      {/* Header */}
      <div className="flex items-center justify-between px-3 py-4 border-b border-gray-100">
        {!collapsed && (
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-juet-primary flex items-center justify-center">
              <span className="text-white text-sm font-bold">J</span>
            </div>
            <div>
              <p className="text-sm font-bold text-gray-900">JUET Assistant</p>
              <p className="text-xs text-gray-400">AI Powered</p>
            </div>
          </div>
        )}
        <button onClick={() => setCollapsed(!collapsed)} className="p-1.5 rounded-lg hover:bg-gray-100 text-gray-500 transition">
          {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
        </button>
      </div>

      {/* New Chat Button */}
      <div className="px-2 py-2">
        <button
          onClick={onNewChat}
          className={`w-full flex items-center gap-2 px-3 py-2.5 rounded-xl bg-juet-primary hover:bg-blue-700 text-white text-sm font-medium transition-colors ${collapsed ? 'justify-center' : ''}`}
        >
          <Plus className="w-4 h-4 shrink-0" />
          {!collapsed && <span>New Chat</span>}
        </button>
      </div>

      {/* Conversations */}
      {!collapsed && (
        <div className="flex-1 overflow-y-auto px-2 py-1 space-y-0.5">
          {conversations.length === 0 ? (
            <p className="text-xs text-gray-400 text-center py-8">No conversations yet</p>
          ) : (
            conversations.map((convo) => (
              <ConvoItem
                key={convo.thread_id}
                convo={convo}
                isActive={convo.thread_id === activeThreadId}
                onSelect={onSelect}
                onDelete={onDelete}
                onRename={onRename}
              />
            ))
          )}
        </div>
      )}

      {!collapsed && (
        <div className="px-3 py-3 border-t border-gray-100">
          <p className="text-xs text-gray-400 text-center">JUET Guna · AI Assistant v2.0</p>
        </div>
      )}
    </aside>
  )
}
