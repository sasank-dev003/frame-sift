import { useState, useCallback } from "react"
import { Search, X, RefreshCw } from "lucide-react"

interface SearchBarProps {
  value: string
  onChange: (v: string) => void
}

export function SearchBar({ value, onChange }: SearchBarProps) {
  const [local, setLocal] = useState(value)

  const handleSubmit = useCallback((e: React.FormEvent) => {
    e.preventDefault()
    onChange(local)
  }, [local, onChange])

  return (
    <form onSubmit={handleSubmit} className="relative">
      <div className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-500">
        <Search className="w-4 h-4" />
      </div>
      <input
        type="text"
        placeholder="e.g. golden hour sunset silhouette, sharp focus"
        value={local}
        onChange={(e) => setLocal(e.target.value)}
        className="w-full pl-9 pr-3 py-2 bg-gray-900 border border-gray-600 rounded text-sm text-gray-200 focus:outline-none focus:border-blue-500 focus:ring-1 focus:ring-blue-500"
      />
      {local && (
        <button
          type="button"
          onClick={() => {
            setLocal("")
            onChange("")
          }}
          className="absolute right-3 top-1/2 -translate-y-1/2 text-gray-500 hover:text-white"
        >
          <X className="w-4 h-4" />
        </button>
      )}
      <button
        type="submit"
        className="absolute right-3 top-1/2 -translate-y-1/2 opacity-0"
        aria-label="Submit"
      >
        <RefreshCw className="w-4 h-4" />
      </button>
    </form>
  )
}
