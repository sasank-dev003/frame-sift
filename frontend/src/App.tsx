import { useState, useEffect, useCallback } from "react"
import {
  Search,
  Image,
  Flag,
  X,
  CheckCheck,
  Shuffle,
  LayoutGrid,
  Filter,
  Download,
  Play,
  Eye,
  ExternalLink,
} from "lucide-react"
import {
  health,
  indexFolder,
  searchPhotos,
  listBursts,
  updateCull,
  autoCull,
  exportKeepers,
  thumbnailUrl,
  fullImageUrl,
} from "./api/client"
import { SearchBar } from "./components/SearchBar"
import { PhotoGrid } from "./components/PhotoGrid"
import { BurstCompareModal } from "./components/BurstCompareModal"
import { QualityBadge } from "./components/QualityBadge"
import type { PhotoRecord, SearchHit } from "./api/client"

type View = "gallery" | "bursts"

function App() {
  const [view, setView] = useState<View>("gallery")
  const [photos, setPhotos] = useState<PhotoRecord[]>([])
  const [hits, setHits] = useState<SearchHit[]>([])
  const [bursts, setBursts] = useState<any[]>([])
  const [query, setQuery] = useState("")
  const [filters, setFilters] = useState({
    min_quality: null as number | null,
    exclude_blurry: false,
    only_burst_best: false,
    cull_filter: null as string | null,
  })
  const [loading, setLoading] = useState(false)
  const [status, setStatus] = useState("")
  const [selectedPhoto, setSelectedPhoto] = useState<PhotoRecord | null>(null)
  const [modalOpen, setModalOpen] = useState(false)
  const [healthInfo, setHealthInfo] = useState<any>(null)

  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      const res = await searchPhotos({
        query,
        top_k: 200,
        min_quality: filters.min_quality,
        exclude_blurry: filters.exclude_blurry,
        only_burst_best: filters.only_burst_best,
        cull_filter: filters.cull_filter || undefined,
        quality_boost: 0.1,
      })
      setHits(res.hits)
      setPhotos(res.hits.map((h) => h.photo))
    } finally {
      setLoading(false)
    }
  }, [query, filters])

  useEffect(() => {
    health()
      .then(setHealthInfo)
      .catch(() => {})
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  const handleIndex = async (folder: string) => {
    setLoading(true)
    try {
      const res = await indexFolder(folder)
      setStatus(`Indexed ${res.new_indexed} new photos (${res.total_found} found)`)
      await refresh()
    } catch (e: any) {
      setStatus(`Index error: ${e.message}`)
    } finally {
      setLoading(false)
    }
  }

  const handleToggleCull = async (photo: PhotoRecord, status: "keep" | "reject" | "unreviewed") => {
    try {
      await updateCull(photo.id, status)
      await refresh()
    } catch (e: any) {
      setStatus(`Cull error: ${e.message}`)
    }
  }

  const handleAutoCull = async () => {
    setLoading(true)
    try {
      const res = await autoCull()
      setStatus(`Auto-cull: ${res.kept} keep, ${res.rejected} reject across ${res.bursts} bursts`)
      await refresh()
    } catch (e: any) {
      setStatus(`Auto-cull error: ${e.message}`)
    } finally {
      setLoading(false)
    }
  }

  const handleExport = async () => {
    const dest = window.prompt("Enter export destination folder path:", "./export_keepers")
    if (!dest) return
    setLoading(true)
    try {
      const res = await exportKeepers(dest)
      setStatus(`Exported ${res.exported} keepers to ${res.destination}`)
    } catch (e: any) {
      setStatus(`Export error: ${e.message}`)
    } finally {
      setLoading(false)
    }
  }

  const activeHits = hits

  return (
    <div className="min-h-screen bg-gray-900 text-gray-100 p-4">
      <header className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-6">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 rounded bg-blue-500 flex items-center justify-center">
            <Search className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="text-xl font-semibold tracking-tight">FrameSift</h1>
            <p className="text-xs text-gray-400">
              Local semantic photo search & burst culler
            </p>
          </div>
        </div>
        <div className="flex items-center gap-3 text-xs text-gray-400">
          <div className="flex items-center gap-1">
            <div className={`w-2 h-2 rounded-full ${healthInfo?.cuda_available ? "bg-green-500" : "bg-gray-600"}`}></div>
            <span>{healthInfo?.device || "—"}</span>
          </div>
          <span>• {healthInfo?.indexed_photos ?? 0} indexed</span>
        </div>
      </header>

      {status && (
        <div className="mb-4 px-3 py-2 rounded bg-gray-800 border border-gray-700 text-sm text-gray-300">
          {status}
        </div>
      )}

      <div className="flex flex-col lg:flex-row gap-6">
        {/* Sidebar */}
        <aside className="w-full lg:w-72 flex-shrink-0">
          <div className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-gray-400 mb-2">Semantic search</label>
              <SearchBar value={query} onChange={setQuery} />
            </div>

            <div className="p-3 rounded bg-gray-800/50 border border-gray-700">
              <h3 className="text-xs font-semibold text-gray-300 mb-3 uppercase tracking-wider">Filters</h3>
              <div className="space-y-3">
                <div className="flex items-center gap-2">
                  <input
                    id="min-quality"
                    type="range"
                    min="0"
                    max="100"
                    step="5"
                    value={filters.min_quality ?? 0}
                    onChange={(e) => setFilters((f) => ({ ...f, min_quality: Number(e.target.value) || null }))}
                    className="w-full accent-blue-500"
                  />
                  <span className="text-xs text-gray-400">Min quality: {filters.min_quality ?? "none"}</span>
                </div>
                <label className="flex items-center gap-2 cursor-pointer text-sm text-gray-300 hover:text-white">
                  <input
                    type="checkbox"
                    checked={filters.exclude_blurry}
                    onChange={(e) => setFilters((f) => ({ ...f, exclude_blurry: e.target.checked }))}
                    className="rounded accent-blue-500"
                  />
                  Hide blurry
                </label>
                <label className="flex items-center gap-2 cursor-pointer text-sm text-gray-300 hover:text-white">
                  <input
                    type="checkbox"
                    checked={filters.only_burst_best}
                    onChange={(e) => setFilters((f) => ({ ...f, only_burst_best: e.target.checked }))}
                    className="rounded accent-blue-500"
                  />
                  Best of burst only
                </label>
                <div className="flex items-center gap-2">
                  <label className="text-xs text-gray-400">Cull status</label>
                  <select
                    value={filters.cull_filter ?? ""}
                    onChange={(e) =>
                      setFilters((f) => ({ ...f, cull_filter: e.target.value || null }))
                    }
                    className="bg-gray-900 border border-gray-600 text-xs rounded px-2 py-1 text-gray-300 focus:outline-none focus:border-blue-500"
                  >
                    <option value="">All</option>
                    <option value="unreviewed">Unreviewed</option>
                    <option value="keep">Keep</option>
                    <option value="reject">Reject</option>
                  </select>
                </div>
              </div>
            </div>

            <div className="p-3 rounded bg-gray-800/50 border border-gray-700">
              <h3 className="text-xs font-semibold text-gray-300 mb-3 uppercase tracking-wider">Actions</h3>
              <div className="space-y-2">
                <button
                  onClick={() => {
                    const folder = window.prompt("Enter folder path to index:", "")
                    if (folder) handleIndex(folder)
                  }}
                  className="w-full py-2 px-3 bg-gray-700 hover:bg-gray-600 text-xs rounded border border-gray-600 text-left"
                >
                  <Shuffle className="w-4 h-4 mr-2" /> Index folder
                </button>
                <button
                  onClick={handleAutoCull}
                  disabled={loading}
                  className="w-full py-2 px-3 bg-blue-600 hover:bg-blue-500 text-xs rounded disabled:opacity-50"
                >
                  <Play className="w-4 h-4 mr-2" /> Auto-cull bursts
                </button>
                <button
                  onClick={handleExport}
                  disabled={loading}
                  className="w-full py-2 px-3 bg-gray-700 hover:bg-gray-600 text-xs rounded border border-gray-600 disabled:opacity-50"
                >
                  <Download className="w-4 h-4 mr-2" /> Export keepers
                </button>
              </div>
            </div>

            <button
              onClick={() => setView("bursts")}
              className="w-full py-2 px-3 bg-gray-700 hover:bg-gray-600 text-xs rounded border border-gray-600 flex items-center justify-center gap-2"
            >
              <LayoutGrid className="w-4 h-4" /> View bursts ({bursts.length})
            </button>
          </div>
        </aside>

        {/* Main content */}
        <main className="flex-1">
          {view === "gallery" ? (
            <div>
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">Gallery</h2>
                <div className="flex items-center gap-2 text-xs text-gray-400">
                  {activeHits.length} results
                </div>
              </div>
              <PhotoGrid
                photos={photos.map((p) => {
                  const hit = activeHits.find((h) => h.photo.id === p.id)
                  return { photo: p, hit }
                })}
                onCull={handleToggleCull}
                onSelect={setSelectedPhoto}
                loading={loading}
              />
            </div>
          ) : (
            <div>
              <div className="flex items-center justify-between mb-4">
                <button
                  onClick={() => setView("gallery")}
                  className="text-xs text-blue-400 hover:text-blue-300 flex items-center gap-1"
                >
                  ← Back to gallery
                </button>
                <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">Burst clusters</h2>
              </div>
              {bursts.length === 0 ? (
                <div className="text-center py-10 text-gray-500 text-sm">No burst clusters detected.</div>
              ) : (
                <div className="space-y-4">
                  {bursts.map((b) => (
                    <div key={b.burst_id} className="rounded bg-gray-800 border border-gray-700 p-3">
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-xs font-medium text-blue-400">{b.burst_id}</span>
                        <span className="text-xs text-gray-500">{b.member_count} frames</span>
                      </div>
                      <PhotoGrid
                        photos={b.member_ids.map((id) => {
                          const p = photos.find((x) => x.id === id)
                          const hit = activeHits.find((h) => h.photo.id === id)
                          return { photo: p!, hit }
                        }).filter(Boolean)}
                        onCull={handleToggleCull}
                        onSelect={setSelectedPhoto}
                        burstMode
                        showBestBadge
                        loading={false}
                      />
                      <div className="flex gap-2 mt-3">
                        <button
                          onClick={() => {
                            const best = bursts.find((x) => x.burst_id === b.burst_id)?.best_pick_id
                            if (best) {
                              updateCull(best, "keep").then(() => refresh())
                            }
                          }}
                          className="flex-1 py-1.5 bg-green-900/30 border border-green-700/50 rounded text-xs text-green-400 hover:bg-green-900/50"
                        >
                          <CheckCheck className="w-3 h-3 mr-1" /> Mark best keep
                        </button>
                        <button
                          onClick={() => {
                            b.member_ids.forEach((id) => updateCull(id, "reject"))
                            refresh()
                          }}
                          className="flex-1 py-1.5 bg-red-900/30 border border-red-700/50 rounded text-xs text-red-400 hover:bg-red-900/50"
                        >
                          <X className="w-3 h-3 mr-1" /> Reject all
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </main>
      </div>

      {selectedPhoto && (
        <BurstCompareModal
          photo={selectedPhoto}
          open={modalOpen}
          onClose={() => setModalOpen(false)}
          onCull={(status) => {
            handleToggleCull(selectedPhoto, status)
            setModalOpen(false)
          }}
        />
      )}

      <footer className="mt-8 pt-4 border-t border-gray-800 text-xs text-gray-500">
        FrameSift — non-destructive local photo workbench. Originals are never deleted.
      </footer>
    </div>
  )
}

export default App
