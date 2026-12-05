import { Flag, X, CheckCheck, Image as ImageIcon, ExternalLink } from "lucide-react"
import { thumbnailUrl, fullImageUrl } from "../api/client"
import type { PhotoRecord } from "../api/client"

interface PhotoGridItem {
  photo: PhotoRecord | null
  hit?: { similarity: number; final_score: number; match_explanation: string } | null
}

interface PhotoGridProps {
  photos: PhotoGridItem[]
  onCull: (photo: PhotoRecord, status: "keep" | "reject" | "unreviewed") => void
  onSelect: (photo: PhotoRecord | null) => void
  loading?: boolean
  burstMode?: boolean
  showBestBadge?: boolean
}

export function PhotoGrid({
  photos,
  onCull,
  onSelect,
  loading = false,
  burstMode = false,
  showBestBadge = false,
}: PhotoGridProps) {
  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center py-10 text-gray-500 text-sm">
        Loading…
      </div>
    )
  }

  const items = photos.filter((p) => p.photo !== null)

  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-3">
      {items.map(({ photo, hit }) => {
        if (!photo) return null
        return (
          <PhotoCard
            key={photo.id}
            photo={photo}
            hit={hit}
            onCull={onCull}
            onSelect={onSelect}
            burstMode={burstMode}
            showBestBadge={showBestBadge}
          />
        )
      })}
    </div>
  )
}

function PhotoCard({
  photo,
  hit,
  onCull,
  onSelect,
  burstMode,
  showBestBadge,
}: PhotoGridItem & {
  onCull: (photo: PhotoRecord, status: "keep" | "reject" | "unreviewed") => void
  onSelect: (photo: PhotoRecord | null) => void
  burstMode?: boolean
  showBestBadge?: boolean
}) {
  const statusColor: Record<string, string> = {
    unreviewed: "border-transparent",
    keep: "border-green-500/50 bg-green-900/20",
    reject: "border-red-500/50 bg-red-900/20",
  }

  return (
    <div
      className={`relative group rounded overflow-hidden border ${statusColor[photo.cull_status]} bg-gray-800/50`}
      onClick={() => onSelect(photo)}
    >
      <img
        src={thumbnailUrl(photo.id)}
        alt={photo.file_name}
        className="w-full h-40 object-cover"
        loading="lazy"
      />
      <div className="absolute inset-0 bg-black/20 opacity-0 group-hover:opacity-60 transition-opacity flex items-center justify-center">
        <ExternalLink className="w-5 h-5 text-white" />
      </div>

      {showBestBadge && photo.is_burst_best && (
        <div className="absolute top-2 left-2 bg-green-600 text-white text-[10px] px-1.5 py-0.5 rounded">
          Best pick
        </div>
      )}

      {photo.is_blurry && (
        <div className="absolute top-2 right-2 bg-red-900/80 border border-red-500 text-red-200 text-[10px] px-1.5 py-0.5 rounded">
          Blurry
        </div>
      )}

      <div className="p-2">
        <div className="flex items-center justify-between mb-1">
          <span className="text-[10px] truncate text-gray-300" title={photo.file_name}>
            {photo.file_name}
          </span>
          {burstMode && (
            <div className="flex gap-1">
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  onCull(photo, "keep")
                }}
                className="w-6 h-6 rounded bg-green-900/50 text-green-300 hover:text-white flex items-center justify-center text-[10px]"
                title="Keep"
              >
                <CheckCheck className="w-3 h-3" />
              </button>
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  onCull(photo, "reject")
                }}
                className="w-6 h-6 rounded bg-red-900/50 text-red-300 hover:text-white flex items-center justify-center text-[10px]"
                title="Reject"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          )}
        </div>
        {hit && (
          <div className="text-[10px] text-gray-500 truncate" title={hit.match_explanation}>
            {hit.match_explanation}
          </div>
        )}
        {!hit && (
          <div className="flex items-center justify-between text-[10px] text-gray-500">
            <span>Q {Math.round(photo.quality.composite_score)}</span>
            <span>{photo.cull_status[0].toUpperCase()}</span>
          </div>
        )}
      </div>
    </div>
  )
}
