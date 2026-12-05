import { X, CheckCheck, Maximize, RotateCcw, Image as ImageIcon } from "lucide-react"
import { fullImageUrl } from "../api/client"
import type { PhotoRecord } from "../api/client"

interface BurstCompareModalProps {
  photo: PhotoRecord
  open: boolean
  onClose: () => void
  onCull: (status: "keep" | "reject" | "unreviewed") => void
}

export function BurstCompareModal({ photo, open, onClose, onCull }: BurstCompareModalProps) {
  if (!open) return null

  return (
    <div className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-4">
      <div className="bg-gray-900 rounded-xl border border-gray-700 w-full max-w-4xl max-h-[90vh] flex flex-col overflow-hidden">
        <div className="p-4 border-b border-gray-700 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-white">{photo.file_name}</h3>
            <p className="text-xs text-gray-400">
              {photo.exif.width}×{photo.exif.height} • Q {Math.round(photo.quality.composite_score)} • {photo.cull_status}
            </p>
          </div>
          <button onClick={onClose} className="text-gray-400 hover:text-white">
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="flex-1 relative bg-black flex items-center justify-center overflow-auto p-4">
          <img
            src={fullImageUrl(photo.id)}
            alt={photo.file_name}
            className="max-w-full max-h-full object-contain"
          />
        </div>

        <div className="p-4 border-t border-gray-700 bg-gray-900/80">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-4 text-xs text-gray-400">
              <span>Sharpness: {photo.quality.laplacian_var.toFixed(0)}</span>
              <span>Shadow clip: {(photo.quality.shadow_clip_ratio * 100).toFixed(1)}%</span>
              <span>Highlight clip: {(photo.quality.highlight_clip_ratio * 100).toFixed(1)}%</span>
              <span>Contrast: {(photo.quality.rms_contrast * 100).toFixed(1)}%</span>
            </div>
            <div className="flex items-center gap-2">
              {photo.exif.camera_model && (
                <span className="text-xs text-gray-500">{photo.exif.camera_model}</span>
              )}
              {photo.exif.iso && (
                <span className="text-xs text-gray-500">ISO {photo.exif.iso}</span>
              )}
              {photo.exif.focal_length_mm && (
                <span className="text-xs text-gray-500">{photo.exif.focal_length_mm}mm</span>
              )}
              {photo.exif.aperture_f && (
                <span className="text-xs text-gray-500">f/{photo.exif.aperture_f}</span>
              )}
            </div>
          </div>
          <div className="flex gap-2">
            <button
              onClick={() => { onCull("keep"); onClose() }}
              className="flex-1 py-2 bg-green-600 hover:bg-green-500 rounded text-sm font-medium"
            >
              <CheckCheck className="w-4 h-4 mr-2" /> Keep
            </button>
            <button
              onClick={() => { onCull("reject"); onClose() }}
              className="flex-1 py-2 bg-red-600 hover:bg-red-500 rounded text-sm font-medium"
            >
              <X className="w-4 h-4 mr-2" /> Reject
            </button>
            <button
              onClick={() => { onCull("unreviewed"); onClose() }}
              className="px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded text-sm text-gray-300"
            >
              Unreviewed
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
