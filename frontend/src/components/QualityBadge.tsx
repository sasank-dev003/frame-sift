export function QualityBadge({ score, isBlurry }: { score: number; isBlurry: boolean }) {
  const getColor = () => {
    if (isBlurry) return "text-red-400 border-red-900/30 bg-red-900/20"
    if (score >= 70) return "text-green-400 border-green-900/30 bg-green-900/20"
    if (score >= 40) return "text-yellow-400 border-yellow-900/30 bg-yellow-900/20"
    return "text-red-400 border-red-900/30 bg-red-900/20"
  }

  return (
    <span className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${getColor()}`}>
      {isBlurry ? "BLURRY" : `Q ${Math.round(score)}`}
    </span>
  )
}
