import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { ImageIcon, X } from 'lucide-react'
import { api } from '../lib/api'

interface Props {
  documentId: string
  chunkId: string
  label?: string | null
  maxHeight?: number
}

export function FigureThumbnail({ documentId, chunkId, label, maxHeight = 180 }: Props) {
  const [imgUrl, setImgUrl] = useState<string | null>(null)
  const [zoomed, setZoomed] = useState(false)

  useEffect(() => {
    let cancelled = false
    let localUrl: string | null = null
    api
      .documentFigureBlobUrl(documentId, chunkId)
      .then((url) => {
        if (cancelled) {
          URL.revokeObjectURL(url)
          return
        }
        localUrl = url
        setImgUrl(url)
      })
      .catch(() => {
        /* ignore missing figure image */
      })
    return () => {
      cancelled = true
      if (localUrl) URL.revokeObjectURL(localUrl)
    }
  }, [chunkId, documentId])

  if (!imgUrl) return null
  const isFormula = Boolean(label && /^(?:式|公式|Eq\.?)/i.test(label.trim()))
  const kindLabel = isFormula ? '公式原图' : '原图'

  return (
    <>
      <div
        onClick={() => setZoomed(true)}
        title={`点击放大查看${kindLabel}`}
        style={{
          marginTop: 8,
          padding: 8,
          borderRadius: 10,
          border: '1px solid var(--border-subtle)',
          background: '#ffffff',
          display: 'inline-flex',
          flexDirection: 'column',
          alignItems: 'center',
          gap: 6,
          cursor: 'zoom-in',
          maxWidth: '100%',
        }}
      >
        <img
          src={imgUrl}
          alt={label || (isFormula ? '论文公式' : '论文插图')}
          style={{
            maxWidth: '100%',
            maxHeight,
            objectFit: 'contain',
            borderRadius: 6,
            display: 'block',
          }}
        />
        <span
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 4,
            fontSize: 11,
            color: '#475569',
            fontWeight: 500,
          }}
        >
          <ImageIcon size={12} />
          {label ? `${label}（点击放大${kindLabel}）` : `点击放大${kindLabel}`}
        </span>
      </div>

      {zoomed &&
        createPortal(
          <div
            className="modal-backdrop"
            style={{ zIndex: 9999 }}
            onMouseDown={(event) => event.target === event.currentTarget && setZoomed(false)}
          >
            <div
              style={{
                position: 'relative',
                maxWidth: '90vw',
                maxHeight: '90vh',
                background: '#ffffff',
                borderRadius: 14,
                padding: 16,
                boxShadow: '0 24px 60px rgba(0,0,0,0.35)',
                display: 'flex',
                flexDirection: 'column',
                gap: 10,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <strong style={{ color: '#0f172a', fontSize: 14 }}>{label || '原图预览'}</strong>
                <button className="small-button" onClick={() => setZoomed(false)} title="关闭">
                  <X size={14} />
                </button>
              </div>
              <img
                src={imgUrl}
                alt={label || '原图预览'}
                style={{
                  maxWidth: '86vw',
                  maxHeight: '80vh',
                  objectFit: 'contain',
                  display: 'block',
                }}
              />
            </div>
          </div>,
          document.body,
        )}
    </>
  )
}
