import { useEffect, useMemo, useState } from 'react'
import './App.css'

const STATUS_COLORS = {
  verified: '#22c55e',
  spoof: '#ef4444',
  neutral: '#22d3ee',
  uncertain: '#eab308'
}

function App() {
  const apiBase = useMemo(
    () => import.meta.env.VITE_API_BASE || '',
    [],
  )

  const [data, setData] = useState({
    status: 'INITIALIZING',
    motion_naturalness: 0,
    screen_rejection: 0,
    skin_similarity: 0,
    hand_presence: 0,
    hand_occlusion: 0,
    liveness_percent: 0,
    final_score: 0.0
  })
  const [backendOnline, setBackendOnline] = useState(true)

  useEffect(() => {
    let timerId

    const fetchMetrics = async () => {
      try {
        const res = await fetch(`${apiBase}/status`)
        if (!res.ok) throw new Error('Bad response')
        const json = await res.json()

        setBackendOnline(true)
        setData(json)

        // Debug logging for real-time tracking
        console.log("Motion:", json.motion_naturalness);
        console.log("Screen:", json.screen_rejection);
        console.log("Skin:", json.skin_similarity);
        console.log("Live:", json.liveness_percent);

      } catch (err) {
        setBackendOnline(false)
      }
    }

    fetchMetrics()
    // Poll every 300ms for high responsiveness
    timerId = setInterval(fetchMetrics, 300)
    return () => clearInterval(timerId)
  }, [apiBase])

  const safeValue = (v) => {
    if (v === undefined || v === null || isNaN(v)) return 0;
    return Math.max(0, Math.min(100, v));
  }

  const status = data.status || 'OFFLINE'
  const isVerified = status === 'VERIFIED HUMAN'
  const isSpoof = status === 'SPOOF DETECTED'
  const statusColor = isVerified ? STATUS_COLORS.verified : isSpoof ? STATUS_COLORS.spoof : data.status === 'UNCERTAIN' ? STATUS_COLORS.uncertain : STATUS_COLORS.neutral

  const renderMetric = (label, value, idPrefix) => {
    const numValue = safeValue(value);
    const isWarmingUp = numValue === 0 && (status === 'SCANNING...' || status === 'INITIALIZING');

    return (
      <div className="metric">
        <div className="stat-label">
          <span>{label}</span>
          <span id={`${idPrefix}-value`} className="stat-percent">
            {isWarmingUp ? 'Collecting Data...' : `${numValue}%`}
          </span>
        </div>
        <div className="progress">
          <div
            id={`${idPrefix}-bar`}
            className="progress-fill"
            style={{ width: `${numValue}%` }}
          />
        </div>
      </div>
    )
  }

  return (
    <div className="app security-dashboard">
      <div className="bg-glow" />

      <header className="navbar">
        <div className="brand">
          <h1>TrustVerify <span>PRO</span></h1>
          <p>Real-Time Liveness Security Dashboard</p>
        </div>
        <div className={`status-pill ${status.toLowerCase().replace(' ', '-')}`} style={{ borderColor: statusColor }}>
          <span className="dot" style={{ background: statusColor }} />
          <span>{status}</span>
        </div>
      </header>

      <main className="dashboard-grid">
        {/* LEFT PANEL: Live Stream */}
        <section className="panel-left card">
          <div className="panel-header">
            <span className="icon">📹</span>
            <h2>Secure Live Feed</h2>
          </div>
          <div className="camera-container">
            <img src={`${apiBase}/video_feed`} alt="Liveness Feed" className="video-stream" />
            <div className="scan-line" />
          </div>
        </section>

        {/* RIGHT PANEL: Detection Analysis */}
        <section className="panel-right card">
          <div className="panel-header">
            <span className="icon">🛡️</span>
            <h2>Security Analysis</h2>
          </div>

          <div className="analysis-stats-complex">
            {renderMetric("Motion Naturalness", data.motion_naturalness, "motion")}
            {renderMetric("Screen/Grid Rejection", data.screen_rejection, "screen")}
            {renderMetric("Skin Surface Similarity", data.skin_similarity, "skin")}
            {renderMetric("Hand Presence", data.hand_presence, "hand")}
            {renderMetric("Hand Occlusion", data.hand_occlusion, "occlusion")}

            <div className="divider" />

            {/* Liveness Score Metric as requested */}
            {renderMetric("Liveness Score", data.liveness_percent, "liveness")}
          </div>

          <div className="final-judge">
            <div className="score-ring" style={{ background: `conic-gradient(${statusColor} ${safeValue(data.liveness_percent)}%, transparent 0)` }}>
              <div className="score-inner">
                <span id="liveness-value" className="percent">{safeValue(data.liveness_percent)}%</span>
                <span className="label">LIVENESS</span>
              </div>
            </div>
            <div className="verdict" style={{ background: statusColor }}>
              {status}
            </div>
          </div>
        </section>
      </main>

      {!backendOnline && (
        <div className="overlay-error">
          <div className="error-card">
            <h3>Backend Offline</h3>
            <p>Connection lost to <code>{apiBase || 'API'}</code></p>
            <button onClick={() => window.location.reload()}>Reconnect</button>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
