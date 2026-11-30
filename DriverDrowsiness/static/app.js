/* ═══════════════════════════════════════════════════════════
   DriverGuard AI — Real-Time Dashboard JavaScript
   Polls /api/status every 300ms, updates all UI elements,
   renders live mini-charts via Canvas API
══════════════════════════════════════════════════════════════ */

// ── Config ─────────────────────────────────────────────────────
const POLL_MS         = 300;
const HISTORY_LEN     = 60;   // 60 data points ≈ 60 s at 1 pt/s
const CHART_SAMPLE_MS = 1000; // push to history every 1 s

// ── State ──────────────────────────────────────────────────────
let earHistory = new Array(HISTORY_LEN).fill(0);
let marHistory = new Array(HISTORY_LEN).fill(0);
let lastChartSample = 0;
let renderedAlerts  = [];
let sessionSeconds  = 0;
let clockInterval   = null;
let earThresh = 0.22, marThresh = 0.60;

// ── DOM Refs ───────────────────────────────────────────────────
const $ = id => document.getElementById(id);
const earFill      = $('earFill');
const marFill      = $('marFill');
const earThreshLine = $('earThreshLine');
const marThreshLine = $('marThreshLine');
const earCtx       = $('earChart').getContext('2d');
const marCtx       = $('marChart').getContext('2d');
const alertOverlay = $('alertOverlay');
const videoWrapper = $('videoWrapper');
const statusBar    = $('statusBar');

// ── Session Clock ───────────────────────────────────────────────
function formatTime(s) {
  const h = String(Math.floor(s / 3600)).padStart(2, '0');
  const m = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
  const sec = String(s % 60).padStart(2, '0');
  return `${h}:${m}:${sec}`;
}

function startClock(initialSeconds) {
  sessionSeconds = initialSeconds;
  if (clockInterval) clearInterval(clockInterval);
  clockInterval = setInterval(() => {
    sessionSeconds++;
    $('clockDisplay').textContent = formatTime(sessionSeconds);
  }, 1000);
}

// ── Gauge Update ────────────────────────────────────────────────
function updateGauge(fillEl, threshEl, value, maxVal, threshold) {
  const pct = Math.min(100, (value / maxVal) * 100);
  fillEl.style.width = pct + '%';
  threshEl.style.left = ((threshold / maxVal) * 100) + '%';
}

// ── Safety Score ────────────────────────────────────────────────
function updateScore(drowsyAlerts, yawnAlerts, isDrowsy, isYawning) {
  let score = 100;
  score -= Math.min(60, drowsyAlerts * 15);
  score -= Math.min(30, yawnAlerts * 5);
  if (isDrowsy)  score -= 20;
  if (isYawning) score -= 10;
  score = Math.max(0, score);

  $('scoreNumber').textContent = score;

  const circumference = 2 * Math.PI * 50; // r=50
  const offset = circumference * (1 - score / 100);
  const arc = $('scoreArc');
  arc.style.strokeDasharray  = circumference;
  arc.style.strokeDashoffset = offset;

  let color, label;
  if (score >= 80)      { color = '#00e676'; label = 'EXCELLENT'; }
  else if (score >= 60) { color = '#ffd740'; label = 'CAUTION';   }
  else if (score >= 40) { color = '#ff9100'; label = 'WARNING';   }
  else                  { color = '#ff1744'; label = 'CRITICAL';  }

  arc.style.stroke = color;
  arc.style.filter = `drop-shadow(0 0 6px ${color})`;
  $('scoreStatus').style.color = color;
  $('scoreStatus').textContent = label;
}

// ── Mini Chart Renderer ─────────────────────────────────────────
function drawChart(ctx, data, threshold, colorAbove, colorBelow, label) {
  const W = ctx.canvas.width  = ctx.canvas.offsetWidth  || 280;
  const H = ctx.canvas.height = ctx.canvas.offsetHeight || 90;
  ctx.clearRect(0, 0, W, H);

  const max = Math.max(0.5, ...data, threshold * 1.3);
  const toY = v => H - 10 - ((v / max) * (H - 20));
  const toX = i => (i / (data.length - 1)) * (W - 10) + 5;

  // Grid lines
  ctx.strokeStyle = 'rgba(255,255,255,0.04)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = H - 10 - (i / 4) * (H - 20);
    ctx.beginPath(); ctx.moveTo(5, y); ctx.lineTo(W - 5, y); ctx.stroke();
  }

  // Threshold line
  const ty = toY(threshold);
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = 'rgba(255,255,255,0.3)';
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(5, ty); ctx.lineTo(W - 5, ty); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = 'rgba(255,255,255,0.4)';
  ctx.font = '9px JetBrains Mono, monospace';
  ctx.fillText(threshold.toFixed(2), W - 32, ty - 3);

  // Area fill
  const gradient = ctx.createLinearGradient(0, 0, 0, H);
  gradient.addColorStop(0, colorAbove + '44');
  gradient.addColorStop(1, colorAbove + '00');

  ctx.beginPath();
  ctx.moveTo(toX(0), H - 10);
  data.forEach((v, i) => {
    if (i === 0) ctx.lineTo(toX(i), toY(v));
    else {
      const px = toX(i - 1), py = toY(data[i - 1]);
      const cx1 = px + (toX(i) - px) * 0.5;
      ctx.bezierCurveTo(cx1, py, cx1, toY(v), toX(i), toY(v));
    }
  });
  ctx.lineTo(toX(data.length - 1), H - 10);
  ctx.closePath();
  ctx.fillStyle = gradient;
  ctx.fill();

  // Line
  ctx.beginPath();
  data.forEach((v, i) => {
    if (i === 0) ctx.moveTo(toX(i), toY(v));
    else {
      const px = toX(i - 1), py = toY(data[i - 1]);
      const cx1 = px + (toX(i) - px) * 0.5;
      ctx.bezierCurveTo(cx1, py, cx1, toY(v), toX(i), toY(v));
    }
  });
  ctx.strokeStyle = colorAbove;
  ctx.lineWidth = 2;
  ctx.shadowColor = colorAbove;
  ctx.shadowBlur = 6;
  ctx.stroke();
  ctx.shadowBlur = 0;

  // Last value dot
  const lastV = data[data.length - 1];
  ctx.beginPath();
  ctx.arc(toX(data.length - 1), toY(lastV), 4, 0, Math.PI * 2);
  ctx.fillStyle = colorAbove;
  ctx.shadowColor = colorAbove;
  ctx.shadowBlur = 10;
  ctx.fill();
  ctx.shadowBlur = 0;
}

// ── Alert Log Renderer ──────────────────────────────────────────
function renderAlertLog(alerts) {
  const logEl = $('alertLog');
  if (!alerts || alerts.length === 0) {
    logEl.innerHTML = '<div class="log-empty">No alerts yet — stay safe! 🚗</div>';
    return;
  }
  logEl.innerHTML = alerts.map(a => `
    <div class="log-item ${a.type}">
      <span class="log-time">${a.time}</span>
      <span class="log-msg">${a.message}</span>
    </div>
  `).join('');
}

// ── Status Update ───────────────────────────────────────────────
function updateStatus(data) {
  // Session clock
  startClock(data.session_time);

  // Thresholds
  earThresh = data.ear_threshold || 0.22;
  marThresh = data.mar_threshold || 0.60;
  $('earThreshDisplay').textContent = earThresh.toFixed(2);
  $('marThreshDisplay').textContent = marThresh.toFixed(2);

  // FPS + Face Status
  $('fpsValue').textContent = data.fps || 0;
  if (data.face_detected) {
    $('faceStatus').textContent = 'Detected ✓';
    $('statFace').classList.add('active');
  } else {
    $('faceStatus').textContent = 'No Face';
    $('statFace').classList.remove('active');
  }

  // EAR
  const ear = data.ear || 0;
  $('earValue').textContent = ear.toFixed(3);
  $('drowsyCounter').textContent = data.drowsy_counter || 0;
  updateGauge(earFill, earThreshLine, ear, 0.5, earThresh);
  const earClosed = ear < earThresh;
  $('earBadge').textContent = earClosed ? 'CLOSED' : 'OPEN';
  $('earBadge').className   = 'metric-badge' + (earClosed ? ' warning' : '');

  // MAR
  const mar = data.mar || 0;
  $('marValue').textContent = mar.toFixed(3);
  $('yawnCounter').textContent = data.yawn_counter || 0;
  updateGauge(marFill, marThreshLine, mar, 1.0, marThresh);
  const marYawn = mar > marThresh;
  $('marBadge').textContent = marYawn ? 'YAWNING' : 'NORMAL';
  $('marBadge').className   = 'metric-badge' + (marYawn ? ' warning' : '');

  // History charts
  const now = Date.now();
  if (now - lastChartSample > CHART_SAMPLE_MS) {
    earHistory.push(ear);
    marHistory.push(mar);
    if (earHistory.length > HISTORY_LEN) earHistory.shift();
    if (marHistory.length > HISTORY_LEN) marHistory.shift();
    lastChartSample = now;
  }
  drawChart(earCtx, earHistory, earThresh, '#00e5ff', '#ff1744', 'EAR');
  drawChart(marCtx, marHistory, marThresh, '#ff9100', '#ffd740', 'MAR');

  // Alert counts
  $('drowsyAlerts').textContent = data.drowsy_alerts || 0;
  $('yawnAlerts').textContent   = data.yawn_alerts   || 0;

  // Safety score
  updateScore(data.drowsy_alerts, data.yawn_alerts, data.is_drowsy, data.is_yawning);

  // Alert log
  renderAlertLog(data.alert_log);

  // ── Drowsiness Alert ──
  if (data.is_drowsy) {
    alertOverlay.className = 'alert-overlay visible';
    $('alertText').textContent = '⚠ DROWSINESS DETECTED';
    $('alertSub').textContent  = 'Please pull over and take a break!';
    videoWrapper.classList.add('alert-state');
    statusBar.className = 'status-bar warning';
    $('statusBarIcon').textContent = '⚠';
    $('statusBarText').textContent = 'DROWSINESS ALERT — Eyes closed too long!';
    $('statusDot').className = 'status-dot alert';
    $('statusText').textContent = 'DROWSINESS ALERT';

  } else if (data.is_yawning) {
    alertOverlay.className = 'alert-overlay hidden';
    videoWrapper.classList.remove('alert-state');
    statusBar.className = 'status-bar yawn-state';
    $('statusBarIcon').textContent = '🥱';
    $('statusBarText').textContent = 'YAWN DETECTED — Consider taking a break soon';
    $('statusDot').className = 'status-dot online';
    $('statusText').textContent = 'Yawn Detected';

  } else {
    alertOverlay.className = 'alert-overlay hidden';
    videoWrapper.classList.remove('alert-state');
    statusBar.className = 'status-bar';
    $('statusBarIcon').textContent = '✓';
    $('statusBarText').textContent = 'Driver Alert — All Systems Normal';
    $('statusDot').className = 'status-dot online';
    $('statusText').textContent = 'System Online';
  }
}

// ── Clear Log ───────────────────────────────────────────────────
function clearLog() {
  $('alertLog').innerHTML = '<div class="log-empty">Log cleared.</div>';
}

// ── Poll Loop ───────────────────────────────────────────────────
let polling = false;
async function poll() {
  if (polling) return;
  polling = true;
  try {
    const res  = await fetch('/api/status');
    if (!res.ok) throw new Error('API error');
    const data = await res.json();
    updateStatus(data);
  } catch (e) {
    $('statusText').textContent = 'Reconnecting…';
    $('statusDot').className = 'status-dot';
  }
  polling = false;
}

// ── Init ────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  $('clockDisplay').textContent = '00:00:00';
  poll();
  setInterval(poll, POLL_MS);
});
