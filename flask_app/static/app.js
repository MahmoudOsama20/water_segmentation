/* ── AquaVision — app.js ────────────────────────────────────────── */

// ── Health check ────────────────────────────────────────────────
async function checkHealth() {
  try {
    const res  = await fetch('/health');
    const data = await res.json();

    setDot('dot-flask',   'ok');
    setDot('dot-v2',      data.v2      === 'ok' ? 'ok' : 'down');
    setDot('dot-unet',    data.unet    === 'ok' ? 'ok' : 'down');
    setDot('dot-deeplab', data.deeplab === 'ok' ? 'ok' : 'down');
  } catch {
    ['dot-flask', 'dot-v2', 'dot-unet', 'dot-deeplab'].forEach(id => setDot(id, 'down'));
  }
}

function setDot(id, state) {
  const el = document.getElementById(id);
  if (!el) return;
  el.className = 'dot ' + state;
}

// Run on load and every 15s
checkHealth();
setInterval(checkHealth, 15000);

// ── File upload helpers ─────────────────────────────────────────
function triggerUpload(inputId) {
  document.getElementById(inputId).click();
}

function onFileChosen(input, badgeId, cardId) {
  const badge = document.getElementById(badgeId);
  const card  = document.getElementById(cardId);

  if (input.files[0]) {
    const name = input.files[0].name;
    // Truncate long filenames
    const display = name.length > 22 ? name.slice(0, 19) + '…' : name;
    badge.textContent = '✓ ' + display;
    card.classList.add('has-file');
  } else {
    badge.textContent = 'Click to upload';
    card.classList.remove('has-file');
  }
}

// ── UI state helpers ────────────────────────────────────────────
function setLoading(on) {
  document.getElementById('runBtn').disabled         = on;
  document.getElementById('spinner').style.display   = on ? 'flex' : 'none';
  document.getElementById('errorBanner').style.display = 'none';
}

function showError(msg) {
  const banner = document.getElementById('errorBanner');
  document.getElementById('errorMsg').textContent = msg;
  banner.style.display   = 'flex';
  setLoading(false);
}

function hideResults() {
  document.getElementById('results').style.display    = 'none';
  document.getElementById('metricsWrap').style.display = 'none';
}

// ── Animate water bar ───────────────────────────────────────────
function animateBar(id, pct) {
  const el = document.getElementById(id);
  if (!el) return;
  // Small delay so CSS transition fires
  setTimeout(() => { el.style.width = Math.min(pct, 100) + '%'; }, 80);
}

// ── Main prediction ─────────────────────────────────────────────
async function runPrediction() {
  const imageFile = document.getElementById('imageFile').files[0];
  if (!imageFile) {
    showError('Please upload a GeoTIFF image file first.');
    return;
  }

  setLoading(true);
  hideResults();

  // Reset water bars
  ['v2-bar', 'unet-bar', 'deeplab-bar', 'ensemble-bar'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.style.width = '0%';
  });

  const formData = new FormData();
  formData.append('image', imageFile);

  const maskFile = document.getElementById('maskFile').files[0];
  if (maskFile) formData.append('mask', maskFile);

  try {
    const resp = await fetch('/predict', { method: 'POST', body: formData });
    const data = await resp.json();

    if (data.error) {
      showError(data.error);
      return;
    }

    // ── Show the cards of the models that answered ──
    const LABELS = { v2: 'v2', unet: 'U-Net', deeplab: 'DeepLabV3+', ensemble: 'Ensemble' };
    const shown  = data.models || [];
    ['v2', 'unet', 'deeplab', 'ensemble'].forEach(name => {
      const card = document.getElementById('card-' + name);
      const has  = shown.includes(name);
      if (card) card.style.display = has ? '' : 'none';
      if (!has) return;
      document.getElementById(name + '-img').src = 'data:image/png;base64,' + data[name + '_mask'];
      const pct = data.water_pct[name];
      document.getElementById(name + '-pct').textContent = pct + '%';
      animateBar(name + '-bar', pct);
    });

    document.getElementById('v2Wrap').style.display = shown.includes('v2') ? '' : 'none';
    const grid    = document.querySelector('.masks-grid');
    const v1Count = ['unet', 'deeplab', 'ensemble'].filter(n => shown.includes(n)).length;
    grid.style.display = v1Count ? '' : 'none';
    grid.classList.toggle('partial', v1Count > 0 && v1Count < 3);
    document.getElementById('v1Label').style.display = v1Count ? '' : 'none';

    const missing = Object.keys(data.unavailable || {}).map(n => LABELS[n] || n);
    const note    = document.getElementById('modelsNote');
    note.textContent   = missing.length ? 'Not running: ' + missing.join(', ') : '';
    note.style.display = missing.length ? 'block' : 'none';

    // ── Show results ──
    document.getElementById('results').style.display = 'block';

    // ── Metrics (optional) ──
    if (data.metrics) {
      renderMetrics(data.metrics);
      document.getElementById('metricsWrap').style.display = 'block';
    }

    // Smooth scroll to results
    setTimeout(() => {
      document.getElementById('results').scrollIntoView({
        behavior: 'smooth', block: 'start'
      });
    }, 100);

  } catch (e) {
    showError('Request failed: ' + e.message);
  } finally {
    setLoading(false);
  }
}

// ── Render metrics table ────────────────────────────────────────
function renderMetrics(metrics) {
  const tbody = document.getElementById('metricsBody');
  tbody.innerHTML = '';

  // Find best IoU
  const ious   = Object.values(metrics).map(m => m.IoU);
  const bestIou = Math.max(...ious);

  const modelIcons = {
    'v2 (Landsat U-Net)': '★',
    'U-Net'     : '◈',
    'DeepLabV3+': '◆',
    'Ensemble'  : '✦',
  };

  for (const [model, m] of Object.entries(metrics)) {
    const isBest = m.IoU === bestIou;
    const icon   = modelIcons[model] || '·';

    const row = document.createElement('tr');
    row.innerHTML = `
      <td>
        <span style="color:var(--text-muted);margin-right:8px;font-size:12px">${icon}</span>
        ${model}
        ${isBest ? '<span class="badge-best">best</span>' : ''}
      </td>
      <td>${renderMetricCell(m.IoU)}</td>
      <td>${renderMetricCell(m.F1)}</td>
      <td>${renderMetricCell(m.Precision)}</td>
      <td>${renderMetricCell(m.Recall)}</td>
    `;
    tbody.appendChild(row);
  }
}

function renderMetricCell(value) {
  const barWidth = Math.round(value * 60);
  const color    = value >= 0.8 ? '#34d399' : value >= 0.6 ? '#60a5fa' : '#f59e0b';
  return `
    <span class="metric-value">
      <span style="color:${color};font-weight:500">${value.toFixed(4)}</span>
      <span class="metric-bar-mini" style="width:${barWidth}px;background:${color}44;
            box-shadow: 0 0 6px ${color}44"></span>
    </span>`;
}
