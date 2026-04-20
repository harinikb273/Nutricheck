const API = 'http://127.0.0.1:8000';

const foodDatabase = {
  "Iron": ["Spinach", "Red Meat", "Lentils", "Pumpkin Seeds", "Quinoa"],
  "Vitamin B12": ["Shellfish", "Beef", "Eggs", "Dairy Products", "Fortified Cereals"],
  "Vitamin D": ["Fatty Fish (Salmon)", "Egg Yolks", "Mushrooms", "Fortified Milk"],
  "Calcium": ["Yogurt", "Cheese", "Sardines", "Almonds", "Leafy Greens"],
  "Hemoglobin": ["Beetroot", "Pomegranate", "Apples", "Dates", "Legumes"],
  "Zinc": ["Oysters", "Chickpeas", "Cashews", "Dark Chocolate"],
  "Ferritin": ["Liver", "Beans", "Tofu", "Whole Grains"],
  "Vitamin B":["Whole grains","Eggs","Dairy products","Nuts and seeds","Legumes"],
  "Vitamin C": ["Oranges", "Lemons", "Strawberries", "Bell peppers", "Broccoli"],
  "Vitamin K": ["Spinach", "Kale", "Broccoli", "Cabbage", "Green beans"]
};

// ── Health Check ──
async function checkHealth() {
  try {
    const res = await fetch(`${API}/health`);
    const data = await res.json();
    const dot = document.getElementById('statusDot');
    if (dot && data.model_loaded) dot.className = 'status-dot online';
  } catch {
    const dot = document.getElementById('statusDot');
    if(dot) dot.className = 'status-dot offline';
  }
}
checkHealth();
setInterval(checkHealth, 15000);

// ── Navigation ──
function switchTab(tab) {
  document.querySelectorAll('.tab').forEach(t => {
    const isText = t.innerText.toLowerCase().includes('text');
    t.classList.toggle('active', (isText && tab === 'text') || (!isText && tab === 'image'));
  });
  document.getElementById('panel-text').classList.toggle('active', tab === 'text');
  document.getElementById('panel-image').classList.toggle('active', tab === 'image');
  clearResults();
}

function handleFileSelect(e) {
  const file = e.target.files[0];
  if (!file) return;
  const preview = document.getElementById('previewImg');
  if (preview) { preview.src = URL.createObjectURL(file); preview.style.display = 'block'; }
  document.getElementById('btnImage').disabled = false;
}

// ── Prediction ──
async function predictText() {
  const text = document.getElementById('reportText').value.trim();
  if (text.length < 20) { showError("Enter at least 20 chars."); return; }
  setLoading('btnText', true);
  clearResults();
  try {
    const res = await fetch(`${API}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, patient_id: document.getElementById('patientIdText').value })
    });
    const data = await res.json();
    saveResults(data);
    renderResults(data);
  } catch (err) { showError(err.message); }
  finally { setLoading('btnText', false); }
}

async function predictImage() {
  const file = document.getElementById('imageFile').files[0];
  if (!file) return;
  setLoading('btnImage', true);
  clearResults();
  try {
    const fd = new FormData();
    fd.append('file', file);
    const pid = document.getElementById('patientIdImage').value;
    if(pid) fd.append('patient_id', pid);
    const res = await fetch(`${API}/predict/image`, { method: 'POST', body: fd });
    const data = await res.json();
    saveResults(data);
    renderResults(data);
  } catch (err) { showError(err.message); }
  finally { setLoading('btnImage', false); }
}

// ── Rendering Summary ──
function renderResults(data) {
  const container = document.getElementById('results');
  const hasDeficiencies = data.deficiencies && data.deficiencies.length > 0;

  if (!hasDeficiencies) {
    // ── NO DEFICIENCIES: show "all clear" card ──
    container.innerHTML = `
      <div style="margin-top:40px; border-top:1px solid #e2e8f0; padding-top:30px;">
        <h2 style="font-family:'Syne';">Results Summary</h2>
      </div>
      <div style="background:linear-gradient(135deg, #f0fdf4, #ecfdf5); padding:40px 35px; border-radius:20px; border:2px solid #86efac; margin-top:24px; text-align:center;">
        <div style="font-size:3rem; margin-bottom:12px;">✅</div>
        <h3 style="font-family:'Syne'; font-size:1.5rem; color:#166534; margin-bottom:10px;">No Deficiencies Detected</h3>
        <p style="font-size:1.05rem; line-height:1.7; color:#15803d; max-width:600px; margin:0 auto;">${data.summary}</p>
      </div>
      <div style="margin-top:20px; display:flex; gap:10px; justify-content:center;">
        <button onclick="window.location.href='dashboard.html'" style="background:#f1f5f9; border:1px solid #cbd5e1; color:#1e293b; padding:10px 20px; border-radius:10px; cursor:pointer; font-family:'DM Mono'; font-weight:600; font-size:0.9rem;">📊 View All Scores</button>
      </div>
    `;
  } else {
    // ── DEFICIENCIES FOUND: clean cards, NO gauges (gauges live in Confidence overlay only) ──
    const getSeverity = (conf) => {
      if (conf >= 0.7)  return { label: 'HIGH SEVERITY', color: '#ef4444', bg: '#fef2f2' };
      if (conf >= 0.45) return { label: 'MODERATE',      color: '#f59e0b', bg: '#fffbeb' };
      return                   { label: 'MILD',           color: '#10b981', bg: '#f0fdf4' };
    };

    let cardsHtml = `<div style="display:grid; grid-template-columns:repeat(auto-fill,minmax(200px,1fr)); gap:16px; margin-top:20px;">`;
    data.deficiencies.forEach(d => {
      const conf = d.confidence;
      const pct  = Math.round(conf * 100);
      const sev  = getSeverity(conf);

      cardsHtml += `
        <div style="background:white; border:1px solid #e2e8f0; border-top:4px solid ${sev.color};
                    padding:22px 20px; border-radius:14px; transition:transform 0.2s;"
             onmouseenter="this.style.transform='translateY(-3px)'"
             onmouseleave="this.style.transform='translateY(0)'">
          <div style="font-family:'Syne'; font-weight:800; font-size:1rem; color:#1e293b; margin-bottom:8px;">${d.nutrient}</div>
          <div style="display:inline-block; background:${sev.bg}; color:${sev.color};
                      font-size:0.67rem; font-weight:700; letter-spacing:1px; padding:3px 10px;
                      border-radius:20px; margin-bottom:14px;">● ${sev.label}</div>
          <div style="background:#f1f5f9; border-radius:6px; height:6px; overflow:hidden; margin-bottom:10px;">
            <div style="width:${pct}%; height:100%; background:${sev.color}; border-radius:6px;"></div>
          </div>
          <div style="font-size:0.72rem; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:0.8px;">
            ${d.status.toUpperCase()}
          </div>
        </div>`;
    });
    cardsHtml += `</div>`;

    container.innerHTML = `
      <div style="margin-top:40px; border-top:1px solid #e2e8f0; padding-top:26px;">
        <h2 style="font-family:'Syne'; font-size:1.5rem; margin-bottom:12px;">
          ${data.deficiencies.length} Deficien${data.deficiencies.length === 1 ? 'cy' : 'cies'} Detected
        </h2>
        <div style="background:#fef2f2; padding:16px 20px; border-radius:12px; border-left:4px solid #ef4444;">
          <p style="font-size:0.93rem; line-height:1.7; color:#1e293b; margin:0;">${data.summary}</p>
        </div>
      </div>
      ${cardsHtml}
      <div style="display:flex; gap:10px; margin-top:22px; flex-wrap:wrap; justify-content:center;">
        <button onclick="openConfidence()" style="background:#f1f5f9; border:1px solid #cbd5e1; color:#1e293b; padding:11px 20px; border-radius:10px; cursor:pointer; font-family:'DM Mono'; font-weight:600; font-size:0.88rem;">📊 Confidence Levels</button>
        <button onclick="openDiet()" style="background:#10b981; border:none; color:white; padding:11px 20px; border-radius:10px; cursor:pointer; font-family:'DM Mono'; font-weight:600; font-size:0.88rem;">🥗 Dietary Plan</button>
        <button onclick="window.location.href='dashboard.html'" style="background:#1e293b; border:none; color:white; padding:11px 20px; border-radius:10px; cursor:pointer; font-family:'DM Mono'; font-weight:600; font-size:0.88rem;">📋 Full Dashboard</button>
      </div>
    `;
  }
}

// ── Overlay Logic ──
function openConfidence() {
  const raw = sessionStorage.getItem('nutricheck_results');
  const content = document.getElementById('confPageContent');
  if (!raw) {
    content.innerHTML = `<div style="text-align:center; padding:50px;">Analyze a report first to see confidence data.</div>`;
    document.getElementById('confidenceOverlay').classList.add('active');
    return;
  }
  const data = JSON.parse(raw);
  const hasDeficiencies = data.deficiencies && data.deficiencies.length > 0;

  let html = '';

  if (!hasDeficiencies) {
    // Show "all clear" banner + raw entity scores for transparency
    html += `
      <div style="background:linear-gradient(135deg, #f0fdf4, #ecfdf5); padding:30px; border-radius:16px; border:2px solid #86efac; margin-bottom:30px; text-align:center;">
        <div style="font-size:2rem; margin-bottom:8px;">✅</div>
        <h3 style="font-family:'Syne'; color:#166534; margin-bottom:6px;">All Clear — No Deficiencies</h3>
        <p style="color:#15803d; font-size:0.9rem;">All scores are below the detection threshold. Here are the raw model scores:</p>
      </div>`;
    html += `<div style="display:grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap:25px;">`;
    (data.raw_entities || []).forEach(e => {
      const score = e.score || 0;
      const pct = Math.round(score * 100);
      const color = '#94a3b8';  // grey for all-clear
      html += `
        <div style="background:white; border:1px solid #e2e8f0; border-top:5px solid ${color}; padding:25px; border-radius:18px; text-align:center;">
          <div style="font-family:'Syne'; font-weight:700; font-size:1.1rem; color:#1e293b;">${e.nutrient}</div>
          <div style="font-size:0.75rem; color:#64748b; margin-bottom:15px;">● NORMAL</div>
          <div style="position:relative; height:90px; display:flex; align-items:center; justify-content:center;">
            <svg viewBox="0 0 120 70" width="130">
              <path d="M 14 60 A 46 46 0 0 1 106 60" fill="none" stroke="#f1f5f9" stroke-width="10" stroke-linecap="round"/>
              <path d="M 14 60 A 46 46 0 0 1 106 60" fill="none" stroke="${color}" stroke-width="10" stroke-linecap="round"
                    stroke-dasharray="144" stroke-dashoffset="${144 - (144 * score)}" style="transition:1.5s;"/>
            </svg>
            <div style="position:absolute; top:40px; font-family:'Syne'; font-weight:800; font-size:1.6rem; color:${color};">${pct}%</div>
          </div>
        </div>`;
    });
    html += `</div>`;
  } else {
    // Standard deficiency confidence view
    html += `<div style="display:grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap:25px;">`;
    data.deficiencies.forEach(d => {
      const conf = Math.round(d.confidence * 100);
      const color = conf >= 75 ? '#10b981' : conf >= 50 ? '#f59e0b' : '#ef4444';
      html += `
        <div style="background:white; border:1px solid #e2e8f0; border-top:5px solid ${color}; padding:25px; border-radius:18px; text-align:center;">
          <div style="font-family:'Syne'; font-weight:700; font-size:1.1rem; color:#1e293b;">${d.nutrient}</div>
          <div style="font-size:0.75rem; color:#64748b; margin-bottom:15px;">● ${d.status.toUpperCase()}</div>
          <div style="position:relative; height:90px; display:flex; align-items:center; justify-content:center;">
            <svg viewBox="0 0 120 70" width="130">
              <path d="M 14 60 A 46 46 0 0 1 106 60" fill="none" stroke="#f1f5f9" stroke-width="10" stroke-linecap="round"/>
              <path d="M 14 60 A 46 46 0 0 1 106 60" fill="none" stroke="${color}" stroke-width="10" stroke-linecap="round"
                    stroke-dasharray="144" stroke-dashoffset="${144 - (144 * d.confidence)}" style="transition:1.5s;"/>
            </svg>
            <div style="position:absolute; top:40px; font-family:'Syne'; font-weight:800; font-size:1.6rem; color:${color};">${conf}%</div>
          </div>
        </div>`;
    });
    html += `</div>`;
  }

  content.innerHTML = html;
  document.getElementById('confidenceOverlay').classList.add('active');
  document.body.style.overflow = 'hidden';
}

function openDiet() {
  const raw = sessionStorage.getItem('nutricheck_results');
  const content = document.getElementById('dietPageContent');
  if (!raw) {
    content.innerHTML = `<div style="text-align:center; padding:50px;">Analyze a report first to see dietary recommendations.</div>`;
    document.getElementById('dietOverlay').classList.add('active');
    return;
  }
  const data = JSON.parse(raw);
  const defs = data.deficiencies || [];

  if (defs.length === 0) {
    // No deficiencies — show positive message
    content.innerHTML = `
      <div style="background:linear-gradient(135deg, #f0fdf4, #ecfdf5); padding:50px 35px; border-radius:20px; border:2px solid #86efac; text-align:center;">
        <div style="font-size:3rem; margin-bottom:12px;">🎉</div>
        <h3 style="font-family:'Syne'; font-size:1.5rem; color:#166534; margin-bottom:10px;">No Dietary Recovery Needed</h3>
        <p style="font-size:1.05rem; line-height:1.7; color:#15803d; max-width:500px; margin:0 auto;">
          Your report shows no detected nutrient deficiencies. Maintain a balanced diet to keep your levels healthy.
        </p>
      </div>`;
    document.getElementById('dietOverlay').classList.add('active');
    document.body.style.overflow = 'hidden';
    return;
  }

  let html = `<div style="display:grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap:25px;">`;
  defs.forEach(d => {
    const foods = foodDatabase[d.nutrient] || ["Consult a nutritionist for specific sources."];
    html += `
      <div style="background:white; border:1px solid #e2e8f0; padding:30px; border-radius:20px;">
        <h3 style="font-family:'Syne'; margin-bottom:15px; font-size:1.3rem;">For ${d.nutrient}</h3>
        <ul style="list-style:none; padding:0;">
          ${foods.map(f => `<li style="padding:8px 0; border-bottom:1px solid #f1f5f9; color:#1e293b;">✔ ${f}</li>`).join('')}
        </ul>
      </div>`;
  });
  content.innerHTML = html + `</div>`;
  document.getElementById('dietOverlay').classList.add('active');
  document.body.style.overflow = 'hidden';
}

function closeOverlay(id) { document.getElementById(id).classList.remove('active'); document.body.style.overflow = ''; }
function saveResults(d) { sessionStorage.setItem('nutricheck_results', JSON.stringify(d)); }
function setLoading(id, load) { document.getElementById(id).disabled = load; }
function showError(m) { const b = document.getElementById('errorBox'); b.style.display='block'; b.textContent=m; }
function clearResults() { document.getElementById('results').innerHTML=''; document.getElementById('errorBox').style.display='none'; }

const footerTime = document.getElementById('footerTime');
if(footerTime) footerTime.textContent = new Date().toLocaleString();






