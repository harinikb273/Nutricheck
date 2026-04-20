/* ═══════════════════════════════════════════════
   NutriCheck — Dashboard Logic
   ═══════════════════════════════════════════════ */

// ── Scroll helper ──
function scrollToSection(sel) {
  const el = document.querySelector(sel);
  if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ══════════════════════════════════════════════
// FOOD DATABASE — Veg & Non-Veg variants
// ══════════════════════════════════════════════
const DIET_DATA = {
  "Iron": {
    veg: {
      take: ["Spinach & dark leafy greens", "Lentils & chickpeas", "Tofu & tempeh", "Pumpkin seeds", "Quinoa", "Fortified cereals", "Dried apricots & raisins", "Beetroot"],
      avoid: ["Excess tea/coffee (blocks absorption)", "Calcium-rich foods during iron meals", "Processed/refined grains", "Excess dairy with meals"]
    },
    nonveg: {
      take: ["Red meat (beef, lamb)", "Liver & organ meats", "Shellfish (clams, oysters)", "Dark poultry meat", "Sardines", "Eggs", "Pumpkin seeds", "Spinach"],
      avoid: ["Excess tea/coffee with meals", "Calcium supplements during meals", "Processed meats", "Excess dairy with iron-rich meals"]
    }
  },
  "Calcium": {
    veg: {
      take: ["Yogurt & paneer", "Fortified plant milk", "Sesame seeds (til)", "Almonds", "Broccoli & kale", "Figs (dried)", "Ragi (finger millet)", "Tofu (calcium-set)"],
      avoid: ["Excess sodium", "Carbonated drinks", "Excess caffeine", "High-oxalate foods in excess (raw spinach)"]
    },
    nonveg: {
      take: ["Sardines (with bones)", "Salmon", "Yogurt & cheese", "Eggs", "Shrimp", "Almonds", "Broccoli & kale", "Fortified milk"],
      avoid: ["Excess sodium", "Carbonated soft drinks", "Excessive caffeine", "Alcohol in excess"]
    }
  },
  "Vitamin D": {
    veg: {
      take: ["Fortified milk & plant milk", "Mushrooms (UV-exposed)", "Fortified orange juice", "Fortified cereals", "Paneer", "Sunlight exposure (15-20 min)", "Fortified tofu", "Egg yolks (if ovo-veg)"],
      avoid: ["Staying indoors excessively", "Excess processed foods", "High-phytate foods in excess", "Excess sunscreen (some sun needed)"]
    },
    nonveg: {
      take: ["Fatty fish (salmon, mackerel)", "Cod liver oil", "Egg yolks", "Fortified milk", "Sardines", "Tuna", "Shrimp", "Sunlight exposure (15-20 min)"],
      avoid: ["Staying indoors all day", "Excess processed foods", "Very high-fiber meals (reduce absorption)", "Excessive alcohol"]
    }
  },
  "Vitamin B12": {
    veg: {
      take: ["Fortified nutritional yeast", "Fortified plant milk", "Fortified cereals", "Fortified soy products", "Dairy products (milk, curd)", "Paneer", "B12 supplements (consult doctor)", "Fermented foods"],
      avoid: ["Excessive alcohol", "Raw foods only diets", "Antacids (reduce absorption)", "Excess folic acid without B12"]
    },
    nonveg: {
      take: ["Shellfish (clams, mussels)", "Beef & liver", "Salmon & trout", "Eggs", "Dairy products", "Tuna", "Chicken", "Fortified cereals"],
      avoid: ["Excessive alcohol", "Antacids & PPIs long-term", "Raw egg whites (block absorption)", "Highly processed meats"]
    }
  },
  "Vitamin B": {
    veg: {
      take: ["Whole grains", "Legumes & lentils", "Nuts & seeds", "Bananas", "Avocados", "Fortified cereals", "Dark leafy greens", "Dairy products"],
      avoid: ["Refined grains & white rice", "Excess alcohol", "Excess sugar", "Processed foods"]
    },
    nonveg: {
      take: ["Poultry & eggs", "Fish (salmon, tuna)", "Lean meat", "Dairy products", "Whole grains", "Legumes", "Nuts & seeds", "Liver"],
      avoid: ["Excess alcohol", "Refined grains", "Highly processed foods", "Excess caffeine"]
    }
  },
  "Vitamin C": {
    veg: {
      take: ["Oranges & lemons", "Bell peppers", "Strawberries", "Broccoli", "Kiwi", "Amla (Indian gooseberry)", "Guava", "Tomatoes"],
      avoid: ["Overcooking vegetables", "Excess alcohol", "Smoking", "Storing cut fruits too long"]
    },
    nonveg: {
      take: ["Bell peppers", "Broccoli", "Oranges & kiwi", "Strawberries", "Amla", "Guava", "Tomatoes", "Pair Vitamin C with iron-rich meats"],
      avoid: ["Overcooking vegetables", "Excess processed meats", "Smoking", "Excess alcohol"]
    }
  },
  "Vitamin K": {
    veg: {
      take: ["Spinach & kale", "Broccoli", "Brussels sprouts", "Green beans", "Cabbage", "Fermented foods (natto)", "Avocado", "Soybean oil"],
      avoid: ["Excess vitamin E supplements", "Excess alcohol", "Antibiotics long-term (consult doctor)", "Highly processed foods"]
    },
    nonveg: {
      take: ["Chicken", "Liver", "Eggs", "Spinach & kale", "Broccoli", "Green beans", "Fish", "Fermented foods"],
      avoid: ["Excess vitamin E supplements", "Excess alcohol", "Long-term antibiotics", "Processed junk food"]
    }
  }
};

// ══════════════════════════════════════════════
// EXERCISE DATABASE
// ══════════════════════════════════════════════
const EXERCISE_DATA = {
  "Iron": [
    { icon: "🚶", title: "Brisk Walking", desc: "30 min daily to boost circulation and oxygen transport.", tags: ["Cardio", "30 min", "Daily"] },
    { icon: "🧘", title: "Yoga (Gentle)", desc: "Restorative poses to reduce fatigue. Avoid intense exercise.", tags: ["Flexibility", "20 min", "Low Impact"] },
    { icon: "💪", title: "Light Resistance", desc: "Bodyweight squats, wall pushups. Build strength gradually.", tags: ["Strength", "15 min", "3x/week"] }
  ],
  "Calcium": [
    { icon: "🏋️", title: "Weight-Bearing Exercise", desc: "Walking, jogging, stair climbing to strengthen bones.", tags: ["Bones", "30 min", "Daily"] },
    { icon: "🧘", title: "Balance & Flexibility", desc: "Yoga and tai chi to improve balance and prevent falls.", tags: ["Balance", "20 min", "4x/week"] },
    { icon: "💪", title: "Resistance Training", desc: "Light dumbbells or bands to stimulate bone density.", tags: ["Strength", "20 min", "3x/week"] }
  ],
  "Vitamin D": [
    { icon: "☀️", title: "Outdoor Walking", desc: "Morning sunlight exposure (15-20 min) for natural Vitamin D synthesis.", tags: ["Sunlight", "20 min", "Daily"] },
    { icon: "🏊", title: "Swimming", desc: "Low-impact full-body exercise, ideally in outdoor pools.", tags: ["Cardio", "30 min", "3x/week"] },
    { icon: "🧘", title: "Outdoor Yoga", desc: "Sun salutations in morning light combine exercise with D synthesis.", tags: ["Flexibility", "20 min", "Daily"] }
  ],
  "Vitamin B12": [
    { icon: "🚶", title: "Moderate Walking", desc: "Gentle walks to combat fatigue and improve nerve function.", tags: ["Cardio", "25 min", "Daily"] },
    { icon: "🧘", title: "Stretching Routine", desc: "Gentle stretches to address numbness and tingling.", tags: ["Flexibility", "15 min", "Daily"] },
    { icon: "🧠", title: "Coordination Drills", desc: "Balance exercises to support neurological recovery.", tags: ["Neuro", "10 min", "Daily"] }
  ],
  "Vitamin C": [
    { icon: "☀️", title: "Outdoor Walking", desc: "Light walks in fresh air to boost immunity and natural Vitamin C absorption.", tags: ["Cardio", "30 min", "Daily"] },
    { icon: "🧘", title: "Gentle Yoga", desc: "Low-impact stretches to reduce oxidative stress and support healing.", tags: ["Flexibility", "20 min", "Daily"] },
    { icon: "🏃", title: "Light Jogging", desc: "Moderate aerobic activity to improve circulation and collagen production.", tags: ["Cardio", "20 min", "4x/week"] }
  ],
  "Vitamin K": [
    { icon: "🦴", title: "Weight-Bearing Walks", desc: "Walking and stair climbing to support bone health and clotting factor production.", tags: ["Bones", "30 min", "Daily"] },
    { icon: "🧘", title: "Balance & Stability", desc: "Gentle yoga and balance drills to improve coordination and reduce injury risk.", tags: ["Balance", "20 min", "4x/week"] },
    { icon: "💪", title: "Low-Impact Resistance", desc: "Resistance bands or bodyweight exercises — avoid high-impact to reduce bruising risk.", tags: ["Strength", "15 min", "3x/week"] }
  ],
  "Vitamin B": [
    { icon: "🚴", title: "Cycling", desc: "Moderate cycling to boost energy metabolism and nerve function.", tags: ["Cardio", "30 min", "4x/week"] },
    { icon: "🧘", title: "Meditation & Breathing", desc: "Deep breathing exercises to combat fatigue and support nervous system.", tags: ["Mind", "15 min", "Daily"] },
    { icon: "🏋️", title: "Light Strength Training", desc: "Bodyweight exercises to maintain muscle function and energy levels.", tags: ["Strength", "20 min", "3x/week"] }
  ],
  "default": [
    { icon: "🚶", title: "Daily Walking", desc: "30 minutes of brisk walking to improve overall health.", tags: ["Cardio", "30 min", "Daily"] },
    { icon: "🧘", title: "Yoga & Stretching", desc: "Gentle flexibility work to enhance well-being.", tags: ["Flexibility", "20 min", "4x/week"] },
    { icon: "💪", title: "Bodyweight Training", desc: "Squats, pushups, planks for functional strength.", tags: ["Strength", "15 min", "3x/week"] }
  ]
};

// ══════════════════════════════════════════════
// INIT — Load from sessionStorage
// ══════════════════════════════════════════════
let DATA = null;
let isNonVeg = false;

function init() {
  const raw = sessionStorage.getItem('nutricheck_results');
  if (!raw) {
    document.getElementById('noDataBanner').style.display = 'block';
    return;
  }

  DATA = JSON.parse(raw);
  const defs = DATA.deficiencies || [];

  if (defs.length === 0) {
    document.getElementById('allClearSection').style.display = 'block';
    document.getElementById('allClearMsg').textContent = DATA.summary || 'No deficiencies detected.';
    if (DATA.raw_entities) {
      document.getElementById('severity-section').style.display = 'block';
      try { renderRawScores(); } catch(e) { console.error('renderRawScores error:', e); }
    }
    return;
  }

  // Show all sections explicitly
  ['severity-section', 'diet-section', 'exercise-section'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.style.display = 'block';
  });

  try { renderSeverity();  } catch(e) { console.error('renderSeverity error:', e); }
  try { renderRawScores(); } catch(e) { console.error('renderRawScores error:', e); }
  try { renderDiet();      } catch(e) { console.error('renderDiet error:', e); }
  try { renderExercise();  } catch(e) { console.error('renderExercise error:', e); }
}

// ══════════════════════════════════════════════
// SEVERITY CARDS
// ══════════════════════════════════════════════
function getSeverity(confidence) {
  if (confidence >= 0.7) return { label: 'High', cls: 'high', color: '#ef4444' };
  if (confidence >= 0.45) return { label: 'Moderate', cls: 'moderate', color: '#f59e0b' };
  return { label: 'Mild', cls: 'mild', color: '#10b981' };
}

function renderSeverity() {
  const grid = document.getElementById('severityCards');
  grid.innerHTML = DATA.deficiencies.map(d => {
    const sev = getSeverity(d.confidence);
    const pct = Math.round(d.confidence * 100);
    return `
      <div class="sev-card">
        <div class="sev-card__bar" style="background:${sev.color}"></div>
        <div class="sev-card__nutrient">${d.nutrient}</div>
        <span class="sev-card__badge sev-card__badge--${sev.cls}">● ${sev.label} Severity</span>
        <div class="sev-card__gauge">
          <div class="sev-card__gauge-bar">
            <div class="sev-card__gauge-fill" style="width:${pct}%; background:${sev.color}"></div>
          </div>
          <div class="sev-card__pct" style="color:${sev.color}">${pct}%</div>
        </div>
      </div>`;
  }).join('');
}


// ══════════════════════════════════════════════
// RAW SCORES
// ══════════════════════════════════════════════
function renderRawScores() {
  const grid = document.getElementById('rawScoresGrid');
  const entities = DATA.raw_entities || [];
  grid.innerHTML = entities.map(e => {
    const pct = Math.round(e.score * 100);
    return `<div class="raw-chip"><span>${e.nutrient}</span><span class="raw-chip__score">${pct}%</span></div>`;
  }).join('');
}

// ══════════════════════════════════════════════
// DIETARY PLAN (with Veg/Non-Veg toggle)
// ══════════════════════════════════════════════
function toggleDietMode() {
  isNonVeg = document.getElementById('dietToggle').checked;
  document.getElementById('toggleLabelVeg').classList.toggle('active', !isNonVeg);
  document.getElementById('toggleLabelNv').classList.toggle('active', isNonVeg);
  renderDiet();
}

function renderDiet() {
  const grid = document.getElementById('dietCards');
  if (!grid) return;
  const mode = isNonVeg ? 'nonveg' : 'veg';
  const defs = DATA.deficiencies || [];

  grid.innerHTML = defs.map(d => {
    const diet = DIET_DATA[d.nutrient] || DIET_DATA["Iron"];
    const foods = diet[mode] || diet.veg;
    return `
      <div class="diet-card">
        <div class="diet-card__nutrient">${d.nutrient} Recovery</div>
        <div class="diet-card__group">
          <div class="diet-card__group-title diet-card__group-title--take">✅ Foods to Take</div>
          <ul>${foods.take.map(f => `<li>• ${f}</li>`).join('')}</ul>
        </div>
        <div class="diet-card__group">
          <div class="diet-card__group-title diet-card__group-title--avoid">🚫 Foods to Avoid</div>
          <ul>${foods.avoid.map(f => `<li>✕ ${f}</li>`).join('')}</ul>
        </div>
      </div>`;
  }).join('');

  // Null-safe toggle label update
  const vegLabel = document.getElementById('toggleLabelVeg');
  const nvLabel  = document.getElementById('toggleLabelNv');
  if (vegLabel) vegLabel.classList.toggle('active', !isNonVeg);
  if (nvLabel)  nvLabel.classList.toggle('active', isNonVeg);
}

// ══════════════════════════════════════════════
// EXERCISE RECOMMENDATIONS
// ══════════════════════════════════════════════
function renderExercise() {
  const grid = document.getElementById('exerciseCards');
  const defs = DATA.deficiencies || [];
  
  // Collect unique exercises from all deficiencies
  const seen = new Set();
  const exercises = [];
  defs.forEach(d => {
    const exList = EXERCISE_DATA[d.nutrient] || EXERCISE_DATA["default"];
    exList.forEach(ex => {
      if (!seen.has(ex.title)) { seen.add(ex.title); exercises.push(ex); }
    });
  });

  // If nothing matched, use defaults
  if (exercises.length === 0) {
    EXERCISE_DATA["default"].forEach(ex => exercises.push(ex));
  }

  grid.innerHTML = exercises.map(ex => `
    <div class="ex-card">
      <div class="ex-card__icon">${ex.icon}</div>
      <div class="ex-card__title">${ex.title}</div>
      <div class="ex-card__desc">${ex.desc}</div>
      <div class="ex-card__meta">
        ${ex.tags.map(t => `<span class="ex-card__tag">${t}</span>`).join('')}
      </div>
    </div>
  `).join('');
}

// ── Boot ──
document.addEventListener('DOMContentLoaded', init);
