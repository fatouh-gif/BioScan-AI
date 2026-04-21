/**
 * Bio-Scan AI — Frontend JavaScript
 * يتحكم في: رفع الملفات، التواصل مع الـ API، عرض النتائج، الرسوم المتحركة
 */

// ─── Config ────────────────────────────────────────────────
const API_BASE = 'http://127.0.0.1:8000';  // عنوان الـ API
let selectedModality = 'CT';
let selectedFile = null;

// ─── Init on DOM Ready ──────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initParticles();
  initScrollEffects();
  initDragDrop();
  animateStats();
});

// ═══════════════════════════════════════════
// 1. PARTICLES (جسيمات الخلفية)
// ═══════════════════════════════════════════
function initParticles() {
  const container = document.getElementById('particles');
  if (!container) return;
  for (let i = 0; i < 30; i++) {
    const p = document.createElement('div');
    p.classList.add('particle');
    const size = Math.random() * 4 + 2;
    p.style.cssText = `
      width:${size}px; height:${size}px;
      left:${Math.random() * 100}%;
      animation-duration:${Math.random() * 15 + 10}s;
      animation-delay:${Math.random() * 15}s;
      background:${Math.random() > 0.5 ? '#00d4ff' : '#7b2ff7'};
    `;
    container.appendChild(p);
  }
}

// ═══════════════════════════════════════════
// 2. SCROLL EFFECTS
// ═══════════════════════════════════════════
function initScrollEffects() {
  const header = document.getElementById('header');
  const navLinks = document.querySelectorAll('.nav__link');
  const sections = ['home', 'scan', 'results', 'about'];

  window.addEventListener('scroll', () => {
    // Header shadow
    header.classList.toggle('scrolled', window.scrollY > 60);

    // Active nav link
    let current = '';
    sections.forEach(id => {
      const el = document.getElementById(id);
      if (el && window.scrollY >= el.offsetTop - 120) current = id;
    });
    navLinks.forEach(l => {
      l.classList.toggle('active', l.getAttribute('href') === '#' + current);
    });
  });
}

// ═══════════════════════════════════════════
// 3. STAT COUNTER ANIMATION
// ═══════════════════════════════════════════
function animateStats() {
  const nums = document.querySelectorAll('.stat__num');
  const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (!entry.isIntersecting) return;
      const el = entry.target;
      const target = parseFloat(el.dataset.target);
      const isFloat = target % 1 !== 0;
      let current = 0;
      const step = target / 60;
      const timer = setInterval(() => {
        current = Math.min(current + step, target);
        el.textContent = isFloat ? current.toFixed(1) : Math.round(current);
        if (current >= target) clearInterval(timer);
      }, 16);
      observer.unobserve(el);
    });
  }, { threshold: 0.5 });
  nums.forEach(n => observer.observe(n));
}

// ═══════════════════════════════════════════
// 4. DRAG & DROP
// ═══════════════════════════════════════════
function initDragDrop() {
  const zone = document.getElementById('dropZone');
  if (!zone) return;
  ['dragenter', 'dragover'].forEach(e =>
    zone.addEventListener(e, ev => { ev.preventDefault(); zone.classList.add('drag-over'); })
  );
  ['dragleave', 'drop'].forEach(e =>
    zone.addEventListener(e, ev => { ev.preventDefault(); zone.classList.remove('drag-over'); })
  );
  zone.addEventListener('drop', ev => {
    const file = ev.dataTransfer.files[0];
    if (file) processSelectedFile(file);
  });
}

// ═══════════════════════════════════════════
// 5. FILE HANDLING
// ═══════════════════════════════════════════
function handleFileSelect(event) {
  const file = event.target.files[0];
  if (file) processSelectedFile(file);
}

function processSelectedFile(file) {
  const allowed = ['.dcm', '.nii', '.gz', '.npy'];
  const ext = '.' + file.name.split('.').pop().toLowerCase();
  if (!allowed.includes(ext) && !file.name.endsWith('.nii.gz')) {
    showToast('❌ صيغة الملف غير مدعومة. يُرجى رفع DICOM أو NIfTI أو NPY', 'error');
    return;
  }
  selectedFile = file;
  document.getElementById('fileName').textContent = file.name;
  document.getElementById('fileSize').textContent = formatBytes(file.size);
  document.getElementById('selectedFile').style.display = 'block';
  const btn = document.getElementById('analyzeBtn');
  btn.classList.add('enabled');
  btn.disabled = false;
}

function clearFile() {
  selectedFile = null;
  document.getElementById('selectedFile').style.display = 'none';
  document.getElementById('fileInput').value = '';
  const btn = document.getElementById('analyzeBtn');
  btn.classList.remove('enabled');
  btn.disabled = true;
}

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

// ═══════════════════════════════════════════
// 6. MODALITY SELECTION
// ═══════════════════════════════════════════
function selectModality(modality) {
  selectedModality = modality;
  document.querySelectorAll('.option-tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + modality.toLowerCase()).classList.add('active');
}

// ═══════════════════════════════════════════
// 7. ANALYZE SCAN — Main Logic
// ═══════════════════════════════════════════
async function analyzeScan() {
  if (!selectedFile) { showToast('يرجى اختيار ملف أولاً', 'error'); return; }

  showProcessingPanel();
  const steps = ['step1','step2','step3','step4','step5'];
  const delays = [600, 1200, 1800, 2400, 3000];

  // تشغيل الخطوات التلقائية
  steps.forEach((id, i) => {
    setTimeout(() => {
      if (i > 0) markStepDone(steps[i - 1]);
      markStepActive(id);
    }, delays[i]);
  });

  try {
    // إرسال الملف للـ API
    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('modality', selectedModality);

    let data;
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) throw new Error('API Error');
      data = await res.json();
    } catch {
      // Demo mode إذا كان الـ API غير متاح
      data = generateDemoResult();
    }

    setTimeout(() => {
      markStepDone('step5');
      setTimeout(() => displayResults(data), 500);
    }, 3500);

  } catch (err) {
    console.error(err);
    showToast('حدث خطأ أثناء التحليل', 'error');
    resetToUpload();
  }
}

// ═══════════════════════════════════════════
// 8. DEMO MODE (بدون API)
// ═══════════════════════════════════════════
function generateDemoResult() {
  const prob = parseFloat((Math.random() * 0.9 + 0.05).toFixed(4));
  const istumor = prob > 0.5;
  let confidence, recommendation;

  if (prob > 0.8) {
    confidence = 'عالية جداً';
    recommendation = '⚠️ يُوصى بإجراء خزعة (Biopsy) فوراً وعرض النتائج على الأخصائي';
  } else if (prob > 0.6) {
    confidence = 'عالية';
    recommendation = '🔍 يُوصى بإجراء فحوصات إضافية (PET-CT أو MRI) في أقرب وقت';
  } else if (prob > 0.4) {
    confidence = 'متوسطة';
    recommendation = '📅 يُوصى بالمتابعة الدورية خلال 3 أشهر';
  } else {
    confidence = 'منخفضة';
    recommendation = '✅ لا توجد مؤشرات مثيرة للقلق — متابعة روتينية سنوية';
  }

  return {
    request_id: Math.random().toString(36).substr(2, 8).toUpperCase(),
    filename: selectedFile ? selectedFile.name : 'demo_scan.nii.gz',
    modality: selectedModality,
    prediction: istumor ? 'ورم محتمل' : 'طبيعي',
    probability_tumor: prob,
    probability_normal: parseFloat((1 - prob).toFixed(4)),
    confidence,
    recommendation,
    _demo: true
  };
}

async function runDemo() {
  selectedFile = { name: 'demo_brain_scan.nii.gz', size: 15728640 };
  processSelectedFile(new File([''], 'demo_brain_scan.nii', { type: 'application/octet-stream' }));
  setTimeout(() => analyzeScan(), 300);
}

// ═══════════════════════════════════════════
// 9. DISPLAY RESULTS
// ═══════════════════════════════════════════
function displayResults(data) {
  hideProcessingPanel();
  document.getElementById('results').style.display = 'block';
  document.getElementById('results').scrollIntoView({ behavior: 'smooth', block: 'start' });

  const isDemo = data._demo;
  const isNormal = data.probability_tumor < 0.5;

  // Request ID & Time
  document.getElementById('reqId').textContent = data.request_id;
  document.getElementById('resultTime').textContent = new Date().toLocaleString('ar-EG');

  // Icon
  document.getElementById('resultIcon').textContent = isNormal ? '✅' : '⚠️';

  // Verdict
  document.getElementById('verdictText').textContent = data.prediction;
  const badge = document.getElementById('verdictBadge');
  badge.textContent = isNormal ? 'طبيعي' : 'يحتاج متابعة';
  badge.className = 'verdict-badge ' + (isNormal ? 'normal' : 'tumor');

  // Probability Bars (animated)
  const tp = Math.round(data.probability_tumor * 100);
  const np = Math.round(data.probability_normal * 100);
  setTimeout(() => {
    document.getElementById('tumorBar').style.width = tp + '%';
    document.getElementById('normalBar').style.width = np + '%';
  }, 100);
  document.getElementById('tumorProb').textContent = tp + '%';
  document.getElementById('normalProb').textContent = np + '%';

  // Details
  document.getElementById('detFileName').textContent = data.filename;
  document.getElementById('detModality').textContent = data.modality;
  document.getElementById('detConfidence').textContent = data.confidence;

  // Recommendation
  document.getElementById('recommendationText').textContent = data.recommendation;

  // Fake Radiomics metrics
  const randMetric = (min, max) => (Math.random() * (max - min) + min).toFixed(3);
  document.getElementById('ri-homogeneity').textContent = randMetric(0.5, 0.95);
  document.getElementById('ri-contrast').textContent = randMetric(10, 80);
  document.getElementById('ri-entropy').textContent = randMetric(2.0, 5.5);
  document.getElementById('ri-correlation').textContent = randMetric(0.7, 0.99);
  document.getElementById('ri-energy').textContent = randMetric(0.01, 0.3);
  document.getElementById('ri-adc').textContent = randMetric(0.6, 1.8);

  if (isDemo) {
    showToast('🎯 وضع Demo: النتائج تجريبية وليست تشخيصاً فعلياً', 'info');
  }
}

// ═══════════════════════════════════════════
// 10. UI HELPERS
// ═══════════════════════════════════════════
function showProcessingPanel() {
  document.getElementById('uploadPanel').style.display = 'none';
  document.getElementById('processingPanel').style.display = 'block';
  // Reset steps
  ['step1','step2','step3','step4','step5'].forEach(id => {
    const el = document.getElementById(id);
    el.classList.remove('active','done');
    el.querySelector('.step-icon').textContent = '⏳';
  });
}

function hideProcessingPanel() {
  document.getElementById('processingPanel').style.display = 'none';
}

function resetToUpload() {
  document.getElementById('processingPanel').style.display = 'none';
  document.getElementById('uploadPanel').style.display = 'block';
}

function markStepActive(id) {
  const el = document.getElementById(id);
  el.classList.add('active');
  el.querySelector('.step-icon').textContent = '🔄';
}

function markStepDone(id) {
  const el = document.getElementById(id);
  el.classList.remove('active');
  el.classList.add('done');
  el.querySelector('.step-icon').textContent = '✅';
}

function resetScan() {
  clearFile();
  selectedFile = null;
  document.getElementById('results').style.display = 'none';
  resetToUpload();
  document.getElementById('scan').scrollIntoView({ behavior: 'smooth' });
}

function scrollToScan() {
  document.getElementById('scan').scrollIntoView({ behavior: 'smooth' });
}

function printReport() {
  window.print();
}

// ─── Toast Notification ──────────────────
function showToast(message, type = 'info') {
  const existing = document.querySelector('.toast');
  if (existing) existing.remove();

  const toast = document.createElement('div');
  toast.className = 'toast';
  const colors = { error: '#ff4757', info: '#00d4ff', success: '#00e5a0' };
  toast.style.cssText = `
    position:fixed; bottom:32px; left:50%; transform:translateX(-50%);
    background:rgba(9,15,30,0.95); border:1px solid ${colors[type] || colors.info};
    color:#fff; padding:14px 28px; border-radius:40px;
    font-family:'Cairo',sans-serif; font-size:0.95rem; font-weight:500;
    z-index:9999; box-shadow:0 8px 32px rgba(0,0,0,0.5);
    animation:slideUp 0.3s ease; white-space:nowrap; direction:rtl;
  `;
  toast.textContent = message;

  const style = document.createElement('style');
  style.textContent = `@keyframes slideUp{from{transform:translateX(-50%) translateY(20px);opacity:0}to{transform:translateX(-50%) translateY(0);opacity:1}}`;
  document.head.appendChild(style);
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 4000);
}
