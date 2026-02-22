/**
 * DefectLens — Frontend Application Logic
 * Camera capture, API integration, and UI management
 */

// ============================================================
// Configuration
// ============================================================
const API_BASE = window.location.origin;

// ============================================================
// State
// ============================================================
let cameraStream = null;
let cameraActive = false;
let capturedBlob = null;
let trainFiles = [];

// ============================================================
// Initialization
// ============================================================
document.addEventListener('DOMContentLoaded', () => {
    loadStats();
    loadCategories();
    setupDragDrop();
});

// ============================================================
// Tab Navigation
// ============================================================
function switchTab(tabName) {
    // Update buttons
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.tab === tabName);
    });

    // Update content
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.toggle('active', content.id === `tab-${tabName}`);
    });

    // Refresh data when switching to dashboard or train
    if (tabName === 'dashboard') loadStats();
    if (tabName === 'train') loadCategories();
}

// ============================================================
// Camera Functions
// ============================================================
async function toggleCamera() {
    const btn = document.getElementById('btnStartCamera');
    const captureBtn = document.getElementById('btnCapture');
    const video = document.getElementById('cameraFeed');
    const placeholder = document.getElementById('cameraPlaceholder');
    const overlay = document.getElementById('cameraOverlay');
    const preview = document.getElementById('capturedImage');

    if (cameraActive) {
        // Stop camera
        if (cameraStream) {
            cameraStream.getTracks().forEach(track => track.stop());
            cameraStream = null;
        }
        video.style.display = 'none';
        overlay.style.display = 'none';
        placeholder.style.display = 'flex';
        btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="2" y="6" width="20" height="14" rx="2"/><circle cx="12" cy="13" r="4"/></svg> Start Camera`;
        captureBtn.disabled = true;
        cameraActive = false;
        return;
    }

    try {
        // Request camera with preference for rear camera (environment)
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: { ideal: 'environment' },
                width: { ideal: 1280 },
                height: { ideal: 960 }
            }
        });

        video.srcObject = cameraStream;
        video.style.display = 'block';
        placeholder.style.display = 'none';
        overlay.style.display = 'flex';
        preview.style.display = 'none';

        btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg> Stop Camera`;
        captureBtn.disabled = false;
        cameraActive = true;

        showToast('Camera started', 'success');
    } catch (err) {
        console.error('Camera error:', err);
        showToast(`Camera access denied: ${err.message}`, 'error');
    }
}

function captureImage() {
    const video = document.getElementById('cameraFeed');
    const canvas = document.getElementById('captureCanvas');
    const preview = document.getElementById('capturedImage');
    const overlay = document.getElementById('cameraOverlay');
    const checkBtn = document.getElementById('btnCheck');

    if (!cameraActive) return;

    // Draw video frame to canvas
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0);

    // Convert to blob
    canvas.toBlob((blob) => {
        capturedBlob = blob;

        // Show preview
        const url = URL.createObjectURL(blob);
        preview.src = url;
        preview.style.display = 'block';
        video.style.display = 'none';
        overlay.style.display = 'none';

        // Enable check button
        checkBtn.disabled = false;

        showToast('Image captured!', 'success');
    }, 'image/jpeg', 0.92);
}

function handleFileUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    const preview = document.getElementById('capturedImage');
    const placeholder = document.getElementById('cameraPlaceholder');
    const overlay = document.getElementById('cameraOverlay');
    const video = document.getElementById('cameraFeed');
    const checkBtn = document.getElementById('btnCheck');

    // Read file as blob
    capturedBlob = file;

    // Show preview
    const url = URL.createObjectURL(file);
    preview.src = url;
    preview.style.display = 'block';
    placeholder.style.display = 'none';
    overlay.style.display = 'none';
    video.style.display = 'none';

    // Enable check button
    checkBtn.disabled = false;

    showToast(`Loaded: ${file.name}`, 'info');
    event.target.value = ''; // Reset file input
}

// ============================================================
// Defect Detection
// ============================================================
async function checkDefect() {
    if (!capturedBlob) {
        showToast('Please capture or upload an image first', 'error');
        return;
    }

    const btn = document.getElementById('btnCheck');
    const resultCard = document.getElementById('resultCard');

    // Show loading state
    btn.classList.add('loading');
    btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 11l3 3L22 4"/></svg> Analyzing...`;

    try {
        const formData = new FormData();
        formData.append('file', capturedBlob, 'capture.jpg');

        const response = await fetch(`${API_BASE}/predict`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            const errData = await response.json().catch(() => ({}));
            throw new Error(errData.detail || `Server error: ${response.status}`);
        }

        const result = await response.json();
        displayResult(result);

    } catch (err) {
        console.error('Prediction error:', err);
        showToast(`Error: ${err.message}`, 'error');
    } finally {
        btn.classList.remove('loading');
        btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 11l3 3L22 4"/><path d="M21 12v7a2 2 0 01-2 2H5a2 2 0 01-2-2V5a2 2 0 012-2h11"/></svg> Check for Defects`;
    }
}

function displayResult(result) {
    const card = document.getElementById('resultCard');
    const icon = document.getElementById('resultIcon');
    const statusEl = document.getElementById('resultStatus');
    const defectEl = document.getElementById('resultDefect');
    const confValue = document.getElementById('confidenceValue');
    const confFill = document.getElementById('confidenceFill');
    const scoresGrid = document.getElementById('scoresGrid');
    const timeEl = document.getElementById('inferenceTime');
    const header = document.getElementById('resultHeader');

    card.style.display = 'block';

    // Status display
    const statusClass = result.status === 'PASS' ? 'pass' :
                        result.status === 'FAIL' ? 'fail' : 'uncertain';

    icon.className = `result-icon ${statusClass}`;
    icon.textContent = result.status === 'PASS' ? '✅' :
                       result.status === 'FAIL' ? '❌' : '⚠️';

    statusEl.className = statusClass;
    statusEl.textContent = result.status === 'PASS' ? '✅ PASS' :
                           result.status === 'FAIL' ? '❌ FAIL' : '⚠️ UNCERTAIN';

    const defectLabel = result.defect_type === 'none' ? 'No defects detected' :
                        result.defect_type === 'uncertain' ? 'Confidence too low to determine' :
                        `Defect: ${result.defect_type.replace(/_/g, ' ')}`;
    defectEl.textContent = defectLabel;

    // Confidence
    const conf = Math.round(result.confidence);
    confValue.textContent = `${conf}%`;
    confFill.style.width = `${Math.min(conf, 100)}%`;
    confFill.className = `confidence-fill ${conf < 40 ? 'low' : conf < 65 ? 'medium' : ''}`;

    // All scores
    scoresGrid.innerHTML = '';
    if (result.all_scores) {
        const sorted = Object.entries(result.all_scores).sort((a, b) => b[1] - a[1]);
        sorted.forEach(([cat, score]) => {
            const isBest = cat === Object.keys(result.all_scores).reduce((a, b) =>
                result.all_scores[a] > result.all_scores[b] ? a : b);
            scoresGrid.innerHTML += `
                <div class="score-item ${isBest ? 'best' : ''}">
                    <span class="label">${cat.replace(/_/g, ' ')}</span>
                    <span class="value">${Math.round(score)}%</span>
                </div>`;
        });
    }

    // Message (if model not ready)
    if (result.message) {
        defectEl.textContent = result.message;
    }

    // Inference time
    timeEl.textContent = result.inference_time_ms
        ? `Inference: ${result.inference_time_ms}ms`
        : '';

    // Scroll to result
    card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ============================================================
// Training / Sample Upload
// ============================================================
async function loadCategories() {
    try {
        const response = await fetch(`${API_BASE}/categories`);
        const data = await response.json();

        const select = document.getElementById('trainCategory');
        const currentValue = select.value;

        // Keep the first option, replace the rest
        select.innerHTML = '<option value="">Select category...</option>';
        data.categories.forEach(cat => {
            const option = document.createElement('option');
            option.value = cat;
            option.textContent = cat.replace(/_/g, ' ');
            select.appendChild(option);
        });

        // Restore selection
        if (currentValue) select.value = currentValue;

        // Update model status badge
        updateModelStatus();

    } catch (err) {
        console.error('Failed to load categories:', err);
    }
}

function handleCategoryChange() {
    updateUploadButton();
}

function showNewCategoryInput() {
    document.getElementById('newCategoryInput').style.display = 'flex';
    document.getElementById('newCategoryName').focus();
}

function hideNewCategoryInput() {
    document.getElementById('newCategoryInput').style.display = 'none';
    document.getElementById('newCategoryName').value = '';
}

async function createCategory() {
    const name = document.getElementById('newCategoryName').value.trim();
    if (!name) {
        showToast('Enter a category name', 'error');
        return;
    }

    try {
        const formData = new FormData();
        formData.append('name', name);

        const response = await fetch(`${API_BASE}/add_category`, {
            method: 'POST',
            body: formData,
        });

        const data = await response.json();
        showToast(data.message, 'success');

        hideNewCategoryInput();
        await loadCategories();

        // Select the new category
        document.getElementById('trainCategory').value = data.category;

    } catch (err) {
        showToast(`Error: ${err.message}`, 'error');
    }
}

function handleTrainUpload(event) {
    const files = Array.from(event.target.files);
    trainFiles = files;

    const preview = document.getElementById('uploadPreview');
    preview.innerHTML = '';

    files.forEach(file => {
        const img = document.createElement('img');
        img.src = URL.createObjectURL(file);
        img.className = 'preview-thumb';
        img.alt = file.name;
        preview.appendChild(img);
    });

    updateUploadButton();
    event.target.value = ''; // Reset
}

function updateUploadButton() {
    const btn = document.getElementById('btnUploadSamples');
    const category = document.getElementById('trainCategory').value;
    btn.disabled = !category || trainFiles.length === 0;
}

async function uploadTrainingSamples() {
    const category = document.getElementById('trainCategory').value;
    if (!category || trainFiles.length === 0) return;

    const btn = document.getElementById('btnUploadSamples');
    const progress = document.getElementById('uploadProgress');
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progressText');

    btn.disabled = true;
    progress.style.display = 'flex';

    let uploaded = 0;
    const total = trainFiles.length;

    for (const file of trainFiles) {
        try {
            const formData = new FormData();
            formData.append('file', file);
            formData.append('category', category);

            await fetch(`${API_BASE}/add_sample`, {
                method: 'POST',
                body: formData,
            });

            uploaded++;
            const percent = Math.round((uploaded / total) * 100);
            progressFill.style.width = `${percent}%`;
            progressText.textContent = `${uploaded}/${total}`;

        } catch (err) {
            console.error(`Failed to upload ${file.name}:`, err);
        }
    }

    showToast(`Uploaded ${uploaded}/${total} images to "${category}"`, 'success');

    // Reset
    trainFiles = [];
    document.getElementById('uploadPreview').innerHTML = '';
    updateUploadButton();

    setTimeout(() => {
        progress.style.display = 'none';
        progressFill.style.width = '0%';
    }, 1500);

    // Refresh stats
    loadStats();
}

// ============================================================
// Model Update
// ============================================================
async function updateModel() {
    const btn = document.getElementById('btnUpdateModel');
    const statusEl = document.getElementById('updateStatus');

    btn.disabled = true;
    btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 11-2.12-9.36L23 10"/></svg> Building Index...`;
    statusEl.textContent = 'Computing embeddings for all images...';
    statusEl.className = 'update-status';

    try {
        const response = await fetch(`${API_BASE}/update_index`, { method: 'POST' });
        const data = await response.json();

        if (data.success) {
            statusEl.textContent = `✓ ${data.message} (${data.build_time_ms}ms)`;
            statusEl.className = 'update-status success';
            showToast('Model updated successfully!', 'success');
        } else {
            statusEl.textContent = `⚠ ${data.message}`;
            statusEl.className = 'update-status error';
            showToast(data.message, 'error');
        }

        updateModelStatus();
        loadStats();

    } catch (err) {
        statusEl.textContent = `✗ Error: ${err.message}`;
        statusEl.className = 'update-status error';
        showToast(`Update failed: ${err.message}`, 'error');
    } finally {
        btn.disabled = false;
        btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 11-2.12-9.36L23 10"/></svg> Update Model Index`;
    }
}

// ============================================================
// Dashboard / Stats
// ============================================================
async function loadStats() {
    try {
        const response = await fetch(`${API_BASE}/stats`);
        const data = await response.json();

        document.getElementById('statTotalImages').textContent = data.total_images || 0;
        document.getElementById('statCategories').textContent = data.total_categories || 0;
        document.getElementById('statModelReady').textContent = data.model_ready ? '✓ Ready' : '—';

        // Category breakdown
        const list = document.getElementById('categoryList');
        const stats = data.stats || {};

        if (Object.keys(stats).length === 0) {
            list.innerHTML = '<p class="empty-state">No categories yet. Add samples in the Train tab.</p>';
            return;
        }

        const indexedCats = data.indexed_categories || [];
        list.innerHTML = Object.entries(stats)
            .sort((a, b) => b[1] - a[1])
            .map(([cat, count]) => `
                <div class="category-item ${indexedCats.includes(cat) ? 'indexed' : ''}">
                    <span class="cat-name">${cat.replace(/_/g, ' ')}</span>
                    <span class="cat-count">${count} image${count !== 1 ? 's' : ''}</span>
                </div>
            `).join('');

    } catch (err) {
        console.error('Failed to load stats:', err);
    }
}

async function updateModelStatus() {
    try {
        const response = await fetch(`${API_BASE}/stats`);
        const data = await response.json();

        const badge = document.getElementById('modelStatus');
        const dot = badge.querySelector('.status-dot');
        const text = badge.querySelector('.status-text');

        if (data.model_ready) {
            dot.className = 'status-dot ready';
            text.textContent = 'Model Ready';
        } else if (data.total_images > 0) {
            dot.className = 'status-dot';
            text.textContent = 'Needs Update';
        } else {
            dot.className = 'status-dot error';
            text.textContent = 'No Data';
        }
    } catch (err) {
        const badge = document.getElementById('modelStatus');
        badge.querySelector('.status-dot').className = 'status-dot error';
        badge.querySelector('.status-text').textContent = 'Offline';
    }
}

// ============================================================
// Drag & Drop
// ============================================================
function setupDragDrop() {
    const zone = document.getElementById('uploadZone');
    if (!zone) return;

    zone.addEventListener('dragover', (e) => {
        e.preventDefault();
        zone.classList.add('dragover');
    });

    zone.addEventListener('dragleave', () => {
        zone.classList.remove('dragover');
    });

    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.classList.remove('dragover');

        const files = Array.from(e.dataTransfer.files).filter(f => f.type.startsWith('image/'));
        if (files.length > 0) {
            trainFiles = files;

            const preview = document.getElementById('uploadPreview');
            preview.innerHTML = '';
            files.forEach(file => {
                const img = document.createElement('img');
                img.src = URL.createObjectURL(file);
                img.className = 'preview-thumb';
                img.alt = file.name;
                preview.appendChild(img);
            });

            updateUploadButton();
            showToast(`${files.length} image(s) ready`, 'info');
        }
    });
}

// ============================================================
// Toast Notifications
// ============================================================
function showToast(message, type = 'info') {
    const container = document.getElementById('toastContainer');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);

    setTimeout(() => {
        if (toast.parentNode) toast.parentNode.removeChild(toast);
    }, 3000);
}
