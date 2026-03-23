/* ─────────────────────────────────────────────
   EmbedGen · app.js
   All logic for file handling, chunking,
   and embedding API calls.
───────────────────────────────────────────── */

let fileContent      = null;
let fileName         = '';
let embeddingResults = null;
let activeTab        = 'file'; // 'file' | 'paste'

/* ── Init ─────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  initDragDrop();
  onModelChange(); // populate chunk info bar with defaults
});

/* ── Drag & Drop ──────────────────────────── */
function initDragDrop() {
  const dz = document.getElementById('dropZone');
  dz.addEventListener('dragover',  e => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragleave', ()  => dz.classList.remove('dragover'));
  dz.addEventListener('drop', e => {
    e.preventDefault();
    dz.classList.remove('dragover');
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });
}

/* ── File Handling ────────────────────────── */
function handleFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = e => {
    fileContent = e.target.result;
    fileName    = file.name;
    document.getElementById('fileName').textContent = file.name;
    document.getElementById('fileSize').textContent = formatBytes(file.size);
    document.getElementById('fileInfo').classList.add('visible');
    checkReady();
  };
  reader.readAsText(file);
}

function removeFile() {
  fileContent = null;
  fileName    = '';
  document.getElementById('fileInfo').classList.remove('visible');
  document.getElementById('fileInput').value = '';
  checkReady();
}

function checkReady() {
  const hasFile  = activeTab === 'file'  && fileContent;
  const hasPaste = activeTab === 'paste' && document.getElementById('pasteText').value.trim().length > 0;
  document.getElementById('generateBtn').disabled = !(hasFile || hasPaste);
}

/* ── Tab switching ────────────────────────── */
function switchTab(tab) {
  activeTab = tab;

  document.getElementById('tabFile').classList.toggle('active',  tab === 'file');
  document.getElementById('tabPaste').classList.toggle('active', tab === 'paste');
  document.getElementById('panelFile').classList.toggle('active',  tab === 'file');
  document.getElementById('panelPaste').classList.toggle('active', tab === 'paste');

  // Clear the other source so there's no ambiguity
  if (tab === 'file')  { document.getElementById('pasteText').value = ''; updatePasteMeta(); }
  if (tab === 'paste') { fileContent = null; fileName = ''; document.getElementById('fileInfo').classList.remove('visible'); }

  checkReady();
}

/* ── Paste text ───────────────────────────── */
function onPasteInput() {
  updatePasteMeta();
  checkReady();
}

function updatePasteMeta() {
  const val = document.getElementById('pasteText').value;
  document.getElementById('pasteCharCount').textContent = val.length.toLocaleString();
  document.getElementById('pasteWordCount').textContent =
    val.trim() ? val.trim().split(/\s+/).length.toLocaleString() : '0';
}

/* ── Model change ─────────────────────────── */
function onModelChange() {
  const [provider] = document.getElementById('modelSelect').value.split('|');

  // Show/hide MedGemma Vertex fields
  document.getElementById('medgemmaNote').style.display =
    provider === 'medgemma' ? 'block' : 'none';

  // Update auto-chunking info bar
  const { chunkSize, overlap, maxTokens } = getChunkConfig();
  document.getElementById('infoChunkSize').textContent    = chunkSize.toLocaleString();
  document.getElementById('infoChunkOverlap').textContent = overlap.toLocaleString();
  document.getElementById('infoMaxTokens').textContent    = typeof maxTokens === 'number'
    ? maxTokens.toLocaleString() : maxTokens;
}

/* ── UI helpers ───────────────────────────── */
function toggleApiVis() {
  const inp = document.getElementById('apiKey');
  inp.type = inp.type === 'password' ? 'text' : 'password';
}

function formatBytes(b) {
  if (b < 1024)    return b + ' B';
  if (b < 1048576) return (b / 1024).toFixed(1) + ' KB';
  return (b / 1048576).toFixed(2) + ' MB';
}

function showError(msg) {
  const box = document.getElementById('errorBox');
  box.textContent = '⚠ ' + msg;
  box.classList.add('visible');
}

function setLoading(on) {
  const btn     = document.getElementById('generateBtn');
  const spinner = document.getElementById('spinner');
  const txt     = document.getElementById('btnText');
  btn.disabled         = on;
  spinner.style.display = on ? 'block' : 'none';
  txt.textContent       = on ? 'Generating…' : '🌸 Generate Embeddings';
}

/* ── Text extraction ──────────────────────── */
function extractText(raw, fname) {
  const ext = fname.split('.').pop().toLowerCase();
  if (ext === 'json') {
    try { return JSON.stringify(JSON.parse(raw), null, 2); } catch { return raw; }
  }
  if (ext === 'html' || ext === 'htm') {
    const tmp = document.createElement('div');
    tmp.innerHTML = raw;
    return tmp.innerText || tmp.textContent || raw;
  }
  return raw;
}

/* ══════════════════════════════════════════
   MODEL CHUNKING CONFIG
   chunkSize  : chars per chunk
   overlap    : overlap between chunks (chars)
   maxTokens  : model's context/token limit (shown in UI for reference)
   rationale  : why these values were chosen
══════════════════════════════════════════ */
const MODEL_CHUNK_CONFIG = {
  // ── OpenAI ──────────────────────────────
  // text-embedding-3-small: 8191 token limit; sweet spot ~512 tokens ≈ 2048 chars
  'openai|text-embedding-3-small': { chunkSize: 2048, overlap: 256, maxTokens: 8191 },
  // text-embedding-3-large: same limit, benefits from slightly larger chunks for richer context
  'openai|text-embedding-3-large': { chunkSize: 2048, overlap: 256, maxTokens: 8191 },
  // ada-002: 8191 token limit; keep chunks moderate for best recall
  'openai|text-embedding-ada-002': { chunkSize: 1600, overlap: 200, maxTokens: 8191 },

  // ── Cohere ──────────────────────────────
  // embed-v3 models: 512 token limit; ~4 chars/token → 2048 chars max, use 1800 to stay safe
  'cohere|embed-english-v3.0':      { chunkSize: 1800, overlap: 180, maxTokens: 512 },
  'cohere|embed-multilingual-v3.0': { chunkSize: 1800, overlap: 180, maxTokens: 512 },

  // ── Google Gemini ────────────────────────
  // text-embedding-004: 2048 token limit; ~4 chars/token → up to 8192 chars
  'google|text-embedding-004': { chunkSize: 3000, overlap: 300, maxTokens: 2048 },

  // ── MedGemma (Vertex AI) ─────────────────
  // Medical domain: shorter, dense chunks preserve clinical context better
  'medgemma|medgemma-27b-it': { chunkSize: 1200, overlap: 200, maxTokens: 8192 },

  // ── Mistral ──────────────────────────────
  // mistral-embed: 8192 token limit; large chunks capture long-range semantics
  'mistral|mistral-embed': { chunkSize: 2500, overlap: 300, maxTokens: 8192 },

  // ── Voyage AI ────────────────────────────
  // voyage-3: 32000 token limit; can use larger chunks, ~600 tokens ≈ 2400 chars is optimal
  'voyage|voyage-3':      { chunkSize: 2400, overlap: 240, maxTokens: 32000 },
  // voyage-3-lite: same limit, lighter model; keep chunks smaller for efficiency
  'voyage|voyage-3-lite': { chunkSize: 1600, overlap: 160, maxTokens: 32000 },

  // ── Nomic ────────────────────────────────
  // nomic-embed-text-v1.5: 8192 token limit; optimised for 512-token chunks ≈ 2048 chars
  'nomic|nomic-embed-text-v1.5': { chunkSize: 2048, overlap: 256, maxTokens: 8192 },
};

/* Returns the chunking config for the currently selected model */
function getChunkConfig() {
  const key = document.getElementById('modelSelect').value;
  return MODEL_CHUNK_CONFIG[key] ?? { chunkSize: 1600, overlap: 160, maxTokens: '—' };
}

/* ── Chunking ─────────────────────────────── */
function chunkText(text, size, overlap) {
  const chunks = [];
  let i = 0;
  while (i < text.length) {
    chunks.push(text.slice(i, i + size));
    const next = i + size - overlap;
    if (next + overlap >= text.length && next < text.length) {
      chunks.push(text.slice(next));
      break;
    }
    i = next;
  }
  return chunks.filter(c => c.trim().length > 0);
}

/* ── Main generate ────────────────────────── */
async function generate() {
  const apiKey = document.getElementById('apiKey').value.trim();
  const [provider, model] = document.getElementById('modelSelect').value.split('|');

  document.getElementById('errorBox').classList.remove('visible');
  document.getElementById('outputSection').classList.remove('visible');

  if (!apiKey) { showError('Please enter your API key.'); return; }

  // Resolve text source
  let rawText;
  if (activeTab === 'paste') {
    rawText = document.getElementById('pasteText').value.trim();
    if (!rawText) { showError('Please paste some text first.'); return; }
  } else {
    rawText = extractText(fileContent, fileName);
  }

  const { chunkSize, overlap } = getChunkConfig();
  const chunks = chunkText(rawText, chunkSize, overlap);
  if (chunks.length === 0) { showError('No text content found in the file.'); return; }

  setLoading(true);

  try {
    let embeddings;

    switch (provider) {
      case 'openai':    embeddings = await callOpenAI(chunks, model, apiKey);  break;
      case 'cohere':    embeddings = await callCohere(chunks, model, apiKey);  break;
      case 'google':    embeddings = await callGoogle(chunks, model, apiKey);  break;
      case 'medgemma':  embeddings = await callMedGemma(chunks, apiKey);       break;
      case 'mistral':   embeddings = await callMistral(chunks, model, apiKey); break;
      case 'voyage':    embeddings = await callVoyage(chunks, model, apiKey);  break;
      case 'nomic':     embeddings = await callNomic(chunks, model, apiKey);   break;
      default: throw new Error('Unknown provider: ' + provider);
    }

    embeddingResults = {
      model, provider,
      chunkSize, overlap,
      chunks: chunks.map((c, i) => ({
        index: i,
        text:  c.slice(0, 80) + (c.length > 80 ? '…' : ''),
        embedding: embeddings[i]
      }))
    };

    renderOutput(embeddingResults);
  } catch (err) {
    showError('API Error: ' + err.message);
  } finally {
    setLoading(false);
  }
}

/* ── Output rendering ─────────────────────── */
function renderOutput(res) {
  document.getElementById('statChunks').textContent = res.chunks.length;
  document.getElementById('statDims').textContent   = res.chunks[0]?.embedding?.length ?? '?';
  document.getElementById('statModel').textContent  = res.provider.toUpperCase();

  document.getElementById('outputScroll').innerHTML = res.chunks.map(c => `
    <div class="chunk-block">
      <div class="chunk-idx">chunk #${c.index + 1} · "${c.text}"</div>
      <div class="chunk-vec">[<em>${c.embedding.slice(0, 6).map(v => v.toFixed(6)).join(', ')}</em>, … +${c.embedding.length - 6} more]</div>
    </div>
  `).join('');

  document.getElementById('outputSection').classList.add('visible');
}

/* ── Copy / Download ──────────────────────── */
function copyJSON() {
  if (!embeddingResults) return;
  navigator.clipboard.writeText(JSON.stringify(embeddingResults, null, 2));
  const btn = document.getElementById('copyBtn');
  btn.textContent = '✓ Copied!';
  btn.classList.add('ok');
  setTimeout(() => { btn.textContent = '⎘ Copy JSON'; btn.classList.remove('ok'); }, 2000);
}

function downloadJSON() {
  if (!embeddingResults) return;
  const blob = new Blob([JSON.stringify(embeddingResults, null, 2)], { type: 'application/json' });
  const a    = document.createElement('a');
  a.href     = URL.createObjectURL(blob);
  a.download = `embeddings_${embeddingResults.model}_${Date.now()}.json`;
  a.click();
}

/* ══════════════════════════════════════════
   EMBEDDING API CALLS
══════════════════════════════════════════ */

/* OpenAI ─────────────────────────────────── */
async function callOpenAI(texts, model, apiKey) {
  const results = [];
  for (const t of texts) {
    const r = await fetch('https://api.openai.com/v1/embeddings', {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${apiKey}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, input: t })
    });
    const d = await r.json();
    if (d.error) throw new Error(d.error.message);
    results.push(d.data[0].embedding);
  }
  return results;
}

/* Cohere ─────────────────────────────────── */
async function callCohere(texts, model, apiKey) {
  const r = await fetch('https://api.cohere.com/v1/embed', {
    method: 'POST',
    headers: { 'Authorization': `Bearer ${apiKey}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, texts, input_type: 'search_document' })
  });
  const d = await r.json();
  if (d.message) throw new Error(d.message);
  return d.embeddings;
}

/* Google Gemini ──────────────────────────── */
async function callGoogle(texts, model, apiKey) {
  const results = [];
  for (const t of texts) {
    const r = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${model}:embedContent?key=${apiKey}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content: { parts: [{ text: t }] } })
      }
    );
    const d = await r.json();
    if (d.error) throw new Error(d.error.message);
    results.push(d.embedding.values);
  }
  return results;
}

/* MedGemma via Vertex AI ─────────────────── */
async function callMedGemma(texts, accessToken) {
  const project  = document.getElementById('gcpProject').value.trim();
  const location = document.getElementById('gcpLocation').value.trim() || 'us-central1';
  const endpoint = document.getElementById('vertexEndpoint').value.trim();

  if (!project)  throw new Error('GCP Project ID is required for MedGemma.');
  if (!endpoint) throw new Error('Vertex AI Endpoint ID is required for MedGemma.');

  const url = `https://${location}-aiplatform.googleapis.com/v1/projects/${project}/locations/${location}/endpoints/${endpoint}:predict`;

  const results = [];
  for (const t of texts) {
    const r = await fetch(url, {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${accessToken}`,
        'Content-Type':  'application/json'
      },
      body: JSON.stringify({
        instances: [{ content: t }]
      })
    });
    const d = await r.json();
    if (d.error) throw new Error(d.error.message);
    // Vertex AI returns predictions array; embedding is in the first prediction
    const pred = d.predictions?.[0];
    const vec  = pred?.embeddings?.values ?? pred?.embedding ?? pred;
    if (!Array.isArray(vec)) throw new Error('Unexpected MedGemma response shape.');
    results.push(vec);
  }
  return results;
}

/* Mistral ────────────────────────────────── */
async function callMistral(texts, model, apiKey) {
  const results = [];
  for (const t of texts) {
    const r = await fetch('https://api.mistral.ai/v1/embeddings', {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${apiKey}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, input: [t] })
    });
    const d = await r.json();
    if (d.message) throw new Error(d.message);
    results.push(d.data[0].embedding);
  }
  return results;
}

/* Voyage AI ──────────────────────────────── */
async function callVoyage(texts, model, apiKey) {
  const r = await fetch('https://api.voyageai.com/v1/embeddings', {
    method: 'POST',
    headers: { 'Authorization': `Bearer ${apiKey}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, input: texts })
  });
  const d = await r.json();
  if (d.detail) throw new Error(d.detail);
  return d.data.map(x => x.embedding);
}

/* Nomic ──────────────────────────────────── */
async function callNomic(texts, model, apiKey) {
  const results = [];
  for (const t of texts) {
    const r = await fetch('https://api-atlas.nomic.ai/v1/embedding/text', {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${apiKey}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, texts: [t] })
    });
    const d = await r.json();
    if (d.detail) throw new Error(JSON.stringify(d.detail));
    results.push(d.embeddings[0]);
  }
  return results;
}