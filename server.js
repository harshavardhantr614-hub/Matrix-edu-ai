const express = require('express');
const fetch = require('node-fetch');
const cors = require('cors');
const fs = require('fs');
const path = require('path');
require('dotenv').config();

const app = express();
app.use(cors());
app.use(express.json({ limit: '2mb' }));

const PORT = process.env.PORT || 3000;
const KB_FILE = path.join(__dirname, 'ai_kb.json');

function loadKB() {
  try {
    if (!fs.existsSync(KB_FILE)) return [];
    const raw = fs.readFileSync(KB_FILE, 'utf8');
    return JSON.parse(raw || '[]');
  } catch (e) {
    console.error('Failed to load KB', e);
    return [];
  }
}

function saveKB(kb) {
  try {
    fs.writeFileSync(KB_FILE, JSON.stringify(kb, null, 2), 'utf8');
  } catch (e) {
    console.error('Failed to save KB', e);
  }
}

app.get('/', (req, res) => res.send('EduAI OpenAI proxy + KB running'));

// Admin auth middleware - expects header 'x-admin-token' or 'authorization: Bearer <token>'
function requireAdmin(req, res, next) {
  const adminToken = process.env.ADMIN_TOKEN;
  if (!adminToken) return res.status(500).json({ error: 'Server admin token not configured (ADMIN_TOKEN)' });
  const header = (req.headers['x-admin-token'] || req.headers['authorization'] || '').toString();
  const token = header.startsWith('Bearer ') ? header.slice(7) : header;
  if (token !== adminToken) return res.status(401).json({ error: 'Unauthorized - invalid admin token' });
  next();
}

// Proxy to OpenAI Chat Completions
app.post('/api/openai', async (req, res) => {
  const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
  if (!OPENAI_API_KEY) {
    return res.status(500).json({ error: 'OpenAI API key is not configured on the server. Set OPENAI_API_KEY in your .env file.' });
  }

  try {
    const response = await fetch('https://api.openai.com/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${OPENAI_API_KEY}`
      },
      body: JSON.stringify(req.body)
    });

    const data = await response.json();
    res.status(response.status).json(data);
  } catch (err) {
    console.error('Proxy error', err);
    res.status(500).json({ error: 'Proxy request failed', detail: String(err) });
  }
});

// Add KB item (computes embedding and stores it)
app.post('/api/kb/add', requireAdmin, async (req, res) => {
  const { title, content } = req.body || {};
  const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
  if (!title || !content) return res.status(400).json({ error: 'title and content required' });
  if (!OPENAI_API_KEY) return res.status(500).json({ error: 'Server missing OPENAI_API_KEY' });

  try {
    const embResp = await fetch('https://api.openai.com/v1/embeddings', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${OPENAI_API_KEY}`
      },
      body: JSON.stringify({ model: 'text-embedding-3-small', input: content })
    });

    const embData = await embResp.json();
    const vector = embData.data && embData.data[0] && embData.data[0].embedding;
    if (!vector) return res.status(500).json({ error: 'Embedding failed', detail: embData });

    const kb = loadKB();
    const item = { id: Date.now(), title, content, embedding: vector, createdAt: new Date().toISOString() };
    kb.unshift(item);
    saveKB(kb);
    return res.json({ ok: true, item });
  } catch (err) {
    console.error('KB add error', err);
    return res.status(500).json({ error: 'KB add failed', detail: String(err) });
  }
});

// List KB
app.get('/api/kb/list', requireAdmin, (req, res) => {
  const kb = loadKB();
  // return without embeddings to save bandwidth
  const out = kb.map(({ id, title, content, createdAt }) => ({ id, title, content, createdAt }));
  res.json(out);
});

// Delete KB item
app.delete('/api/kb/:id', requireAdmin, (req, res) => {
  const id = parseInt(req.params.id);
  let kb = loadKB();
  const before = kb.length;
  kb = kb.filter(i => i.id !== id);
  saveKB(kb);
  res.json({ ok: true, deleted: before - kb.length });
});

// KB search: compute query embedding and return top_k matches
app.post('/api/kb/search', async (req, res) => {
  const { query, top_k } = req.body || {};
  const k = parseInt(top_k) || 3;
  const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
  if (!query) return res.status(400).json({ error: 'query required' });
  if (!OPENAI_API_KEY) return res.status(500).json({ error: 'Server missing OPENAI_API_KEY' });

  try {
    const embResp = await fetch('https://api.openai.com/v1/embeddings', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${OPENAI_API_KEY}`
      },
      body: JSON.stringify({ model: 'text-embedding-3-small', input: query })
    });
    const embData = await embResp.json();
    const qvec = embData.data && embData.data[0] && embData.data[0].embedding;
    if (!qvec) return res.status(500).json({ error: 'Embedding failed', detail: embData });

    const kb = loadKB();
    // compute cosine similarity
    function dot(a,b){let s=0; for(let i=0;i<a.length;i++) s+=a[i]*b[i]; return s;}
    function norm(a){let s=0; for(let i=0;i<a.length;i++) s+=a[i]*a[i]; return Math.sqrt(s);} 
    const qnorm = norm(qvec) || 1;
    const scored = kb.map(item => {
      const v = item.embedding || [];
      const score = v.length === qvec.length ? dot(qvec,v) / (qnorm * (norm(v)||1)) : 0;
      return { id: item.id, title: item.title, content: item.content, createdAt: item.createdAt, score };
    }).sort((a,b) => b.score - a.score).slice(0,k);

    res.json(scored);
  } catch (err) {
    console.error('KB search error', err);
    res.status(500).json({ error: 'KB search failed', detail: String(err) });
  }
});

app.listen(PORT, () => {
  console.log(`EduAI OpenAI proxy + KB listening on port ${PORT}`);
});
