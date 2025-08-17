// server.js
require('dotenv').config();
const express = require('express');
const cors = require('cors');
const multer = require('multer');
const fs = require('fs');
const path = require('path');
const axios = require('axios');
const pdfParse = require('pdf-parse');
const nodemailer = require('nodemailer');

const app = express();
const PORT = process.env.PORT || 5000;

// Ensure uploads folder exists
const UPLOAD_DIR = path.join(__dirname, 'uploads');
if (!fs.existsSync(UPLOAD_DIR)) fs.mkdirSync(UPLOAD_DIR, { recursive: true });

// Middleware
app.use(cors({
  origin: process.env.FRONTEND_URL || '*'
}));
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

// Serve frontend static files from /public
app.use(express.static(path.join(__dirname, 'public')));

// Multer config
const storage = multer.diskStorage({
  destination: (req, file, cb) => cb(null, UPLOAD_DIR),
  filename: (req, file, cb) => {
    const safe = Date.now() + '-' + file.originalname.replace(/\s+/g, '_');
    cb(null, safe);
  }
});
const upload = multer({
  storage,
  limits: { fileSize: 10 * 1024 * 1024 }, // 10MB
  fileFilter: (req, file, cb) => {
    const allowed = ['text/plain', 'application/pdf', 'text/csv'];
    if (allowed.includes(file.mimetype)) cb(null, true);
    else cb(new Error('Only .txt, .csv, .pdf allowed'));
  }
});

// Simple in-memory history (for demo)
const history = [];

// Templates map
const TEMPLATES = {
  detailed: {
    name: 'Detailed Analysis',
    prompt:
      `Create a comprehensive analysis with:
1. Meeting Context - Purpose, attendees, duration
2. Discussion Points - Detailed breakdown
3. Decisions Made
4. Action Items - owners & deadlines
5. Follow-up Required`
  },
  executive: {
    name: 'Executive Summary',
    prompt:
      `Create an executive summary with:
1. Exec Overview (2-3 sentences)
2. Key Outcomes
3. Strategic Impact
4. Next Steps`
  },
  action: {
    name: 'Action-Focused',
    prompt:
      `Create action-oriented summary emphasizing:
1. Immediate Actions (48 hours)
2. Weekly Goals
3. Owners & Deadlines`
  }
};

// ROUTES

// GET templates
app.get('/api/templates', (req, res) => {
  res.json(TEMPLATES);
});

// POST /api/upload -> accepts file, returns extracted text
app.post('/api/upload', upload.single('file'), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: 'No file uploaded' });
    const filePath = req.file.path;
    let text = '';

    if (req.file.mimetype === 'application/pdf') {
      const data = fs.readFileSync(filePath);
      const parsed = await pdfParse(data);
      text = parsed.text || '';
    } else {
      text = fs.readFileSync(filePath, 'utf8');
    }

    // store minimal history entry
    history.push({
      id: history.length + 1,
      filename: req.file.originalname,
      timestamp: new Date().toISOString(),
      contentSnippet: text.substring(0, 400)
    });

    // delete uploaded file to avoid long-term storage
    try { fs.unlinkSync(filePath); } catch (e) {}

    res.json({ content: text, filename: req.file.originalname });
  } catch (err) {
    console.error('Upload error', err.message || err);
    res.status(500).json({ error: 'Failed to process file' });
  }
});

// POST /api/generate-summary -> { content, template, customInstruction }
app.post('/api/generate-summary', async (req, res) => {
  try {
    const { content, template = 'detailed', customInstruction = '' } = req.body;
    if (!content || !content.trim()) return res.status(400).json({ error: 'Content is required' });

    const model = process.env.OPENAI_MODEL || 'gpt-4-turbo';
    const maxTokens = Number(process.env.OPENAI_MAX_TOKENS || 1000);
    const templatePrompt = (TEMPLATES[template] && TEMPLATES[template].prompt) || '';

    // System prompt + user prompt
    const systemPrompt = `You are an expert meeting summarizer. Follow these instructions:\n\n${templatePrompt}\n\n${customInstruction ? 'Additional instructions: ' + customInstruction : ''}\n\nBe concise, use bullet points where appropriate, provide action items with owners & deadlines if present.`;
    const userPrompt = `Meeting content:\n\n${content}`;

    const openaiKey = process.env.OPENAI_API_KEY;
    if (!openaiKey) return res.status(500).json({ error: 'OpenAI API key not configured' });

    const payload = {
      // model property is not used by Azure, it's part of the deployment name in the URL
      // but we leave it here as it doesn't hurt and is used by standard OpenAI
      model,
      messages: [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: userPrompt }
      ],
      max_tokens: maxTokens,
      temperature: 0.2
    };

    // ** MODIFICATION START **
    // Determine API endpoint and headers based on environment variables
    let apiUrl;
    let headers;
    const azureEndpoint = process.env.AZURE_OPENAI_ENDPOINT;

    if (azureEndpoint) {
      // Use Azure OpenAI configuration
      apiUrl = azureEndpoint;
      headers = {
        'api-key': openaiKey,
        'Content-Type': 'application/json'
      };
      // For Azure, the model is specified in the deployment URL, so we can remove it from payload
      delete payload.model;
    } else {
      // Use standard OpenAI configuration
      apiUrl = 'https://api.openai.com/v1/chat/completions';
      headers = {
        'Authorization': `Bearer ${openaiKey}`,
        'Content-Type': 'application/json'
      };
    }
    // ** MODIFICATION END **

    const aiRes = await axios.post(apiUrl, payload, { headers });

    const summary = aiRes.data?.choices?.[0]?.message?.content || '';
    const tokens = aiRes.data?.usage || null;

    // add to history
    history.push({
      id: history.length + 1,
      filename: 'generated_summary',
      timestamp: new Date().toISOString(),
      contentSnippet: summary.substring(0, 400)
    });

    res.json({ summary, tokenUsage: tokens });
  } catch (err) {
    console.error('OpenAI error', err.response?.data || err.message || err);
    res.status(500).json({ error: 'AI generation failed', details: err.response?.data || err.message });
  }
});

// POST /api/send-email -> { summary, recipients (comma-separated string), subject }
app.post('/api/send-email', async (req, res) => {
  try {
    const { summary, recipients, subject } = req.body;
    if (!summary || !recipients) return res.status(400).json({ error: 'Summary and recipients required' });

    const toList = recipients.split(',').map(s => s.trim()).filter(Boolean);
    if (toList.length === 0) return res.status(400).json({ error: 'No valid recipients' });

    if (!process.env.EMAIL_USER || !process.env.EMAIL_PASS) {
      return res.status(500).json({ error: 'Email transporter not configured' });
    }

    const transporter = nodemailer.createTransport({
      service: 'gmail',
      auth: {
        user: process.env.EMAIL_USER,
        pass: process.env.EMAIL_PASS
      }
    });

    const html = `
      <h3>Meeting Summary</h3>
      <div>${summary.replace(/\n/g, '<br/>')}</div>
      <hr/>
      <p>Sent via AI Meeting Summarizer Demo</p>
    `;

    const info = await transporter.sendMail({
      from: `"AI Meeting Summarizer" <${process.env.EMAIL_USER}>`,
      to: toList.join(','),
      subject: subject || `Meeting Summary - ${new Date().toLocaleDateString()}`,
      html
    });

    res.json({ message: 'Email sent', messageId: info.messageId });
  } catch (err) {
    console.error('Email error', err.response || err.message || err);
    res.status(500).json({ error: 'Failed to send email', details: err.message || err });
  }
});

// GET /api/history
app.get('/api/history', (req, res) => {
  res.json(history.slice().reverse());
});

// fallback to index.html for SPA routes
app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

// Start
app.listen(PORT, () => {
  console.log(`🚀 Server running at http://localhost:${PORT}`);
});