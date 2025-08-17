// app.js (frontend)
const uploadBtn = document.getElementById('uploadBtn');
const fileInput = document.getElementById('fileInput');
const uploadStatus = document.getElementById('uploadStatus');
const contentArea = document.getElementById('contentArea');
const generateBtn = document.getElementById('generateBtn');
const generateStatus = document.getElementById('generateStatus');
const templateSelect = document.getElementById('templateSelect');
const customInstr = document.getElementById('customInstr');
const summaryArea = document.getElementById('summaryArea');
const sendEmailBtn = document.getElementById('sendEmailBtn');
const emailRecipients = document.getElementById('emailRecipients');
const emailSubject = document.getElementById('emailSubject');
const emailStatus = document.getElementById('emailStatus');
const historyList = document.getElementById('historyList');

const apiBase = '/api';

async function refreshHistory() {
  try {
    const res = await fetch(apiBase + '/history');
    const data = await res.json();
    historyList.innerHTML = '';
    data.forEach(h => {
      const li = document.createElement('li');
      li.innerText = `${new Date(h.timestamp).toLocaleString()} — ${h.filename} — ${h.contentSnippet.substring(0,100)}${h.contentSnippet.length>100?'...':''}`;
      historyList.appendChild(li);
    });
  } catch (e) {
    console.warn('history load failed', e);
  }
}

uploadBtn.onclick = async () => {
  const f = fileInput.files[0];
  if (!f) return alert('Select a file first');
  uploadStatus.innerText = 'Uploading...';
  const fd = new FormData();
  fd.append('file', f);
  try {
    const res = await fetch(apiBase + '/upload', { method: 'POST', body: fd });
    const data = await res.json();
    if (res.ok) {
      contentArea.value = data.content || '';
      uploadStatus.innerText = `Extracted: ${data.filename}`;
      refreshHistory();
    } else {
      uploadStatus.innerText = 'Upload failed: ' + (data.error || res.statusText);
    }
  } catch (err) {
    uploadStatus.innerText = 'Network error';
  }
};

generateBtn.onclick = async () => {
  const content = contentArea.value.trim();
  if (!content) return alert('No content to summarize');
  generateStatus.innerText = 'Generating summary...';
  generateBtn.disabled = true;
  try {
    const payload = {
      content,
      template: templateSelect.value,
      customInstruction: customInstr.value || ''
    };
    const res = await fetch(apiBase + '/generate-summary', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (res.ok) {
      summaryArea.value = data.summary || '';
      generateStatus.innerText = 'Summary generated';
      refreshHistory();
    } else {
      generateStatus.innerText = 'AI failed: ' + (data.error || res.statusText);
    }
  } catch (err) {
    generateStatus.innerText = 'Network error';
  } finally {
    generateBtn.disabled = false;
  }
};

sendEmailBtn.onclick = async () => {
  const summary = summaryArea.value.trim();
  const recipients = emailRecipients.value.trim();
  if (!summary) return alert('No summary to send');
  if (!recipients) return alert('Enter recipients');
  emailStatus.innerText = 'Sending email...';
  sendEmailBtn.disabled = true;
  try {
    const payload = { summary, recipients, subject: emailSubject.value || '' };
    const res = await fetch(apiBase + '/send-email', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (res.ok) {
      emailStatus.innerText = 'Email sent successfully';
    } else {
      emailStatus.innerText = 'Email failed: ' + (data.error || res.statusText);
    }
  } catch (err) {
    emailStatus.innerText = 'Network error';
  } finally {
    sendEmailBtn.disabled = false;
  }
};

// initial load
refreshHistory();
