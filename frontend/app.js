/* ── app.js — Frontend logic for LuatY-te AI ─────────────────────────── */

const API_BASE = '';   // same origin

let conversationHistory = [];
let allArticles = [];
let allFaqs = [];

// ── Init ─────────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  checkHealth();
  loadArticles();
  loadFaqs();
  loadStats();
});

// ── Health Check ─────────────────────────────────────────────────────────

async function checkHealth() {
  const statusEl = document.getElementById('sysStatus');
  const dotEl = document.querySelector('.badge-dot');
  try {
    const res = await fetch(`${API_BASE}/health`);
    const data = await res.json();
    if (data.status === 'ok') {
      statusEl.textContent = `Sẵn sàng (${data.stats.total_chunks} chunks)`;
      dotEl.style.background = 'var(--success)';
    } else {
      statusEl.textContent = 'Index chưa được tạo';
      statusEl.style.color = 'var(--warning)';
      dotEl.style.background = 'var(--warning)';
    }
  } catch {
    statusEl.textContent = 'Không kết nối được';
    statusEl.style.color = 'var(--danger)';
    dotEl.style.background = 'var(--danger)';
    dotEl.style.animation = 'none';
  }
}

// ── Tab Switching ─────────────────────────────────────────────────────────

function switchTab(name) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById(`tab-${name}`).classList.add('active');
  document.getElementById(`nav${name.charAt(0).toUpperCase() + name.slice(1)}`).classList.add('active');
  if (window.innerWidth < 769) closeSidebar();
}

// ── Sidebar (mobile) ──────────────────────────────────────────────────────

function openSidebar() {
  document.getElementById('sidebar').classList.add('open');
  document.getElementById('overlay').classList.add('open');
}
function closeSidebar() {
  document.getElementById('sidebar').classList.remove('open');
  document.getElementById('overlay').classList.remove('open');
}

// ── Chat ──────────────────────────────────────────────────────────────────

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 140) + 'px';
}

function sendQuick(text) {
  document.getElementById('questionInput').value = text;
  sendMessage();
}

async function sendMessage() {
  const input = document.getElementById('questionInput');
  const question = input.value.trim();
  if (!question) return;

  input.value = '';
  input.style.height = 'auto';

  const sendBtn = document.getElementById('sendBtn');
  sendBtn.disabled = true;

  // Remove welcome message on first real send
  const welcome = document.getElementById('welcomeMsg');
  if (welcome) welcome.remove();

  appendMessage('user', question);
  const botMsg = appendTyping();

  try {
    const res = await fetch(`${API_BASE}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        history: conversationHistory.slice(-6),
      }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const data = await res.json();

    // Update history
    conversationHistory.push({ role: 'user', content: question });
    conversationHistory.push({ role: 'assistant', content: data.answer });

    replaceTyping(botMsg, data.answer, data.sources, data.duration_ms);
  } catch (e) {
    replaceTypingError(botMsg, `Lỗi: ${e.message}`);
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

function appendMessage(role, text) {
  const container = document.getElementById('chatContainer');
  const div = document.createElement('div');
  div.className = `message ${role}-message`;

  const avatar = document.createElement('div');
  avatar.className = `avatar ${role}-avatar`;
  avatar.textContent = role === 'user' ? 'B' : '⚕️';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;

  div.appendChild(avatar);
  div.appendChild(bubble);
  container.appendChild(div);
  scrollToBottom();
  return div;
}

function appendTyping() {
  const container = document.getElementById('chatContainer');
  const div = document.createElement('div');
  div.className = 'message bot-message';
  div.innerHTML = `
    <div class="avatar bot-avatar">⚕️</div>
    <div class="bubble">
      <div class="typing-dots">
        <span></span><span></span><span></span>
      </div>
    </div>`;
  container.appendChild(div);
  scrollToBottom();
  return div;
}

function replaceTyping(msgEl, answer, sources, durationMs) {
  const bubble = msgEl.querySelector('.bubble');
  bubble.innerHTML = '';

  // Answer text (markdown-lite)
  const answerDiv = document.createElement('div');
  answerDiv.innerHTML = markdownLite(answer);
  bubble.appendChild(answerDiv);

  // Duration
  if (durationMs) {
    const meta = document.createElement('p');
    meta.style.cssText = 'font-size:.72rem;color:#94a3b8;margin-top:8px;';
    meta.textContent = `⏱ ${(durationMs / 1000).toFixed(1)}s`;
    bubble.appendChild(meta);
  }

  // Sources
  if (sources && sources.length > 0) {
    const srcBlock = document.createElement('div');
    srcBlock.className = 'sources-block';
    srcBlock.innerHTML = `<p class="sources-title">📚 Nguồn tham chiếu (${sources.length}):</p>`;

    sources.forEach(src => {
      const item = document.createElement('div');
      item.className = 'source-item';
      const icon = src.type === 'law_article' ? '📜' : '❓';
      const score = src.score ? `<span class="score-badge">${(src.score * 100).toFixed(0)}%</span>` : '';
      item.innerHTML = `
        <span class="source-icon">${icon}</span>
        <div style="flex:1;min-width:0;">
          <div class="source-label">${escapeHtml(src.label)}</div>
          ${src.chapter ? `<div class="source-sub">${escapeHtml(src.chapter)}</div>` : ''}
        </div>
        ${score}`;

      // Click → open article detail
      if (src.type === 'law_article' && src.article_num) {
        item.title = 'Xem chi tiết điều luật';
        item.onclick = () => openArticleModal(src.article_num);
      }
      srcBlock.appendChild(item);
    });

    bubble.appendChild(srcBlock);
  }

  scrollToBottom();
}

function replaceTypingError(msgEl, text) {
  const bubble = msgEl.querySelector('.bubble');
  bubble.className = 'bubble error-bubble';
  bubble.textContent = text;
  scrollToBottom();
}

function clearChat() {
  conversationHistory = [];
  const container = document.getElementById('chatContainer');
  container.innerHTML = '';
  // Re-add welcome
  const welcomeHtml = `
    <div class="message bot-message" id="welcomeMsg">
      <div class="avatar bot-avatar">⚕️</div>
      <div class="bubble">
        <p><strong>Chat đã được xóa.</strong> Tôi sẵn sàng trả lời câu hỏi của bạn về Luật Khám bệnh, Chữa bệnh 2023.</p>
      </div>
    </div>`;
  container.innerHTML = welcomeHtml;
}

function scrollToBottom() {
  const c = document.getElementById('chatContainer');
  c.scrollTop = c.scrollHeight;
}

// ── Articles ───────────────────────────────────────────────────────────────

async function loadArticles() {
  try {
    const res = await fetch(`${API_BASE}/articles`);
    if (!res.ok) throw new Error();
    const data = await res.json();
    allArticles = data.articles;

    // Build chapter filter
    const chapters = [...new Set(allArticles.map(a => `${a.chapter_num}::${a.chapter_title}`))];
    const sel = document.getElementById('chapterFilter');
    chapters.forEach(ch => {
      const [num, title] = ch.split('::');
      const opt = document.createElement('option');
      opt.value = num;
      opt.textContent = `Chương ${num}: ${title.substring(0, 30)}`;
      sel.appendChild(opt);
    });

    renderArticles(allArticles);
  } catch {
    document.getElementById('articlesGrid').innerHTML =
      '<div class="loading-spinner">⚠️ Không tải được danh sách điều luật.</div>';
  }
}

function searchArticles() {
  const q = document.getElementById('articleSearch').value.toLowerCase();
  const ch = document.getElementById('chapterFilter').value;
  const filtered = allArticles.filter(a => {
    const matchChapter = !ch || a.chapter_num === ch;
    const matchSearch = !q ||
      a.article_title.toLowerCase().includes(q) ||
      a.content_preview.toLowerCase().includes(q) ||
      String(a.article_num).includes(q);
    return matchChapter && matchSearch;
  });
  renderArticles(filtered);
}

function renderArticles(articles) {
  const grid = document.getElementById('articlesGrid');
  if (!articles.length) {
    grid.innerHTML = '<div class="loading-spinner">Không tìm thấy điều luật phù hợp.</div>';
    return;
  }
  grid.innerHTML = articles.map(a => `
    <div class="article-card" onclick="openArticleModal(${a.article_num})">
      <div class="article-num">Điều ${a.article_num}</div>
      <div class="article-title">${escapeHtml(a.article_title)}</div>
      <div class="article-chapter">Chương ${a.chapter_num} – ${escapeHtml(a.chapter_title)}
        ${a.section_title ? ` › ${escapeHtml(a.section_title)}` : ''}</div>
      <div class="article-preview">${escapeHtml(a.content_preview)}</div>
      ${a.keywords && a.keywords.length > 0 ? `
        <div class="article-keywords">
          ${a.keywords.slice(0, 4).map(k => `<span class="keyword-tag">${escapeHtml(k)}</span>`).join('')}
        </div>` : ''}
    </div>`).join('');
}

async function openArticleModal(articleNum) {
  const modal = document.getElementById('articleModal');
  const content = document.getElementById('modalContent');
  content.innerHTML = '<div class="loading-spinner">⏳ Đang tải…</div>';
  modal.classList.add('open');
  document.body.style.overflow = 'hidden';

  try {
    const res = await fetch(`${API_BASE}/articles/${articleNum}`);
    if (!res.ok) throw new Error('Không tìm thấy');
    const a = await res.json();
    content.innerHTML = `
      <div class="modal-article-num">Điều ${a.article_num}</div>
      <div class="modal-article-title">${escapeHtml(a.article_title)}</div>
      <div class="modal-chapter">
        ${escapeHtml(a.chapter_title)} – Chương ${a.chapter_num}
        ${a.section_title ? ` › ${escapeHtml(a.section_title)}` : ''}
      </div>
      <div class="modal-content">${escapeHtml(a.content)}</div>
      <div style="margin-top:16px;">
        <button onclick="askAboutArticle(${a.article_num}, '${escapeHtml(a.article_title.replace(/'/g,"&#39;"))}')"
          style="background:var(--primary);color:#fff;border:none;padding:8px 16px;border-radius:8px;cursor:pointer;font-size:.88rem;font-family:var(--font);">
          💬 Hỏi về điều này
        </button>
      </div>`;
  } catch (e) {
    content.innerHTML = `<p style="color:var(--danger)">Lỗi: ${e.message}</p>`;
  }
}

function closeModal() {
  document.getElementById('articleModal').classList.remove('open');
  document.body.style.overflow = '';
}

function askAboutArticle(num, title) {
  closeModal();
  switchTab('chat');
  document.getElementById('questionInput').value =
    `Cho tôi biết chi tiết về Điều ${num} (${title})?`;
  document.getElementById('questionInput').focus();
}

// ── FAQs ───────────────────────────────────────────────────────────────────

async function loadFaqs() {
  try {
    const res = await fetch(`${API_BASE}/faqs?limit=200`);
    if (!res.ok) throw new Error();
    const data = await res.json();
    allFaqs = data.faqs;
    renderFaqs(allFaqs);
  } catch {
    document.getElementById('faqList').innerHTML =
      '<div class="loading-spinner">⚠️ Không tải được FAQ.</div>';
  }
}

function searchFAQs() {
  const q = document.getElementById('faqSearch').value.toLowerCase();
  const filtered = q
    ? allFaqs.filter(f =>
        f.question.toLowerCase().includes(q) ||
        f.answer_preview.toLowerCase().includes(q))
    : allFaqs;
  renderFaqs(filtered);
}

function renderFaqs(faqs) {
  const list = document.getElementById('faqList');
  if (!faqs.length) {
    list.innerHTML = '<div class="loading-spinner">Không tìm thấy câu hỏi phù hợp.</div>';
    return;
  }
  list.innerHTML = faqs.map((f, i) => `
    <div class="faq-item" id="faq-item-${i}">
      <div class="faq-question" onclick="toggleFaq(${i})">
        <span>${escapeHtml(f.question)}</span>
        <span class="faq-toggle">▼</span>
      </div>
      <div class="faq-answer">${markdownLite(f.answer_preview)}</div>
    </div>`).join('');
}

function toggleFaq(idx) {
  const item = document.getElementById(`faq-item-${idx}`);
  item.classList.toggle('open');
}

// ── Stats ──────────────────────────────────────────────────────────────────

async function loadStats() {
  const grid = document.getElementById('statsGrid');
  try {
    const res = await fetch(`${API_BASE}/stats`);
    if (!res.ok) throw new Error();
    const s = await res.json();

    const chapterRows = Object.entries(s.chapters)
      .map(([ch, cnt]) => `
        <div class="chapter-row">
          <span class="chapter-name">${escapeHtml(ch)}</span>
          <span class="chapter-count">${cnt} điều</span>
        </div>`)
      .join('');

    grid.innerHTML = `
      <div class="stat-card">
        <h3>📜 Điều luật</h3>
        <div class="stat-value">${s.law_articles}</div>
        <div class="stat-label">Các điều trong Luật 15/2023/QH15</div>
      </div>
      <div class="stat-card">
        <h3>❓ Câu hỏi thường gặp</h3>
        <div class="stat-value">${s.faq_entries}</div>
        <div class="stat-label">FAQ được thu thập và index</div>
      </div>
      <div class="stat-card">
        <h3>🗄️ Tổng chunks trong CSDL</h3>
        <div class="stat-value">${s.total_chunks}</div>
        <div class="stat-label">Có thể tìm kiếm ngữ nghĩa</div>
      </div>
      <div class="stat-card" style="grid-column: 1/-1;">
        <h3>📚 Phân bố theo Chương</h3>
        <div class="chapter-list">${chapterRows}</div>
      </div>
      <div class="stat-card">
        <h3>📖 Nguồn Dữ liệu</h3>
        <p style="font-size:.82rem;line-height:1.7;color:var(--text-muted);">
          <strong>Luật:</strong> ${escapeHtml(s.law_source)}<br/>
          <strong>FAQ:</strong> ${escapeHtml(s.faq_source)}
        </p>
      </div>`;
  } catch {
    grid.innerHTML = '<div class="loading-spinner">⚠️ Không tải được thống kê (Index chưa được tạo?).</div>';
  }
}

// ── Utilities ──────────────────────────────────────────────────────────────

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function markdownLite(text) {
  if (!text) return '';
  return escapeHtml(text)
    // Bold **text**
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    // Bullet lists starting with - or •
    .replace(/^[•\-]\s+(.+)$/gm, '<li>$1</li>')
    .replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>')
    // Numbered lists
    .replace(/^\d+\.\s+(.+)$/gm, '<li>$1</li>')
    // Double newline → paragraph
    .replace(/\n\n/g, '</p><p>')
    // Single newline → <br>
    .replace(/\n/g, '<br/>')
    // Wrap in paragraph
    .replace(/^(.+)$/, '<p>$1</p>');
}
