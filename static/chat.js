// Minimal chat client. All text is inserted with textContent, never innerHTML,
// so neither student questions nor course material can inject markup.
(() => {
  const log = document.getElementById('log');
  const form = document.getElementById('form');
  const input = document.getElementById('q');
  const button = form.querySelector('button');
  const course = document.body.dataset.course;

  document.getElementById('course-select').addEventListener('change', (e) => {
    location.href = '?course=' + encodeURIComponent(e.target.value);
  });

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function add(node) {
    const empty = log.querySelector('.empty');
    if (empty) empty.remove();
    log.appendChild(node);
    node.scrollIntoView({ block: 'nearest' });
    return node;
  }

  function citationBlock(c) {
    const box = el('div', 'cite' + (c.used ? '' : ' unused'));
    box.appendChild(el('b', '', `[${c.n}] ${c.source} · ${c.heading}`));
    box.appendChild(el('span', '', c.excerpt));
    return box;
  }

  function renderResult(r) {
    const bot = el('div', 'msg bot' + (r.answered ? '' : ' refused'));
    if (r.answered) {
      bot.appendChild(el('div', 'verdict', 'From the course materials'));
      bot.appendChild(el('p', 'answer', r.answer));
      const used = r.citations.filter((c) => c.used);
      const sources = el('div', 'sources');
      used.forEach((c) => sources.appendChild(el('code', '', `${c.source} · ${c.heading}`)));
      bot.appendChild(sources);
      const details = el('details');
      details.appendChild(el('summary', '', 'Show the passages'));
      r.citations.forEach((c) => details.appendChild(citationBlock(c)));
      bot.appendChild(details);
    } else {
      bot.appendChild(el('div', 'verdict', 'Not covered in the course materials'));
      bot.appendChild(el('p', 'answer',
        "I can't answer that from this course's materials, so I won't guess. " +
        'Please ask the teacher. Your question was recorded anonymously so the gap can be fixed.'));
      const details = el('details');
      details.appendChild(el('summary', '', 'Closest passages (for reference, not an answer)'));
      r.citations.forEach((c) => details.appendChild(citationBlock(c)));
      bot.appendChild(details);
    }
    const reason = { ok: '', low_similarity: 'nothing similar in the materials',
      low_coverage: 'key words of the question are missing from the materials',
      model_declined: 'the language model found no answer in the passages' }[r.reason] || '';
    const how = r.answered ? `answer by ${r.engine}` : reason;
    bot.appendChild(el('div', 'meta',
      `similarity ${r.confidence.score} · keyword coverage ${Math.round(r.confidence.coverage * 100)}%` +
      (how ? ` · ${how}` : '')));
    return bot;
  }

  async function ask(question) {
    add(el('div', 'msg user', question));
    const pending = add(el('div', 'msg pending', 'Searching the course materials…'));
    button.disabled = true;
    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ course, question }),
      });
      const data = await res.json();
      pending.remove();
      add(res.ok ? renderResult(data) : el('div', 'msg error', data.error || 'Something went wrong.'));
    } catch (err) {
      pending.remove();
      add(el('div', 'msg error', 'Could not reach the server.'));
    } finally {
      button.disabled = false;
      input.focus();
    }
  }

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const question = input.value.trim();
    if (!question) return;
    input.value = '';
    ask(question);
  });

  document.querySelectorAll('.chip').forEach((chip) =>
    chip.addEventListener('click', () => ask(chip.dataset.q)));
})();
