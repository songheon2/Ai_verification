window.setAnalysisEffortOptions = (select, levels) => {
  const previous = select.value;
  const labels = {default:'모델 기본값', minimal:'최소', low:'낮음', medium:'보통', high:'높음', xhigh:'매우 높음'};
  levels ||= ['default'];
  if (select.options.length === levels.length && levels.every((level, index) => select.options[index].value === level)) return;
  select.replaceChildren(...levels.map(level => new Option(labels[level], level)));
  select.value = levels.includes(previous) ? previous : levels.includes('low') ? 'low' : levels[0];
};

window.setAnalysisModelOptions = (select, models, preferred) => {
  const selected = models.includes(preferred) ? preferred : '';
  const choices = models.map(model => new Option(model, model));
  if (!selected) choices.unshift(new Option(models.length ? '모델 선택' : '사용 가능한 모델 없음', ''));
  select.replaceChildren(...choices);
  select.value = selected;
};

window.bindAnalysisQuotaLink = (link, openQuota) => {
  if (!link || location.protocol === 'file:') return;
  const status = link.parentElement.querySelector('[data-quota-status]');
  let opening = false;
  const open = async event => {
    event.preventDefault();
    if (opening) return;
    opening = true;
    status.textContent = '';
    try {
      await openQuota();
      status.textContent = '기본 브라우저에서 열었습니다.';
    } catch (error) {
      status.textContent = error.message;
    } finally {
      opening = false;
    }
  };
  link.addEventListener('click', open);
  link.addEventListener('auxclick', event => { if (event.button === 1) open(event); });
};

function watchAnalysisSelection(report, container, onSelect, available, signal) {
  const action = document.createElement('button');
  action.type = 'button';
  action.className = 'llm-button llm-excerpt-action';
  action.setAttribute('popover', 'manual');
  container.append(action);
  let excerpt = '', scheduled = null;
  function update() {
    scheduled = null;
    const selection = getSelection();
    const range = selection?.rangeCount && selection.getRangeAt(0);
    if (available() && range && !range.collapsed && report.contains(range.startContainer)
        && report.contains(range.endContainer)) {
      excerpt = selection.toString().trim();
      if (excerpt) {
        const rect = range.getBoundingClientRect();
        const bounds = report.getBoundingClientRect();
        if (rect.bottom >= Math.max(bounds.top, 0) && rect.top <= Math.min(bounds.bottom, innerHeight)) {
          action.disabled = excerpt.length > 10000 || excerpt.length > 5000 && [...excerpt].length > 5000;
          action.textContent = action.disabled ? '5000자 이하로 선택' : '이 부분 질문하기';
          if (!action.matches(':popover-open')) action.showPopover();
          const {width, height} = action.getBoundingClientRect();
          const x = Math.max(8, Math.min(innerWidth - width - 8, (rect.left + rect.right - width) / 2));
          const top = Math.max(rect.top, bounds.top);
          const y = top >= height + 12 ? top - height - 8 : Math.min(innerHeight - height - 8, rect.bottom + 8);
          action.style.left = x + 'px';
          action.style.top = Math.max(8, y) + 'px';
          return;
        }
      }
    }
    excerpt = '';
    if (action.matches(':popover-open')) action.hidePopover();
  }
  const schedule = () => { if (scheduled === null) scheduled = setTimeout(update, 16); };
  document.addEventListener('selectionchange', schedule, {signal});
  document.addEventListener('scroll', () => { if (excerpt) schedule(); }, {capture:true, passive:true, signal});
  action.addEventListener('pointerdown', event => event.preventDefault());
  action.addEventListener('click', () => {
    if (!excerpt || !available()) return;
    const selected = excerpt;
    action.hidePopover();
    getSelection().removeAllRanges();
    onSelect(selected);
  });
  signal?.addEventListener('abort', () => clearTimeout(scheduled), {once:true});
}

function excerptPreview(text, limit = 64) {
  const characters = [...text.trim().replace(/\s+/g, ' ')];
  return characters.length > limit ? characters.slice(0, limit).join('').trimEnd() + '…' : characters.join('');
}

const excerptSourceMarkup = `
  <div class="llm-excerpt-source">
    <p class="llm-excerpt-preview"><strong>선택 부분</strong> <span></span></p>
    <details hidden><summary>선택 원문 보기</summary><blockquote class="llm-excerpt-quote"></blockquote></details>
  </div>`;

function showExcerptSource(pane, excerpt) {
  const preview = excerptPreview(excerpt);
  const quote = pane.querySelector('.llm-excerpt-quote');
  const details = quote.parentElement;
  if (quote.textContent !== excerpt) details.open = false;
  quote.textContent = excerpt;
  details.hidden = preview === excerpt;
  pane.querySelector('.llm-excerpt-preview span').textContent = preview;
}

function makeExcerptPane(ask, stop, remember) {
  const pane = document.createElement('aside');
  pane.className = 'llm-excerpt-pane';
  pane.setAttribute('aria-label', '선택 부분 질문');
  pane.innerHTML = `
    <h2>선택 부분 질문</h2>
    ${excerptSourceMarkup}
    <form>
      <label>질문<textarea required maxlength="2000" rows="3" placeholder="선택 부분에 대해 질문하세요."></textarea></label>
      <div class="llm-buttons">
        <button class="llm-button llm-primary" type="submit">질문하기</button>
        <button class="llm-button" type="button" hidden>질문 중단</button>
      </div>
      <div class="llm-excerpt-status" role="status"></div>
    </form>
    <article class="llm-result llm-excerpt-answer" aria-label="선택 부분 답변" hidden></article>`;
  const quote = pane.querySelector('blockquote');
  const form = pane.querySelector('form');
  const question = form.querySelector('textarea');
  const submit = form.querySelector('[type="submit"]');
  const cancel = form.querySelector('[type="button"]');
  const status = pane.querySelector('[role="status"]');
  const answer = pane.querySelector('article');
  let sent = null;
  const show = (text, message = '', citations = {}) => {
    answer.hidden = !text;
    if (text) window.renderLogAnalysisMarkdown(answer, text, citations);
    else answer.replaceChildren();
    status.textContent = message;
  };
  const controls = {
    ready: () => { cancel.disabled = false; if (sent) sent.accepted = true; },
    failed: message => { status.textContent = message; },
    finish: (text, message, citations) => {
      submit.disabled = false;
      cancel.hidden = true;
      show(text, message, citations);
      if (sent?.accepted) remember({question:sent.question, excerpt:sent.excerpt, text, message, citations});
      sent = null;
    },
  };
  cancel.addEventListener('click', stop);
  form.addEventListener('submit', event => {
    event.preventDefault();
    if (submit.disabled || !question.value.trim()) return;
    try {
      submit.disabled = cancel.disabled = true;
      cancel.hidden = false;
      show('', '선택한 부분에 대해 답변을 작성 중입니다.');
      sent = {question:question.value.trim(), excerpt:quote.textContent};
      ask(sent.question, sent.excerpt, controls);
    } catch (error) {
      controls.finish('', error.message);
    }
  });
  return {
    element:pane,
    select(excerpt) {
      if (submit.disabled) return;
      if (quote.textContent !== excerpt) {
        showExcerptSource(pane, excerpt);
        question.value = '';
        show('');
      }
      question.focus({preventScroll:true});
    },
    focus:() => question.focus({preventScroll:true}),
    busy:() => submit.disabled,
  };
}

function makeExcerptHistoryPane(entries) {
  const pane = document.createElement('aside');
  pane.className = 'llm-excerpt-pane';
  pane.setAttribute('aria-label', '선택 질문 기록');
  pane.innerHTML = `
    <h2>선택 질문 기록</h2>
    <label>이전 질문<select></select></label>
    <p class="llm-excerpt-history-question"></p>
    ${excerptSourceMarkup}
    <div class="llm-excerpt-status" role="status"></div>
    <article class="llm-result llm-excerpt-answer" aria-label="이전 선택 질문 답변" hidden></article>`;
  const menu = pane.querySelector('select');
  const question = pane.querySelector('.llm-excerpt-history-question');
  const status = pane.querySelector('[role="status"]');
  const answer = pane.querySelector('article');
  let current = null;
  function show() {
    const entry = current = entries[Number(menu.value)];
    showExcerptSource(pane, entry.excerpt);
    question.textContent = entry.question;
    status.textContent = entry.message || '';
    answer.hidden = !entry.text;
    if (entry.text) window.renderLogAnalysisMarkdown(answer, entry.text, entry.citations);
    else answer.replaceChildren();
  }
  menu.addEventListener('change', show);
  return {
    element:pane,
    show(focus = true) {
      const selection = focus ? 0 : Math.max(0, entries.indexOf(current));
      menu.replaceChildren(...entries.map((entry, index) => new Option(
        `${entries.length-index}. ${excerptPreview(entry.question, 42)} · 선택 ${excerptPreview(entry.excerpt, 38)}`, String(index))));
      menu.value = String(selection);
      show();
      if (focus) menu.focus({preventScroll:true});
    },
  };
}

window.bindAnalysisFullscreen = (button, report, {ask, stop, historyButton} = {}) => {
  const scrollContainer = content => {
    for (let element = content; element && element !== document.body; element = element.parentElement) {
      if (/^(auto|scroll|overlay)$/.test(getComputedStyle(element).overflowY)
          && element.scrollHeight > element.clientHeight) return element;
    }
    return document.scrollingElement;
  };
  const viewportTop = scroller => scroller === document.scrollingElement ? 0 :
    scroller.getBoundingClientRect().top + scroller.clientTop;
  const readingPosition = (content, scroller) => {
    const edge = viewportTop(scroller);
    const blocks = Array.from(content.children);
    const index = blocks.findIndex(block => block.getBoundingClientRect().bottom > edge);
    const block = index < 0 ? blocks.at(-1) || content : blocks[index];
    const rect = block.getBoundingClientRect();
    return {index: blocks.indexOf(block), fraction: Math.max(0, Math.min(1, (edge - rect.top) / Math.max(1, rect.height))),
      atStart: (blocks[0] || content).getBoundingClientRect().top >= edge};
  };
  const moveToPosition = (content, scroller, position) => {
    const block = content.children[position.index] || content;
    const rect = block.getBoundingClientRect();
    const top = position.atStart && scroller === content ? 0 :
      scroller.scrollTop + rect.top + rect.height * position.fraction - viewportTop(scroller);
    scroller.scrollTo({top, behavior:'instant'});
  };
  const container = button.closest('section');
  const historyKey = `log-analysis-excerpt-history:v1:${location.pathname}:${report.id || 'batch'}`;
  let entries = [], side = null, sideSource = null, updateHistoryLink = null;
  if (historyButton) {
    try {
      const saved = JSON.parse(sessionStorage.getItem(historyKey));
      if (Array.isArray(saved)) entries = saved.filter(entry => typeof entry?.question === 'string' && typeof entry.excerpt === 'string');
    } catch (_error) {}
    historyButton.hidden = historyButton.disabled = !entries.length;
    historyButton.addEventListener('click', () => openReport('', true));
  }
  function remember(entry) {
    entries.unshift(entry);
    try { sessionStorage.setItem(historyKey, JSON.stringify(entries)); } catch (_error) {}
    if (historyButton) historyButton.hidden = historyButton.disabled = false;
    updateHistoryLink?.();
  }
  function openReport(excerpt, openHistory = false) {
    const normalScroll = scrollContainer(report);
    const originalPosition = readingPosition(report, normalScroll);
    const originalContent = report.firstChild;
    const dialog = document.createElement('dialog');
    dialog.className = 'llm-fullscreen';
    dialog.setAttribute('aria-label', '분석 결과');
    const header = document.createElement('header');
    header.className = 'llm-report-header';
    const title = document.createElement('span');
    title.className = 'llm-report-title';
    title.textContent = '분석 결과';
    const close = document.createElement('button');
    close.className = 'llm-button llm-fullscreen-close';
    close.type = 'button';
    close.textContent = '닫기';
    const actions = document.createElement('div');
    actions.className = 'llm-buttons';
    actions.append(close);
    const historyLink = document.createElement('button');
    historyLink.className = 'llm-button llm-fullscreen-close llm-excerpt-history-button';
    historyLink.type = 'button';
    if (historyButton) actions.append(historyLink);
    const paneId = (report.id || 'batch-report') + '-excerpt-pane';
    const paneToggle = document.createElement('button');
    paneToggle.type = 'button';
    paneToggle.className = 'llm-button llm-fullscreen-close llm-excerpt-toggle';
    paneToggle.hidden = true;
    paneToggle.setAttribute('aria-controls', paneId);
    if (ask) actions.append(paneToggle);
    header.append(title, actions);
    const content = report.cloneNode(true);
    content.citationTargets = report.citationTargets;
    content.removeAttribute('id');
    content.tabIndex = 0;
    dialog.append(header, content);
    container.append(dialog);
    const selectionEvents = new AbortController();
    let activePane = null;
    const history = makeExcerptHistoryPane(entries);
    const updateLink = () => {
      const inHistory = activePane === history.element;
      historyLink.hidden = !entries.length || (inHistory && (!side || sideSource !== originalContent));
      historyLink.textContent = inHistory ? '질문으로 돌아가기' : '선택 질문 기록';
    };
    const refreshHistory = () => {
      updateLink();
      if (activePane === history.element) history.show(false);
    };
    updateHistoryLink = refreshHistory;
    function placePane(pane, expanded = true) {
      if (activePane === pane && pane.hidden === !expanded) return;
      const position = readingPosition(content, content);
      if (activePane !== pane) {
        activePane?.remove();
        activePane = pane;
        pane.id = paneId;
        dialog.append(pane);
      }
      pane.hidden = !expanded;
      dialog.classList.toggle('llm-with-excerpt', expanded);
      paneToggle.hidden = false;
      paneToggle.setAttribute('aria-expanded', String(expanded));
      paneToggle.textContent = expanded ? '선택 질문 접기' : '선택 질문 펼치기';
      moveToPosition(content, content, position);
      updateLink();
    }
    paneToggle.addEventListener('click', () => placePane(activePane, activePane.hidden));
    const showHistory = () => {
      placePane(history.element);
      history.show();
    };
    historyLink.addEventListener('click', () => {
      if (activePane === history.element && side && sideSource === originalContent) {
        placePane(side.element);
        side.focus();
      } else if (entries.length) showHistory();
    });
    updateLink();
    const showExcerpt = selected => {
      if (sideSource !== originalContent) {
        side = makeExcerptPane(ask, stop, remember);
        sideSource = originalContent;
      }
      placePane(side.element);
      side.select(selected);
    };
    const closeReport = () => {
      const position = readingPosition(content, content);
      dialog.close();
      if (report.firstChild === originalContent && (!position.atStart || !originalPosition.atStart)) {
        moveToPosition(report, scrollContainer(report), position);
      }
    };
    close.addEventListener('click', closeReport);
    dialog.addEventListener('cancel', event => { event.preventDefault(); closeReport(); });
    dialog.addEventListener('close', () => {
      selectionEvents.abort();
      if (updateHistoryLink === refreshHistory) updateHistoryLink = null;
      dialog.remove();
    }, {once:true});
    if (ask) watchAnalysisSelection(content, dialog, showExcerpt,
      () => dialog.open && !button.disabled && !(sideSource === originalContent && side?.busy()),
      selectionEvents.signal);
    dialog.showModal();
    content.focus({preventScroll:true});
    if (!originalPosition.atStart) moveToPosition(content, content, originalPosition);
    if (openHistory && entries.length) showHistory();
    else if (excerpt) showExcerpt(excerpt);
    else if (side && sideSource === originalContent) {
      const expanded = !side.element.hidden;
      placePane(side.element, expanded);
      if (expanded) side.focus();
    }
  }
  button.addEventListener('click', () => openReport(''));
  if (ask) watchAnalysisSelection(report, container, openReport,
    () => !button.disabled && !container.querySelector('.llm-fullscreen[open]'));
};
