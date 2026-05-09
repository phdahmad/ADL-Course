/* =========================================================
   App Logic — Advanced Deep Learning (AI4203)
   Hash-based SPA router + quiz engine + progress storage
   ========================================================= */

(() => {
  'use strict';

  const STORAGE_KEY = 'adl_ai4203_progress_v1';
  const THEME_KEY = 'adl_ai4203_theme';
  const $app = document.getElementById('app');
  // Pull in data from window globals (set by content.js / quizzes.js)
  const COURSE_CONTENT = window.COURSE_CONTENT || [];
  const QUIZ_BANK = window.QUIZ_BANK || {};

  // ===== STATE: Progress storage =====
  function loadProgress() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : {};
    } catch (e) {
      console.warn('Failed to load progress', e);
      return {};
    }
  }
  function saveProgress(p) {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(p)); }
    catch (e) { console.warn('Failed to save progress', e); }
  }
  function updateUnitProgress(unitId, patch) {
    const p = loadProgress();
    p[unitId] = Object.assign({}, p[unitId] || {}, patch, { lastVisited: Date.now() });
    saveProgress(p);
  }

  // ===== THEME =====
  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    try { localStorage.setItem(THEME_KEY, theme); } catch(e) {}
  }
  function initTheme() {
    let saved;
    try { saved = localStorage.getItem(THEME_KEY); } catch(e) { saved = null; }
    const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    const theme = saved || (prefersDark ? 'dark' : 'light');
    applyTheme(theme);
  }
  document.getElementById('themeToggle').addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') || 'light';
    applyTheme(cur === 'light' ? 'dark' : 'light');
  });

  // ===== MOBILE MENU =====
  const mobileBtn = document.getElementById('mobileMenuBtn');
  const primaryNav = document.getElementById('primaryNav');
  mobileBtn.addEventListener('click', () => primaryNav.classList.toggle('open'));
  // Close on nav click
  primaryNav.addEventListener('click', (e) => {
    if (e.target.closest('.nav-link')) primaryNav.classList.remove('open');
  });

  // ===== ROUTER =====
  function parseRoute() {
    const hash = window.location.hash.slice(1) || 'home';
    const parts = hash.split('/');
    return { name: parts[0], param: parts[1] };
  }
  function navigateTo(hash) {
    if (window.location.hash === '#' + hash) {
      // Force re-render by manually calling
      render();
    } else {
      window.location.hash = hash;
    }
  }
  function setActiveNav(routeName) {
    document.querySelectorAll('.nav-link').forEach(l => {
      l.classList.toggle('active', l.dataset.route === routeName);
    });
  }

  // ===== POST-RENDER =====
  function postRender() {
    // KaTeX render
    if (typeof renderMathInElement === 'function') {
      try {
        renderMathInElement($app, {
          delimiters: [
            { left: '$$', right: '$$', display: true },
            { left: '$', right: '$', display: false }
          ],
          throwOnError: false
        });
      } catch (e) { console.warn('KaTeX failed', e); }
    }
    // Highlight code
    if (window.hljs) {
      $app.querySelectorAll('pre code').forEach(b => {
        try { hljs.highlightElement(b); } catch(e) {}
      });
    }
    window.scrollTo({ top: 0, behavior: 'instant' });
  }

  // ===== VIEWS =====
  function renderHome() {
    const completed = Object.values(loadProgress()).filter(u => u.completed).length;
    const total = COURSE_CONTENT.length;
    return `
      <section class="hero fade-up">
        <div>
          <span class="hero-eyebrow">AI4203 · Bachelor in Artificial Intelligence · Level 6</span>
          <h1>Advanced <em>Deep Learning</em>, end-to-end.</h1>
          <p class="hero-lede">
            A nine-unit journey through the architectures and ideas defining modern AI:
            attention, Transformers, generative models, scaling, and the responsibilities
            that come with them. Built for students of the College of Computing
            at Umm Al-Qura University.
          </p>
          <div class="hero-cta">
            <a href="#units" class="btn btn-primary">
              Browse the units
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M5 12h14M13 6l6 6-6 6"/>
              </svg>
            </a>
            <a href="#about" class="btn btn-ghost">About the course</a>
          </div>
        </div>
        <aside class="course-card">
          <h3>Course at a glance</h3>
          <div class="cc-row"><span>Code</span><span>AI4203</span></div>
          <div class="cc-row"><span>Credit hours</span><span>3</span></div>
          <div class="cc-row"><span>Contact hours</span><span>45</span></div>
          <div class="cc-row"><span>Units</span><span>9</span></div>
          <div class="cc-row"><span>Quiz questions</span><span>~95+</span></div>
          <div class="cc-row"><span>Your progress</span><span>${completed} / ${total}</span></div>
        </aside>
      </section>

      <section class="section">
        <header class="section-header">
          <span class="section-eyebrow">Curriculum</span>
          <h2>Nine units, one coherent path.</h2>
          <p>
            From the foundations and the attention mechanism, through Transformers
            in NLP, vision, and speech, into generative models, optimization, scaling,
            and finally the ethics and frontiers of advanced AI.
          </p>
        </header>
        ${renderUnitsGrid()}
      </section>
    `;
  }

  function renderUnitsGrid() {
    const progress = loadProgress();
    return `
      <div class="units-grid">
        ${COURSE_CONTENT.map(u => {
          const p = progress[u.id] || {};
          let badge = '';
          let progressBar = '';
          if (p.completed) {
            const score = p.score != null ? Math.round(100 * p.score / p.total) : null;
            badge = `<span class="badge completed">✓ Completed${score != null ? ` · ${score}%` : ''}</span>`;
            progressBar = `<span class="unit-progress-bar" style="width:100%"></span>`;
          } else if (p.lastVisited) {
            badge = `<span class="badge in-progress">In progress</span>`;
            progressBar = `<span class="unit-progress-bar" style="width:35%"></span>`;
          }
          return `
            <a href="#unit/${u.id}" class="unit-card">
              <span class="unit-num">${String(u.id).padStart(2,'0')}</span>
              <h3 class="unit-title">${u.title}</h3>
              <span class="unit-meta">${u.hours} hrs · ${u.objectives.length} objectives</span>
              <p class="unit-desc">${u.shortDesc}</p>
              <div class="unit-status">
                ${badge || `<span>Start unit →</span>`}
              </div>
              ${progressBar}
            </a>
          `;
        }).join('')}
      </div>
    `;
  }

  function renderUnitsPage() {
    return `
      <section class="section fade-up">
        <header class="section-header">
          <span class="section-eyebrow">Curriculum · 9 units</span>
          <h2>Course Units</h2>
          <p>Pick any unit to start learning. Your progress is saved automatically in this browser.</p>
        </header>
        ${renderUnitsGrid()}
      </section>
    `;
  }

  function renderUnit(id) {
    const unit = COURSE_CONTENT.find(u => u.id === Number(id));
    if (!unit) return `<section class="section"><h2>Unit not found</h2><p><a href="#units">← Back to units</a></p></section>`;

    // Mark visited
    updateUnitProgress(unit.id, { visited: true });

    const prevUnit = COURSE_CONTENT.find(u => u.id === unit.id - 1);
    const nextUnit = COURSE_CONTENT.find(u => u.id === unit.id + 1);

    const objectivesHTML = `
      <div class="objectives-box">
        <h4>Learning objectives</h4>
        <ul>${unit.objectives.map(o => `<li>${o}</li>`).join('')}</ul>
      </div>
    `;

    const sectionsHTML = unit.sections.map((s, i) => `
      <section>
        <h2><span class="num">§ ${unit.id}.${i+1}</span>${s.title}</h2>
        ${s.body}
      </section>
    `).join('');

    const grouped = {};
    unit.resources.forEach(r => {
      grouped[r.type] = grouped[r.type] || [];
      grouped[r.type].push(r);
    });
    const labels = { paper: 'Papers', video: 'Videos', blog: 'Blog posts', docs: 'Docs & books' };
    const order = ['paper', 'video', 'blog', 'docs'];
    const resourcesHTML = `
      <aside class="resources">
        <h3>Further reading & references</h3>
        ${order.filter(t => grouped[t]).map(t => `
          <div class="resource-group">
            <h4>${labels[t]}</h4>
            <ul class="resource-list">
              ${grouped[t].map(r => `
                <li>
                  <span class="res-type ${t}">${t}</span>
                  <span>
                    <a href="${r.url}" target="_blank" rel="noopener noreferrer">${r.title}</a>
                    <span class="res-author">${r.author}</span>
                  </span>
                </li>
              `).join('')}
            </ul>
          </div>
        `).join('')}
      </aside>
    `;

    return `
      <article class="unit-view fade-up">
        <nav class="breadcrumbs">
          <a href="#home">Home</a><span>/</span>
          <a href="#units">Units</a><span>/</span>
          Unit ${unit.id}
        </nav>

        <header class="unit-header">
          <span class="unit-eyebrow">Unit ${String(unit.id).padStart(2,'0')} · ${unit.hours} contact hours</span>
          <h1>${unit.title}</h1>
          <p class="unit-summary">${unit.shortDesc}</p>
          <div class="unit-header-meta">
            <span><strong>Objectives:</strong> ${unit.objectives.length}</span>
            <span><strong>Sections:</strong> ${unit.sections.length}</span>
            <span><strong>Resources:</strong> ${unit.resources.length}</span>
            <span><strong>Quiz:</strong> ${(QUIZ_BANK[unit.id] || []).length} questions</span>
          </div>
        </header>

        ${unit.story ? `<div class="unit-story">${unit.story}</div>` : ''}

        ${objectivesHTML}

        <div class="unit-body">
          ${sectionsHTML}
        </div>

        ${resourcesHTML}

        ${renderQuiz(unit.id)}

        ${renderUnitNav(prevUnit, nextUnit)}
      </article>
    `;
  }

  function renderUnitNav(prev, next) {
    return `
      <nav class="unit-nav-bottom">
        ${prev ? `
          <a href="#unit/${prev.id}" class="prev">
            <span class="nav-dir">← Previous</span>
            <span class="nav-title">Unit ${prev.id}: ${prev.title}</span>
          </a>` : `<a class="prev disabled"><span class="nav-dir">— start of course —</span><span class="nav-title">&nbsp;</span></a>`}
        ${next ? `
          <a href="#unit/${next.id}" class="next">
            <span class="nav-dir">Next →</span>
            <span class="nav-title">Unit ${next.id}: ${next.title}</span>
          </a>` : `<a href="#progress" class="next">
            <span class="nav-dir">Course finished →</span>
            <span class="nav-title">View your progress</span>
          </a>`}
      </nav>
    `;
  }

  function renderQuiz(unitId) {
    const questions = QUIZ_BANK[unitId] || [];
    if (!questions.length) return '';
    return `
      <section class="quiz-section" id="quiz-${unitId}">
        <header class="quiz-header">
          <div class="quiz-title">
            <h2>Check your understanding</h2>
            <p>${questions.length} questions. Pick an answer for each, then submit to grade and see explanations.</p>
          </div>
          <span class="quiz-progress-text" id="quizProgressText">0 / ${questions.length} answered</span>
        </header>
        <form id="quizForm" novalidate>
          ${questions.map((q, qi) => `
            <div class="question" data-qi="${qi}">
              <span class="question-num">Q${String(qi+1).padStart(2,'0')}</span>
              <h3 class="question-text">${q.q}</h3>
              <div class="choices">
                ${q.choices.map((c, ci) => {
                  const letter = String.fromCharCode(65 + ci);
                  return `
                    <label class="choice" data-ci="${ci}">
                      <input type="radio" name="q${qi}" value="${ci}" />
                      <span class="choice-letter">${letter}.</span>
                      <span class="choice-text">${c}</span>
                    </label>
                  `;
                }).join('')}
              </div>
              <div class="explanation" data-explanation-for="${qi}">
                <strong>Explanation:</strong> ${q.explanation}
              </div>
            </div>
          `).join('')}
          <div class="quiz-actions">
            <button type="button" class="btn btn-primary" id="submitQuiz">Submit answers</button>
            <button type="button" class="btn btn-ghost" id="resetQuiz">Reset</button>
            <span class="quiz-result" id="quizResult"></span>
          </div>
        </form>
      </section>
    `;
  }

  // ===== Quiz interactivity =====
  function attachQuizHandlers(unitId) {
    const form = document.getElementById('quizForm');
    if (!form) return;
    const questions = QUIZ_BANK[unitId] || [];
    const progressText = document.getElementById('quizProgressText');
    const submitBtn = document.getElementById('submitQuiz');
    const resetBtn = document.getElementById('resetQuiz');
    const resultEl = document.getElementById('quizResult');

    function updateProgressText() {
      const answered = questions.reduce((acc, _, qi) => {
        const r = form.querySelector(`input[name="q${qi}"]:checked`);
        return r ? acc + 1 : acc;
      }, 0);
      progressText.textContent = `${answered} / ${questions.length} answered`;
    }

    // Update visual selection on each choice
    form.addEventListener('change', (e) => {
      if (e.target && e.target.matches('input[type="radio"]')) {
        const qBlock = e.target.closest('.question');
        qBlock.querySelectorAll('.choice').forEach(c => c.classList.remove('selected'));
        e.target.closest('.choice').classList.add('selected');
        updateProgressText();
      }
    });

    submitBtn.addEventListener('click', () => {
      let score = 0;
      let unanswered = 0;
      questions.forEach((q, qi) => {
        const radio = form.querySelector(`input[name="q${qi}"]:checked`);
        const expEl = form.querySelector(`[data-explanation-for="${qi}"]`);
        const qBlock = form.querySelector(`.question[data-qi="${qi}"]`);
        const choices = qBlock.querySelectorAll('.choice');
        // Disable further interaction
        qBlock.querySelectorAll('input').forEach(i => i.disabled = true);
        if (!radio) { unanswered++; }
        const userIdx = radio ? Number(radio.value) : -1;
        choices.forEach((c, ci) => {
          c.classList.remove('selected');
          if (ci === q.correct) c.classList.add('correct');
          if (userIdx !== -1 && ci === userIdx && ci !== q.correct) c.classList.add('incorrect');
        });
        if (userIdx === q.correct) score++;
        expEl.classList.add('show');
      });
      const pct = Math.round(100 * score / questions.length);
      resultEl.innerHTML = `Score: <strong>${score}/${questions.length}</strong> (${pct}%)`;
      submitBtn.disabled = true;
      // Save to progress
      updateUnitProgress(unitId, {
        completed: true,
        score: score,
        total: questions.length
      });
    });

    resetBtn.addEventListener('click', () => {
      form.reset();
      form.querySelectorAll('input').forEach(i => i.disabled = false);
      form.querySelectorAll('.choice').forEach(c => {
        c.classList.remove('selected', 'correct', 'incorrect');
      });
      form.querySelectorAll('.explanation').forEach(e => e.classList.remove('show'));
      resultEl.textContent = '';
      submitBtn.disabled = false;
      updateProgressText();
    });

    updateProgressText();
  }

  function renderProgress() {
    const progress = loadProgress();
    const total = COURSE_CONTENT.length;
    const completed = Object.values(progress).filter(p => p.completed).length;
    const inProgress = Object.values(progress).filter(p => !p.completed && p.lastVisited).length;

    let totalScore = 0, totalQuestions = 0;
    Object.values(progress).forEach(p => {
      if (p.completed && typeof p.score === 'number') {
        totalScore += p.score;
        totalQuestions += p.total || 0;
      }
    });
    const overallPct = totalQuestions ? Math.round(100 * totalScore / totalQuestions) : 0;
    const completionPct = Math.round(100 * completed / total);

    const items = COURSE_CONTENT.map(u => {
      const p = progress[u.id] || {};
      let status, scoreStr = '—';
      if (p.completed) {
        status = '<span class="pl-status done">Completed</span>';
        scoreStr = `${p.score}/${p.total}`;
      } else if (p.lastVisited) {
        status = '<span class="pl-status active">In progress</span>';
      } else {
        status = '<span class="pl-status">Not started</span>';
      }
      return `
        <a href="#unit/${u.id}" class="progress-list-item">
          <li>
            <span class="pl-num">${String(u.id).padStart(2,'0')}</span>
            <span class="pl-title">${u.title}</span>
            ${status}
            <span class="pl-score">${scoreStr}</span>
          </li>
        </a>
      `;
    }).join('');

    return `
      <section class="section fade-up">
        <header class="section-header">
          <span class="section-eyebrow">Your dashboard</span>
          <h2>My Progress</h2>
          <p>Saved locally in your browser. Clearing browser data will reset it.</p>
        </header>

        <div class="progress-overview">
          <div class="progress-stats">
            <div class="stat">
              <span class="stat-num">${completed}</span>
              <span class="stat-label">Units completed</span>
            </div>
            <div class="stat">
              <span class="stat-num">${inProgress}</span>
              <span class="stat-label">In progress</span>
            </div>
            <div class="stat">
              <span class="stat-num">${total - completed - inProgress}</span>
              <span class="stat-label">Not yet started</span>
            </div>
            <div class="stat">
              <span class="stat-num">${overallPct}%</span>
              <span class="stat-label">Average quiz score</span>
            </div>
          </div>
          <div style="margin-top:2rem;">
            <div style="display:flex;justify-content:space-between;font-size:0.85rem;color:var(--ink-mute);margin-bottom:6px;">
              <span>Course completion</span>
              <span>${completionPct}%</span>
            </div>
            <div class="global-progress-bar">
              <span style="width:${completionPct}%"></span>
            </div>
          </div>
        </div>

        <ul class="progress-list">${items}</ul>

        <button class="reset-btn" id="resetProgressBtn">Reset all progress</button>
      </section>
    `;
  }

  function attachProgressHandlers() {
    // Make whole list rows clickable while keeping the anchor wrapping
    document.querySelectorAll('.progress-list-item').forEach(a => {
      a.style.textDecoration = 'none';
      a.style.color = 'inherit';
    });
    const btn = document.getElementById('resetProgressBtn');
    if (btn) {
      btn.addEventListener('click', () => {
        if (confirm('This will erase all your saved progress and quiz scores in this browser. Continue?')) {
          try { localStorage.removeItem(STORAGE_KEY); } catch(e) {}
          render();
        }
      });
    }
  }

  function renderAbout() {
    return `
      <section class="section fade-up">
        <header class="section-header">
          <span class="section-eyebrow">Course information</span>
          <h2>About this course</h2>
          <p>An advanced study of modern deep learning, intended as the gateway from foundations to research-grade practice.</p>
        </header>

        <div class="about-grid">
          <div class="about-content">
            <p>
              <strong>Advanced Deep Learning</strong> (AI4203) is a third-year course in the Bachelor of
              Artificial Intelligence programme at the College of Computing, Umm Al-Qura University.
              It assumes prior coursework in machine learning fundamentals and basic neural networks.
            </p>
            <p>
              The course is structured around the architectures and techniques that define current deep learning
              practice: attention mechanisms, the Transformer, its applications across language, vision, and speech,
              advanced generative models (VAE, GAN, autoregressive, diffusion), modern optimization,
              scalable training, and the ethical and explainability considerations that responsible deployment requires.
            </p>
            <p>
              Each unit on this site combines explanatory text, mathematical formulation,
              code in PyTorch, references to canonical papers and high-quality external resources,
              and a self-assessment quiz with explanations.
              Progress through quizzes is saved locally in your browser, allowing you to track
              your journey through the curriculum at your own pace.
            </p>
          </div>

          <aside class="about-meta">
            <h4>Course meta</h4>
            <div class="meta-row"><span>Code</span><span>AI4203</span></div>
            <div class="meta-row"><span>Programme</span><span>Bachelor in AI</span></div>
            <div class="meta-row"><span>Level</span><span>6 (Third year)</span></div>
            <div class="meta-row"><span>Credit hours</span><span>3</span></div>
            <div class="meta-row"><span>Contact hours</span><span>45 (theory)</span></div>
            <div class="meta-row"><span>Prerequisites</span><span>ML foundations</span></div>
            <div class="meta-row"><span>Department</span><span>Computer Science & AI</span></div>
            <div class="meta-row"><span>College</span><span>College of Computing</span></div>
            <div class="meta-row"><span>University</span><span>Umm Al-Qura University</span></div>
          </aside>
        </div>

        <div class="clos-section">
          <h2>Course Learning Outcomes (CLOs)</h2>
          <p style="color:var(--ink-soft); max-width:60ch; margin-bottom:2rem;">
            On successful completion of this course, students will be able to:
          </p>

          <div class="clo-group">
            <h3>Knowledge & Understanding</h3>
            <ol>
              <li>Explain the core architectural ideas of advanced deep learning models — attention, Transformers, generative models — and the optimization techniques used to train them.</li>
              <li>Describe how Transformer-based models are applied across natural language processing, vision, and speech, and articulate their relative strengths and limitations.</li>
              <li>Identify the principal scaling, efficiency, and ethical challenges associated with deploying large deep learning systems.</li>
            </ol>
          </div>

          <div class="clo-group">
            <h3>Skills</h3>
            <ol>
              <li>Implement, train, and evaluate Transformer-based and generative models in PyTorch (or an equivalent framework).</li>
              <li>Apply modern optimization, regularization, and mixed-precision techniques to stabilize and accelerate training.</li>
              <li>Critically read and reproduce results from research papers in advanced deep learning.</li>
              <li>Use interpretability and fairness tools to evaluate the behavior of trained models.</li>
            </ol>
          </div>

          <div class="clo-group">
            <h3>Values & Professional Competencies</h3>
            <ol>
              <li>Reason about the ethical, social, and environmental implications of advanced AI systems and apply established frameworks (Model Cards, NIST AI RMF, EU AI Act) to real deployments.</li>
              <li>Communicate technical results clearly, both verbally and in writing, to specialist and non-specialist audiences.</li>
              <li>Engage in lifelong learning, keeping pace with a field that evolves faster than its textbooks.</li>
            </ol>
          </div>
        </div>
      </section>
    `;
  }

  // ===== MAIN RENDER =====
  function render() {
    const route = parseRoute();
    setActiveNav(route.name);

    let html;
    switch (route.name) {
      case 'home':
        html = renderHome();
        break;
      case 'units':
        html = renderUnitsPage();
        break;
      case 'unit':
        html = renderUnit(route.param);
        break;
      case 'progress':
        html = renderProgress();
        break;
      case 'about':
        html = renderAbout();
        break;
      default:
        html = renderHome();
    }
    $app.innerHTML = html;

    // Hooks per page
    if (route.name === 'unit' && route.param) attachQuizHandlers(Number(route.param));
    if (route.name === 'progress') attachProgressHandlers();

    postRender();
  }

  // ===== INIT =====
  initTheme();
  window.addEventListener('hashchange', render);
  document.addEventListener('DOMContentLoaded', render);
  // If DOM already ready (script at end of body), render now
  if (document.readyState !== 'loading') render();

})();
