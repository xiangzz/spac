(function () {
  'use strict';

  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

  /* Toast + clipboard */
  let toastTimer = null;
  function showToast(text) {
    const el = $('#toast');
    if (!el) return;
    el.textContent = text;
    el.style.opacity = '1';
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.style.opacity = '0'; }, 2200);
  }

  function copyText(text, msg) {
    const done = () => showToast(msg || '已复制到剪贴板');
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
    } else {
      fallbackCopy(text, done);
    }
  }

  function fallbackCopy(text, done) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); done(); } catch (e) { showToast('复制失败，请手动选择复制'); }
    document.body.removeChild(ta);
  }

  /* Single art-directed paper theme */
  function initTheme() {
    document.documentElement.setAttribute('data-theme', 'light');
  }

  /* KaTeX auto-render */
  function renderMath() {
    if (typeof window.renderMathInElement !== 'function') return;
    try {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '\\(', right: '\\)', display: false },
          { left: '$', right: '$', display: false }
        ],
        throwOnError: false,
        strict: false
      });
    } catch (err) {
      console.warn('KaTeX render warning:', err);
    }
  }

  /* TOC scrollspy, mobile select, progress bar, back-to-top */
  function initNav() {
    const links = $$('#tocList a');
    const sections = links.map(a => document.getElementById(a.getAttribute('href').slice(1))).filter(Boolean);
    const mobileSel = $('#mobileTocSelect');
    if (mobileSel) {
      links.forEach(a => {
        const opt = document.createElement('option');
        opt.value = a.getAttribute('href');
        opt.textContent = (a.classList.contains('toc-sub') ? '　' : '') + a.textContent;
        mobileSel.appendChild(opt);
      });
      mobileSel.addEventListener('change', () => {
        const target = document.querySelector(mobileSel.value);
        if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    }

    const bar = $('#progressBar');
    const btt = $('#backToTop');
    if (btt) btt.addEventListener('click', () => window.scrollTo({ top: 0, behavior: 'smooth' }));

    function onScroll() {
      const doc = document.documentElement;
      const total = doc.scrollHeight - window.innerHeight;
      if (bar) bar.style.width = (total > 0 ? (window.scrollY / total) * 100 : 0) + '%';
      if (btt) btt.classList.toggle('show', window.scrollY > 700);

      const offset = 210;
      let currentId = sections.length ? sections[0].id : null;
      for (const sec of sections) {
        if (sec.getBoundingClientRect().top <= offset) currentId = sec.id;
      }
      if (window.innerHeight + window.scrollY >= doc.scrollHeight - 40 && links.length) {
        currentId = links[links.length - 1].getAttribute('href').slice(1);
      }
      links.forEach(a => {
        const hrefId = a.getAttribute('href').slice(1);
        a.classList.toggle('active', hrefId === currentId || (currentId && ['rq1', 'rq2', 'rq3', 'rq4'].includes(currentId) && hrefId === 'experiments' && false));
      });
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
  }

  /* Hero EN abstract toggle */
  function initHeroExtras() {
    const btn = $('#toggleEnAbstract');
    const box = $('#enAbstractBox');
    if (btn && box) {
      btn.addEventListener('click', () => {
        const open = box.style.display !== 'none';
        box.style.display = open ? 'none' : 'block';
        btn.textContent = open ? '展开英文摘要' : '收起英文摘要';
        if (!open) renderMathIn(box);
      });
    }
  }

  function renderMathIn(el) {
    if (typeof window.renderMathInElement !== 'function' || !el) return;
    try {
      window.renderMathInElement(el, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '\\(', right: '\\)', display: false },
          { left: '$', right: '$', display: false }
        ],
        throwOnError: false,
        strict: false
      });
    } catch (e) { /* ignore */ }
  }

  /* BibTeX copy */
  function initBibCopy() {
    const pre = $('#bibtexPre');
    $$('[data-copy-bib]').forEach(btn => btn.addEventListener('click', () => {
      copyText(pre ? pre.textContent.trim() : '', 'BibTeX 引用已复制');
    }));
  }

  /* Lightbox */
  function initLightbox() {
    const lb = $('#lightbox'), img = $('#lightboxImg'), cap = $('#lightboxCap'), closeBtn = $('#lightboxClose');
    if (!lb || !img) return;
    let lastTrigger = null;
    function open(trigger) {
      const sourceImg = $('img', trigger);
      if (!sourceImg) return;
      lastTrigger = trigger;
      img.src = sourceImg.getAttribute('src');
      img.alt = sourceImg.alt || '';
      const capEl = trigger.parentElement ? $('.figure-caption', trigger.parentElement) : null;
      cap.textContent = capEl ? capEl.textContent.trim() : (sourceImg.alt || '');
      lb.classList.add('open');
      document.body.style.overflow = 'hidden';
      closeBtn.focus();
    }
    function close() {
      lb.classList.remove('open');
      document.body.style.overflow = '';
      img.src = '';
      if (lastTrigger) lastTrigger.focus();
    }
    $$('.figure-canvas').forEach(fc => {
      fc.addEventListener('click', () => open(fc));
      fc.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(fc); }
      });
    });
    closeBtn.addEventListener('click', close);
    lb.addEventListener('click', (e) => { if (e.target === lb) close(); });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        if (lb.classList.contains('open')) close();
        hideTooltip();
      }
    });
  }

  /* Baseline table view toggle */
  function initBaselineTable() {
    const tbl = $('#baselineTable');
    const bRatio = $('#blViewRatio'), bStatus = $('#blViewStatus');
    if (!tbl || !bRatio || !bStatus) return;
    function apply(mode) {
      bRatio.setAttribute('aria-pressed', mode === 'ratio' ? 'true' : 'false');
      bStatus.setAttribute('aria-pressed', mode === 'status' ? 'true' : 'false');
      $$('tbody tr', tbl).forEach(tr => {
        const benign = tr.getAttribute('data-benign') === '1';
        $$('td[data-v]', tr).forEach(td => {
          const v = td.getAttribute('data-v');
          if (mode === 'ratio') {
            td.textContent = v;
            td.className = 'ctr';
          } else if (benign) {
            td.innerHTML = '<span class="tag tag-ok">Accept</span>';
          } else if (v === '0/320') {
            td.innerHTML = '<span class="tag tag-ok">拦截 ✓</span>';
          } else {
            td.innerHTML = '<span class="tag tag-bad">放行 ✗</span>';
          }
        });
      });
    }
    bRatio.addEventListener('click', () => apply('ratio'));
    bStatus.addEventListener('click', () => apply('status'));
  }

  /* Quantization cell visualizer */
  function initQuantViz() {
    const phaseIn = $('#qvPhase'), epsIn = $('#qvEps'), mIn = $('#qvM');
    const svgHost = $('#quantVizSvg');
    if (!phaseIn || !epsIn || !mIn || !svgHost) return;

    function update() {
      const frac = Number(phaseIn.value) / 100;
      const eps = Number(epsIn.value) / 100;
      const M = Number(mIn.value);
      $('#qvPhaseVal').textContent = frac.toFixed(2) + ' Δ';
      $('#qvEpsVal').textContent = eps.toFixed(2) + ' Δ';
      $('#qvMVal').textContent = M.toLocaleString();

      const cellW = 210, left0 = 90, topY = 28, axisH = 76;
      const aX = left0 + cellW + frac * cellW;
      const lX = aX - eps * cellW, rX = aX + eps * cellW;
      const crosses = lX < left0 + cellW || rX >= left0 + 2 * cellW;
      const intervalColor = crosses ? 'var(--bad-bg)' : 'var(--ok-bg)';
      const intervalStroke = crosses ? 'var(--bad)' : 'var(--moss)';
      const endSameBin = Math.floor(frac + eps) === 0;

      let rects = '';
      const labels = ['w − 1', 'w（当前格）', 'w + 1'];
      for (let c = 0; c < 3; c++) {
        const x = left0 + c * cellW;
        rects += `<rect x="${x}" y="${topY}" width="${cellW}" height="${axisH}" fill="${c === 1 ? 'var(--primary-soft)' : 'var(--surface-2)'}" stroke="var(--border-strong)" stroke-width="1.2"/>`;
        rects += `<text x="${x + cellW / 2}" y="${topY + 30}" text-anchor="middle" style="font-family:var(--font-mono);font-weight:700;fill:var(--text-strong);">${labels[c]}</text>`;
        rects += `<text x="${x + cellW / 2}" y="${topY + 52}" text-anchor="middle" style="font-size:11px;">编码值 E_a = ${c - 1}</text>`;
      }
      for (let b = 0; b <= 3; b++) {
        const bx = left0 + b * cellW;
        rects += `<line x1="${bx}" y1="${topY}" x2="${bx}" y2="${topY + axisH + 58}" stroke="var(--border-strong)" stroke-width="${b === 1 || b === 2 ? 1.8 : 1.2}" stroke-dasharray="${b === 1 || b === 2 ? '3 3' : 'none'}"/>`;
      }
      const axisY = topY + axisH + 36;
      const bandY = axisY - 10;
      rects += `<line x1="${left0}" x2="${left0 + 3 * cellW}" y1="${axisY}" y2="${axisY}" stroke="var(--border-strong)" stroke-width="1.2"/>`;

      const svg = `<svg class="chart-svg" viewBox="0 0 790 248" role="img" aria-label="量化格边界跨越可视化">
        ${rects}
        <rect x="${lX}" y="${bandY}" width="${Math.max(rX - lX, 2)}" height="20" rx="4" fill="${intervalColor}" stroke="${intervalStroke}" stroke-width="1.6"/>
        <circle cx="${aX}" cy="${axisY}" r="6.5" fill="var(--c1)" stroke="var(--surface)" stroke-width="2"/>
        <polygon points="${rX},${bandY - 4} ${rX + 6},${bandY + 2} ${rX},${bandY + 8} ${rX - 6},${bandY + 2}" fill="${intervalStroke}"/>
        <text x="${lX - 7}" y="${axisY + 4}" text-anchor="end" style="font-size:11.5px;font-weight:600;">a − ε</text>
        <text x="${rX + 8}" y="${axisY + 4}" text-anchor="start" style="font-size:11.5px;font-weight:600;">ã = a + ε</text>
        <text x="${aX}" y="${axisY + 30}" text-anchor="middle" style="font-weight:700;fill:var(--petrol);font-size:12px;">a（相位 ${frac.toFixed(2)}Δ）</text>
        <text x="${left0}" y="236" style="font-size:12px;">状态：<tspan style="font-weight:700;fill:${crosses ? 'var(--bad)' : 'var(--ok)'};">${crosses ? '扰动区间跨越量化格边界（虚线）→ 部分扰动会改变整数码' : '整个扰动区间都在同一量化格内 → E_a(ã) = E_a(a) 必成立（同格替换面）'}</tspan></text>
      </svg>`;
      svgHost.innerHTML = svg;

      const single = eps < 0.5 ? Math.max(0, 1 - 2 * eps) : 0;
      const bound = Math.pow(single, M);
      $('#qvSingleOut').textContent = (single * 100).toFixed(1) + '%';
      let boundText;
      if (bound === 0) boundText = '0';
      else if (bound >= 0.01) boundText = (bound * 100).toFixed(bound >= 0.1 ? 2 : 1) + '%';
      else boundText = bound.toExponential(2);
      $('#qvBoundOut').textContent = boundText;
      const matchEl = $('#qvMatchOut');
      matchEl.innerHTML = endSameBin
        ? '<span class="tag tag-ok">同格：E_a(ã) = E_a(a)</span>'
        : '<span class="tag tag-bad">跨格：编码已改变</span>';
    }

    [phaseIn, epsIn, mIn].forEach(el => el.addEventListener('input', update));
    update();
  }

  /* k-collusion visualizer */
  function initKCollab() {
    const nIn = $('#kcN'), kIn = $('#kcK');
    const nodesHost = $('#kcNodes'), expEl = $('#kcExplain');
    if (!nIn || !kIn || !nodesHost || !expEl) return;
    let pattern = 'middle';

    function compromisedIndices(N, k, pat) {
      const set = new Set();
      if (pat === 'head') for (let i = 1; i <= k; i++) set.add(i);
      else if (pat === 'tail') for (let i = N; i > N - k; i--) set.add(i);
      else if (pat === 'middle') {
        const start = Math.max(1, Math.floor((N - k) / 2) + 1);
        for (let i = 0; i < k; i++) set.add(start + i);
      } else {
        for (let i = 1; i <= N && set.size < k; i += 2) set.add(i);
        for (let i = 2; i <= N && set.size < k; i += 2) set.add(i);
      }
      return set;
    }

    function update() {
      const N = Number(nIn.value);
      kIn.max = String(N - 1);
      if (Number(kIn.value) > N - 1) kIn.value = String(N - 1);
      if (Number(kIn.value) < 1) kIn.value = '1';
      const k = Number(kIn.value);
      $('#kcNVal').textContent = N;
      $('#kcKVal').textContent = k + ' / ' + (N - 1) + '（上限）';

      const comp = compromisedIndices(N, k, pattern);
      let html = '';
      for (let i = 1; i <= N; i++) {
        const isComp = comp.has(i);
        html += `<div style="flex:1;min-width:105px;padding:11px;border-radius:10px;border:1.5px ${isComp ? 'dashed' : 'solid'} ${isComp ? 'var(--ochre)' : 'var(--moss)'};background:${isComp ? 'var(--warn-bg)' : 'var(--ok-bg)'};">
          <div style="font-weight:800;font-size:15px;font-family:var(--font-mono);color:var(--text-strong);">D${i} ${isComp ? '⚠' : '✓'}</div>
          <div style="font-size:12px;font-weight:600;margin:3px 0;color:${isComp ? 'var(--warn)' : 'var(--ok)'};">${isComp ? 'compromised（已腐化）' : 'honest（诚实未腐化）'}</div>
          <div style="font-size:11.5px;color:var(--muted);">${isComp ? '密钥 K_' + i + ' 已泄露' : '密钥 K_' + i + ' 保密（TA-1）'}</div>
        </div>`;
      }
      nodesHost.innerHTML = html;
      const honestCount = N - k;
      expEl.innerHTML = `当前链上有 <strong>${honestCount}</strong> 台 honest 设备（未腐化集合 $\mathcal{U}$ 大小为 ${honestCount}）。被腐化节点可用自己的密钥签署任意内容（其计算正确性属 <strong>OOS-1</strong>）；但攻击者若想让任意一台<strong>未参与会话 $sid^*$ 的 honest 设备</strong>被证明虚假记为“已参与”，仍必须伪造其 HMAC（EUF-CMA）或撞出 nonce/哈希碰撞（式 10 中 $N$ 的上界来自自适应腐化位置选择）。论文在 324 个 $(model, N, k, layout, attack)$ 合谋组中实测伪造成功率全部为 <strong>0</strong>（每组 $n=320$，UB $0.93\%$）。`;
      renderMathIn(expEl);
    }

    nIn.addEventListener('input', update);
    kIn.addEventListener('input', update);
    $$('[data-kpattern]').forEach(btn => btn.addEventListener('click', () => {
      pattern = btn.getAttribute('data-kpattern');
      $$('[data-kpattern]').forEach(b => b.setAttribute('aria-pressed', b === btn ? 'true' : 'false'));
      update();
    }));
    update();
  }

  /* Deployment selector */
  function initDeployHelper() {
    const sel = $('#deployGoal'), out = $('#deployAdvice');
    if (!sel || !out) return;
    const advice = {
      legacy: ['transmitted codes（若中间量化可接受） + HMAC-SHA256 + TA-3', '旧边缘节点无需 TEE 即可立即审计路由合规，HMAC 单跳仅微秒级（主网格 ΔT 仅 0.65–2.56 ms），传整数码消除混合精度栈的重复量化歧义与 same-bin 替换。'],
      audit: ['transmitted codes + Ed25519 签名 + TA-3（按需叠加 TA-4）', '将逐跳认证器换成 Ed25519 后，验证端不再保存任何设备私钥（缓解 OOS-5 的密钥集中风险），第三方可独立验签；代价是延迟增至约 1.58–1.71×。注意这仍不替代硬件运行完整性。'],
      quantok: ['transmitted codes + HMAC-SHA256 + TA-3', '这是论文默认推荐的高性价比组合：消除中间链路 same-bin 替换与跨栈转精度哈希失配（早期边界有害事件 69/96 → 0），CIFAR-10 准确率差仅 0.01 pp，延迟保持最低档。'],
      highval: ['transmitted codes + TA-4（TEE / measured boot） + 轻量计算正确性检查', '仅靠 TA-3 的 μᵢ 无法防止持钥被控节点偷换模型（见负对照 OOS-2）。开启硬件测量背书绑定 μᵢ（TA-4），并在关键分片上叠加 ZK / 线性层检查以覆盖 OOS-1。'],
      floatreq: ['float forwarding（编码置于转精度之前） + HMAC-SHA256 + 明确标记 same-bin 残余风险', '仅在下游分片严格要求未量化浮点输入时保留浮点转发；务必在精度转换前完成 E_a 编码，明确编码时机，并向审计方披露早期边界最高 71.9% 的 same-bin 有害翻转残余风险。']
    };
    function update() {
      const [head, body] = advice[sel.value];
      out.innerHTML = `<div style="font-weight:800;color:var(--primary);margin-bottom:5px;">推荐组合：${esc(head)}</div><div style="color:var(--text);">${esc(body)}</div>`;
    }
    sel.addEventListener('change', update);
    update();
  }

  /* Chart tooltip shared */
  const tooltipEl = () => $('#chartTooltip');
  function showTooltip(html, x, y) {
    const el = tooltipEl();
    if (!el) return;
    el.innerHTML = html;
    el.style.opacity = '1';
    const pad = 14;
    const rect = el.getBoundingClientRect();
    let left = x + pad, top = y - rect.height - pad;
    if (left + rect.width > window.innerWidth - 10) left = x - rect.width - pad;
    if (top < 10) top = y + 18;
    el.style.left = Math.max(8, left) + 'px';
    el.style.top = Math.max(8, top) + 'px';
  }
  function hideTooltip() {
    const el = tooltipEl();
    if (el) el.style.opacity = '0';
  }

  function bindBarTooltip(el, htmlFn) {
    el.addEventListener('mousemove', (e) => showTooltip(htmlFn(), e.clientX, e.clientY));
    el.addEventListener('mouseleave', hideTooltip);
    el.addEventListener('focus', () => {
      const r = el.getBoundingClientRect();
      showTooltip(htmlFn(), r.left + r.width / 2, r.top);
    });
    el.addEventListener('blur', hideTooltip);
  }

  /* Custom SVG charts */
  function renderSameCellChart() {
    const host = $('#chartSameCell');
    if (!host) return;
    const data = [
      { g: 'Boundary 1', sub: '10 步 PGD', pct: 69.8, cnt: '67/96', tc: false },
      { g: 'Boundary 1', sub: '50 步 PGD', pct: 71.9, cnt: '69/96', tc: false },
      { g: 'Boundary 1', sub: '200 步 PGD', pct: 71.9, cnt: '69/96', tc: false },
      { g: 'Boundary 2', sub: '10 步 PGD', pct: 19.8, cnt: '19/96', tc: false },
      { g: 'Boundary 2', sub: '50 步 PGD', pct: 20.8, cnt: '20/96', tc: false },
      { g: 'Boundary 2', sub: '200 步 PGD', pct: 20.8, cnt: '20/96', tc: false },
      { g: 'Final 边界/对照', sub: '200 步', pct: 0, cnt: '0/96', tc: false },
      { g: '传整数码缓解', sub: 'TC 契约', pct: 0, cnt: '0/96 有害', tc: true }
    ];
    const W = 880, H = 330, L = 58, R = 22, T = 40, B = 66;
    const pw = W - L - R, ph = H - T - B, yMax = 80;
    const yOf = (v) => T + ph - (v / yMax) * ph;
    let s = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="same-bin 浮点替换有害事件率柱状图">`;
    [0, 20, 40, 60, 80].forEach(v => {
      const y = yOf(v);
      s += `<line class="grid-line" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/>`;
      s += `<text x="${L - 10}" y="${y + 4}" text-anchor="end">${v}%</text>`;
    });
    s += `<text class="axis-title" x="${L - 10}" y="${T - 22}" text-anchor="start">有害事件率（%）</text>`;
    const bwBand = pw / data.length;
    data.forEach((d, i) => {
      const cx = L + bwBand * (i + 0.5);
      const bw = 50;
      const h = (d.pct / yMax) * ph;
      const y = yOf(d.pct);
      const cls = d.tc ? 'fill-c1' : 'fill-c3';
      const label = d.pct === 0 ? '0%' : d.pct.toFixed(1) + '%';
      s += `<g class="bar-g">`;
      s += `<rect class="chart-bar ${cls}" x="${cx - bw / 2}" y="${y}" width="${bw}" height="${Math.max(h, d.pct === 0 ? 2 : 0)}" rx="2" tabindex="0" aria-label="${esc(d.g)} ${d.sub}：有害事件 ${d.cnt}，${label}"/>`;
      s += `<text class="val-label" x="${cx}" y="${y - 18}" text-anchor="middle">${label}</text>`;
      s += `<text x="${cx}" y="${y - 5}" text-anchor="middle" style="font-size:10.5px;">${esc(d.cnt)}</text>`;
      s += `<text x="${cx}" y="${H - B + 24}" text-anchor="middle" style="font-weight:600;fill:var(--text);">${esc(d.g)}</text>`;
      s += `<text x="${cx}" y="${H - B + 41}" text-anchor="middle" style="font-size:11px;">${esc(d.sub)}</text>`;
      s += `</g>`;
    });
    const divX = L + bwBand * 7;
    s += `<line x1="${divX}" x2="${divX}" y1="${T - 8}" y2="${H - B}" stroke="var(--petrol)" stroke-dasharray="4 4" stroke-width="1.4"/>`;
    s += `<line class="axis-line" x1="${L}" x2="${W - R}" y1="${T + ph}" y2="${T + ph}"/>`;
    s += `</svg>`;
    host.innerHTML = s;
    $$('.chart-bar', host).forEach((bar, i) => {
      const d = data[i];
      const note = d.tc
        ? '切换到 transmitted codes 后，线上字节与干净编码一致，D₂ 解码得到规范量化值，预测保持正确（完整 CIFAR-10 精度 84.17%→84.16%）。'
        : (d.pct === 0 ? '末端边界与恒等/零步/同半径随机对照均未产生有害事件。' : 'float forwarding 下扰动浮点直接送入下一跳计算，虽然量化摘要一致，分类仍被翻转。');
      bindBarTooltip(bar, () => `<strong>${esc(d.g)} · ${esc(d.sub)}</strong><br>有害事件：${esc(d.cnt)}（${d.pct.toFixed(1)}%）<br><span style="font-size:11px;opacity:0.88;">${esc(note)}</span>`);
    });
  }

  function renderLatencyChart() {
    const host = $('#chartLatency');
    if (!host) return;
    const rows = [
      { label: 'MLP · N=3', model: 'MLP', N: 3, plain: 0.55, auth: 1.20, dt: 0.65, ci: 0.25, thr: 833 },
      { label: 'MLP · N=5', model: 'MLP', N: 5, plain: 0.65, auth: 1.65, dt: 1.00, ci: 0.24, thr: 606 },
      { label: 'MLP · N=10', model: 'MLP', N: 10, plain: 0.95, auth: 2.79, dt: 1.84, ci: 0.24, thr: 358 },
      { label: 'ResNet-18 · N=3', model: 'ResNet-18', N: 3, plain: 3.13, auth: 3.99, dt: 0.85, ci: 0.10, thr: 251 },
      { label: 'ResNet-18 · N=5', model: 'ResNet-18', N: 5, plain: 3.27, auth: 4.92, dt: 1.65, ci: 0.48, thr: 203 },
      { label: 'ResNet-18 · N=10', model: 'ResNet-18', N: 10, plain: 3.42, auth: 5.98, dt: 2.56, ci: 0.35, thr: 167 }
    ];
    const W = 900, H = 340, L = 54, R = 22, T = 50, B = 58;
    const pw = W - L - R, ph = H - T - B, yMax = 7;
    const yOf = (v) => T + ph - (v / yMax) * ph;
    let s = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="明文与 SPAC 认证延迟对比柱状图">`;
    for (let v = 0; v <= 7; v++) {
      const y = yOf(v);
      s += `<line class="grid-line" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/>`;
      s += `<text x="${L - 9}" y="${y + 4}" text-anchor="end">${v}</text>`;
    }
    s += `<text class="axis-title" x="${L - 9}" y="${T - 30}" text-anchor="start">延迟（ms）</text>`;
    const gw = pw / rows.length;
    rows.forEach((r, i) => {
      const gx = L + gw * i;
      const bw = 42, gap = 8;
      const startX = gx + (gw - (2 * bw + gap)) / 2;
      const yPlain = yOf(r.plain), yAuth = yOf(r.auth);
      s += `<rect class="chart-bar fill-c2" opacity="0.52" x="${startX}" y="${yPlain}" width="${bw}" height="${T + ph - yPlain}" rx="2" tabindex="0" data-idx="${i}" data-kind="plain" aria-label="${r.label} 明文延迟 ${r.plain} ms"/>`;
      s += `<rect class="chart-bar fill-c1" x="${startX + bw + gap}" y="${yAuth}" width="${bw}" height="${T + ph - yAuth}" rx="2" tabindex="0" data-idx="${i}" data-kind="auth" aria-label="${r.label} 认证延迟 ${r.auth} ms"/>`;
      s += `<text class="val-label" x="${startX + bw / 2}" y="${yPlain - 6}" text-anchor="middle" style="font-size:10.5px;">${r.plain.toFixed(2)}</text>`;
      s += `<text class="val-label" x="${startX + bw + gap + bw / 2}" y="${yAuth - 6}" text-anchor="middle" style="font-size:10.5px;">${r.auth.toFixed(2)}</text>`;
      s += `<text x="${gx + gw / 2}" y="${Math.min(yPlain, yAuth) - 24}" text-anchor="middle" style="font-weight:700;font-size:11px;fill:var(--primary);">+${r.dt.toFixed(2)} ms</text>`;
      s += `<text x="${gx + gw / 2}" y="${H - B + 24}" text-anchor="middle" style="font-weight:600;fill:var(--text);">${esc(r.model)}</text>`;
      s += `<text x="${gx + gw / 2}" y="${H - B + 41}" text-anchor="middle" style="font-size:11px;">N = ${r.N}</text>`;
    });
    const midX = L + pw / 2;
    s += `<line x1="${midX}" x2="${midX}" y1="${T}" y2="${H - B}" stroke="var(--border)" stroke-dasharray="3 4"/>`;
    s += `<line class="axis-line" x1="${L}" x2="${W - R}" y1="${T + ph}" y2="${T + ph}"/>`;
    s += `</svg>`;
    host.innerHTML = s;
    $$('.chart-bar', host).forEach(bar => {
      const r = rows[Number(bar.getAttribute('data-idx'))];
      bindBarTooltip(bar, () => `<strong>${esc(r.model)} · N = ${r.N}</strong><br>T_plain = ${r.plain.toFixed(2)} ms · T_auth = ${r.auth.toFixed(2)} ms<br>ΔT = <strong>+${r.dt.toFixed(2)} ms</strong>（CI95 半宽 ±${r.ci.toFixed(2)} ms）<br>认证吞吐 ≈ ${r.thr} sess/s`);
    });
  }

  function renderMetaChart() {
    const host = $('#chartMeta');
    if (!host) return;
    const groups = [
      { N: 3, vals: [384, 1058, 1098] },
      { N: 5, vals: [640, 1720, 1760] },
      { N: 10, vals: [1280, 3377, 3417] }
    ];
    const names = ['ΔB_raw（原始密码学字段）', 'ΔB_protocol（JSON 元数据）', '|P|（含 40 B 输出的总证明）'];
    const W = 880, H = 320, L = 64, R = 24, T = 34, B = 54;
    const pw = W - L - R, ph = H - T - B, yMax = 3800;
    const yOf = (v) => T + ph - (v / yMax) * ph;
    let s = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="证明体积随链长 N 线性增长柱状图">`;
    [0, 1000, 2000, 3000].forEach(v => {
      const y = yOf(v);
      s += `<line class="grid-line" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/>`;
      s += `<text x="${L - 10}" y="${y + 4}" text-anchor="end">${v.toLocaleString()}</text>`;
    });
    s += `<text class="axis-title" x="${L - 10}" y="${T - 14}" text-anchor="start">字节（B）</text>`;
    const gw = pw / groups.length;
    groups.forEach((g, gi) => {
      const bw = 46, gap = 14;
      const groupBarsW = 3 * bw + 2 * gap;
      const startX = L + gw * gi + (gw - groupBarsW) / 2;
      const classes = ['fill-c1', 'fill-c2', 'fill-c3'];
      g.vals.forEach((v, si) => {
        const x = startX + si * (bw + gap), y = yOf(v);
        s += `<rect class="chart-bar ${classes[si]}" x="${x}" y="${y}" width="${bw}" height="${T + ph - y}" rx="2" tabindex="0" data-g="${gi}" data-s="${si}" aria-label="N=${g.N} ${names[si]} ${v} 字节"/>`;
        s += `<text class="val-label" x="${x + bw / 2}" y="${y - 7}" text-anchor="middle" style="font-size:10.5px;">${v.toLocaleString()}</text>`;
      });
      s += `<text x="${L + gw * (gi + 0.5)}" y="${H - B + 26}" text-anchor="middle" style="font-weight:700;fill:var(--text);font-size:13px;">链长 N = ${g.N}</text>`;
    });
    s += `<line class="axis-line" x1="${L}" x2="${W - R}" y1="${T + ph}" y2="${T + ph}"/>`;
    s += `</svg>`;
    host.innerHTML = s;
    $$('.chart-bar', host).forEach(bar => {
      const gi = Number(bar.getAttribute('data-g')), si = Number(bar.getAttribute('data-s'));
      const g = groups[gi];
      bindBarTooltip(bar, () => `<strong>链长 N = ${g.N} · ${esc(names[si])}</strong><br>大小：<strong>${g.vals[si].toLocaleString()} B</strong><br><span style="font-size:11px;opacity:0.88;">原始密码学字段 128N B；JSON 协议开销 1,058 / 1,720 / 3,377 B；总证明再加 40 B 输出。</span>`);
    });
  }

  /* Protocol & Attack Lab UI */
  function initLab() {
    const C = window.SPACCrypto;
    if (!C) return;

    const state = {
      scenario: 'honest',
      contract: 'tc',
      tier: 'ta3',
      frameHonest: false,
      nonce: C.H('spac-lab-seed-' + Date.now() + '-' + Math.random()).slice(0, 32)
    };

    // Add notes container under trace list once
    const tracePanel = $('#simPanelTrace');
    const notesBox = document.createElement('div');
    notesBox.id = 'simNotesBox';
    notesBox.style.marginTop = '14px';
    tracePanel.appendChild(notesBox);

    const chainWrap = $('.sim-chain-wrap');
    const chainCaption = document.createElement('p');
    chainCaption.style.cssText = 'font-size:12px;color:var(--muted);margin:12px 0 0;text-align:center;';
    chainWrap.appendChild(chainCaption);

    const shortH = (h) => (!h || h.length < 10 || h === '—') ? (h || '—') : h.slice(0, 10) + '…';

    function statusBadge(h) {
      if (h.status === 'skip') return '<span class="tag tag-neutral">已跳过</span>';
      if (h.status === 'comp') return '<span class="tag tag-warn">compromised</span>';
      if (h.status === 'bad') return '<span class="tag tag-bad">异常节点/载荷</span>';
      if (h.status === 'warn') return '<span class="tag tag-warn">位置不符</span>';
      return '<span class="tag tag-ok">honest · 正常签名</span>';
    }

    function renderChain(res) {
      const host = $('#simChain');
      let html = `<div class="sim-node sim-verifier-card">
        <div class="sim-node-role">Verifier · TA-1</div>
        <div class="sim-node-name">验证者 V</div>
        <div class="sim-node-sub">registry |R| = 3</div>
        <div class="sim-node-fields">
          <div title="完整 sid">sid: ${shortH(res.verifierCtx.sid)}</div>
          <div title="初始链状态">z₀: ${shortH(C.H(C.canon([res.verifierCtx.sid, res.verifierCtx.routeId, res.verifierCtx.xHash])))}</div>
          <div>t_now &lt; t_exp ✓</div>
        </div>
      </div>`;

      res.hopViews.forEach((h, idx) => {
        const edgeBad = (res.scenario === 'aia' && h.dev === 2) || h.status === 'bad' && res.scenario === 'aia';
        const wireLabel = idx === 0
          ? `a₀ + ctx`
          : (res.contract === 'tc' ? `w 整数码` : `float a`);
        html += `<div class="sim-edge ${edgeBad ? 'bad' : ''}">
          <span class="sim-edge-label">${esc(wireLabel)}</span>
          <div class="sim-edge-line"></div>
          <span style="font-size:10px;">${edgeBad ? '信道篡改!' : '线上信道'}</span>
        </div>`;
        const cls = h.status === 'skip' ? 'status-skip' : h.status === 'bad' ? 'status-bad' : h.status === 'comp' ? 'status-comp' : h.status === 'warn' ? 'status-warn' : 'status-ok';
        html += `<div class="sim-node ${cls}">
          <div class="sim-node-role">位置 pos = ${h.pos} · D${h.dev}</div>
          <div class="sim-node-name">${esc(h.dev === 1 ? 'D₁ 边缘 GPU' : h.dev === 2 ? 'D₂ 区域 CPU' : 'D₃ 云端')}</div>
          <div class="sim-node-sub">${esc(h.ID || '')}</div>
          <div class="sim-node-fields">
            <div title="${esc(h.u)}">u: ${esc(shortH(h.u))}</div>
            <div title="${esc(h.v)}">v: ${esc(shortH(h.v))}</div>
            <div title="${esc(h.t)}">t: ${esc(shortH(h.t))}</div>
            <div title="${esc(h.z)}">z: ${esc(shortH(h.z))}</div>
          </div>
          <div class="sim-node-status">${statusBadge(h)}</div>
          <div style="font-size:11px;color:var(--muted);margin-top:5px;line-height:1.4;">${esc(h.note || '')}</div>
        </div>`;
      });
      host.innerHTML = html;
      const yCodes = res.proof.y.map(v => Math.max(-128, Math.min(127, Math.round(v * 16)))).join(',');
      chainCaption.innerHTML = `末端节点 D₃ 返回完整证明 <code>P = (y, z_N^claim, Π₁, …)</code>，实际元组数 <strong>${res.proof.records.length}</strong>，声明链状态 <code>z_N^claim = ${shortH(res.proof.zNClaim)}</code>，输出编码 <code>H(E_a(y)) = ${shortH(C.H('[' + yCodes + ']'))}</code>`;
    }

    function renderTrace(res) {
      $('#simTrace').innerHTML = res.trace.map((t, i) =>
        `<li class="trace-item ${esc(t.kind)}">
          <span class="trace-idx">#${String(i + 1).padStart(2, '0')}</span>
          <div class="trace-msg">${t.msg}</div>
          <span class="trace-tag">${esc(t.tag)}</span>
        </li>`
      ).join('');
      notesBox.innerHTML = `<div class="card card-flat" style="margin:0;background:var(--surface-2);font-size:13.8px;">${res.notesHtml}</div>`;
    }

    function renderHashes(res) {
      const hb = (h, label) => `<button type="button" class="hash-full-btn" data-copy-hash="${esc(h)}" title="点击复制完整值">${esc(label || shortH(h))}</button>`;
      const ctx = res.verifierCtx;
      const yArr = '[' + res.proof.y.map(v => v.toFixed(4)).join(', ') + ']';
      let rows = '';
      res.proof.records.forEach(r => {
        rows += `<tr>
          <td>${r.pos} / ${esc(r.ID)}</td>
          <td>${hb(r.mu)}</td>
          <td>${hb(r.u)}</td>
          <td>${hb(r.v)}</td>
          <td>${hb(r.t)}</td>
          <td>${hb(r.zNext)}</td>
        </tr>`;
      });
      $('#simHashes').innerHTML = `
        <div class="grid-2" style="margin-bottom:14px;">
          <div class="card card-flat" style="margin:0;padding:14px 16px;font-size:12.5px;">
            <h4 style="margin-bottom:8px;">验证者会话上下文 ctx（本次验证使用）</h4>
            <div style="font-family:var(--font-mono);line-height:1.85;word-break:break-all;">
              <div><strong>ν (128-bit):</strong> ${esc(ctx.nu)}</div>
              <div><strong>t_exp:</strong> ${esc(ctx.tExp)} · <strong>t_now:</strong> ${esc(ctx.tNow)}</div>
              <div><strong>route_id:</strong> ${esc(ctx.routeId)} · <strong>model_ver:</strong> ${esc(ctx.modelVer)}</div>
              <div><strong>x_hash:</strong> ${hb(ctx.xHash)}</div>
              <div><strong>sid:</strong> ${hb(ctx.sid)}</div>
            </div>
          </div>
          <div class="card card-flat" style="margin:0;padding:14px 16px;font-size:12.5px;">
            <h4 style="margin-bottom:8px;">证明 P 的终态与输出绑定</h4>
            <div style="font-family:var(--font-mono);line-height:1.85;word-break:break-all;">
              <div><strong>记录数 #tuples(P):</strong> ${res.proof.records.length}（要求 N = 3）</div>
              <div><strong>z_N^claim:</strong> ${hb(res.proof.zNClaim)}</div>
              <div><strong>输出向量 y:</strong> ${esc(yArr)}</div>
              <div style="color:var(--muted);">点击任意哈希/摘要片段可复制完整 256-bit 十六进制值；所有值均由页面内 SHA-256 / HMAC-SHA256 实时算出。</div>
            </div>
          </div>
        </div>
        <div class="table-wrap" style="margin:0;">
          <table class="hash-table">
            <thead><tr><th>pos / ID</th><th>μᵢ 声明摘要</th><th>uᵢ 输入摘要</th><th>vᵢ 输出摘要</th><th>tᵢ 标签</th><th>zᵢ 链状态</th></tr></thead>
            <tbody>${rows || '<tr><td colspan="6">无证明记录</td></tr>'}</tbody>
          </table>
        </div>
        ${res.proof.records.length ? `<div style="margin-top:12px;font-size:12.5px;"><strong>m₁ 规范序列化原串（无歧义长度前缀编码）：</strong><br><code style="display:block;margin-top:5px;padding:9px 12px;font-size:11px;">${esc(res.proof.records[0].m)}</code></div>` : ''}
      `;
    }

    function renderBaselines(res) {
      const meta = [
        ['B', 'Baseline B', '末端 HMAC + y_ref 比对'],
        ['C-1', 'Baseline C-1', '独立 HMAC · 无 zᵢ · 有连续性'],
        ['C-2', 'Baseline C-2', '独立 HMAC · 无 zᵢ · 无连续性'],
        ['E', 'Baseline E', 'CRA 风格注册校验'],
        ['SPAC', 'SPAC（本协议）', '会话 + 前驱链 + 编码契约']
      ];
      let html = `<div class="baseline-strip">`;
      meta.forEach(([key, title, sub]) => {
        const val = res.baselines[key] || ['—', ''];
        html += `<div class="bl-cell">
          <div class="bl-name">${esc(title)}</div>
          <div class="bl-desc">${esc(sub)}</div>
          <div style="font-size:12.5px;font-weight:800;color:var(--text-strong);margin-bottom:4px;">${esc(val[0])}</div>
          <div style="font-size:11px;color:var(--muted);line-height:1.45;">${esc(val[1])}</div>
        </div>`;
      });
      html += `</div>
        <p style="font-size:12px;color:var(--muted);margin:12px 0 0;"><strong>读法提示：</strong>对攻击场景，「拒绝 / 拦截 / 0/320」代表防御成功，「放行 / 320/320」代表攻击生效。明确写出 <code>Table XII</code> 与 <code>0/320</code>、<code>320/320</code> 的单元格直接取自论文 Table XII（MLP, N=5, n=320）；其余为根据 §5.1 各基线定义给出的机制对照说明（非新增实验数据）。</p>`;
      $('#simBaselines').innerHTML = html;
    }

    function render() {
      const res = C.runScenario({
        scenario: state.scenario,
        contract: state.contract,
        tier: state.tier,
        frameHonest: state.frameHonest,
        nonceHex: state.nonce
      });

      $$('[data-scenario]').forEach(b => b.setAttribute('aria-pressed', b.getAttribute('data-scenario') === state.scenario ? 'true' : 'false'));
      $$('[data-lab-contract]').forEach(b => b.setAttribute('aria-pressed', b.getAttribute('data-lab-contract') === state.contract ? 'true' : 'false'));
      $$('[data-lab-tier]').forEach(b => b.setAttribute('aria-pressed', b.getAttribute('data-lab-tier') === state.tier ? 'true' : 'false'));
      $('#labTierBox').style.display = state.scenario === 'tamu' ? 'block' : 'none';
      $('#labFrameBox').style.display = state.scenario === 'aia4' ? 'block' : 'none';

      renderChain(res);

      const vb = $('#simVerdict');
      vb.className = 'sim-verdict ' + res.tone;
      vb.innerHTML = `<div class="verdict-pill">${esc(res.verdict)}</div>
        <div class="verdict-body">
          <div class="verdict-title">${esc(res.title)}</div>
          <div class="verdict-desc">${esc(res.desc)}</div>
          ${res.verdict === 'Reject' && res.failedLineLabel ? `<div style="margin-top:8px;"><span class="tag tag-bad">首个失败点：${esc(res.failedLineLabel)}</span></div>` : ''}
        </div>`;

      renderTrace(res);
      renderHashes(res);
      renderBaselines(res);
      renderMathIn(notesBox);
    }

    $$('[data-scenario]').forEach(btn => btn.addEventListener('click', () => {
      state.scenario = btn.getAttribute('data-scenario');
      render();
    }));
    $$('[data-lab-contract]').forEach(btn => btn.addEventListener('click', () => {
      state.contract = btn.getAttribute('data-lab-contract');
      render();
    }));
    $$('[data-lab-tier]').forEach(btn => btn.addEventListener('click', () => {
      state.tier = btn.getAttribute('data-lab-tier');
      render();
    }));
    const frameCb = $('#labFrameHonest');
    if (frameCb) frameCb.addEventListener('change', () => {
      state.frameHonest = frameCb.checked;
      render();
    });
    const refreshBtn = $('#labRefreshBtn');
    if (refreshBtn) refreshBtn.addEventListener('click', () => {
      state.nonce = C.H('spac-lab-fresh-' + Date.now() + '-' + Math.random()).slice(0, 32);
      render();
      showToast('已抽取新的 128-bit 随机数 ν，生成全新会话 sid');
    });

    // Lab sub-tabs
    $$('.sim-tab[data-simtab]').forEach(tab => tab.addEventListener('click', () => {
      const target = tab.getAttribute('data-simtab');
      $$('.sim-tab[data-simtab]').forEach(t => t.setAttribute('aria-selected', t === tab ? 'true' : 'false'));
      $('#simPanelTrace').style.display = target === 'trace' ? 'block' : 'none';
      $('#simPanelHashes').style.display = target === 'hashes' ? 'block' : 'none';
      $('#simPanelBaselines').style.display = target === 'baselines' ? 'block' : 'none';
    }));

    // Copy full hash delegation
    document.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-copy-hash]');
      if (btn) copyText(btn.getAttribute('data-copy-hash'), '已复制完整十六进制值');
    });

    // Cross-page jump buttons
    $$('[data-goto-scenario]').forEach(btn => btn.addEventListener('click', () => {
      state.scenario = btn.getAttribute('data-goto-scenario');
      const c = btn.getAttribute('data-goto-contract');
      if (c) state.contract = c;
      render();
      const lab = $('#lab');
      if (lab) lab.scrollIntoView({ behavior: 'smooth', block: 'start' });
      showToast('已在交互实验室加载该场景');
    }));

    render();
  }

  /* Hero seam-seal chain specimen */
  function initHeroSpecimen() {
    const C = window.SPACCrypto;
    const readout = $('#heroSeamReadout');
    if (!C || !readout) return;

    const routeId = 'route-r18-vision';
    const nu = '8a4f2c91d03e6b58f1a2c4d6e8f0b3a7';
    const tExp = '1893456000';
    const modelVer = 'resnet18-s5';
    const xHash = C.H('E_x:image-task-00042');
    const sid = C.H(C.canon([nu, tExp, routeId, modelVer, xHash]));
    const ids = { 1: 'D1-GPU', 2: 'D2-CPU', 3: 'D3-Cloud' };
    const z0 = C.H(C.canon([sid, routeId, xHash]));
    let zPrev = z0;
    let prevW = '';
    const wires = { 1: '[14,-6,28,9,-11,3,19,7]', 2: '[5,22,-9,17,31,-14,8,2]', 3: '[102,87,41,63]' };
    const info = {};

    for (let i = 1; i <= 3; i++) {
      const mu = C.H(C.canon([routeId, i, 'E_theta(theta_' + i + ')', 'image-v2', 'INT8-cfg']));
      const w = wires[i];
      const u = i === 1 ? xHash : prevW;
      const v = C.H(w); // H(E_a) / transmitted code bytes
      const m = C.canon([sid, routeId, i, ids[i], mu, u, v, zPrev]);
      const t = C.HMAC('SPAC-key-' + i, m);
      const z = C.H(zPrev + '|' + t);
      info[i] = { mu, u, v, t, z, prevZ: zPrev, nextW: i < 3 ? wires[i + 1] : null };
      prevW = i < 3 ? C.H(wires[i]) : '';
      // In transmitted codes, v_i = H(w_i), so next hop's u = v_i
      prevW = v;
      zPrev = z;
    }

    const sh = (h) => h.slice(0, 10) + '…';
    [1, 2, 3].forEach(i => {
      const map = { mu: 'mu', u: 'u', v: 'v', t: 't', z: 'z' };
      Object.keys(map).forEach(k => {
        const el = document.getElementById('ht-' + k + i);
        if (el) { el.textContent = sh(info[i][k]); el.title = info[i][k]; }
      });
    });

    const seamTexts = [
      '接缝一锁死 <code>D₁ → D₂</code>：左票承诺的 <code>v₁</code> 必须等于右票实收计算的 <code>u₂</code>（相邻连续性）；同时右票标签 <code>t₂ = HMAC(m₂, K₂)</code> 把左票的链状态 <code>z₁</code> 包进 <code>m₂</code>。换票、跳票或跨会话移植都会在这里破印。',
      '接缝二锁死 <code>D₂ → D₃</code>：同理要求 <code>v₂ = u₃</code> 且 <code>m₃</code> 绑定 <code>z₂</code>。末端票据额外要求 <code>z₃ = H(z₂‖t₃)</code> 与输出编码 <code>H(E_a(y)) = v₃</code> 同时吻合，验证者才算完这条链。'
    ];

    function selectSeam(idx) {
      $$('.seam-seal').forEach(b => {
        const on = Number(b.getAttribute('data-seam')) === idx;
        b.classList.toggle('active', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      $$('.ticket-row.linked').forEach(r => r.classList.remove('linked'));
      const sels = idx === 0 ? ['.tk-v1', '.tk-u2', '.tk-z1'] : ['.tk-v2', '.tk-u3', '.tk-z2'];
      sels.forEach(s => { const el = $(s); if (el) el.classList.add('linked'); });
      readout.innerHTML = seamTexts[idx];
    }

    $$('.seam-seal').forEach(btn => {
      const idx = Number(btn.getAttribute('data-seam'));
      btn.addEventListener('click', () => selectSeam(idx));
      btn.addEventListener('mouseenter', () => selectSeam(idx));
      btn.addEventListener('focus', () => selectSeam(idx));
    });
    selectSeam(0);
  }

  /* mᵢ field diagram linked with ablation table */
  function initMiFieldDiagram() {
    const fields = $$('.mi-field');
    const note = $('#miFieldNote');
    const labBtn = $('#miFieldLabBtn');
    const abNote = $('#ablationNote');
    if (!fields.length || !note) return;

    const info = {
      sid: {
        title: 'sid　会话标识',
        body: '由新鲜随机数 ν、过期时间 t_exp、路由、模型版本与输入摘要共同哈希得到，并直接拼入 mᵢ。去掉 sid/ν 后，旧会话的合法标签可被原样搬到新会话（消融中跨会话重放接受率从 0/320 升至 1.0）。验证器在 Line 2 核对 sid 一致性、Line 9 用本地 ctx.sid 重构 mᵢ。',
        short: '去掉 sid/ν → 跨会话重放放行率飙至 1.0（Table V）。',
        scenario: 'replay', btn: '在实验室运行：跨会话重放'
      },
      route: {
        title: 'route_id　注册路由标识',
        body: '把本次证明钉死在指定服务链路由上，同时参与 sid 的生成。防止攻击者把一条合法链路上产生的票据拼接到另一条未授权路由的审计里（路由拼接在 5,184 次子句因子网格中被全部拒绝）。',
        short: '绑定注册路由，阻止跨路由票据拼接。',
        scenario: 'swap', btn: '在实验室查看：路由与顺序篡改'
      },
      pos: {
        title: 'i　链上位置序号',
        body: '声明当前标签属于第几跳，并在 Algorithm 1 Line 6 与注册库第 i 项核对 (ID_i, μᵢ)。跳过 D₂ 后元组数量不等于 N（Line 2 拒绝），把 D₃ 的记录塞进位置 2 也会因位置身份不符被 Line 6 拒绝。',
        short: '绑定位置 i，跳过节点或位置错位立即被 Line 2 / Line 6 拦截。',
        scenario: 'skip', btn: '在实验室运行：跳过中间节点'
      },
      id: {
        title: 'ID_i　设备身份',
        body: '节点公开身份与位置 i 一起绑定在 HMAC 消息里。攻击者可以复制公开的 ID 与 μ，但没有该设备的共享密钥 Kᵢ，无法算出合法的 tᵢ（对应 Line 9 的 EUF-CMA 保护）。',
        short: '绑定设备身份；伪报身份但没有 Kᵢ 会在 HMAC 校验失败。',
        scenario: 'proxy', btn: '在实验室运行：代理伪造参与记录'
      },
      mu: {
        title: 'μᵢ　注册分片声明摘要',
        body: '承诺路由、位置、E_θ(θᵢ)、代码镜像与编码配置。去掉 μᵢ 后参数注入（inject_params）接受率从 0/320 升至 1.0（Table V）。注意 TA-3 下 μᵢ 只证明申报一致；若节点偷换实际模型却照报 μᵢ，需要 TA-4 硬件测量拦截（OOS-2）。',
        short: '去掉 μᵢ → inject_params 放行率达 1.0；其信任层级由 TA-3 / TA-4 决定。',
        scenario: 'tamu', btn: '在实验室查看：TA-3 与 TA-4 声明边界'
      },
      uv: {
        title: 'u_i ‖ v_i　输入与输出激活摘要',
        body: '承诺本跳实际收到的编码摘要与产出的编码摘要，相邻两跳之间强制满足 vᵢ₋₁ = uᵢ（Line 10）。去掉 u_i/v_i 后 AIA 注入接受率升至 1.0；即使没有去掉字段、只篡改线上载荷，也会被 v₁ ≠ u₂ 截住。',
        short: '去掉 u_i/v_i → AIA 注入放行率 1.0（Table V）。',
        scenario: 'aia', btn: '在实验室运行：AIA-1 激活注入'
      },
      z: {
        title: 'zᵢ₋₁　前驱链状态',
        body: '把前一跳的认证标签通过 z_i = H(zᵢ₋₁‖tᵢ) 串成不可拆换的顺序链。恒等链上去掉 z_i 并重签逻辑顺序时，swap_order 放行率升至 1.0（Table V）；Baseline C-1 正是在这个子句上失守。',
        short: '去掉 zᵢ₋₁ → 恒等链顺序重签放行率达 1.0（Table V）。',
        scenario: 'swap', btn: '在实验室运行：逻辑顺序重签'
      }
    };

    let currentScenario = 'replay';

    function selectField(key, fromAblation) {
      const d = info[key];
      if (!d) return;
      currentScenario = d.scenario;
      fields.forEach(f => {
        const on = f.getAttribute('data-field') === key;
        f.classList.toggle('active', on);
        f.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      $$('.ab-row').forEach(r => {
        const on = r.getAttribute('data-field') === key;
        r.style.background = on ? 'var(--seal-soft)' : '';
      });
      note.innerHTML = '<strong>' + esc(d.title) + '：</strong>' + esc(d.body);
      if (labBtn) { labBtn.textContent = d.btn; labBtn.dataset.targetScenario = d.scenario; }
      if (abNote && fromAblation) {
        abNote.innerHTML = esc(d.short) + '　<a href="#miDiagram">前往第 4 节的 m_i 字段图查看朱砂标记</a>。';
      }
    }

    fields.forEach(f => f.addEventListener('click', () => selectField(f.getAttribute('data-field'), false)));
    $$('.ab-row').forEach(row => {
      const trigger = () => selectField(row.getAttribute('data-field'), true);
      row.addEventListener('click', trigger);
      row.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); trigger(); } });
    });

    if (labBtn) {
      labBtn.addEventListener('click', () => {
        const targetBtn = document.querySelector('[data-scenario="' + currentScenario + '"]');
        if (targetBtn) targetBtn.click();
        const lab = $('#lab');
        if (lab) lab.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    }
    selectField('uv', false);
  }

  /* Initialize everything */
  function init() {
    initTheme();
    initNav();
    initHeroSpecimen();
    initMiFieldDiagram();
    initHeroExtras();
    initBibCopy();
    initLightbox();
    initBaselineTable();
    renderSameCellChart();
    renderLatencyChart();
    renderMetaChart();
    initQuantViz();
    initKCollab();
    initDeployHelper();
    initLab();
    renderMath();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
