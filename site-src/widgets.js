// Interactive Labs for The Ultra-Scale Playbook (CN)
// Includes faithful Chinese-localized port of Hugging Face's original src/memory.js calculator!
(function () {
  const MODELS = {
    llama1b:  { name: 'Llama-3 1B',  a: 32,  h: 2048,  h_ff: 8192,  L: 16,  v: 128256 },
    llama3b:  { name: 'Llama-3 3B',  a: 24,  h: 3072,  h_ff: 8192,  L: 28,  v: 128256 },
    llama8b:  { name: 'Llama-3 8B',  a: 32,  h: 4096,  h_ff: 14336, L: 32,  v: 128256 },
    llama70b: { name: 'Llama-3 70B', a: 64,  h: 8192,  h_ff: 28672, L: 80,  v: 128256 },
    llama405b:{ name: 'Llama-3 405B',a: 128, h: 16384, h_ff: 53248, L: 126, v: 128256 }
  };

  // Exact formulas ported verbatim from upstream src/memory.js
  function computeMemory(cfg) {
    const { a, b, h, h_ff, L, s, v, tp, dp, pp, zero, mixed, recomputation, ff_activation, seq_parallel } = cfg;
    const bytesPerVal = mixed ? 2 : 4;
    let oneAttn;
    if (recomputation === 'none' || recomputation === 'full') {
      oneAttn = seq_parallel
        ? (s * b * h / tp) * (bytesPerVal * 5 + 1) + (2 * bytesPerVal + 1) * a * s * s * b / tp
        : s * b * h * (bytesPerVal * 4 / tp + bytesPerVal + 1) + ((2 * bytesPerVal + 1) * a * s * s * b / tp);
    } else {
      oneAttn = seq_parallel
        ? (s * b * h / tp) * (bytesPerVal * 5 + 1)
        : s * b * h * (bytesPerVal * 4 / tp + bytesPerVal + 1);
    }
    let oneFF;
    const ffMult = ff_activation === 'swiglu' ? 3 : (ff_activation === 'gelu' ? 1 : 0);
    if (seq_parallel) {
      oneFF = (s * b * h * bytesPerVal / tp) + (s * b * h_ff * bytesPerVal / tp) + (s * b * h_ff * bytesPerVal * ffMult / tp) + (s * b * h / tp);
    } else {
      oneFF = (s * b * h * bytesPerVal) + (s * b * h_ff * bytesPerVal / tp) + (s * b * h_ff * bytesPerVal * ffMult / tp) + (s * b * h);
    }
    const ln = seq_parallel ? (s * b * h * bytesPerVal / tp) : (s * b * h * bytesPerVal);
    const outCE = seq_parallel ? (s * b * v * 4 / tp) : (s * b * v * 4);
    const localL = L / pp;
    let actBytes;
    if (recomputation === 'full') {
      actBytes = s * b * h * bytesPerVal * localL + outCE + 3 * ln;
    } else {
      actBytes = localL * (oneAttn + oneFF + 2 * ln) + outCE + 3 * ln;
    }

    const emb = h * (v + s);
    const oneLayerParams = 4 * h * h + 3 * h * h_ff + 13 * h;
    const n = (emb + L * oneLayerParams + 2 * h) / (tp * pp);
    const k = mixed ? 12 : 8; // AdamW fp32 master (4) + m (4) + v (4)
    const pBytes = (zero >= 3 ? bytesPerVal * n / dp : bytesPerVal * n);
    const gBytes = (zero >= 2 ? bytesPerVal * n / dp : bytesPerVal * n);
    const oBytes = (zero >= 1 ? k * n / dp : k * n);
    return {
      paramsGB: pBytes / 1e9,
      gradsGB: gBytes / 1e9,
      optGB: oBytes / 1e9,
      actGB: actBytes / 1e9,
      totalGB: (pBytes + gBytes + oBytes + actBytes) / 1e9
    };
  }

  const REGISTRY = {
    // Part 0: 5D Parallelism Learning Map
    'hf-roadmap'(el) {
      const NODES = [
        { k: 'single', t: '单卡基础 (Part 1)', u: 'single-gpu/', d: '权重/梯度/优化器/激活四块显存拆解、选择性激活重计算与梯度累积。' },
        { k: 'dp', t: 'DP & ZeRO (Part 2)', u: 'data-parallelism/', d: '反向通信重叠、桶化归约，以及 ZeRO-1/2/3 逐级消除静态显存冗余。' },
        { k: 'tp', t: 'TP & SP (Part 3)', u: 'tensor-parallelism/', d: 'Megatron 列行切分与序列并行，把 LayerNorm/Dropout 激活显存按 TP 等比切掉。' },
        { k: 'cp', t: 'Context Parallel (Part 4)', u: 'context-parallelism/', d: '长上下文序列切分、Ring Attention 通信隐藏与 Zig-Zag 因果掩码负载均衡。' },
        { k: 'pp', t: 'Pipeline Parallel (Part 5)', u: 'pipeline-parallelism/', d: '跨节点层切分，对比 AFAB、1F1B、交错 1F1B 与 ZeroBubble/DualPipe 气泡压榨。' },
        { k: 'ep', t: 'EP & 5D 全景 (Part 6-7)', u: '5d-parallelism/', d: 'MoE 专家并行、5D 组合决策树，以及数千次集群实测总结出的最优配置方法论。' },
        { k: 'gpu', t: 'GPU 底层与 FP8 (Part 8-9)', u: 'gpu-deep-dive/', d: 'SM/Warp/内存合并、算子融合、FlashAttention 1-3、FP8 训练与集合通信数学附录。' }
      ];
      el.innerHTML = `
        <div class="w-header"><div class="w-title">全书 5D 并行知识地图（点击直达章节）</div></div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:0.6rem;">
          ${NODES.map(n => `
            <a href="${n.u}" style="display:block;padding:0.75rem 0.85rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);text-decoration:none;color:var(--text);">
              <div style="font-weight:700;font-size:0.88rem;color:var(--primary);margin-bottom:0.25rem;">${n.t} →</div>
              <div style="font-size:0.79rem;color:var(--text-muted);line-height:1.5;">${n.d}</div>
            </a>
          `).join('')}
        </div>
      `;
    },

    // Original Hugging Face src/memory.js ported & Chinese-localized!
    'hf-memory-predictor'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">原版交互工具汉化 · 模型显存占用预测器（基于 Nanotron memory.js 公式）</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-btn-group" style="margin-bottom:0.75rem;">
          ${Object.entries(MODELS).map(([k, m]) => `<button type="button" class="w-btn ${k === 'llama8b' ? 'active' : ''}" data-m="${k}">${m.name}</button>`).join('')}
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>微批次 Micro Batch (mbs)</span><span class="w-val" data-vb>2</span></span><input type="range" min="1" max="16" value="2" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>序列长度 Seq Len (s)</span><span class="w-val" data-vs>4096</span></span><input type="range" min="1024" max="32768" step="1024" value="4096" data-s /></label>
          <label class="w-field"><span>激活重计算（Recomputation）</span><select data-rec><option value="none">关闭（None）</option><option value="selective" selected>选择性（Selective · 推荐）</option><option value="full">全量重计算（Full）</option></select></label>
          <label class="w-field"><span>ZeRO 阶段</span><select data-zero><option value="0">ZeRO-0 (纯 DP)</option><option value="1">ZeRO-1 (切分优化器)</option><option value="2">ZeRO-2 (+切分梯度)</option><option value="3" selected>ZeRO-3 (+切分参数)</option></select></label>
          <label class="w-field"><span class="w-field-row"><span>DP / TP / PP</span><span class="w-val" data-vp>DP=8, TP=1, PP=1</span></span>
            <div style="display:flex;gap:4px;">
              <select data-dp><option value="1">DP=1</option><option value="4">DP=4</option><option value="8" selected>DP=8</option><option value="32">DP=32</option><option value="64">DP=64</option></select>
              <select data-tp><option value="1" selected>TP=1</option><option value="2">TP=2</option><option value="4">TP=4</option><option value="8">TP=8</option></select>
              <select data-pp><option value="1" selected>PP=1</option><option value="2">PP=2</option><option value="4">PP=4</option><option value="8">PP=8</option></select>
            </div>
          </label>
          <label class="w-field"><span>序列并行 SP &amp; 混合精度</span>
            <div style="display:flex;gap:10px;align-items:center;padding-top:4px;">
              <label style="display:flex;align-items:center;gap:4px;cursor:pointer;"><input type="checkbox" data-sp checked /> 序列并行 SP</label>
              <label style="display:flex;align-items:center;gap:4px;cursor:pointer;"><input type="checkbox" data-mix checked /> BF16 混合精度</label>
            </div>
          </label>
        </div>
        <div data-bar style="margin-bottom:0.75rem;"></div>
        <div class="w-kpis" data-kpis></div>
      `;
      let curM = 'llama8b';
      const bEl = el.querySelector('[data-b]'), sEl = el.querySelector('[data-s]'), recEl = el.querySelector('[data-rec]');
      const zeroEl = el.querySelector('[data-zero]'), dpEl = el.querySelector('[data-dp]'), tpEl = el.querySelector('[data-tp]'), ppEl = el.querySelector('[data-pp]');
      const spEl = el.querySelector('[data-sp]'), mixEl = el.querySelector('[data-mix]');
      const vb = el.querySelector('[data-vb]'), vs = el.querySelector('[data-vs]'), vp = el.querySelector('[data-vp]');
      const badge = el.querySelector('[data-badge]'), bar = el.querySelector('[data-bar]'), kpis = el.querySelector('[data-kpis]');

      function draw() {
        const m = MODELS[curM];
        const cfg = {
          a: m.a, h: m.h, h_ff: m.h_ff, L: m.L, v: m.v,
          b: +bEl.value, s: +sEl.value, recomputation: recEl.value,
          zero: +zeroEl.value, dp: +dpEl.value, tp: +tpEl.value, pp: +ppEl.value,
          seq_parallel: spEl.checked, mixed: mixEl.checked, ff_activation: 'swiglu'
        };
        vb.textContent = cfg.b; vs.textContent = cfg.s.toLocaleString();
        vp.textContent = `DP=${cfg.dp}, TP=${cfg.tp}, PP=${cfg.pp} (共 ${cfg.dp * cfg.tp * cfg.pp} 卡)`;
        const r = computeMemory(cfg);
        const oom = r.totalGB > 80;
        badge.style.color = oom ? 'var(--danger)' : 'var(--success)';
        badge.style.background = oom ? 'var(--danger-soft)' : 'var(--success-soft)';
        badge.textContent = oom ? `单卡 ${r.totalGB.toFixed(1)} GB · 超出 H100 80GB！` : `单卡 ${r.totalGB.toFixed(1)} / 80 GB · 可放进 H100`;
        const cap = Math.max(80, r.totalGB);
        bar.innerHTML = `
          <div style="font-size:0.76rem;color:var(--text-muted);margin-bottom:4px;display:flex;justify-content:space-between;">
            <span>单卡显存构成（红线 = 80 GB H100 上限）</span><span style="font-family:monospace;">总计 ${r.totalGB.toFixed(1)} GB</span>
          </div>
          <div style="height:24px;border-radius:6px;background:var(--bg);border:1px solid var(--border);position:relative;display:flex;overflow:hidden;font-size:11px;color:#fff;font-weight:600;">
            <div style="width:${(r.paramsGB / cap) * 100}%;background:#6366f1;display:flex;align-items:center;justify-content:center;">${r.paramsGB / cap > 0.1 ? '权重' : ''}</div>
            <div style="width:${(r.gradsGB / cap) * 100}%;background:#f59e0b;display:flex;align-items:center;justify-content:center;">${r.gradsGB / cap > 0.1 ? '梯度' : ''}</div>
            <div style="width:${(r.optGB / cap) * 100}%;background:#0ea5e9;display:flex;align-items:center;justify-content:center;">${r.optGB / cap > 0.1 ? '优化器' : ''}</div>
            <div style="width:${(r.actGB / cap) * 100}%;background:#10b981;display:flex;align-items:center;justify-content:center;">${r.actGB / cap > 0.1 ? '激活' : ''}</div>
            <div style="position:absolute;top:0;bottom:0;left:${(80 / cap) * 100}%;width:2px;background:var(--danger);"></div>
          </div>
        `;
        kpis.innerHTML = [
          { t: '模型权重', v: `${r.paramsGB.toFixed(2)} GB`, c: '#6366f1' },
          { t: '梯度显存', v: `${r.gradsGB.toFixed(2)} GB`, c: '#f59e0b' },
          { t: '优化器状态', v: `${r.optGB.toFixed(2)} GB`, c: '#0ea5e9' },
          { t: '激活值显存', v: `${r.actGB.toFixed(2)} GB`, c: '#10b981' }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val" style="color:${x.c}">${x.v}</div></div>`).join('');
      }
      el.querySelectorAll('[data-m]').forEach(btn => btn.addEventListener('click', () => {
        curM = btn.dataset.m; el.querySelectorAll('[data-m]').forEach(x => x.classList.toggle('active', x === btn)); draw();
      }));
      [bEl, sEl, recEl, zeroEl, dpEl, tpEl, ppEl, spEl, mixEl].forEach(x => x.addEventListener('input', draw));
      [recEl, zeroEl, dpEl, tpEl, ppEl, spEl, mixEl].forEach(x => x.addEventListener('change', draw));
      draw();
    },

    // Part 2: ZeRO-0/1/2/3 Memory & Comms Comparator
    'hf-zero-compare'(el) {
      el.innerHTML = `
        <div class="w-header"><div class="w-title">交互对比 · ZeRO-0 / 1 / 2 / 3 单卡静态显存与通信量</div></div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>模型参数量 Ψ</span><span class="w-val" data-vp>8B</span></span><input type="range" min="1" max="70" step="1" value="8" data-p /></label>
          <label class="w-field"><span class="w-field-row"><span>数据并行路数 N_d</span><span class="w-val" data-vn>16 GPUs</span></span><input type="range" min="1" max="7" step="1" value="4" data-n /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div class="w-note">混合精度 BF16 + AdamW 下每参数静态状态共 16 字节（权重 2 + 梯度 2 + 优化器 12）。ZeRO-1/2 与纯 DP 通信量同为 <strong>2Ψ</strong>（几乎免费省显存）；ZeRO-3 通信量升至 <strong>3Ψ</strong>，换来近乎线性的静态显存切分。</div>
      `;
      const pEl = el.querySelector('[data-p]'), nEl = el.querySelector('[data-n]');
      const vp = el.querySelector('[data-vp]'), vn = el.querySelector('[data-vn]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const P = +pEl.value, N = 1 << +nEl.value;
        vp.textContent = `${P}B`; vn.textContent = `${N} GPUs`;
        const rows = [
          { name: 'ZeRO-0 (纯 DP)', gb: 16 * P, comm: '2Ψ (AllReduce)' },
          { name: 'ZeRO-1 (切优化器)', gb: (4 + 12 / N) * P, comm: '2Ψ (RS + AG)' },
          { name: 'ZeRO-2 (+切梯度)', gb: (2 + 14 / N) * P, comm: '2Ψ (RS + AG)' },
          { name: 'ZeRO-3 (+切参数)', gb: (16 / N) * P, comm: '3Ψ (+前/反向 AG)' }
        ];
        kpis.innerHTML = rows.map(r => `<div class="w-kpi"><div class="w-kpi-label">${r.name}</div><div class="w-kpi-val" style="color:${r.gb > 80 ? 'var(--danger)' : 'var(--success)'}">${r.gb.toFixed(1)} GB/卡</div><div style="font-size:0.72rem;color:var(--text-muted);">通信：${r.comm}</div></div>`).join('');
      }
      pEl.addEventListener('input', draw); nEl.addEventListener('input', draw); draw();
    },

    // Part 4: Naive Ring vs Zig-Zag Ring Attention Load Balance
    'hf-ring-attn'(el) {
      let mode = 'naive';
      function render() {
        const ranks = mode === 'naive'
          ? [{ r: 0, chunks: '[0, 1]', load: 18 }, { r: 1, chunks: '[2, 3]', load: 45 }, { r: 2, chunks: '[4, 5]', load: 72 }, { r: 3, chunks: '[6, 7]', load: 100 }]
          : [{ r: 0, chunks: '[0, 7]', load: 100 }, { r: 1, chunks: '[1, 6]', load: 100 }, { r: 2, chunks: '[2, 5]', load: 100 }, { r: 3, chunks: '[3, 4]', load: 100 }];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互对比 · 朴素 Ring Attention vs Zig-Zag 因果掩码负载均衡</div>
            <div class="w-btn-group">
              <button type="button" class="w-btn ${mode === 'naive' ? 'active' : ''}" data-m="naive">朴素顺序切分</button>
              <button type="button" class="w-btn ${mode === 'zigzag' ? 'active' : ''}" data-m="zigzag">Zig-Zag 首尾配对</button>
            </div>
          </div>
          <div style="display:grid;gap:8px;">
            ${ranks.map(x => `
              <div style="display:flex;align-items:center;gap:10px;font-size:0.82rem;">
                <span style="width:92px;font-family:monospace;">GPU ${x.r} ${x.chunks}</span>
                <div style="flex:1;height:18px;background:var(--bg);border:1px solid var(--border);border-radius:5px;overflow:hidden;">
                  <div style="width:${x.load}%;height:100%;background:${mode === 'zigzag' ? 'var(--success)' : (x.load < 50 ? 'var(--danger)' : 'var(--warning)')};"></div>
                </div>
                <span style="width:52px;text-align:right;font-family:monospace;font-weight:700;">${x.load}%</span>
              </div>
            `).join('')}
          </div>
          <div class="w-note">${mode === 'naive' ? '因果掩码是下三角矩阵：GPU 0 只算开头极少量 token，很快算完空转等 GPU 3！' : 'Zig-Zag 把最轻的头块与最重的尾块配对（[0,7]、[1,6]...），4 张 GPU 计算量严格 100% 均衡！'}</div>
        `;
        el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => { mode = b.dataset.m; render(); }));
      }
      render();
    },

    // Part 5: Pipeline Parallelism Schedule & Bubble Calculator
    'hf-pp-schedule'(el) {
      el.innerHTML = `
        <div class="w-header"><div class="w-title">交互计算器 · 流水线并行调度（AFAB / 1F1B / 交错 1F1B / ZeroBubble）气泡对比</div></div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>流水线阶段数 p</span><span class="w-val" data-vp>8</span></span><input type="range" min="2" max="16" value="8" data-p /></label>
          <label class="w-field"><span class="w-field-row"><span>微批次数 m</span><span class="w-val" data-vm>32</span></span><input type="range" min="4" max="64" step="4" value="32" data-m /></label>
          <label class="w-field"><span class="w-field-row"><span>交错虚拟块数 v</span><span class="w-val" data-vv>4</span></span><input type="range" min="1" max="8" value="4" data-v /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const pEl = el.querySelector('[data-p]'), mEl = el.querySelector('[data-m]'), vEl = el.querySelector('[data-v]');
      const vp = el.querySelector('[data-vp]'), vm = el.querySelector('[data-vm]'), vv = el.querySelector('[data-vv]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const p = +pEl.value, m = +mEl.value, v = +vEl.value;
        vp.textContent = p; vm.textContent = m; vv.textContent = v;
        const b1 = ((p - 1) / (m + p - 1)) * 100;
        const bInter = ((p - 1) / (v * m + p - 1)) * 100;
        const bZB = ((p - 1) / (3 * m + p - 1)) * 100;
        kpis.innerHTML = [
          { t: 'AFAB 气泡 / 峰值激活', v: `${b1.toFixed(1)}%`, s: `需存 ${m} 个微批次激活` },
          { t: '1F1B 气泡 / 峰值激活', v: `${b1.toFixed(1)}%`, s: `仅存 ${p} 个微批次激活` },
          { t: `交错 1F1B (v=${v}) 气泡`, v: `${bInter.toFixed(1)}%`, s: `气泡降 ~${v}×，通信升 ${v}×` },
          { t: 'ZeroBubble / DualPipe', v: `~${bZB.toFixed(1)}%`, s: '拆开 dX 与 dW 填满空隙' }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val" style="color:var(--primary)">${x.v}</div><div style="font-size:0.72rem;color:var(--text-muted);">${x.s}</div></div>`).join('');
      }
      [pEl, mEl, vEl].forEach(x => x.addEventListener('input', draw)); draw();
    },

    // Part 8: GPU Kernel Fusion & FP8 Dynamic Range Explorer
    'hf-gpu-kernel'(el) {
      el.innerHTML = `
        <div class="w-header"><div class="w-title">交互演示 · 算子融合（Kernel Fusion）如何砍掉 HBM 往返流量</div></div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>融合逐元素算子个数 K</span><span class="w-val" data-vk>4 个 (Add+Norm+GeLU+Drop)</span></span><input type="range" min="1" max="6" value="4" data-k /></label>
          <label class="w-field"><span class="w-field-row"><span>张量体积（MB）</span><span class="w-val" data-vs>64 MB</span></span><input type="range" min="8" max="256" step="8" value="64" data-s /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const kEl = el.querySelector('[data-k]'), sEl = el.querySelector('[data-s]');
      const vk = el.querySelector('[data-vk]'), vs = el.querySelector('[data-vs]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const K = +kEl.value, mb = +sEl.value;
        vk.textContent = `${K} 个算子`; vs.textContent = `${mb} MB`;
        const hbmBW = 3350; // H100 GB/s
        const unfusedMB = K * 2 * mb; // read + write each op
        const fusedMB = 2 * mb;       // read once, write once
        const tUnfused = (unfusedMB / 1000) / hbmBW * 1e6;
        const tFused = (fusedMB / 1000) / hbmBW * 1e6;
        kpis.innerHTML = [
          { t: '未融合 HBM 读写总量', v: `${unfusedMB} MB`, c: 'var(--danger)' },
          { t: '融合后 HBM 读写总量', v: `${fusedMB} MB`, c: 'var(--success)' },
          { t: '带宽节省 / 理论加速', v: `${K}.0×`, c: 'var(--primary)' },
          { t: 'H100 访存耗时对比', v: `${tUnfused.toFixed(0)} → ${tFused.toFixed(0)} µs`, c: 'var(--warning)' }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val" style="color:${x.c}">${x.v}</div></div>`).join('');
      }
      kEl.addEventListener('input', draw); sEl.addEventListener('input', draw); draw();
    },

    // Part 9 (Appendix A0): Collective Communication Cost Calculator
    'hf-collectives-lab'(el) {
      el.innerHTML = `
        <div class="w-header"><div class="w-title">交互计算器 · 分布式集合通信原语（NCCL / Ring）流量与耗时</div></div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>每卡张量大小（MB）</span><span class="w-val" data-vs>256 MB</span></span><input type="range" min="16" max="1024" step="16" value="256" data-s /></label>
          <label class="w-field"><span class="w-field-row"><span>GPU 数量 N</span><span class="w-val" data-vn>8 GPUs</span></span><input type="range" min="1" max="6" value="3" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>单卡互联带宽（GB/s）</span><span class="w-val" data-vb>450 GB/s (NVLink4)</span></span><input type="range" min="50" max="900" step="50" value="450" data-b /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const sEl = el.querySelector('[data-s]'), nEl = el.querySelector('[data-n]'), bEl = el.querySelector('[data-b]');
      const vs = el.querySelector('[data-vs]'), vn = el.querySelector('[data-vn]'), vb = el.querySelector('[data-vb]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const mb = +sEl.value, N = 1 << +nEl.value, bw = +bEl.value;
        vs.textContent = `${mb} MB`; vn.textContent = `${N} GPUs`; vb.textContent = `${bw} GB/s`;
        const ag = ((N - 1) / N) * (mb * 1e6) / (bw * 1e9) * 1e3;
        const ar = 2 * ag;
        const a2a = ((N - 1) / N) * (mb * 1e6) / (bw * 1e9) * 1e3;
        kpis.innerHTML = [
          { t: 'AllGather / ReduceScatter', v: `${ag.toFixed(2)} ms`, s: '数据量 (N-1)/N · M' },
          { t: 'AllReduce (RS + AG)', v: `${ar.toFixed(2)} ms`, s: '数据量 2(N-1)/N · M' },
          { t: 'All-to-All (MoE 路由)', v: `${a2a.toFixed(2)} ms`, s: '全互联近似 (N-1)/N · M' }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val">${x.v}</div><div style="font-size:0.72rem;color:var(--text-muted);">${x.s}</div></div>`).join('');
      }
      [sEl, nEl, bEl].forEach(x => x.addEventListener('input', draw)); draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('.interactive-widget[data-widget]').forEach(el => {
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
