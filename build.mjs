import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const GUIDE_DIR = path.join(ROOT, 'content-guide');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');
const BIB_PATH = path.join(OUT_DIR, 'assets', 'bibliography', 'main.bib');

export const CHAPTERS = [
  { file: 'index.md',                slug: '',                    part: 'Part 0', short: '导言与总览',            title: '超大规模训练手册（The Ultra-Scale Playbook）',      subtitle: '在 GPU 集群上训练大语言模型的系统指南',            group: '概览与单卡' },
  { file: 'single-gpu.md',           slug: 'single-gpu',          part: 'Part 1', short: '单卡训练基础',          title: '第一步：在单张 GPU 上训练',                         subtitle: '显存组成剖析、激活重计算与梯度累积',               group: '概览与单卡' },
  { file: 'data-parallelism.md',     slug: 'data-parallelism',    part: 'Part 2', short: '数据并行与 ZeRO',       title: '数据并行与 ZeRO 优化',                              subtitle: 'DP 通信重叠、桶化归约与 ZeRO-1/2/3 分片',         group: '5D 并行技术' },
  { file: 'tensor-parallelism.md',   slug: 'tensor-parallelism',  part: 'Part 3', short: '张量与序列并行',        title: '张量并行与序列并行（TP & SP）',                     subtitle: 'Megatron 列/行切分、LayerNorm/Dropout 序列分片',   group: '5D 并行技术' },
  { file: 'context-parallelism.md',  slug: 'context-parallelism', part: 'Part 4', short: '上下文并行',            title: '上下文并行与 Ring Attention',                       subtitle: '长序列切分、Ring Attention 与 Zig-Zag 负载均衡',   group: '5D 并行技术' },
  { file: 'pipeline-parallelism.md', slug: 'pipeline-parallelism',part: 'Part 5', short: '流水线并行',            title: '流水线并行（Pipeline Parallelism）',                subtitle: 'AFAB、1F1B、交错调度与 ZeroBubble / DualPipe',     group: '5D 并行技术' },
  { file: '5d-parallelism.md',       slug: '5d-parallelism',      part: 'Part 6', short: '专家并行与 5D 全景',    title: '专家并行与 5D 并行全景总结',                        subtitle: 'MoE 路由与五维并行显存/通信/适用场景对照',          group: '全局与选型' },
  { file: 'best-config.md',          slug: 'best-config',         part: 'Part 7', short: '寻找最优训练配置',      title: '寻找最优训练配置（数千次基准实测）',                subtitle: '三步配置法与 1B/8B/70B 集群实测交互探索',          group: '全局与选型' },
  { file: 'gpu-deep-dive.md',        slug: 'gpu-deep-dive',       part: 'Part 8', short: '深入 GPU 底层与 FP8',   title: '深入 GPU：算子融合、线程模型与混合精度',            subtitle: 'SM/Warp/内存合并、FlashAttention 1–3 与 FP8 训练', group: '底层与附录' },
  { file: 'appendix.md',             slug: 'appendix',            part: 'Part 9', short: '总结、参考与附录 A0–A3', title: '总结、参考文献与附录（A0–A3）',                     subtitle: '集合通信速成、性能剖析、典型规模与重叠数学推导',    group: '底层与附录' }
];

const UPSTREAM_URL = 'https://huggingface.co/spaces/nanotron/ultrascale-playbook';
const REPO_URL = 'https://github.com/Seanium/ultrascale-playbook-cn';

function loadBib() {
  const map = {};
  if (!fs.existsSync(BIB_PATH)) return map;
  const raw = fs.readFileSync(BIB_PATH, 'utf8');
  const entries = raw.split(/\n(?=@\w+\s*\{)/g);
  for (const entry of entries) {
    const m = entry.match(/^@\w+\s*\{\s*([^,\s]+)\s*,([\s\S]*)\}\s*$/);
    if (!m) continue;
    const key = m[1].trim();
    const body = m[2];
    const getField = name => {
      const fm = body.match(new RegExp(`\\b${name}\\s*=\\s*(?:"([\\s\\S]*?)"|\\{([\\s\\S]*?)\\}|(\\d+))`, 'i'));
      if (!fm) return '';
      return (fm[1] || fm[2] || fm[3] || '').replace(/\s+/g, ' ').replace(/[{}]/g, '').trim();
    };
    const title = getField('title');
    const author = getField('author');
    const year = getField('year');
    const journal = getField('journal') || getField('booktitle') || getField('publisher');
    const url = getField('url');
    const firstAuthor = author ? author.split(/\s+and\s+/i)[0].split(',')[0].trim() : key;
    const hasEtAl = author && /\s+and\s+/i.test(author);
    map[key] = { key, title: title || key, author, year, journal, url, shortLabel: `${firstAuthor}${hasEtAl ? ' et al.' : ''}${year ? ', ' + year : ''}` };
  }
  return map;
}

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try {
          return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`;
        } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  if (!m) return { fm: {}, body: mdText };
  return { fm: {}, body: mdText.slice(m[0].length) };
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    const isMultiline = inner.includes('\n');
    if (hasBlockEnv || isMultiline) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim();
    const after = full.slice(offset + match.length, lineEnd).trim();
    const beforeClean = before.replace(/^[>\s]+/, '');
    if (beforeClean === '' && after === '') return `\\[${inner}\\]`;
    return `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');

  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) {
      s = s.replace(`@@HOLD_${i}@@`, () => v);
    } else {
      mathPlaceholders.add(i);
    }
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'sec';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  used.add(id);
  return id;
}

function processChapterContent(rawBody, assetPrefix, bibMap, mdEngine) {
  const footnotes = [];
  const citedKeys = [];
  const citedSet = new Set();
  const citeFirstRef = new Set();
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };

  let text = rawBody;

  // Rewrite {{ 'assets/...' | relative_url }}
  text = text.replace(/\{\{\s*['"]([^'"]+)['"]\s*\|\s*relative_url\s*\}\}/g, (_, p) => `${assetPrefix}${p.replace(/^\/+/, '')}`);

  // Rewrite markdown image paths (/assets/... or assets/...) and wrap standalone images cleanly
  text = text.replace(/!\[([^\]]*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  // Rewrite raw <iframe src="...assets/data/..."> cleanly into .plotly-embed
  text = text.replace(/<iframe\b([^>]*)><\/iframe>/g, (_, attrs) => {
    const fixedAttrs = attrs.replace(/src="\/?(assets\/[^"]+)"/, (__, p) => `src="${assetPrefix}${p}"`);
    const heightMatch = attrs.match(/data-height="(\d+)"/);
    const styleAttr = heightMatch ? ` style="height:${heightMatch[1]}px;"` : '';
    return stashBlock(`<div class="plotly-embed"><iframe${fixedAttrs}${styleAttr} loading="lazy"></iframe></div>`);
  });

  // Citations
  text = text.replace(/<d-cite\s+key="([^"]+)"\s*(?:\/>|>\s*<\/d-cite>|>(?!\s*<\/d-cite>))/g, (_, keyStr) => {
    return keyStr.split(',').map(k => k.trim()).filter(Boolean).map(k => {
      if (!citedSet.has(k)) { citedSet.add(k); citedKeys.push(k); }
      const entry = bibMap[k];
      const label = entry ? entry.shortLabel : k;
      const refIdAttr = !citeFirstRef.has(k) ? (citeFirstRef.add(k), ` id="citeref-${escapeHtml(k)}"`) : '';
      return `<a class="cite-ref"${refIdAttr} href="#ref-${escapeHtml(k)}" title="${escapeHtml(entry ? entry.title : k)}">[${escapeHtml(label)}]</a>`;
    }).join(' ');
  });

  // Footnotes
  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}" aria-label="注释 ${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  // Balanced markdown=1 containers
  function replaceBalancedMarkdownContainers(input) {
    const openRe = /<(p|h[1-6]|div)\s+markdown=(?:"1"|'1'|1)([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase(), attrs = m[2], startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalancedMarkdownContainers(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalancedMarkdownContainers(text);

  // {% details SUMMARY %}...{% enddetails %}
  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes, citedKeys };
}

function buildSidebar(currentSlug, editionPrefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part.replace('Part ', 'P')}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered, bibMap, edition) {
  const isRoot = ch.slug === '';
  const isGuide = edition === 'guide';
  const editionPrefix = isRoot ? './' : '../';
  const assetPrefix = isGuide ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;

  const fullHref = isGuide ? (isRoot ? '../index.html' : `../../${ch.slug}/`) : (isRoot ? './index.html' : './');
  const guideHref = isGuide ? (isRoot ? './index.html' : './') : (isRoot ? './guide/' : `../guide/${ch.slug}/`);

  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;

  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释（Footnotes）</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}" title="跳回正文引用处">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';

  const refsHtml = rendered.citedKeys.length
    ? `<section class="endnotes-section" id="references"><h2>参考文献（References）</h2><ol>${rendered.citedKeys.map(k => {
        const b = bibMap[k];
        const back = ` <a class="fn-back" href="#citeref-${escapeHtml(k)}" title="跳回正文引用处">↩ 返回正文</a>`;
        if (!b) return `<li id="ref-${escapeHtml(k)}">${escapeHtml(k)}${back}</li>`;
        const parts = [b.author, b.year ? `(${b.year})` : '', `<strong>${escapeHtml(b.title)}</strong>`, b.journal].filter(Boolean);
        return `<li id="ref-${escapeHtml(k)}">${parts.join('. ')}${b.url ? ` <a href="${escapeHtml(b.url)}" target="_blank" rel="noopener">[链接]</a>` : ''}${back}</li>`;
      }).join('')}</ol></section>`
    : '';

  const prevHref = prev ? (prev.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${prev.slug}/`) : '';
  const nextHref = next ? `${editionPrefix}${next.slug}/` : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · ${isGuide ? '交互精学版' : '完整译文版'} · Ultra-Scale Playbook</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${assetPrefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${editionPrefix}index.html">Ultra-Scale Playbook<span>${isGuide ? '交互精学版' : '完整译文版'}</span></a>
    </div>
    <div class="header-right">
      <nav class="version-switch" aria-label="切换阅读版本">
        <a href="${guideHref}" class="${isGuide ? 'active' : ''}">交互精学版</a>
        <a href="${fullHref}" class="${!isGuide ? 'active' : ''}">完整译文版</a>
      </nav>
      <a class="icon-btn" href="${UPSTREAM_URL}" target="_blank" rel="noopener">原文 ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, editionPrefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${ch.part} · ${isGuide ? '交互精学版' : '完整译文版'}</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原著：Hugging Face Nanotron 团队（Nouamane Tazi 等, 2025）</span>
          <span>·</span>
          <a href="${isGuide ? fullHref : guideHref}">${isGuide ? '切换至完整译文版 →' : '切换至交互精学版 →'}</a>
          <span>·</span>
          <a href="${UPSTREAM_URL}" target="_blank" rel="noopener">Hugging Face 原版 ↗</a>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      ${refsHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一章 (${prev.part})</span><span class="pager-title">${prev.short}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一章 (${next.part}) →</span><span class="pager-title">${next.short}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${assetPrefix}assets/app.js"></script>
  <script src="${assetPrefix}assets/widgets.js"></script>
</body>
</html>`;
}

function buildEdition(edition, srcDir, outRoot, bibMap, mdEngine) {
  let built = 0;
  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const srcPath = path.join(srcDir, ch.file);
    if (!fs.existsSync(srcPath)) continue;
    const { body } = stripFrontmatter(fs.readFileSync(srcPath, 'utf8'));
    const isRoot = ch.slug === '';
    const assetPrefix = edition === 'guide' ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
    const rendered = processChapterContent(body, assetPrefix, bibMap, mdEngine);
    const outDir = isRoot ? outRoot : path.join(outRoot, ch.slug);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, bibMap, edition));
    built++;
    console.log(`[${edition.toUpperCase().padEnd(5)}] ${ch.part.padEnd(7)} -> ${path.relative(ROOT, path.join(outDir, 'index.html'))}`);
  }
  return built;
}

function main() {
  const bibMap = loadBib();
  const mdEngine = makeMd();
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  for (const f of ['styles.css', 'app.js', 'widgets.js']) {
    const fp = path.join(SRC_DIR, f);
    if (fs.existsSync(fp)) fs.copyFileSync(fp, path.join(OUT_DIR, 'assets', f));
  }
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');
  const nFull = buildEdition('full', CONTENT_DIR, OUT_DIR, bibMap, mdEngine);
  const nGuide = fs.existsSync(GUIDE_DIR) ? buildEdition('guide', GUIDE_DIR, path.join(OUT_DIR, 'guide'), bibMap, mdEngine) : 0;
  console.log(`\nBuilt Full: ${nFull}/${CHAPTERS.length} | Guide: ${nGuide}/${CHAPTERS.length}`);
}

main();
