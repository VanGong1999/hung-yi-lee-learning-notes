import fs from "node:fs";
import { escape as esc, notes } from "./notes.mjs";
import { illustration, hero, logo, cover } from "./art.mjs";
const read = (p) => fs.readFileSync(p, "utf8");
const put = (p, s) => fs.writeFileSync(p, s);
const courses = JSON.parse(read("courses.json"));
const site = "https://vangong1999.github.io/hung-yi-lee-learning-notes/";
const repo = "https://github.com/VanGong1999/hung-yi-lee-learning-notes";
const teacher = "https://speech.ee.ntu.edu.tw/~hylee/";
const yt = (v) => "https://www.youtube.com/watch?v=" + v;
const icon = (n) =>
  read("node_modules/lucide-static/icons/" + n + ".svg")
    .replace(/<!--.*?-->/g, "")
    .replace("<svg", '<svg aria-hidden="true"')
    .replace(/\s+/g, " ")
    .trim();
const ext = (u, label, cls = "") =>
  `<a class="${cls}" href="${u}" target="_blank" rel="noopener noreferrer">${label}</a>`;
const num = (i) => String(i).padStart(2, "0");
put("assets/book.svg", logo);
put("assets/study.svg", hero);
fs.mkdirSync("assets/fonts", { recursive: true });
for (const name of ["lucide-static", "katex"])
  fs.copyFileSync(
    "node_modules/" + name + "/LICENSE",
    "assets/" + name + "-LICENSE.txt",
  );
for (const f of fs.readdirSync("node_modules/katex/dist/fonts"))
  if (f.endsWith(".woff2"))
    fs.copyFileSync("node_modules/katex/dist/fonts/" + f, "assets/fonts/" + f);
put(
  "assets/katex.css",
  read("node_modules/katex/dist/katex.min.css").replace(
    /format\("woff2"\),[^;}]+/g,
    'format("woff2")',
  ),
);
const lessons = [];
for (const [i, c] of courses.entries()) {
  c.url = "courses/" + c.slug + "/";
  c.order = num(i + 1);
  c.art = "assets/" + c.slug + ".svg";
  put(c.art, illustration(i));
  c.lessons.forEach((l) => {
    l.url = c.url + l.folder + "/";
    l.course = c.title;
    l.order = c.order;
    lessons.push(l);
  });
}
const count = lessons.length;
const clips = lessons.flatMap((l) => l.videos).length;
const manifest = lessons.map(
  ({ url, title, number, course, intro, keywords, order }) => ({
    url,
    title,
    number,
    course,
    intro,
    keywords,
    order,
  }),
);
put(
  "assets/index.js",
  "window.lessonIndex=" + JSON.stringify(manifest) + ";\n",
);
const title = "李宏毅机器学习笔记";
function page(
  dir,
  heading,
  description,
  inner,
  active = "home",
  reader = false,
) {
  const base = "../".repeat(dir.split("/").filter(Boolean).length) || "./";
  const nav = [
    ["home", "课程总览", ""],
    ["lessons", "课时索引", "lessons/"],
    ["history", "学习记录", "history/"],
    ["about", "关于", "about/"],
  ];
  const full = heading === title ? heading : heading + " · " + title;
  const body = `<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(full)}</title><meta name="description" content="${esc(description)}">
<link rel="canonical" href="${site + dir}"><link rel="icon" href="${base}assets/book.svg">
<script>try{if(localStorage.getItem("lee:theme")==="dark")document.documentElement.dataset.theme="dark"}catch{}</script>
${reader ? '<link rel="stylesheet" href="' + base + 'assets/katex.css">' : ""}
<link rel="stylesheet" href="${base}assets/site.css">
<script defer src="${base}assets/index.js"></script><script defer src="${base}assets/app.js"></script>
</head>
<body data-base="${base}" data-path="${dir}">
<a class="skip" href="#main">跳至正文</a>
<header class="top"><div class="wrap bar">
<a href="${base}" class="brand"><img src="${base}assets/book.svg" width="36" height="36" alt="">ML Notes</a>
<nav>${nav.map(([id, name, url]) => `<a href="${base + url}" ${active === id ? 'aria-current="page"' : ""}>${name}</a>`).join("")}</nav>
<div class="actions"><button type="button" data-search aria-label="搜索课时">${icon("search")}</button><button id="theme" aria-label="切换深浅模式">${icon("moon")}${icon("sun")}</button>${ext(repo, icon("github") + "<span>GitHub</span>", "github")}</div>
</div></header>
<main id="main" class="wrap">${inner}</main>
<footer class="wrap"><div><b>ML Notes</b> · 李宏毅课程学习笔记</div><div>${ext(teacher, "李宏毅主页")} ${ext("https://vangong1999.github.io/ai-inference/", "AI Inference")} ${ext(repo, "GitHub " + icon("arrow-up-right"))}</div></footer>
<dialog id="searchBox" aria-label="搜索课程"><div class="search-box">${icon("search")}<input type="search" autocomplete="off" placeholder="搜课程、概念或关键词" aria-label="搜索关键词" autofocus><button aria-label="关闭搜索">${icon("x")}</button></div><div class="results"></div></dialog>
</body></html>`;
  fs.mkdirSync(dir || ".", { recursive: true });
  put(dir + "index.html", body);
}
function row(l, base = "../../") {
  return `<a class="lesson-row" data-url="${l.url}" href="${base + l.url}"><span class="no">${l.number}</span><div><h3>${l.title}</h3><p>${l.intro}</p></div><span class="video-count">${icon("play-circle")}${l.videos.length} 段视频</span>${icon("chevron-right")}</a>`;
}
const stats = `<div class="stats">${[
  [courses.length, "个系列", "library"],
  [count, "篇笔记", "notebook-pen"],
  [clips, "段原课视频", "youtube"],
]
  .map(([n, label, ic]) => `<span>${icon(ic)}<b>${n}</b>${label}</span>`)
  .join("")}</div>`;
const tags = (c) =>
  `<div class="tags">${c.tags.map((t) => "<span>" + t + "</span>").join("")}</div>`;
const search = `<button data-search class="finder">${icon("search")}<span>搜索笔记，如 Transformer、PPO…</span><kbd>/</kbd></button>`;
page(
  "",
  title,
  "李宏毅机器学习课程的中文笔记、原始视频与讲义。按主题检索，逐节学习。",
  `
<section class="hero">
<div><small class="eyebrow">HUNG-YI LEE <i></i> COURSE NOTES</small>
<h1>李宏毅<span>机器学习笔记</span></h1>
<p>从第一堂机器学习课到大模型推理，边看原课，边读中文笔记。</p>
${search}${stats}</div>
<img class="hero-art" src="assets/study.svg" width="580" height="355" alt="">
</section>
<div id="resume" hidden></div>
<section class="collection"><div class="section-head"><h2>课程系列</h2><a href="lessons/">全部 ${count} 个课时 ${icon("arrow-right")}</a></div>
<div class="cards">${courses
    .map(
      (
        c,
      ) => `<a href="${c.url}" class="card tint-${c.order}"><div class="picture"><img src="${c.art}" alt=""><b>${c.order}</b></div>
<div class="card-content"><small>${c.level} <i></i> ${c.lessons.length} 节课</small>
<h2>${c.title}</h2><p>${c.blurb}</p>
<div class="card-end">${tags(c)}${icon("arrow-up-right")}</div></div></a>`,
    )
    .join("")}</div></section>`,
);
const crumb = (base, c) =>
  `<div class="crumb"><a href="${base}">课程总览</a>${icon("chevron-right")}${c ? `<a href="../">${c.title}</a>` : "系列介绍"}</div>`;
for (const c of courses) {
  const first = c.lessons[0];
  page(
    c.url,
    c.title,
    c.blurb,
    `${crumb("../../")}
 <section class="course-heading tint-${c.order}"><div><small class="eyebrow">SERIES ${c.order}<i></i>${esc(c.en)}</small>
 <h1>${c.title}</h1><p>${c.blurb}</p>
 <div class="buttons"><a id="start" class="btn primary" href="${first.folder}/">${icon("book-open")}开始学习</a>
 ${ext(c.source, (c.sourceLabel ?? "台大课程页") + " " + icon("arrow-up-right"), "btn")}</div></div>
 <img src="../../${c.art}" alt=""></section>
 <div class="course-grid"><section><div class="section-head"><h2>课时目录</h2><span>${c.lessons.length} 节 · ${c.lessons.flatMap((l) => l.videos).length} 段视频</span></div>
 <div class="rows">${c.lessons.map((l) => row(l)).join("")}</div></section>
 <aside class="guide"><h3>${icon("compass")}如何学习</h3><b>适合谁</b><p>${c.audience}</p><b>阅读建议</b><p>${c.guide}</p>${tags(c)}</aside></div>`,
  );
  for (const [j, l] of c.lessons.entries()) {
    const { html, toc, images } = await notes(l.url);
    const parts = toc.filter((t) => /^(Part \d|第 \d+ 集)/i.test(t.title));
    const multi = l.videos.length > 1;
    if (multi && parts.length !== l.videos.length)
      throw Error(l.folder + ": missing segments");
    const pdfButtons = l.pdfs
      .map((u, k) =>
        ext(
          u,
          icon("file-text") + pdfName(l, k) + icon("arrow-up-right"),
          "btn",
        ),
      )
      .join("");
    const prev = c.lessons[j - 1],
      next = c.lessons[j + 1];
    const side = `<nav class="toc" aria-label="本节目录">${toc.map((t) => `<a href="#${esc(t.id)}">${esc(t.title)}</a>`).join("")}</nav>`;
    page(
      l.url,
      l.title,
      l.intro,
      `<div class="progress"></div>${crumb("../../../", c)}
 <div class="reading"><div class="column">
 <section class="lesson-head"><small class="eyebrow">第 ${l.number} 讲 <i></i> ${images} 张配图</small><h1>${l.title}</h1><p>${l.intro}</p>
 <div class="buttons"><a href="#notes" class="btn primary">${icon("book-open")}阅读笔记</a>
 ${multi ? `<a href="#videos" class="btn">${icon("youtube")}${l.videos.length} 段原课</a>` : ext(yt(l.videos[0]), icon("youtube") + "YouTube 原课" + icon("arrow-up-right"), "btn")}
 ${pdfButtons}</div>${l.resourceNote ? '<p class="resource">' + l.resourceNote + "</p>" : ""}
 ${multi ? `<details id="videos" open><summary>分段导读与原课</summary>${parts.map(({ id, title }, k) => `<div class="segment"><a href="#${esc(id)}">${esc(title)}</a>${ext(yt(l.videos[k]), icon("youtube") + "视频 " + num(k + 1))}</div>`).join("")}</details>` : ""}
 </section>
 <details class="mobile-toc"><summary>本节目录</summary>${side}</details>
 <div id="notes" class="tools"><b>课堂笔记</b><button id="mark" aria-pressed="false">${icon("circle-check")}<span>标为已读</span></button><button data-font="-1" aria-label="缩小字号">A−</button><button data-font="1" aria-label="放大字号">A+</button><button id="print" aria-label="打印或另存为 PDF" title="打印或另存为 PDF">${icon("printer")}</button></div>
 <article>${html}</article>
 <div class="adjacent">${prev ? `<a href="../${prev.folder}/">上一节 <strong>${prev.title}</strong></a>` : '<a href="../">返回课程目录</a>'}${next ? `<a href="../${next.folder}/">下一节 <strong>${next.title} →</strong></a>` : '<a href="../">返回课程目录 →</a>'}</div>
 </div><aside class="rail"><div><h3>${icon("list")}本节目录</h3>${side}
 <a class="more" href="../">${icon("library")}系列全部课时</a></div></aside></div>
 <button id="top" aria-label="返回页首" hidden>${icon("arrow-up")}</button>
 <dialog id="zoom" aria-label="查看大图"><button aria-label="关闭大图">${icon("x")}</button><img alt=""></dialog>`,
      "lessons",
      true,
    );
  }
}
function lessonCard(lesson) {
  const { url, title, course, number, order, intro, videos, pdfs } = lesson;
  return `<a class="lesson-card" data-series="${order}" href="../${url}">
    <div class="lesson-meta">
      <span class="lesson-symbol">${icon(lesson.icon ?? "book-open")}</span>
      <span>${esc(course)}</span><span class="lesson-number">第 ${esc(number)} 讲</span>
    </div>
    <h2>${esc(title)}</h2>
    <p>${esc(intro)}</p>
    <div class="lesson-foot">
      <span>${icon("circle-play")}${videos.length} 段视频</span>
      <span>${icon("file-text")}${pdfs.length} 份讲义</span>
      <span class="lesson-done" hidden>${icon("circle-check")}已读</span>
      ${icon("arrow-right")}
    </div>
  </a>`;
}
page(
  "lessons/",
  "课时索引",
  "按课程或关键词检索全部课堂笔记。",
  `<section class="lesson-index"><div class="index-bar">
 <div class="index-heading"><h1>课时索引</h1><span role="status" id="total">共 ${count} 个课时</span></div>
 <div class="filters"><label class="finder">${icon("search")}<input type="search" id="filter" placeholder="搜索全部笔记" aria-label="搜索全部笔记"></label><select aria-label="筛选系列"><option value="">全部系列</option>${courses.map((c) => `<option value="${c.order}">${c.title}</option>`).join("")}</select></div>
 </div>
 <div id="list" class="lesson-grid">${lessons.map(lessonCard).join("\n")}</div>
 <div id="no-results" class="empty" hidden><p>没有匹配的课时，请尝试其他关键词。</p><button>清空搜索和筛选</button></div></section>`,
  "lessons",
);
page(
  "history/",
  "学习记录",
  "回到最近打开的笔记，查看已读课时。",
  `<section class="listing"><small class="eyebrow">MY LEARNING</small><h1>学习记录</h1><p>记录仅保存在当前浏览器，点击笔记可以接着上次的位置阅读。</p><div class="section-head"><h2 id="completed">最近阅读</h2><button id="clear">清空记录</button></div><div id="history" class="results"></div></section>`,
  "history",
);
page(
  "about/",
  "关于这份笔记",
  "课程来源、笔记使用说明与学习建议。",
  `<div class="listing about"><small class="eyebrow">ABOUT ML NOTES</small><h1>关于这份笔记</h1>
<p>同一个注意力公式，在 Transformer 里解释信息如何流动，在 Flash Attention 里却变成了内存读写问题。这里把李宏毅老师不同年份的课程串联起来，让你可以带着问题来回查阅。</p>
<h2>从哪里开始</h2>
${courses.map((c) => `<a class="about-link" href="../${c.url}"><b>${c.title} ↗</b><span>${c.audience}</span></a>`).join("")}
<h2>怎样用这份笔记</h2><p>按 / 搜索概念，点开课时后可以直接阅读，也可以对照 YouTube 视频和台大课件。点击配图能放大查看，打印按钮可将笔记另存为 PDF。学习进度保存在本机浏览器。</p>
<h2>课程来源与勘误</h2><p>这是个人整理的简体中文学习笔记，与台湾大学和李宏毅老师没有官方隶属关系。视频、讲义及课堂截图的权利归原作者所有。转写和公式可能有误，请以原课为准。</p><div class="buttons">${ext(teacher, "教师主页 ↗", "btn")}${ext(repo + "/issues", "反馈勘误 ↗", "btn")}</div></div>`,
  "about",
);
const uniquePDFs = new Set(lessons.flatMap((l) => l.pdfs)).size;
put(
  "assets/cover.svg",
  cover(
    title,
    "沿着课堂问题读公式，回到原始视频看推导。",
    courses.length +
      " 个系列   /   " +
      count +
      " 篇笔记   /   " +
      clips +
      " 段原课视频",
  ),
);
function pdfName(l, k) {
  if (l.pdfs.length === 1) return "讲义 PDF";
  if (l.folder === "10-gan")
    return ["GAN", "条件 GAN", "CycleGAN"][k] + " 参考 PDF";
  return "讲义 PDF " + num(k + 1);
}
function pdfLinks(l) {
  return l.pdfs
    .map((url, i) => `[${pdfName(l, i)}](<${url}>)`)
    .join(" · ");
}
const directory = (c) => `<details>
<summary><b>${c.title}</b>　·　${c.lessons.length} 节</summary>

${c.blurb} [${c.sourceLabel ?? "台大课程页"}](<${c.source}>) · [在线学习](<${site + c.url}>)

| 课时 | 介绍与笔记 | 原始视频 | 课件 |
| :--: | :-- | :-- | :-- |
${c.lessons.map((l) => `| ${l.number} | [${l.title}](<${site + l.url}>) · [Markdown](<${l.url}notes.md>) | ${l.videos.map((v, k) => `[${l.videos.length > 1 ? num(k + 1) : "YouTube"}](${yt(v)})`).join(" · ")} | ${pdfLinks(l) || "见笔记截图"} |`).join("\n")}

</details>`;
const pick = (i, j, label) => `[${label}](${site + courses[i].lessons[j].url})`;
put(
  "README.md",
  `[![李宏毅机器学习笔记](assets/cover.svg)](${site})

<div align="center">

**[开始阅读](${site})　 · 　[检索全部课时](${site}lessons/)　 · 　[学习记录](${site}history/)　 · 　[报告勘误](${repo}/issues)**

</div>

## 同一个注意力公式，为什么能算得更快？

先在 ${pick(1, 11, "Transformer")} 里看清查询、键和值怎样组成注意力，再到 ${pick(4, 0, "Flash Attention")} 看一次分块计算如何减少显存读写。走到 ${pick(4, 1, "KV Cache")}，同一个问题变成了「下一个词生成时，哪些结果值得留下？」

这份中文学习笔记把李宏毅老师不同年份的课放在一起。每一节都可以从问题导读开始，跟着课堂截图和公式往下读，遇到不明白的地方，直接回到对应的 YouTube 和台大讲义。

## 从一个问题出发

| 我想弄懂 | 建议的阅读顺序 |
| --- | --- |
| 大语言模型怎么学会对话？ | ${pick(0, 1, "生成原理")} → ${pick(0, 3, "拆开模型")} → ${pick(0, 7, "训练历程")} |
| 智能体如何从反馈中学习？ | ${pick(2, 0, "策略梯度")} → ${pick(2, 1, "PPO")} → ${pick(2, 5, "Actor-Critic")} |
| 为什么生成图片时还要加噪声？ | ${pick(3, 0, "去噪直觉")} → ${pick(3, 2, "DDPM")} → ${pick(3, 5, "随机采样")} |
| 怎样让模型在有限显存中运行？ | ${pick(1, 8, "网络压缩")} → ${pick(4, 0, "分块注意力")} → ${pick(4, 1, "缓存复用")} |

## 课程系列，按需选读

${courses
  .map(
    (c) => `### [${c.order}　${c.title}](${site + c.url})

${c.guide}

${directory(c)}`,
  )
  .join("\n\n")}

## 阅读提示

- 按 **/** 搜索术语。课时页可以跳转小节、放大图片、调整字号和切换深色模式。
- [学习记录](${site}history/)保存在当前浏览器。点击「标为已读」记录完成状态，继续阅读可回到上次的位置。
- 共 ${clips} 段授课视频、${uniquePDFs} 份不同的官方 PDF。部分讲次共用一份讲义。GAN 快速复习附三份相关专题讲义。使用打印按钮可以另存当前笔记为 PDF。

## 添加新课

1. 将简体中文笔记放在 \`courses/<系列>/<课时>/notes.md\`，配图使用同级相对路径。
2. 按 [courses.json](courses.json) 现有条目填写课时、导读、YouTube ID、讲义链接。多段视频按顺序对应正文中的二级标题 \`Part 1/N\` 或 \`第 1 集\`。
3. 在仓库根目录运行 \`npm ci\`、\`npm run build\` 和 \`npm test\`，再用 \`python3 -m http.server 8080\` 本地预览。生成脚本会同步更新网页、课时索引和本 README，修改模板请编辑 [build.mjs](scripts/build.mjs)。
4. 提交源文件和生成的页面。GitHub Pages 通过 \`main\` 根目录发布，无需部署应用服务器。

## 来源与致谢

感谢 [李宏毅老师](${teacher}) 公开课程。本项目是个人学习整理，与台湾大学及授课团队无官方隶属关系。课件、视频和截图的权利归各自作者所有，笔记如有出入请以原课为准。公式由 [KaTeX](https://katex.org/) 排版，图标来自 [Lucide](https://lucide.dev/)。

[返回 AI Inference 资料库](https://vangong1999.github.io/ai-inference/)
`,
);
