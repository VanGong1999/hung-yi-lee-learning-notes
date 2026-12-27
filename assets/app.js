const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const { base, path } = document.body.dataset;
const items = window.lessonIndex;
const here = items.find((l) => l.url === path);
function read(k, defaultValue) {
  try {
    return JSON.parse(localStorage.getItem("lee:" + k)) ?? defaultValue;
  } catch {
    return defaultValue;
  }
}
function save(k, v) {
  try {
    localStorage.setItem("lee:" + k, JSON.stringify(v));
  } catch {}
}
$("#theme").onclick = () => {
  const theme =
    document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem("lee:theme", theme);
  } catch {}
};
const state = read("progress", {});
const recent = items
  .filter((l) => state[l.url])
  .sort((a, b) => state[b.url].date - state[a.url].date);
const done = (l) => state[l.url]?.done;
function add(parent, tag, text, cls = "") {
  const e = document.createElement(tag);
  e.textContent = text;
  e.className = cls;
  parent.append(e);
  return e;
}
function results(root, list, resume = false) {
  root.replaceChildren();
  if (!list.length) {
    add(
      root,
      "p",
      resume
        ? "还没有阅读记录，去课程总览选一节开始吧。"
        : "没有匹配的课时，请尝试其他关键词。",
      "empty",
    );
    return;
  }
  list.forEach((l) => {
    const a = add(root, "a", "", "result");
    a.href = base + l.url + (resume ? "?resume=1" : "");
    add(a, "small", l.course + "  /  " + l.number);
    add(a, "b", l.title + (done(l) ? "  ✓" : ""));
    add(a, "span", l.intro);
  });
}
const normalize = (s) => s.toLowerCase().replace(/[\s._-]/g, "");
function match(q, series = "") {
  q = normalize(q);
  const score = (l) => (q && normalize(l.title).includes(q) ? 1 : 0);
  return items
    .filter(
      (l) =>
        (!series || l.order === series) &&
        normalize([l.title, l.course, l.intro, l.keywords].join(" ")).includes(
          q,
        ),
    )
    .sort((a, b) => score(b) - score(a));
}
const dialog = $("#searchBox"),
  input = $("#searchBox input");
function openSearch() {
  dialog.showModal();
  input.value = "";
  input.oninput();
  input.focus();
}
input.oninput = () => results($("#searchBox .results"), match(input.value));
input.onkeydown = (e) => {
  if (e.key === "Enter" && !e.isComposing)
    dialog.querySelector(".result")?.click();
};
$$("button[data-search]").forEach((b) => (b.onclick = openSearch));
$$("dialog").forEach((d) => {
  d.querySelector("button").onclick = () => d.close();
  d.addEventListener("click", (e) => {
    if (e.target === d) d.close();
  });
});
document.addEventListener("keydown", (e) => {
  if (
    e.key === "/" &&
    !e.metaKey &&
    !e.ctrlKey &&
    !$("dialog[open]") &&
    !["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)
  ) {
    e.preventDefault();
    if ($("#filter")) $("#filter").focus();
    else openSearch();
  }
});
if ($("#filter")) {
  const field = $("#filter"),
    series = $("select"),
    params = new URLSearchParams(location.search);
  field.value = params.get("q") || "";
  series.value = params.get("series") || "";
  const list = $("#list");
  const cards = new Map(
    $$(".lesson-card").map((card) => [card.getAttribute("href"), card]),
  );
  for (const lesson of items) {
    const card = cards.get(base + lesson.url);
    if (done(lesson)) card.querySelector(".lesson-done").hidden = false;
  }
  $("#no-results button").onclick = () => {
    field.value = series.value = "";
    filter();
    field.focus();
  };
  function filter() {
    const found = match(field.value, series.value);
    $("#total").textContent = "共 " + found.length + " 个课时";
    list.replaceChildren(...found.map((l) => cards.get(base + l.url)));
    $("#no-results").hidden = found.length > 0;
    const next = new URLSearchParams();
    if (field.value) next.set("q", field.value);
    if (series.value) next.set("series", series.value);
    history.replaceState(
      null,
      "",
      location.pathname + (next.size ? "?" + next : ""),
    );
  }
  field.oninput = series.onchange = filter;
  filter();
}
if ($("#history")) {
  results($("#history"), recent, true);
  $("#completed").textContent =
    "已读 " + items.filter(done).length + " / " + items.length + " 节";
  $("#clear").disabled = !recent.length;
  $("#clear").onclick = () => {
    if (confirm("清空此浏览器的全部学习记录？")) {
      save("progress", {});
      location.reload();
    }
  };
}
if ($("#resume") && recent.length) {
  $("#resume").hidden = false;
  const a = add($("#resume"), "a", "继续阅读　" + recent[0].title + " →");
  a.href = recent[0].url + "?resume=1";
}
if ($("#start")) {
  const last = recent.find((l) => l.url.startsWith(path));
  if (last) {
    $("#start").textContent = "继续学习 · " + last.number;
    $("#start").href = base + last.url + "?resume=1";
  }
  $$(".lesson-row").forEach((a) => {
    if (state[a.dataset.url]?.done) a.classList.add("done");
  });
}
if (here) {
  const article = $("article"),
    mark = $("#mark"),
    root = document.documentElement;
  const current = { ...state[path], date: Date.now() };
  const persist = () =>
    save("progress", { ...read("progress", {}), [path]: current });
  function sync() {
    mark.setAttribute("aria-pressed", !!current.done);
    mark.querySelector("span").textContent = current.done
      ? "已读完"
      : "标为已读";
    persist();
  }
  mark.onclick = () => {
    current.done = !current.done;
    sync();
  };
  sync();
  let size = Number(read("size", 18));
  function resize(diff) {
    size = Math.min(25, Math.max(15, size + diff));
    article.style.fontSize = size + "px";
    save("size", size);
  }
  resize(0);
  $$("[data-font]").forEach(
    (b) => (b.onclick = () => resize(Number(b.dataset.font))),
  );
  const zoom = $("#zoom");
  $$("article img").forEach((img) => {
    img.tabIndex = 0;
    img.setAttribute("role", "button");
    img.onclick = () => {
      const large = zoom.querySelector("img");
      large.src = img.src;
      large.alt = img.alt;
      zoom.showModal();
    };
    img.onkeydown = (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        img.click();
      }
    };
  });
  zoom.querySelector("img").onclick = () => zoom.close();
  $("#print").onclick = async () => {
    const imgs = $$("article img");
    imgs.forEach((i) => (i.loading = "eager"));
    await Promise.allSettled(imgs.map((i) => i.decode()));
    window.print();
  };
  const toc = $$(".rail .toc a"),
    heads = toc.map((a) =>
      document.getElementById(a.getAttribute("href").slice(1)),
    );
  const bar = $(".progress");
  const buttons = $("#top");
  buttons.onclick = () => window.scrollTo({ top: 0, behavior: "smooth" });
  const distance = () => Math.max(1, root.scrollHeight - innerHeight);
  const resume = new URLSearchParams(location.search).has("resume");
  const original = current.position || 0;
  if (resume && !location.hash)
    document.fonts.ready.then(() => scrollTo(0, original * distance()));
  let timer,
    active = -1;
  function status() {
    const amount = scrollY / distance();
    bar.style.transform = "scaleX(" + Math.min(1, amount) + ")";
    buttons.hidden = scrollY < 600;
    let k = heads.findLastIndex(
      (e) => e && e.getBoundingClientRect().top < 155,
    );
    if (k !== active) {
      toc[active]?.removeAttribute("aria-current");
      if (k >= 0) {
        const link = toc[k],
          parent = link.parentElement;
        link.setAttribute("aria-current", "true");
        const top = link.offsetTop - parent.offsetTop;
        if (
          top < parent.scrollTop ||
          top + link.offsetHeight > parent.scrollTop + parent.clientHeight
        )
          parent.scrollTop = top - 65;
      }
      active = k;
    }
  }
  const record = () => {
    current.position = Math.max(0, scrollY / distance());
    persist();
  };
  addEventListener(
    "scroll",
    () => {
      status();
      clearTimeout(timer);
      timer = setTimeout(record, 320);
    },
    { passive: true },
  );
  addEventListener("pagehide", record);
  status();
}
addEventListener("pageshow", (e) => {
  if (e.persisted && !here) location.reload();
});
