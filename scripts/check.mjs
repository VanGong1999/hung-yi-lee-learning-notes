import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { escape as esc } from "./notes.mjs";
import { imageSizeFromFile } from "image-size/fromFile";
const courses = JSON.parse(fs.readFileSync("courses.json"));
const readme = fs.readFileSync("README.md", "utf8");
const images = new Set(),
  videos = new Set(),
  pdfs = new Set(),
  lessonPages = new Set();
const lessonIndex = fs.readFileSync("lessons/index.html", "utf8");
const cards = Array.from(
  lessonIndex.matchAll(
    /<a class="lesson-card"[^>]* href="\.\.\/([^"]+)\/">([\s\S]*?)<\/a>/g,
  ),
);
const indexed = new Map(cards.map(([, folder, card]) => [folder, card]));
assert.equal(indexed.size, cards.length, "课时卡片链接重复");
const dirFiles = fs.readdirSync("courses", { recursive: true });
for (const course of courses) {
  const dir = "courses/" + course.slug;
  const contents = fs.readFileSync(dir + "/index.html", "utf8");
  for (const l of course.lessons) {
    const folder = dir + "/" + l.folder;
    assert(!lessonPages.has(folder));
    lessonPages.add(folder);
    const card = indexed.get(folder);
    assert.ok(
      card && card.includes(esc(l.title)) && card.includes(esc(l.intro)),
      folder + " missing index card",
    );
    assert.ok(
      card.includes(l.videos.length + " 段视频") &&
        card.includes(l.pdfs.length + " 份讲义"),
      folder + " resource counts",
    );
    const html = fs.readFileSync(folder + "/index.html", "utf8");
    const md = fs.readFileSync(folder + "/notes.md", "utf8");
    assert(
      contents.includes(l.folder + "/") &&
        html.includes(l.intro) &&
        readme.includes(folder + "/notes.md"),
      folder,
    );
    assert(l.videos.length);
    if (!l.pdfs.length) {
      assert(l.resourceNote?.trim() && html.includes(l.resourceNote), folder);
      assert(md.includes("](slides/"), folder + " missing slides");
    }
    for (const id of l.videos) {
      assert(
        /^[\w-]{11}$/.test(id) &&
          html.includes("watch?v=" + id) &&
          readme.includes("watch?v=" + id),
        id,
      );
      videos.add(id);
    }
    for (const pdf of l.pdfs) {
      assert(
        pdf.startsWith("https://") &&
          html.includes(pdf) &&
          readme.includes(pdf),
        pdf,
      );
      pdfs.add(pdf);
    }
    assert(!html.includes("katex-error"), folder);
    const ids = new Set(
      Array.from(html.matchAll(/\bid="([^"]+)"/g), (m) => m[1]),
    );
    for (const [, href] of html.matchAll(/href="#([^"]+)"/g)) {
      assert(ids.has(decodeURIComponent(href)), folder + " #" + href);
    }
    const linked = Array.from(
      html.matchAll(/<img loading="lazy"[^>]* src="([^"]+)"/g),
      (m) => decodeURI(m[1]),
    );
    const originals = Array.from(md.matchAll(/!\[.*?\]\(([^)\n]+)\)/g), (m) =>
      decodeURI(m[1]),
    );
    assert.deepEqual(linked, originals, folder);
    for (const href of linked) {
      const file = path.join(folder, href);
      assert((await imageSizeFromFile(file)).width > 0, file);
      images.add(file);
    }
  }
}
assert.equal(cards.length, lessonPages.size);
for (const f of dirFiles.filter((f) => f.endsWith("/notes.md")))
  assert(lessonPages.has("courses/" + path.dirname(f)), f);
for (const filename of [
  "index.html",
  "lessons/index.html",
  "history/index.html",
  "about/index.html",
  ...dirFiles
    .filter((f) => f.endsWith("index.html"))
    .map((f) => "courses/" + f),
]) {
  const html = fs.readFileSync(filename, "utf8");
  for (const [, link] of html.matchAll(/(?:src|href)="([^"#]+)"/g)) {
    if (/^(https?:|mailto:|data:|\/\/)/.test(link)) continue;
    const ref = path.join(
      path.dirname(filename),
      decodeURIComponent(link.split(/[?#]/)[0]),
    );
    assert(fs.existsSync(ref), filename + " -> " + ref);
  }
}
console.log({
  series: courses.length,
  lessons: lessonPages.size,
  videos: videos.size,
  PDFs: pdfs.size,
  images: images.size,
});
