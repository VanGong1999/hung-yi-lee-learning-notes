import { Marked } from "marked";
import Slugger from "github-slugger";
import sanitize from "sanitize-html";
import { imageSizeFromFile } from "image-size/fromFile";
import fs from "node:fs";
import path from "node:path";
import katex from "katex";

export const escape = (s) =>
  s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const plain = (s) =>
  sanitize(s, { allowedTags: [] })
    .replaceAll("&amp;", "&")
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">");
function math(level, regex, start) {
  return {
    level,
    name: "tex" + level,
    start: (src) => src.search(start),
    tokenizer(src) {
      const m = regex.exec(src);
      if (m) return { type: "tex" + level, raw: m[0], text: m[1] ?? m[2] };
    },
    renderer(t) {
      const display = level === "block";
      return (
        '<span class="' +
        (display ? "display formula" : "formula") +
        '">' +
        escape(t.text.trim()) +
        "</span>" +
        (display ? "\n" : "")
      );
    },
  };
}
export async function notes(dir) {
  const source = fs
    .readFileSync(path.join(dir, "notes.md"), "utf8")
    .replace(/^# .+\r?\n/, "");
  const toc = [],
    ids = new Slugger(),
    sizes = new Map();
  for (const [, src] of source.matchAll(/!\[.*?\]\(([^)\n]+)\)/g)) {
    const file = path.resolve(dir, decodeURIComponent(src));
    if (!file.startsWith(path.resolve(dir) + "/")) throw Error(src);
    sizes.set(src, await imageSizeFromFile(file));
  }
  const md = new Marked({
    extensions: [
      math(
        "block",
        /^(?:\\\[([\s\S]+?)\\\]|\$\$([\s\S]+?)\$\$)[ \t]*(?:\n|$)/,
        /\\\[|\$\$/,
      ),
      math("inline", /^(?:\\\(([\s\S]+?)\\\)|\$([^\n$]+?)\$(?!\d))/, /\\\(|\$/),
    ],
    renderer: {
      heading({ tokens, depth }) {
        const h = Math.max(2, depth);
        const inside = this.parser.parseInline(tokens);
        const title = plain(inside);
        const id = ids.slug(title) || "part-" + toc.length;
        if (h === 2) toc.push({ title, id });
        return (
          "<h" + h + ' id="' + escape(id) + '">' + inside + "</h" + h + ">\n"
        );
      },
      image({ href, text }) {
        const d = sizes.get(decodeURI(href)) ?? sizes.get(href);
        if (!d) throw Error("No local image " + href);
        return (
          '<img loading="lazy" decoding="async" width="' +
          d.width +
          '" height="' +
          d.height +
          '" src="' +
          escape(href) +
          '" alt="' +
          escape(text) +
          '">'
        );
      },
      table(token) {
        return (
          '<div class="table-wrap">' +
          this.constructor.prototype.table.call(this, token) +
          "</div>"
        );
      },
    },
  });
  const html = sanitize(md.parse(source), {
    allowedTags: [
      ...sanitize.defaults.allowedTags,
      "img",
      "input",
      "sub",
      "sup",
      "kbd",
      "details",
      "summary",
    ],
    allowedAttributes: {
      "*": ["class", "id"],
      a: ["href", "title", "name"],
      ol: ["start"],
      input: ["type", "disabled", "checked"],
      img: ["width", "height", "src", "alt", "decoding", "loading"],
    },
    allowedSchemes: ["http", "https", "mailto"],
    allowProtocolRelative: false,
  }).replace(
    /<span class="(display )?formula">([\s\S]*?)<\/span>/g,
    (_, mode, raw) => {
      const tex = plain(raw).replaceAll("&quot;", '"');
      const result = katex.renderToString(tex, {
        throwOnError: false,
        displayMode: !!mode,
        strict: false,
        output: "html",
      });
      if (result.includes("katex-error"))
        console.warn("TeX:", dir, tex.slice(0, 85));
      return result;
    },
  );
  return { html, toc, images: sizes.size };
}
