// Parametric ink illustrations for the site and the repository cover.
const range = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join("");
const points = (n, f) =>
  Array.from({ length: n }, (_, i) =>
    f(i)
      .map((v) => v.toFixed(1))
      .join(","),
  ).join(" ");
const path = (d, attrs = "") => '<path d="' + d + '" ' + attrs + "/>";
const dot = (x, y, r, c) =>
  '<circle cx="' +
  x +
  '" cy="' +
  y +
  '" r="' +
  r +
  '" fill="' +
  c +
  '" stroke="none"/>';
const svg = (w, h, s) =>
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' +
  w +
  " " +
  h +
  '" fill="none">' +
  s +
  "</svg>";
const navy = "#1d3680",
  blue = "#365ff3",
  yellow = "#ffac46";
export const logo = svg(
  40,
  40,
  `<path d="M2 9Q10 6 18 13V36Q10 30 2 32ZM38 9Q30 6 22 13V36Q30 30 38 32Z" fill="${blue}"/><path d="M20 0l1.8 4.4L26 6l-4.2 1.6L20 12l-1.8-4.4L14 6l4.2-1.6Z" fill="${yellow}"/>`,
);
function leaf(sign) {
  const edge = "M0 0 Q62 -27 159 -39 L220 54 Q118 63 32 112 Q22 113 17 110Z";
  const page = "M0 0 Q47 -50 145 -58 L210 36 Q95 38 23 108Z";
  return `<g transform="scale(${sign} 1)" stroke="${navy}" stroke-width="1.5">
 ${path(edge, 'fill="#284ad5" transform="translate(0 7)"')}${path(edge, 'fill="#5378ff"')}
 ${range(8, (i) => path(page, 'fill="' + (i === 7 ? "url(#paper)" : "#e3eaff") + '" stroke-width=".9" transform="translate(0 ' + (19 - i * 3) + ')"'))}
 ${range(10, (i) => {
   const y = 1 + i * 7.6;
   return path(
     "M" +
       (18 + i * 2.2) +
       " " +
       y +
       " q38 -34 " +
       (i % 4 === 2 ? 81 : 119 + i * 2) +
       " " +
       (-42 - i * 1.6),
     'stroke="#98b3fc" opacity=".75" stroke-width=".9"',
   );
 })}
 </g>`;
}
const grid = `<defs><pattern id="dot" width="17" height="17" patternUnits="userSpaceOnUse">${dot(2, 2, 0.95, "#c2cef8")}</pattern>
<linearGradient id="paper" x2="0" y2="1"><stop stop-color="white"/><stop offset="1" stop-color="#e7edff"/></linearGradient>
<radialGradient id="orb" cx=".3" cy=".25" r=".8"><stop stop-color="#769fff"/><stop offset=".67" stop-color="#375df3"/><stop offset="1" stop-color="#223db8"/></radialGradient>
<radialGradient id="sun" cx=".3" cy=".25" r=".9"><stop stop-color="#ffe290"/><stop offset="1" stop-color="#ff9727"/></radialGradient></defs>`;
const art = `${grid}<rect x="32" y="28" width="505" height="264" fill="url(#dot)"/>
<g stroke="#8ca7f6" stroke-width="1" stroke-dasharray="4 5"><ellipse cx="294" cy="235" rx="248" ry="64"/><path d="M284 17V337M63 224L501 104M99 80L510 225"/></g>
<g transform="translate(290 198) rotate(-9)">
<ellipse cx="0" cy="64" rx="221" ry="59" fill="#c3d2ff" opacity=".47"/>
${leaf(-1)}${leaf(1)}
<path d="M-22 109Q-4 126 22 108L25 127Q0 145 -25 127Z" fill="#3158df" stroke="${navy}"/>
<path d="M85 71l12 34 9 -11 12 3 -13 -34" fill="${yellow}" stroke="#c67d20"/>
</g>
<g transform="translate(288,123) rotate(-18)" stroke="${blue}">
<ellipse rx="151" ry="41" stroke-width="1.6"/>
<ellipse rx="119" ry="58" transform="rotate(65)" stroke-dasharray="3 4"/>
<circle r="63" fill="url(#orb)" stroke-width="1.5"/>
<g stroke="#d7e6ff" stroke-width=".8" transform="rotate(-17)">
${range(7, (i) => '<ellipse ry="63" rx="' + i * 9 + '"/>')}
${range(9, (i) => {
  let y = (i - 4) * 14;
  return (
    '<ellipse cy="' +
    y +
    '" rx="' +
    Math.sqrt(3969 - y * y).toFixed(1) +
    '" ry="5" />'
  );
})}
</g>
<path d="M-151 0 A151 41 0 0 0 151 0" stroke-width="2"/>
${dot(-104, 29, 12, "url(#sun)")}${dot(146, -10, 7, blue)}${dot(78, -72, 5, navy)}
</g>
${dot(130, 86, 17, "url(#sun)")}${dot(438, 168, 9, blue)}${dot(64, 177, 5, blue)}
${[
  [190, 45],
  [509, 134],
  [84, 258],
  [473, 252],
  [349, 19],
]
  .map(
    ([x, y], i) =>
      '<path d="M0 -11Q0 0 10 0Q0 0 0 11Q0 0 -10 0Q0 0 0 -11Z" transform="translate(' +
      x +
      " " +
      y +
      ')" fill="' +
      (i % 2 ? yellow : blue) +
      '"/>',
  )
  .join("")}
<g font-family="Georgia,serif" font-style="italic" font-size="22" fill="${navy}"><text x="58" y="132" transform="rotate(-12 58 132)">f(x)</text><text x="450" y="77" transform="rotate(8 450 77)">Σ</text></g>`;
export const hero = svg(580, 355, art);
export function cover(title, subtitle, stats) {
  return svg(
    1200,
    378,
    `<rect width="1200" height="378" rx="24" fill="#f1f5ff"/><g transform="translate(602 10)">${art}</g><g font-family="system-ui, sans-serif" font-weight="700" fill="#112450"><text x="60" y="90" font-size="21" letter-spacing="3" fill="${blue}">HUNG-YI LEE  /  ML NOTES</text><text x="55" y="178" font-size="54">${title}</text><text x="60" y="236" font-weight="400" font-size="24">${subtitle}</text><text x="60" y="306" font-size="20" fill="${blue}">${stats}</text></g>`,
  );
}
const palettes = [
  ["#e3ecff", "#315adc", "#7797ff"],
  ["#e0f5ef", "#05796b", "#4bc7ac"],
  ["#eee8ff", "#6c45c9", "#a98cf8"],
  ["#ffece1", "#d25926", "#ff9a60"],
  ["#dff3ff", "#016ca3", "#50b8ef"],
  ["#f3e9ff", "#6d3cc9", "#b48cff"],
];
export function illustration(i) {
  const [bg, ink, light] = palettes[i % palettes.length];
  const line = (p, q, attr = "") =>
    path("M" + p.join(" ") + "L" + q.join(" "), attr);
  const node = (p, r = 5, c = ink) => dot(...p, r, c);
  let g = "";
  if (i === 0) {
    const layers = [3, 5, 5, 3].map((n, x) =>
      Array.from({ length: n }, (_, y) => [
        117 + x * 57,
        78 + (y - (n - 1) / 2) * 28,
      ]),
    );
    g = layers
      .map((l, j) =>
        l
          .map((p) =>
            layers[j + 1]?.map((q) => line(p, q, 'opacity=".47"')).join(""),
          )
          .join(""),
      )
      .join("");
    g += layers
      .map((l, x) =>
        l
          .map(
            (p, y) =>
              node(p, 8, ink) +
              node(
                p,
                6,
                (x + y) % 4 === 0 ? yellow : x === 2 ? light : "white",
              ),
          )
          .join(""),
      )
      .join("");
  } else if (i === 1) {
    function pt(x, z) {
      return [
        201 + 57 * x + 29 * z,
        86 +
          20 * z -
          54 * Math.exp(-((x - 0.45) ** 2 + z * z) * 2) +
          25 * Math.cos(x * 2.4 + z),
      ];
    }
    g =
      range(
        23,
        (k) =>
          '<polyline opacity=".84" stroke-width="1.1" points="' +
          points(60, (j) => pt(j / 15 - 2, k / 11 - 1)) +
          '"/>',
      ) +
      range(
        34,
        (k) =>
          '<polyline stroke-width=".85" points="' +
          points(28, (j) => pt(k / 8 - 2, j / 14 - 1)) +
          '"/>',
      );
    g += node(pt(0.45, 0), 7, yellow) + node(pt(-1, 0), 5, ink);
  } else if (i === 2) {
    const p = (i, j) => [210 + (i - j) * 26, 14 + (i + j) * 13];
    g = range(25, (k) => {
      let a = Math.floor(k / 5),
        b = k % 5;
      return (
        '<polygon fill="' +
        ([2, 9, 15, 21].includes(k) ? light : "white") +
        '" points="' +
        [p(a, b), p(a + 1, b), p(a + 1, b + 1), p(a, b + 1)].join(" ") +
        '"/>'
      );
    });
    const steps = [
      [0, 0],
      [0, 1],
      [1, 1],
      [2, 1],
      [2, 2],
      [2, 3],
      [3, 3],
      [4, 3],
      [4, 4],
    ].map(([x, y]) => p(x + 0.5, y + 0.5));
    g +=
      '<polyline stroke-width="3" points="' +
      steps.join(" ") +
      '"/>' +
      steps.map((q) => node(q, 3)).join("") +
      node(steps[0], 7, ink) +
      node(steps.at(-1), 9, yellow);
    g += path(
      "M210 130v-34l20 6 -20 8",
      'fill="' + yellow + '" stroke-width="2"',
    );
  } else if (i === 3) {
    g = range(4, (j) =>
      range(135, (k) => {
        let a = k * 2.4,
          r =
            Math.sqrt(k) * 3.2 * (1 + 0.52 * Math.sin(k * 17.4) * (1 - j / 3));
        return node(
          [91 + j * 79 + Math.sin(a) * r, 78 + Math.cos(a) * r],
          1 + j * 0.34,
          k % 7 === 1 ? light : ink,
        );
      }),
    );
  } else if (i === 4) {
    g = range(3, (k) =>
      range(6, (j) =>
        range(
          6,
          (i) =>
            '<rect x="' +
            (93 + k * 74 + i * 10) +
            '" y="' +
            (33 + 18 * k + 10 * j) +
            '" width="9" height="9" rx="1" fill="' +
            (i == j ? yellow : i < j ? light : "white") +
            '"/>',
        ),
      ),
    );
    g += path(
      "M160 47h50l-6 -5m6 5 -6 5 M235 64h50l-6 -5m6 5 -6 5",
      'stroke-width="2"',
    );
  } else if (i === 5) {
    g = range(28, (k) => {
      const x = 78 + k * 9.2;
      const h = 10 + 28 * Math.abs(Math.sin(k * 0.55)) + 8 * Math.abs(Math.cos(k * 0.31));
      return (
        '<rect x="' +
        x +
        '" y="' +
        (80 - h / 2) +
        '" width="5" height="' +
        h +
        '" rx="2" fill="' +
        (k % 5 === 0 ? yellow : k % 2 ? light : ink) +
        '" stroke="none"/>'
      );
    });
    g +=
      '<rect x="86" y="118" width="238" height="18" rx="9" fill="white"/>' +
      range(7, (k) =>
        node([108 + k * 32, 127], 4, k === 3 ? yellow : ink),
      );
  } else if (i === 6) {
    // Piecewise linear approximations at increasing resolution.
    g = range(3, (k) => {
      const x = 32 + 120 * k;
      const curve = (t) => [x + t * 104, 38 + 80 * (2 * t - 1) ** 2];
      const n = 2 ** (k + 1);
      return line([x, 24], [x, 128]) + line([x, 128], [x + 110, 128]) +
        path("M" + x + " 118q52 -160 104 0", 'fill="none" stroke-dasharray="3 3"') +
        range(n, (j) => line(curve(j / n), curve((j + 1) / n), 'stroke-width="2"')) +
        range(n + 1, (j) => node(curve(j / n), 3.5, yellow));
    });
  }
  return svg(
    410,
    160,
    `<rect width="410" height="160" fill="${bg}"/><defs><pattern width="14" height="14" id="d" patternUnits="userSpaceOnUse">${dot(1, 1, 0.75, ink)}</pattern></defs><rect width="410" height="160" fill="url(#d)" opacity=".17"/><g stroke="${ink}" stroke-linejoin="round">${g}</g>`,
  );
}
