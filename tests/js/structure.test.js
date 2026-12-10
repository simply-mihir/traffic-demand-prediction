// Static checks that catch the usual wiring mistakes without a browser:
// every element the script looks up must exist in the page, and house style rules hold.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const web = path.join(__dirname, "..", "..", "web");
const read = (f) => fs.readFileSync(path.join(web, f), "utf8");
const html = read("index.html");
const app = read("app.js");

test("every id the script looks up exists in index.html", () => {
  const used = new Set([...app.matchAll(/\$\("([A-Za-z0-9_-]+)"\)/g)].map((m) => m[1]));
  const defined = new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]));
  const missing = [...used].filter((id) => !defined.has(id));
  assert.deepEqual(missing, []);
});

test("element ids are unique", () => {
  const ids = [...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]);
  const dupes = ids.filter((id, i) => ids.indexOf(id) !== i);
  assert.deepEqual(dupes, []);
});

test("local scripts and styles referenced by the page exist and lib.js loads first", () => {
  const refs = [...html.matchAll(/(?:src|href)="((?!https?:|#|\.\.)[^"?]+\.(?:js|css))/g)].map((m) => m[1]);
  assert.ok(refs.length >= 3);
  for (const r of refs) assert.ok(fs.existsSync(path.join(web, r)), `${r} is missing`);
  assert.ok(html.indexOf("lib.js") < html.indexOf("app.js"), "lib.js must load before app.js");
});

test("web files use no em dashes", () => {
  for (const f of ["index.html", "app.js", "lib.js", "styles.css", "config.js"]) {
    assert.ok(!read(f).includes("—"), `${f} contains an em dash`);
  }
});

test("buttons are typed so they never submit a form", () => {
  const bad = [...html.matchAll(/<button\b(?![^>]*\btype=)[^>]*>/g)].map((m) => m[0]);
  assert.deepEqual(bad, []);
});

test("scroll reveal keeps observing so it replays on every pass", () => {
  const block = app.slice(app.indexOf("function wireScroll"), app.indexOf("const bar = $(\"scroll-progress\")"));
  assert.ok(!block.includes("unobserve"), "cards must not be unobserved after the first reveal");
  assert.ok(block.includes('classList.remove("in")'), "cards must reset when they leave the viewport");
});

test("trajectory is never requested before a cell is chosen", () => {
  const body = app.slice(app.indexOf("async function loadCurve"), app.indexOf("async function refreshAll"));
  assert.match(body, /if \(!state\.gh\) return;/);
});
