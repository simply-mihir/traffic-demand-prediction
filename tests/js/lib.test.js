// Unit tests for the console's pure helpers. Run with: node --test tests/js
const test = require("node:test");
const assert = require("node:assert/strict");
const lib = require("../../web/lib.js");

test("clamp and fmt", () => {
  assert.equal(lib.clamp(5, 0, 1), 1);
  assert.equal(lib.clamp(-2, 0, 1), 0);
  assert.equal(lib.clamp(0.4, 0, 1), 0.4);
  assert.equal(lib.fmt(0.47751234), "0.4775");
  assert.equal(lib.fmt(0.47751234, 2), "0.48");
});

test("hexToRgb parses with and without a hash", () => {
  assert.deepEqual(lib.hexToRgb("#c4ee5a"), [196, 238, 90]);
  assert.deepEqual(lib.hexToRgb("3a4250"), [58, 66, 80]);
});

test("rampColor runs from the low end to the high end and clamps", () => {
  const ramp = { lo: [58, 66, 80], hi: [196, 238, 90] };
  assert.equal(lib.rampColor(ramp, 0), "rgb(58,66,80)");
  assert.equal(lib.rampColor(ramp, 1), "rgb(196,238,90)");
  assert.equal(lib.rampColor(ramp, 5), lib.rampColor(ramp, 1));
  assert.equal(lib.rampColor(ramp, -1), lib.rampColor(ramp, 0));
  // the gamma lifts the low end: halfway in value is brighter than halfway in colour
  const mid = lib.rampColor(ramp, 0.5).match(/\d+/g).map(Number);
  assert.ok(mid[1] > (66 + 238) / 2);
});

test("quantile interpolates and handles empty input", () => {
  assert.equal(lib.quantile([], 0.5), 0);
  assert.equal(lib.quantile([1, 2, 3, 4], 0.5), 2.5);
  assert.equal(lib.quantile([4, 1, 3, 2], 0), 1);
  assert.equal(lib.quantile([4, 1, 3, 2], 1), 4);
  assert.equal(lib.quantile([7], 0.95), 7);
});

test("classifyTier matches the API cut points", () => {
  const cases = [
    [0, "low"], [0.049, "low"], [0.05, "moderate"], [0.149, "moderate"],
    [0.15, "high"], [0.349, "high"], [0.35, "severe"], [0.99, "severe"],
  ];
  for (const [v, tier] of cases) assert.equal(lib.classifyTier(v), tier, `demand ${v}`);
});

test("percentRankBelow counts strictly lower values", () => {
  assert.equal(lib.percentRankBelow([], 1), 0);
  assert.equal(lib.percentRankBelow([0.1, 0.2, 0.3, 0.4], 0.3), 50);
  assert.equal(lib.percentRankBelow([0.1, 0.2, 0.3, 0.4], 0.5), 100);
  assert.equal(lib.percentRankBelow([0.1, 0.2, 0.3, 0.4], 0.05), 0);
});

test("summarise gives mean, p95 and the count of high or severe cells", () => {
  const cells = [0.01, 0.1, 0.15, 0.2, 0.9].map((pred) => ({ pred }));
  const s = lib.summarise(cells);
  assert.equal(s.n, 5);
  assert.ok(Math.abs(s.mean - 0.272) < 1e-9);
  assert.equal(s.hot, 3);
  assert.ok(s.p95 > 0.2 && s.p95 <= 0.9);
  assert.deepEqual(lib.summarise([]), { n: 0, mean: 0, p95: 0, hot: 0 });
});

test("pctChange signs and zero baseline", () => {
  assert.equal(lib.pctChange(0.31, 0.0888), "+249%");
  assert.equal(lib.pctChange(0.0765, 0.0888), "-14%");
  assert.equal(lib.pctChange(1, 1), "+0%");
  assert.equal(lib.pctChange(1, 0), "");
});

test("scenario links round trip", () => {
  const s = { gh: "qp03qf", hour: 8, minute: 30, weather: "Rainy", temp: 12.5, road: "Highway" };
  const hash = lib.encodeScenario(s);
  assert.deepEqual(lib.decodeScenario("#" + hash), {
    hour: 8, minute: 30, weather: "Rainy", temp: 12.5, road: "Highway", gh: "qp03qf",
  });
  assert.ok(!lib.encodeScenario({ ...s, road: "" }).includes("road="));
  assert.equal(lib.encodeScenario({ ...s, gh: null }), "");
});

test("decodeScenario ignores bad or out of range fields", () => {
  const d = lib.decodeScenario("#gh=QP03QF&t=25:00&w=Hail&temp=99&road=Motorway");
  assert.deepEqual(d, { gh: "qp03qf" });
  assert.deepEqual(lib.decodeScenario("#t=7:15&temp=-5&w=Snowy"), { hour: 7, minute: 15, temp: -5, weather: "Snowy", gh: "" });
  assert.deepEqual(lib.decodeScenario("#t=08:20"), { gh: "" });
  assert.deepEqual(lib.decodeScenario(""), { gh: "" });
});
