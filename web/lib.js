/* Pure helpers for the console: no DOM access, so they can be unit tested with Node.
   Loaded as a plain script in the browser (window.CorridorLib) and with require() in tests. */
(function (root, factory) {
  const lib = factory();
  if (typeof module === "object" && module.exports) module.exports = lib;
  else root.CorridorLib = lib;
})(typeof self !== "undefined" ? self : this, function () {
  const ROADS = ["Highway", "Street", "Residential"];
  const WEATHER = ["Sunny", "Foggy", "Rainy", "Snowy"];
  const MINUTES = [0, 15, 30, 45];
  const TEMP_RANGE = [-5, 45];

  // Same cut points as classify_intensity() in src/inference.py. The map colour scale tops out at 0.5.
  const TIERS = [
    { key: "low", label: "Low", range: "under 0.05", from: 0, mid: 0.025 },
    { key: "moderate", label: "Moderate", range: "0.05 to 0.15", from: 0.05, mid: 0.1 },
    { key: "high", label: "High", range: "0.15 to 0.35", from: 0.15, mid: 0.25 },
    { key: "severe", label: "Severe", range: "0.35 and above", from: 0.35, mid: 0.42 },
  ];
  const HOT_THRESHOLD = 0.15;
  const SCALE_MAX = 0.5;

  const fmt = (v, d = 4) => Number(v).toFixed(d);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

  function hexToRgb(h) {
    const s = String(h).replace("#", "");
    return [0, 2, 4].map((i) => parseInt(s.slice(i, i + 2), 16));
  }

  // Colour for a value on the 0..1 ramp. A gamma below 1 lifts the low end so quiet cells stay visible.
  function rampColor(ramp, t) {
    const k = Math.pow(clamp(t, 0, 1), 0.7);
    const c = ramp.lo.map((a, i) => Math.round(a + (ramp.hi[i] - a) * k));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  function quantile(arr, q) {
    if (!arr.length) return 0;
    const s = [...arr].sort((a, b) => a - b);
    const i = (s.length - 1) * q;
    const lo = Math.floor(i);
    return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (i - lo);
  }

  function classifyTier(demand) {
    let key = TIERS[0].key;
    for (const t of TIERS) if (demand >= t.from) key = t.key;
    return key;
  }

  // Share of values strictly below v, as a whole percent.
  function percentRankBelow(values, v) {
    if (!values.length) return 0;
    return Math.round((values.filter((x) => x < v).length / values.length) * 100);
  }

  function summarise(cells) {
    const preds = cells.map((c) => c.pred);
    const mean = preds.length ? preds.reduce((a, b) => a + b, 0) / preds.length : 0;
    return { n: preds.length, mean, p95: quantile(preds, 0.95), hot: preds.filter((v) => v >= HOT_THRESHOLD).length };
  }

  function pctChange(now, was) {
    if (!(was > 0)) return "";
    return `${now >= was ? "+" : ""}${(((now - was) / was) * 100).toFixed(0)}%`;
  }

  // Shareable view state: #gh=qp03qf&t=08%3A30&w=Sunny&temp=24&road=Highway
  function encodeScenario(s) {
    if (!s.gh) return "";
    const p = new URLSearchParams({
      gh: s.gh,
      t: `${String(s.hour).padStart(2, "0")}:${String(s.minute).padStart(2, "0")}`,
      w: s.weather,
      temp: String(s.temp),
    });
    if (s.road) p.set("road", s.road);
    return p.toString();
  }

  // Unknown or out of range fields are ignored, so a hand edited link can never break the page.
  function decodeScenario(hash) {
    const p = new URLSearchParams(String(hash).replace(/^#/, ""));
    const out = {};
    const t = /^(\d{1,2}):(\d{2})$/.exec(p.get("t") || "");
    if (t && +t[1] <= 23 && MINUTES.includes(+t[2])) {
      out.hour = +t[1];
      out.minute = +t[2];
    }
    if (WEATHER.includes(p.get("w"))) out.weather = p.get("w");
    const temp = parseFloat(p.get("temp"));
    if (Number.isFinite(temp) && temp >= TEMP_RANGE[0] && temp <= TEMP_RANGE[1]) out.temp = temp;
    if (ROADS.includes(p.get("road"))) out.road = p.get("road");
    out.gh = (p.get("gh") || "").toLowerCase();
    return out;
  }

  return {
    ROADS, WEATHER, MINUTES, TIERS, HOT_THRESHOLD, SCALE_MAX,
    fmt, clamp, hexToRgb, rampColor, quantile, classifyTier,
    percentRankBelow, summarise, pctChange, encodeScenario, decodeScenario,
  };
});
