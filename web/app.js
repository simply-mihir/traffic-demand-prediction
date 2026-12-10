/* Corridor web console. Talks to the FastAPI service that serves this folder. */
(() => {
  "use strict";

  // API base: ?api=URL, then window.CORRIDOR_API from config.js, then same origin
  // (the FastAPI service serves this folder at /console/). On GitHub Pages there is
  // no same-origin API, so a hosted API URL must be configured.
  const fromQuery = new URLSearchParams(window.location.search).get("api");
  // When the FastAPI service itself serves this page (/console/), it is the API: ignore config.js.
  const servedByApi = window.location.pathname.includes("/console/");
  const configured = (fromQuery || (servedByApi ? "" : window.CORRIDOR_API) || "").replace(/\/$/, "");
  const onStaticHost = window.location.hostname.endsWith("github.io");
  const API = configured || new URL("../", window.location.href).pathname.replace(/\/$/, "");
  const NO_API = !configured && onStaticHost;
  const ROADS = ["Highway", "Street", "Residential"];
  const SVGNS = "http://www.w3.org/2000/svg";
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const $ = (id) => document.getElementById(id);
  const state = {
    hour: 8,
    minute: 30,
    weather: "Sunny",
    temp: 24,
    road: "",
    gh: null,
    enabled: { Highway: true, Street: true, Residential: true },
    cells: [],
    byGh: new Map(),
    pred: null,
    curve: null,
    diag: null,
    seq: { snap: 0, pred: 0, curve: 0 },
    firstFlow: true,
  };

  /* ---------- helpers ---------- */
  const fmt = (v, d = 4) => Number(v).toFixed(d);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const debounce = (fn, ms) => {
    let t;
    return (...a) => {
      clearTimeout(t);
      t = setTimeout(() => fn(...a), ms);
    };
  };
  const svgEl = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };
  const hexToRgb = (h) => {
    const s = h.replace("#", "");
    return [0, 2, 4].map((i) => parseInt(s.slice(i, i + 2), 16));
  };
  let ramp = { lo: [58, 66, 80], hi: [196, 238, 90] };
  const readRamp = () => {
    ramp = { lo: hexToRgb(css("--ramp-lo")), hi: hexToRgb(css("--ramp-hi")) };
  };
  const rampColor = (t) => {
    const k = Math.pow(clamp(t, 0, 1), 0.7);
    const c = ramp.lo.map((a, i) => Math.round(a + (ramp.hi[i] - a) * k));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  };
  // Same cut points as the API's congestion levels; the map colour scale tops out at 0.5.
  const TIERS = [
    { key: "low", label: "Low", range: "under 0.05", mid: 0.025 },
    { key: "moderate", label: "Moderate", range: "0.05 to 0.15", mid: 0.1 },
    { key: "high", label: "High", range: "0.15 to 0.35", mid: 0.25 },
    { key: "severe", label: "Severe", range: "0.35 and above", mid: 0.42 },
  ];
  function paintLegends() {
    const stops = Array.from({ length: 11 }, (_, i) => `${rampColor(i / 10)} ${i * 10}%`).join(", ");
    $("scale-bar").style.background = `linear-gradient(90deg, ${stops})`;
    const active = state.pred ? state.pred.intensity : "";
    $("tier-legend").innerHTML = TIERS.map(
      (t) =>
        `<span class="tier-chip${t.key === active ? " is-active" : ""}"><i style="background:${rampColor(t.mid / 0.5)}"></i><b>${t.label}</b> ${t.range}</span>`
    ).join("");
  }
  function paintCompare() {
    const c = state.byGh.get(state.gh);
    if (!c || !state.cells.length) return;
    const preds = state.cells.map((x) => x.pred);
    const mean = preds.reduce((a, b) => a + b, 0) / preds.length;
    const below = preds.filter((v) => v < c.pred).length;
    $("cmp-cell").textContent = fmt(c.pred);
    $("cmp-mean").textContent = fmt(mean);
    $("cmp-pct").textContent = `${Math.round((below / preds.length) * 100)}% of cells`;
  }
  const tween = (el, to, dp) => {
    const from = parseFloat(el.dataset.v || "0") || 0;
    el.dataset.v = String(to);
    if (reduceMotion || Math.abs(to - from) < 1e-9) {
      el.textContent = fmt(to, dp);
      return;
    }
    const t0 = performance.now();
    const step = (now) => {
      const p = clamp((now - t0) / 450, 0, 1);
      const e = 1 - Math.pow(1 - p, 3);
      el.textContent = fmt(from + (to - from) * e, dp);
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  const quantile = (arr, q) => {
    if (!arr.length) return 0;
    const s = [...arr].sort((a, b) => a - b);
    const i = (s.length - 1) * q;
    const lo = Math.floor(i);
    return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (i - lo);
  };

  // Free hosting sleeps when idle, so the first request can fail or time out while the
  // container boots. Retry transient failures and tell the user why it is slow.
  const STATUS = {
    online: ["is-online", "API online", "The forecast API is online"],
    connecting: ["is-connecting", "Connecting to API", "Connecting to the forecast API. A free server can take up to a minute to wake up."],
    offline: ["is-offline", "API inactive", "The forecast API is not responding. Click to try again."],
  };
  function setApiStatus(kind) {
    const el = $("api-status");
    const [cls, text, title] = STATUS[kind];
    el.className = `api-status ${cls}`;
    el.title = title;
    $("api-status-text").textContent = text;
  }

  const TRANSIENT = new Set([408, 425, 429, 500, 502, 503, 504]);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  async function request(path, init) {
    const MAX_TRIES = 9;
    for (let attempt = 1; ; attempt++) {
      try {
        const res = await fetch(API + path, init);
        if (res.ok) {
          setApiStatus("online");
          if (attempt > 1) clearError();
          return res.json();
        }
        if (!TRANSIENT.has(res.status) || attempt === MAX_TRIES) {
          if (attempt === MAX_TRIES) setApiStatus("offline");
          throw new Error(`${res.status} ${res.statusText} for ${path}`);
        }
      } catch (err) {
        const network = err instanceof TypeError;
        if (!network || attempt === MAX_TRIES) {
          if (network) setApiStatus("offline");
          throw err;
        }
      }
      setApiStatus("connecting");
      showError("The API is waking up (free hosting sleeps when idle). Retrying, this can take up to a minute.");
      await sleep(Math.min(3000 * attempt, 9000));
    }
  }
  const api = (path) => request(path);
  const showError = (msg) => {
    $("error-text").textContent = msg;
    $("error-banner").hidden = false;
  };
  const clearError = () => {
    $("error-banner").hidden = true;
  };

  /* ---------- theme ---------- */
  function applyThemeIcon() {
    const dark = document.documentElement.dataset.theme === "dark";
    $("theme-toggle").innerHTML = `<i class="ph ph-${dark ? "sun" : "moon"}" aria-hidden="true"></i>`;
  }
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("corridor-theme", next);
    applyThemeIcon();
    readRamp();
    paintMap();
    renderFlow(false);
    renderCurve();
    renderGauge();
  });

  /* ---------- shareable URL state (#gh=...&t=08:30&w=Sunny&temp=24&road=) ---------- */
  function writeHash() {
    if (!state.gh) return;
    const p = new URLSearchParams({
      gh: state.gh,
      t: `${String(state.hour).padStart(2, "0")}:${String(state.minute).padStart(2, "0")}`,
      w: state.weather,
      temp: String(state.temp),
    });
    if (state.road) p.set("road", state.road);
    history.replaceState(null, "", `#${p}`);
  }
  function readHash() {
    const p = new URLSearchParams(window.location.hash.replace(/^#/, ""));
    const t = /^(\d{1,2}):(\d{2})$/.exec(p.get("t") || "");
    if (t && +t[1] <= 23 && [0, 15, 30, 45].includes(+t[2])) {
      state.hour = +t[1];
      state.minute = +t[2];
    }
    if (["Sunny", "Foggy", "Rainy", "Snowy"].includes(p.get("w"))) state.weather = p.get("w");
    const temp = parseFloat(p.get("temp"));
    if (Number.isFinite(temp) && temp >= -5 && temp <= 45) state.temp = temp;
    if (ROADS.includes(p.get("road"))) state.road = p.get("road");
    state.hashGh = (p.get("gh") || "").toLowerCase();
  }
  function syncControlsFromState() {
    syncSegments();
    $("temp").value = state.temp;
    $("temp-out").textContent = `${state.temp.toFixed(1)} °C`;
  }

  /* ---------- scenario controls ---------- */
  function wireControls() {
    $("hour").addEventListener("input", (e) => {
      state.hour = +e.target.value;
      $("hour-out").textContent = String(state.hour).padStart(2, "0");
      scheduleRefresh();
    });
    $("temp").addEventListener("input", (e) => {
      state.temp = +e.target.value;
      $("temp-out").textContent = `${state.temp.toFixed(1)} °C`;
      scheduleRefresh();
    });
    for (const [id, key, num] of [
      ["seg-minute", "minute", true],
      ["seg-weather", "weather", false],
      ["seg-road", "road", false],
    ]) {
      $(id).addEventListener("click", (e) => {
        const b = e.target.closest("button[data-v]");
        if (!b) return;
        state[key] = num ? +b.dataset.v : b.dataset.v;
        syncSegments();
        scheduleRefresh();
      });
    }
    wireCellPicker();
    $("retry").addEventListener("click", () => boot());
    $("api-status").addEventListener("click", () => {
      if ($("api-status").classList.contains("is-offline")) boot();
    });
    window.addEventListener("resize", debounce(() => {
      renderFlow(false);
      renderCurve();
    }, 120));
  }
  /* ---------- geohash picker: searchable list, prev / next / random ---------- */
  function wireCellPicker() {
    const input = $("gh-input");
    const list = $("gh-list");
    let active = -1;
    let shown = [];
    const label = (c) => `${c.road}, C${String(c.cluster).padStart(2, "0")}`;
    const close = () => {
      list.hidden = true;
      input.setAttribute("aria-expanded", "false");
      active = -1;
    };
    const mark = () => {
      [...list.children].forEach((li, i) => li.classList.toggle("is-active", i === active));
      const el = list.children[active];
      if (el) el.scrollIntoView({ block: "nearest" });
    };
    const open = (q) => {
      const t = q.trim().toLowerCase();
      shown = state.cells
        .filter((c) => !t || c.geohash.startsWith(t) || c.geohash.includes(t) || c.road.toLowerCase().startsWith(t))
        .slice(0, 40);
      list.innerHTML = shown.length
        ? shown
            .map((c, i) => `<li role="option" data-i="${i}"><span class="mono">${c.geohash}</span><span>${label(c)}</span></li>`)
            .join("")
        : `<li class="empty">No cell matches that search</li>`;
      list.hidden = false;
      input.setAttribute("aria-expanded", "true");
      active = shown.length ? 0 : -1;
      mark();
    };
    const choose = (gh) => {
      close();
      input.blur();
      if (gh !== state.gh) selectCell(gh);
      else input.value = gh;
    };
    const step = (d) => {
      if (!state.cells.length) return;
      const i = state.cells.findIndex((c) => c.geohash === state.gh);
      choose(state.cells[(i + d + state.cells.length) % state.cells.length].geohash);
    };
    input.addEventListener("focus", () => {
      input.select();
      open("");
    });
    input.addEventListener("input", () => open(input.value));
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        if (list.hidden) open(input.value);
        active = Math.max(0, Math.min(shown.length - 1, active + (e.key === "ArrowDown" ? 1 : -1)));
        mark();
      } else if (e.key === "Enter") {
        e.preventDefault();
        const typed = input.value.trim().toLowerCase();
        if (state.byGh.has(typed)) choose(typed);
        else if (shown[active]) choose(shown[active].geohash);
        else {
          $("gh-help").textContent = "That cell is not in the catalogue. Pick one from the list.";
          $("gh-help").classList.add("is-error");
        }
      } else if (e.key === "Escape") {
        input.value = state.gh || "";
        close();
      }
    });
    list.addEventListener("mousedown", (e) => {
      const li = e.target.closest("li[data-i]");
      if (!li) return;
      e.preventDefault();
      choose(shown[+li.dataset.i].geohash);
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest(".combo") && !list.hidden) {
        input.value = state.gh || "";
        close();
      }
    });
    $("cell-prev").addEventListener("click", () => step(-1));
    $("cell-next").addEventListener("click", () => step(1));
    $("cell-random").addEventListener("click", () => {
      if (state.cells.length) choose(state.cells[Math.floor(Math.random() * state.cells.length)].geohash);
    });
  }

  /* ---------- scroll: reveal tiles as they enter, plus a progress line ---------- */
  function wireScroll() {
    const targets = [...document.querySelectorAll(".tile, .scenario-bar")];
    targets.forEach((el, i) => el.style.setProperty("--d", `${(i % 3) * 70}ms`));
    if (!("IntersectionObserver" in window)) {
      targets.forEach((el) => el.classList.add("in"));
    } else {
      const io = new IntersectionObserver(
        (entries) => {
          for (const en of entries) {
            if (en.isIntersecting) {
              en.target.classList.add("in");
              io.unobserve(en.target);
            }
          }
        },
        { threshold: 0.08, rootMargin: "0px 0px -6% 0px" }
      );
      targets.forEach((el) => io.observe(el));
    }
    const bar = $("scroll-progress");
    let ticking = false;
    const update = () => {
      const max = document.documentElement.scrollHeight - window.innerHeight;
      bar.style.transform = `scaleX(${max > 0 ? Math.min(1, window.scrollY / max) : 0})`;
      ticking = false;
    };
    window.addEventListener(
      "scroll",
      () => {
        if (!ticking) {
          ticking = true;
          requestAnimationFrame(update);
        }
      },
      { passive: true }
    );
    update();
  }

  function syncSegments() {
    for (const b of $("seg-minute").children) b.setAttribute("aria-checked", String(+b.dataset.v === state.minute));
    for (const b of $("seg-weather").children) b.setAttribute("aria-checked", String(b.dataset.v === state.weather));
    for (const b of $("seg-road").children) b.setAttribute("aria-checked", String(b.dataset.v === state.road));
    $("hour").value = state.hour;
    $("hour-out").textContent = String(state.hour).padStart(2, "0");
  }

  /* ---------- data loading ---------- */
  const scheduleRefresh = debounce(() => refreshAll(), 110);

  async function loadSnapshot() {
    const id = ++state.seq.snap;
    const q = new URLSearchParams({
      hour: state.hour,
      minute: state.minute,
      weather: state.weather,
      temperature: state.temp,
    });
    // With a road simulation on, also load the actual-roads snapshot so the page can show what changed.
    const baseKey = q.toString();
    const needBase = Boolean(state.road) && state.baseKey !== baseKey;
    if (state.road) q.set("road_override", state.road);
    const [data, base] = await Promise.all([
      api(`/city/snapshot?${q}`),
      needBase ? api(`/city/snapshot?${baseKey}`) : Promise.resolve(null),
    ]);
    if (id !== state.seq.snap) return;
    state.cells = data.cells;
    state.byGh = new Map(data.cells.map((c) => [c.geohash, c]));
    if (!state.road) {
      state.baseCells = null;
      state.baseKey = "";
    } else if (base) {
      state.baseCells = new Map(base.cells.map((c) => [c.geohash, c]));
      state.baseKey = baseKey;
    }
  }

  async function loadPrediction() {
    const id = ++state.seq.pred;
    const cell = state.byGh.get(state.gh);
    if (!cell) return;
    const body = {
      geohash: state.gh,
      hour: state.hour,
      minute: state.minute,
      road_type: state.road || cell.road,
      lanes: cell.lanes,
      large_vehicles: cell.large,
      landmarks: cell.marks,
      weather: state.weather,
      temperature: state.temp,
      explain: true,
    };
    const data = await request("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (id === state.seq.pred) state.pred = data;
  }

  let lastCurveKey = "";
  async function loadCurve() {
    const key = [state.gh, state.weather, state.temp, state.road].join("|");
    if (key === lastCurveKey && state.curve) return;
    const id = ++state.seq.curve;
    const q = new URLSearchParams({ weather: state.weather, temperature: state.temp });
    if (state.road) q.set("road_type", state.road);
    const data = await api(`/locations/${state.gh}/trajectory?${q}`);
    if (id === state.seq.curve) {
      state.curve = data.slots;
      lastCurveKey = key;
    }
  }

  async function refreshAll() {
    document.body.classList.add("is-loading");
    try {
      await loadSnapshot();
      await Promise.all([loadPrediction(), loadCurve()]);
      clearError();
      renderAll();
    } catch (err) {
      showError(`Could not reach the forecast API. ${err.message}`);
    } finally {
      document.body.classList.remove("is-loading");
    }
  }

  function selectCell(gh) {
    state.gh = gh;
    const c = state.byGh.get(gh);
    $("gh-input").value = gh;
    $("gh-help").classList.remove("is-error");
    $("gh-help").textContent = c ? `${c.road}, ${c.lanes} lanes, cluster C${String(c.cluster).padStart(2, "0")}` : "";
    refreshAll();
  }

  /* ---------- render: all ---------- */
  function renderAll() {
    writeHash();
    $("slot-big").textContent = `${String(state.hour).padStart(2, "0")}:${String(state.minute).padStart(2, "0")}`;
    renderFlow(state.firstFlow);
    state.firstFlow = false;
    renderImpact();
    paintMap();
    renderCurve();
    renderGauge();
    renderDrivers();
  }

  /* ---------- road simulation: say plainly what the what-if changed ---------- */
  function renderImpact() {
    const box = $("impact");
    const sim = state.road && state.baseCells;
    box.hidden = !sim;
    document.body.classList.toggle("is-simulating", Boolean(sim));
    if (!sim) return;
    const on = enabledCells();
    const stat = (cells) => {
      const p = cells.map((c) => c.pred);
      return { mean: p.length ? p.reduce((a, b) => a + b, 0) / p.length : 0, hot: p.filter((v) => v >= 0.15).length };
    };
    const now = stat(on);
    const was = stat(on.map((c) => state.baseCells.get(c.geohash)).filter(Boolean));
    const sel = state.byGh.get(state.gh);
    const selWas = state.baseCells.get(state.gh);
    const pct = (a, b) => (b > 0 ? `${a >= b ? "+" : ""}${(((a - b) / b) * 100).toFixed(0)}%` : "");
    const dChip = (label, from, to, a, b) => {
      const dir = a - b > 1e-9 ? "up" : a - b < -1e-9 ? "down" : "same";
      const icon = dir === "up" ? "arrow-up-right" : dir === "down" ? "arrow-down-right" : "equals";
      return `<div class="chip is-${dir}"><span class="chip-k">${label}</span><span class="chip-v mono">${from} <i class="ph ph-arrow-right" aria-hidden="true"></i> ${to}</span><span class="chip-d mono"><i class="ph ph-${icon}" aria-hidden="true"></i>${dir === "same" ? "no change" : pct(a, b)}</span></div>`;
    };
    box.innerHTML =
      `<div class="impact-title"><i class="ph ph-flask" aria-hidden="true"></i>Simulating every cell as ${state.road}. Compared with actual roads:</div>` +
      `<div class="chips">` +
      dChip("City mean demand", fmt(was.mean), fmt(now.mean), now.mean, was.mean) +
      dChip("High or severe cells", was.hot.toLocaleString(), now.hot.toLocaleString(), now.hot, was.hot) +
      (sel && selWas ? dChip(`Cell ${state.gh}`, fmt(selWas.pred), fmt(sel.pred), sel.pred, selWas.pred) : "") +
      `</div>`;
    box.classList.remove("flash");
    void box.offsetWidth;
    box.classList.add("flash");
  }

  /* ---------- render: flow ---------- */
  function enabledCells() {
    return state.cells.filter((c) => state.enabled[c.road]);
  }

  function renderFlow(animate) {
    const all = state.cells;
    const on = enabledCells();
    const preds = on.map((c) => c.pred);
    const mean = preds.length ? preds.reduce((a, b) => a + b, 0) / preds.length : 0;
    tween($("flow-mean"), mean, 4);
    $("p95").textContent = fmt(quantile(preds, 0.95), 3);
    $("hot-count").textContent = on.filter((c) => c.pred >= 0.15).length.toLocaleString();
    $("flow-meta").textContent = `${on.length.toLocaleString()} of ${all.length.toLocaleString()} cells${state.road ? `, as ${state.road}` : ""}`;

    const groups = ROADS.map((r) => {
      const cs = all.filter((c) => c.road === r);
      const sum = cs.reduce((a, c) => a + c.pred, 0);
      return { road: r, n: cs.length, sum, mean: cs.length ? sum / cs.length : 0 };
    });
    const enabledSum = groups.filter((g) => state.enabled[g.road]).reduce((a, g) => a + g.sum, 0) || 1;

    const ul = $("ports");
    ul.innerHTML = "";
    for (const g of groups) {
      const li = document.createElement("li");
      li.className = "port" + (state.enabled[g.road] ? "" : " is-off");
      const share = state.enabled[g.road] ? (g.sum / enabledSum) * 100 : 0;
      li.innerHTML = `
        <div>
          <div class="port-name">${g.road}</div>
          <div class="port-sub">${g.n.toLocaleString()} cells, mean ${fmt(g.mean, 3)}, ${share.toFixed(1)}% of flow</div>
        </div>
        <button class="switch" type="button" role="switch" aria-checked="${state.enabled[g.road]}" aria-label="Include ${g.road} cells"></button>`;
      li.querySelector(".switch").addEventListener("click", () => {
        const others = ROADS.filter((r) => r !== g.road && state.enabled[r]).length;
        if (state.enabled[g.road] && others === 0) return; // keep at least one road type on
        state.enabled[g.road] = !state.enabled[g.road];
        renderFlow(false);
        paintMap();
      });
      ul.appendChild(li);
    }

    // curved flow bands from the source node to each port
    const svg = $("flow-svg");
    svg.innerHTML = "";
    const host = $("flow").getBoundingClientRect();
    const src = document.querySelector(".flow-source").getBoundingClientRect();
    if (host.width < 560 || !src.width) return;
    const x0 = src.right - host.left;
    const defs = svgEl("defs", {}, svg);
    const ports = [...ul.children];
    groups.forEach((g, i) => {
      const pr = ports[i].getBoundingClientRect();
      const x1 = pr.left - host.left;
      const y1 = pr.top - host.top + pr.height / 2;
      const y0 = src.top - host.top + 14 + ((i + 0.5) / groups.length) * (src.height - 28);
      const on_ = state.enabled[g.road];
      const share = on_ ? g.sum / enabledSum : 0;
      const w = on_ ? clamp(share * 46, 4, 40) : 2;
      const gid = `g${i}`;
      const grad = svgEl("linearGradient", { id: gid, gradientUnits: "userSpaceOnUse", x1: x0, y1: 0, x2: x1, y2: 0 }, defs);
      svgEl("stop", { offset: "0", "stop-color": on_ ? css("--accent") : css("--line-strong"), "stop-opacity": on_ ? "0.95" : "0.6" }, grad);
      svgEl("stop", { offset: "1", "stop-color": on_ ? css("--accent") : css("--line-strong"), "stop-opacity": on_ ? "0.28" : "0.3" }, grad);
      const xm = x0 + (x1 - x0) * 0.55;
      const p = svgEl("path", { d: `M ${x0} ${y0} C ${xm} ${y0}, ${xm - 40} ${y1}, ${x1} ${y1}`, stroke: `url(#${gid})`, "stroke-width": w }, svg);
      if (animate) p.classList.add("draw");
    });
  }

  /* ---------- render: map ---------- */
  let mapNodes = [];
  let ringEl = null;
  function buildMap() {
    const svg = $("map");
    svg.innerHTML = "";
    const W = MAP_W, H = MAP_H, pad = 22;
    const lats = state.cells.map((c) => c.lat);
    const lons = state.cells.map((c) => c.lon);
    const lat0 = (Math.min(...lats) + Math.max(...lats)) / 2;
    const kx = Math.cos((lat0 * Math.PI) / 180);
    const x = (c) => (c.lon - Math.min(...lons)) * kx;
    const minX = Math.min(...state.cells.map(x));
    const maxX = Math.max(...state.cells.map(x));
    const minY = Math.min(...lats);
    const maxY = Math.max(...lats);
    const s = Math.min((W - 2 * pad) / (maxX - minX || 1), (H - 2 * pad) / (maxY - minY || 1));
    const ox = (W - (maxX - minX) * s) / 2;
    const oy = (H - (maxY - minY) * s) / 2;
    const g = svgEl("g", {}, svg);
    mapNodes = state.cells.map((c) => {
      const n = svgEl("circle", {
        cx: (ox + (x(c) - minX) * s).toFixed(1),
        cy: (H - oy - (c.lat - minY) * s).toFixed(1),
        r: 3.3,
        "data-gh": c.geohash,
      }, g);
      return n;
    });
    ringEl = svgEl("circle", { r: 9, fill: "none", "stroke-width": 2, "pointer-events": "none" }, svg);
    view.k = 1;
    applyView();
  }

  /* ---------- map zoom and pan: wheel with Ctrl or Cmd (also trackpad pinch), drag, buttons ---------- */
  const MAP_W = 400, MAP_H = 440, MAX_ZOOM = 14;
  const view = { k: 1, x: 0, y: 0 };
  function applyView() {
    const svg = $("map");
    const w = MAP_W / view.k;
    const h = MAP_H / view.k;
    view.x = clamp(view.x, 0, MAP_W - w);
    view.y = clamp(view.y, 0, MAP_H - h);
    svg.setAttribute("viewBox", `${view.x.toFixed(2)} ${view.y.toFixed(2)} ${w.toFixed(2)} ${h.toFixed(2)}`);
    svg.classList.toggle("is-zoomed", view.k > 1.001);
    // keep dots readable: they grow a little with zoom but not as fast as the map
    const f = Math.pow(view.k, 0.62);
    const r = (3.3 / f).toFixed(2);
    for (const n of mapNodes) n.setAttribute("r", r);
    if (ringEl) {
      ringEl.setAttribute("r", (9 / f).toFixed(2));
      ringEl.setAttribute("stroke-width", (2 / f).toFixed(2));
    }
    $("map-zoom-in").disabled = view.k >= MAX_ZOOM - 0.001;
    $("map-zoom-out").disabled = view.k <= 1.001;
    $("map-zoom-reset").disabled = view.k <= 1.001;
  }
  function zoomAt(factor, px, py) {
    const k = clamp(view.k * factor, 1, MAX_ZOOM);
    view.x = px - ((px - view.x) * view.k) / k;
    view.y = py - ((py - view.y) * view.k) / k;
    view.k = k;
    applyView();
  }
  const mapCentre = () => [view.x + MAP_W / view.k / 2, view.y + MAP_H / view.k / 2];
  function svgPoint(e) {
    const svg = $("map");
    const m = svg.getScreenCTM();
    if (!m) return mapCentre();
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    return [p.x, p.y];
  }
  let suppressClick = false;
  function wireMapZoom() {
    const svg = $("map");
    svg.addEventListener(
      "wheel",
      (e) => {
        if (!(e.ctrlKey || e.metaKey)) return; // plain scrolling keeps moving the page
        e.preventDefault();
        const [px, py] = svgPoint(e);
        zoomAt(Math.exp(-clamp(e.deltaY, -50, 50) * 0.012), px, py);
      },
      { passive: false }
    );
    svg.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || view.k <= 1.001) return;
      const m = svg.getScreenCTM();
      if (!m) return;
      const startX = e.clientX, startY = e.clientY, vx = view.x, vy = view.y;
      let moved = false;
      const move = (ev) => {
        const dx = ev.clientX - startX, dy = ev.clientY - startY;
        if (!moved && Math.hypot(dx, dy) < 4) return;
        moved = true;
        svg.classList.add("is-panning");
        $("map-tip").hidden = true;
        view.x = vx - dx / m.a;
        view.y = vy - dy / m.d;
        applyView();
      };
      const up = () => {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        svg.classList.remove("is-panning");
        if (moved) {
          suppressClick = true;
          setTimeout(() => (suppressClick = false), 0);
        }
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
    });
    $("map-zoom-in").addEventListener("click", () => zoomAt(1.6, ...mapCentre()));
    $("map-zoom-out").addEventListener("click", () => zoomAt(1 / 1.6, ...mapCentre()));
    $("map-zoom-reset").addEventListener("click", () => {
      view.k = 1;
      applyView();
    });
    $("map-zoom-sel").addEventListener("click", () => {
      const i = state.cells.findIndex((c) => c.geohash === state.gh);
      if (i < 0 || !mapNodes[i]) return;
      view.k = 5;
      view.x = +mapNodes[i].getAttribute("cx") - MAP_W / view.k / 2;
      view.y = +mapNodes[i].getAttribute("cy") - MAP_H / view.k / 2;
      applyView();
    });
  }

  function paintMap() {
    if (!state.cells.length) return;
    if (mapNodes.length !== state.cells.length) buildMap();
    state.cells.forEach((c, i) => {
      const n = mapNodes[i];
      const on = state.enabled[c.road];
      n.setAttribute("fill", rampColor(c.pred / 0.5));
      n.setAttribute("opacity", on ? "0.92" : "0.12");
      n.style.pointerEvents = on ? "auto" : "none";
    });
    const sel = mapNodes[state.cells.findIndex((c) => c.geohash === state.gh)];
    if (sel && ringEl) {
      ringEl.setAttribute("cx", sel.getAttribute("cx"));
      ringEl.setAttribute("cy", sel.getAttribute("cy"));
      ringEl.setAttribute("stroke", css("--text"));
      ringEl.style.display = "";
    }
    paintLegends();
    paintCompare();
    const c = state.byGh.get(state.gh);
    $("map-caption").textContent = c
      ? `Selected ${c.geohash}: ${fmt(c.pred)} at ${$("slot-big").textContent}${state.road ? `, every cell scored as ${state.road}` : ""}`
      : "Select any cell to forecast it.";
  }

  function wireMap() {
    const svg = $("map");
    const tip = $("map-tip");
    svg.addEventListener("click", (e) => {
      if (suppressClick) return;
      const gh = e.target.getAttribute && e.target.getAttribute("data-gh");
      if (gh) selectCell(gh);
    });
    svg.addEventListener("mousemove", (e) => {
      const gh = e.target.getAttribute && e.target.getAttribute("data-gh");
      const c = gh && state.byGh.get(gh);
      if (!c) {
        tip.hidden = true;
        return;
      }
      const r = svg.parentElement.getBoundingClientRect();
      tip.hidden = false;
      tip.textContent = `${c.geohash}  ${c.road}  ${fmt(c.pred)}`;
      tip.style.left = `${clamp(e.clientX - r.left + 12, 4, r.width - 190)}px`;
      tip.style.top = `${clamp(e.clientY - r.top - 34, 4, r.height - 30)}px`;
    });
    svg.addEventListener("mouseleave", () => (tip.hidden = true));
  }

  /* ---------- render: curve ---------- */
  let curveGeom = null;
  function renderCurve() {
    const svg = $("curve");
    const slots = state.curve;
    if (!slots) return;
    const W = svg.clientWidth || 600;
    const H = svg.clientHeight || 230;
    const m = { l: 40, r: 8, t: 8, b: 24 };
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = "";
    const maxY = Math.max(...slots.map((s) => s.upper_80), 0.05) * 1.08;
    const X = (i) => m.l + (i / 95) * (W - m.l - m.r);
    const Y = (v) => m.t + (1 - v / maxY) * (H - m.t - m.b);
    curveGeom = { m, W, X, Y };

    const axis = svgEl("g", { class: "axis" }, svg);
    for (let k = 0; k <= 4; k++) {
      const v = (maxY * k) / 4;
      svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "gridline" }, axis);
      svgEl("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, axis).textContent = v.toFixed(2);
    }
    for (let h = 0; h < 24; h += 4) {
      svgEl("text", { x: X(h * 4), y: H - 6, "text-anchor": "middle" }, axis).textContent = `${String(h).padStart(2, "0")}:00`;
    }
    const up = slots.map((s, i) => `${X(i)},${Y(s.upper_80)}`);
    const lo = slots.map((s, i) => `${X(i)},${Y(s.lower_80)}`).reverse();
    svgEl("polygon", { points: [...up, ...lo].join(" "), fill: css("--accent"), "fill-opacity": 0.16 }, svg);
    svgEl("polyline", { points: slots.map((s, i) => `${X(i)},${Y(s.predicted)}`).join(" "), fill: "none", stroke: css("--accent"), "stroke-width": 2.4, "stroke-linejoin": "round" }, svg);

    const idx = state.hour * 4 + state.minute / 15;
    svgEl("line", { x1: X(idx), x2: X(idx), y1: m.t, y2: H - m.b, stroke: css("--line-strong"), "stroke-dasharray": "3 4" }, svg);
    svgEl("circle", { cx: X(idx), cy: Y(slots[idx].predicted), r: 6, fill: css("--bg"), stroke: css("--accent"), "stroke-width": 3 }, svg);

    const preds = slots.map((s) => s.predicted);
    const pk = preds.indexOf(Math.max(...preds));
    const tr = preds.indexOf(Math.min(...preds));
    $("peak").textContent = `${fmt(preds[pk])} at ${slots[pk].time_label}`;
    $("trough").textContent = `${fmt(preds[tr])} at ${slots[tr].time_label}`;
    $("daymean").textContent = fmt(preds.reduce((a, b) => a + b, 0) / preds.length);
    $("curve-cell").textContent = state.gh || "no cell";
  }

  function wireCurve() {
    const svg = $("curve");
    const tip = $("curve-tip");
    const slotAt = (e) => {
      if (!curveGeom || !state.curve) return null;
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * curveGeom.W;
      return clamp(Math.round(((px - curveGeom.m.l) / (curveGeom.W - curveGeom.m.l - curveGeom.m.r)) * 95), 0, 95);
    };
    svg.addEventListener("mousemove", (e) => {
      const i = slotAt(e);
      if (i === null) return;
      const s = state.curve[i];
      const r = svg.getBoundingClientRect();
      tip.hidden = false;
      tip.textContent = `${s.time_label}  ${fmt(s.predicted)}  [${fmt(s.lower_80, 3)}, ${fmt(s.upper_80, 3)}]`;
      tip.style.left = `${clamp(e.clientX - r.left + 12, 4, r.width - 250)}px`;
      tip.style.top = `4px`;
    });
    svg.addEventListener("mouseleave", () => (tip.hidden = true));
    svg.addEventListener("click", (e) => {
      const i = slotAt(e);
      if (i === null) return;
      state.hour = Math.floor(i / 4);
      state.minute = (i % 4) * 15;
      syncSegments();
      scheduleRefresh();
    });
  }

  /* ---------- render: gauge ---------- */
  function renderGauge() {
    const p = state.pred;
    if (!p) return;
    const svg = $("gauge");
    svg.innerHTML = "";
    const cx = 110, cy = 112, r = 88;
    const arc = `M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`;
    svgEl("path", { d: arc, fill: "none", stroke: css("--panel-2"), "stroke-width": 14, "stroke-linecap": "round" }, svg);
    const v = clamp(p.predicted_demand, 0, 1);
    svgEl("path", { d: arc, fill: "none", stroke: css("--accent"), "stroke-width": 14, "stroke-linecap": "round", pathLength: 100, "stroke-dasharray": `${Math.max(v * 100, 0.8)} 100`, style: "transition: stroke-dasharray 0.7s cubic-bezier(0.16,1,0.3,1)" }, svg);
    for (const t of [0.05, 0.15, 0.35]) {
      const a = Math.PI * (1 - t);
      svgEl("line", {
        x1: cx + (r - 15) * Math.cos(a), y1: cy - (r - 15) * Math.sin(a),
        x2: cx + (r + 11) * Math.cos(a), y2: cy - (r + 11) * Math.sin(a),
        stroke: css("--muted"), "stroke-width": 1.2,
      }, svg);
    }
    tween($("pred-val"), p.predicted_demand, 4);
    $("pred-tier").textContent = `${p.intensity} congestion`;
    paintLegends();
    const c = state.byGh.get(state.gh);
    $("pred-ci").textContent = `[${fmt(p.lower_80, 3)}, ${fmt(p.upper_80, 3)}]`;
    $("pred-road").textContent = state.road || (c ? c.road : "-");
    $("pred-cluster").textContent = c ? `C${String(c.cluster).padStart(2, "0")}` : "-";
    $("pred-coord").textContent = `${p.lat.toFixed(3)}, ${p.lon.toFixed(3)}`;
    $("pred-lat").textContent = `${p.latency_ms.toFixed(1)} ms`;
  }

  /* ---------- render: drivers ---------- */
  function renderDrivers() {
    const p = state.pred;
    if (!p) return;
    const ul = $("drivers");
    const items = [...p.top_drivers].sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
    const max = Math.max(...items.map((d) => Math.abs(d.impact)), 1e-6);
    $("drv-sub").textContent = `City base ${fmt(p.base_demand, 3)} to ${fmt(p.predicted_demand, 4)}`;
    if (!items.length) {
      ul.innerHTML = `<li class="caption">No attributions returned for this cell.</li>`;
      return;
    }
    ul.innerHTML = items
      .map((d) => {
        const w = (Math.abs(d.impact) / max) * 50;
        return `<li class="driver">
          <span class="driver-name" title="${d.label}">${d.label}</span>
          <span class="driver-track"><span class="driver-bar ${d.impact >= 0 ? "pos" : "neg"}" style="width:${w}%"></span></span>
          <span class="driver-val mono">${d.impact >= 0 ? "+" : ""}${fmt(d.impact)}</span>
        </li>`;
      })
      .join("");
  }

  /* ---------- reliability + footer ---------- */
  function renderReliability(meta) {
    const rows = [
      [`${(meta.conformal.calibrated_picp * 100).toFixed(1)}%`, "Interval coverage, target 80%"],
      [fmt(meta.validation.temporal_forward_holdout.r2), "Forward holdout R2"],
      [fmt(meta.validation.oof_5fold.r2), "Five fold R2"],
      [`-${meta.spatial_autocorrelation.reduction_pct.toFixed(1)}%`, "Residual clustering (Moran's I)"],
    ];
    $("rel-grid").innerHTML = rows.map(([v, k]) => `<div class="k"><strong class="mono">${v}</strong><span class="caption">${k}</span></div>`).join("");
    $("foot-model").textContent = `Traffic Demand Prediction v${meta.model_version}, ${meta.n_features} features, ${meta.n_geohashes.toLocaleString()} cells`;
  }

  /* ---------- boot ---------- */
  async function boot() {
    if (NO_API) {
      setApiStatus("offline");
      showError(
        "No forecast API is configured for this static page. Set window.CORRIDOR_API in config.js or open this page with ?api=https://your-api-host."
      );
      return;
    }
    setApiStatus("connecting");
    readHash();
    syncControlsFromState();
    document.body.classList.add("is-loading", "is-booting");
    try {
      const [cfg, meta] = await Promise.all([api("/config"), api("/diagnostics")]);
      for (const id of ["link-streamlit", "link-streamlit-2"]) $(id).href = cfg.streamlit_url;
      state.diag = meta;
      renderReliability(meta);

      await loadSnapshot();
      if (!state.gh && state.hashGh && state.byGh.has(state.hashGh)) state.gh = state.hashGh;
      if (!state.gh) {
        const streets = state.cells.filter((c) => c.road === "Street").sort((a, b) => b.hist - a.hist);
        state.gh = (streets[0] || state.cells[0]).geohash;
      }
      $("gh-input").value = state.gh;
      selectCellSilently();
      await Promise.all([loadPrediction(), loadCurve()]);
      clearError();
      renderAll();
    } catch (err) {
      showError(`Could not reach the forecast API. ${err.message}`);
    } finally {
      document.body.classList.remove("is-loading", "is-booting");
    }
  }
  function selectCellSilently() {
    const c = state.byGh.get(state.gh);
    $("gh-help").textContent = c ? `${c.road}, ${c.lanes} lanes, cluster C${String(c.cluster).padStart(2, "0")}` : "";
  }

  applyThemeIcon();
  readRamp();
  wireControls();
  wireScroll();
  wireMap();
  wireMapZoom();
  wireCurve();
  syncSegments();
  boot();
})();
