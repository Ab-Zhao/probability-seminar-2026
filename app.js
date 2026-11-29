(() => {
  "use strict";

  const $ = (selector, parent = document) => parent.querySelector(selector);
  const $$ = (selector, parent = document) => [...parent.querySelectorAll(selector)];
  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
  const number = (value, digits = 4) => Number(value).toFixed(digits);
  const percent = (value, digits = 1) => `${(value * 100).toFixed(digits)}%`;

  const COLORS = {
    ink: "#11223a",
    soft: "#65768b",
    grid: "rgba(20, 53, 92, 0.10)",
    faint: "rgba(20, 53, 92, 0.045)",
    blue: "#2468f2",
    cyan: "#20b9ad",
    orange: "#e99a35",
    red: "#d8524c",
    white: "#ffffff",
    navy: "#102b4f"
  };

  function mulberry32(seed) {
    let value = seed >>> 0;
    return () => {
      value += 0x6d2b79f5;
      let t = value;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeNormalRandom(random) {
    let spare = null;
    return () => {
      if (spare !== null) {
        const value = spare;
        spare = null;
        return value;
      }
      let u;
      let v;
      let radius;
      do {
        u = random() * 2 - 1;
        v = random() * 2 - 1;
        radius = u * u + v * v;
      } while (radius === 0 || radius >= 1);
      const factor = Math.sqrt((-2 * Math.log(radius)) / radius);
      spare = v * factor;
      return u * factor;
    };
  }

  function fitCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(1, rect.width);
    const height = Math.max(1, rect.height);
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.round(width * ratio);
    const pixelHeight = Math.round(height * ratio);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, width, height };
  }

  function line(ctx, x1, y1, x2, y2, color, width = 1, dash = []) {
    ctx.save();
    ctx.beginPath();
    ctx.setLineDash(dash);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.restore();
  }

  function dot(ctx, x, y, radius, fill, stroke = null, strokeWidth = 1) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = strokeWidth;
      ctx.stroke();
    }
  }

  function roundedRect(ctx, x, y, width, height, radius) {
    const r = Math.min(radius, width / 2, height / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + width, y, x + width, y + height, r);
    ctx.arcTo(x + width, y + height, x, y + height, r);
    ctx.arcTo(x, y + height, x, y, r);
    ctx.arcTo(x, y, x + width, y, r);
    ctx.closePath();
  }

  function label(ctx, text, x, y, options = {}) {
    ctx.save();
    ctx.fillStyle = options.color || COLORS.soft;
    ctx.font = `${options.weight || 500} ${options.size || 10}px "Microsoft YaHei", sans-serif`;
    ctx.textAlign = options.align || "left";
    ctx.textBaseline = options.baseline || "alphabetic";
    ctx.fillText(text, x, y);
    ctx.restore();
  }

  // Lanczos approximation and regularized gamma functions for chi-square
  // distribution calculations used in the confidence interval modules.
  const LANCZOS = [
    0.9999999999998099,
    676.5203681218851,
    -1259.1392167224028,
    771.3234287776531,
    -176.6150291621406,
    12.507343278686905,
    -0.13857109526572012,
    9.984369578019572e-6,
    1.5056327351493116e-7
  ];

  function logGamma(z) {
    if (z < 0.5) {
      return Math.log(Math.PI) - Math.log(Math.sin(Math.PI * z)) - logGamma(1 - z);
    }
    z -= 1;
    let x = LANCZOS[0];
    for (let i = 1; i < LANCZOS.length; i += 1) {
      x += LANCZOS[i] / (z + i);
    }
    const t = z + 7.5;
    return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
  }

  function gammaSeries(a, x) {
    let sum = 1 / a;
    let ap = a;
    let delta = sum;
    for (let i = 0; i < 10000; i += 1) {
      ap += 1;
      delta *= x / ap;
      sum += delta;
      if (Math.abs(delta) < Math.abs(sum) * 1e-14) {
        break;
      }
    }
    return sum * Math.exp(-x + a * Math.log(x) - logGamma(a));
  }

  function gammaContinuedFraction(a, x) {
    const tiny = 1e-300;
    let b = x + 1 - a;
    let c = 1 / tiny;
    let d = 1 / (b || tiny);
    let h = d;
    for (let i = 1; i < 10000; i += 1) {
      const an = -i * (i - a);
      b += 2;
      d = an * d + b;
      if (Math.abs(d) < tiny) d = tiny;
      c = b + an / c;
      if (Math.abs(c) < tiny) c = tiny;
      d = 1 / d;
      const delta = d * c;
      h *= delta;
      if (Math.abs(delta - 1) < 1e-14) {
        break;
      }
    }
    return Math.exp(-x + a * Math.log(x) - logGamma(a)) * h;
  }

  function gammaP(a, x) {
    if (x <= 0) return 0;
    if (x < a + 1) return gammaSeries(a, x);
    return 1 - gammaContinuedFraction(a, x);
  }

  function chiSquareCdf(x, df) {
    if (x <= 0) return 0;
    return gammaP(df / 2, x / 2);
  }

  const chiQuantileCache = new Map();
  function chiSquareQuantile(probability, df) {
    const p = clamp(probability, 1e-10, 1 - 1e-10);
    const key = `${df}:${p.toFixed(10)}`;
    if (chiQuantileCache.has(key)) return chiQuantileCache.get(key);
    let low = 0;
    let high = Math.max(30, df * 8);
    while (chiSquareCdf(high, df) < p) high *= 2;
    for (let i = 0; i < 90; i += 1) {
      const middle = (low + high) / 2;
      if (chiSquareCdf(middle, df) < p) low = middle;
      else high = middle;
    }
    const result = (low + high) / 2;
    chiQuantileCache.set(key, result);
    return result;
  }

  function chiSquareDensity(x, df) {
    if (x <= 0) return 0;
    const a = df / 2;
    return Math.exp((a - 1) * Math.log(x) - x / 2 - a * Math.log(2) - logGamma(a));
  }

  function inverseNormalCdf(p) {
    if (p <= 0 || p >= 1) return p <= 0 ? -Infinity : Infinity;
    const a = [
      -39.69683028665376,
      220.9460984245205,
      -275.9285104469687,
      138.357751867269,
      -30.66479806614716,
      2.506628277459239
    ];
    const b = [
      -54.47609879822406,
      161.5858368580409,
      -155.6989798598866,
      66.80131188771972,
      -13.28068155288572
    ];
    const c = [
      -0.007784894002430293,
      -0.3223964580411365,
      -2.400758277161838,
      -2.549732539343734,
      4.374664141464968,
      2.938163982698783
    ];
    const d = [
      0.007784695709041462,
      0.3224671290700398,
      2.445134137142996,
      3.754408661907416
    ];
    const plow = 0.02425;
    const phigh = 1 - plow;
    if (p < plow) {
      const q = Math.sqrt(-2 * Math.log(p));
      return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    if (p > phigh) {
      const q = Math.sqrt(-2 * Math.log(1 - p));
      return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    const q = p - 0.5;
    const r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }

  // Topic 1: Monte Carlo area estimation.
  const curves = {
    doublePeak: {
      name: "双峰型",
      note: "双峰曲线用于展示随机点在不同高度区间内的命中差异。",
      fn: (x) => 0.07 +
        0.63 * Math.exp(-70 * (x - 0.28) ** 2) +
        0.24 * Math.exp(-52 * (x - 0.72) ** 2)
    },
    wave: {
      name: "多波动型",
      note: "多波动曲线模拟局部不规则响应，适合观察区间变化对面积估计的影响。",
      fn: (x) => 0.19 +
        0.34 * Math.sin(Math.PI * x) ** 2 +
        0.16 * Math.cos(4 * Math.PI * x) ** 2 +
        0.10 * Math.sin(8 * Math.PI * x) ** 2
    },
    skew: {
      name: "偏斜上升型",
      note: "偏斜曲线模拟响应随变量增大而整体上升的工程场景。",
      fn: (x) => 0.10 + 0.69 * x * (1 - 0.22 * Math.sin(9 * Math.PI * x) ** 2)
    }
  };

  const mcState = {
    running: false,
    runToken: 0,
    total: 0,
    hits: 0,
    points: [],
    history: []
  };

  function currentCurve() {
    return curves[$("#curveSelect").value] || curves.doublePeak;
  }

  function currentInterval() {
    let lower = Number($("#mcA").value);
    let upper = Number($("#mcB").value);
    if (lower >= upper) {
      lower = Math.max(0, upper - 0.01);
    }
    return { lower, upper };
  }

  function integrateCurve(curve, lower, upper, steps = 2500) {
    const h = (upper - lower) / steps;
    let sum = curve(lower) + curve(upper);
    for (let i = 1; i < steps; i += 1) {
      sum += curve(lower + i * h) * (i % 2 ? 4 : 2);
    }
    return (sum * h) / 3;
  }

  function mcExactArea() {
    const { lower, upper } = currentInterval();
    return integrateCurve(currentCurve().fn, lower, upper);
  }

  function drawMCCanvas() {
    const canvas = $("#mcCanvas");
    const { ctx, width, height } = fitCanvas(canvas);
    const margin = { left: 48, right: 24, top: 28, bottom: 42 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const xPixel = (x) => margin.left + x * plotWidth;
    const yPixel = (y) => margin.top + (1 - y) * plotHeight;
    const fn = currentCurve().fn;
    const { lower, upper } = currentInterval();

    for (let i = 0; i <= 5; i += 1) {
      const x = i / 5;
      const px = xPixel(x);
      line(ctx, px, margin.top, px, margin.top + plotHeight, COLORS.grid);
      label(ctx, x.toFixed(1), px, height - 20, { align: "center", size: 9 });
    }
    for (let i = 0; i <= 5; i += 1) {
      const y = i / 5;
      const py = yPixel(y);
      line(ctx, margin.left, py, margin.left + plotWidth, py, COLORS.grid);
      label(ctx, y.toFixed(1), margin.left - 10, py + 3, { align: "right", size: 9 });
    }

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(xPixel(lower), yPixel(0));
    for (let i = 0; i <= 200; i += 1) {
      const x = lower + ((upper - lower) * i) / 200;
      ctx.lineTo(xPixel(x), yPixel(fn(x)));
    }
    ctx.lineTo(xPixel(upper), yPixel(0));
    ctx.closePath();
    const shade = ctx.createLinearGradient(0, margin.top, 0, margin.top + plotHeight);
    shade.addColorStop(0, "rgba(32, 185, 173, 0.22)");
    shade.addColorStop(1, "rgba(32, 185, 173, 0.035)");
    ctx.fillStyle = shade;
    ctx.fill();
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    for (let i = 0; i <= 280; i += 1) {
      const x = i / 280;
      const py = yPixel(fn(x));
      if (i === 0) ctx.moveTo(xPixel(x), py);
      else ctx.lineTo(xPixel(x), py);
    }
    ctx.strokeStyle = COLORS.blue;
    ctx.lineWidth = 2.7;
    ctx.lineJoin = "round";
    ctx.stroke();
    ctx.restore();

    line(ctx, xPixel(lower), margin.top, xPixel(lower), margin.top + plotHeight, COLORS.blue, 1.5, [5, 5]);
    line(ctx, xPixel(upper), margin.top, xPixel(upper), margin.top + plotHeight, COLORS.blue, 1.5, [5, 5]);

    mcState.points.forEach((point) => {
      const px = xPixel(point.x);
      const py = yPixel(point.y);
      ctx.globalAlpha = point.hit ? 0.72 : 0.34;
      dot(ctx, px, py, point.hit ? 2.2 : 1.7, point.hit ? COLORS.cyan : COLORS.orange);
    });
    ctx.globalAlpha = 1;

    label(ctx, "x", margin.left + plotWidth + 8, margin.top + plotHeight + 4, {
      color: COLORS.ink,
      weight: 700,
      size: 11
    });
    label(ctx, "y = f(x)", margin.left + 8, margin.top - 10, {
      color: COLORS.blue,
      weight: 700,
      size: 11
    });
    label(ctx, `目标区间 [${lower.toFixed(2)}, ${upper.toFixed(2)}]`, xPixel((lower + upper) / 2), margin.top + 10, {
      color: COLORS.blue,
      align: "center",
      size: 10,
      weight: 700
    });
  }

  function updateMCMetrics() {
    const exact = mcExactArea();
    const n = Number($("#mcN").value);
    $("#mcNValue").textContent = Math.round(n).toLocaleString("zh-CN");
    $("#mcExact").textContent = number(exact, 4);

    if (mcState.total === 0) {
      $("#mcEstimate").textContent = "—";
      $("#mcError").textContent = "—";
      $("#mcMargin").textContent = "—";
      $("#mcHitCount").textContent = `目标 n = ${n.toLocaleString("zh-CN")}`;
      return;
    }

    const estimate = mcState.hits / mcState.total;
    const standardError = Math.sqrt(Math.max(estimate * (1 - estimate), 0) / mcState.total);
    const margin = 1.96 * standardError;
    $("#mcEstimate").textContent = number(estimate, 4);
    $("#mcError").textContent = number(Math.abs(estimate - exact), 4);
    $("#mcMargin").textContent = `± ${number(margin, 4)}`;
    $("#mcHitCount").textContent = `命中 ${mcState.hits.toLocaleString("zh-CN")} / ${mcState.total.toLocaleString("zh-CN")}`;
  }

  function drawMCConvergence() {
    const canvas = $("#mcConvergenceCanvas");
    const { ctx, width, height } = fitCanvas(canvas);
    const margin = { left: 40, right: 14, top: 18, bottom: 26 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const exact = mcExactArea();
    const data = mcState.history;

    for (let i = 0; i <= 3; i += 1) {
      const y = margin.top + (plotHeight * i) / 3;
      line(ctx, margin.left, y, margin.left + plotWidth, y, "rgba(255,255,255,0.08)");
    }

    if (!data.length) {
      label(ctx, "运行实验后显示累计估计", margin.left, margin.top + plotHeight / 2, {
        color: "rgba(255,255,255,0.42)",
        size: 10
      });
      return;
    }

    const values = data.flatMap((item) => [
      item.estimate - item.margin,
      item.estimate + item.margin,
      exact
    ]);
    let min = Math.min(...values);
    let max = Math.max(...values);
    const padding = Math.max((max - min) * 0.18, 0.006);
    min -= padding;
    max += padding;
    const xPixel = (index) => margin.left + (plotWidth * index) / Math.max(data.length - 1, 1);
    const yPixel = (value) => margin.top + ((max - value) / (max - min)) * plotHeight;

    ctx.save();
    ctx.beginPath();
    data.forEach((item, index) => {
      const x = xPixel(index);
      const y = yPixel(item.estimate + item.margin);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    for (let index = data.length - 1; index >= 0; index -= 1) {
      const item = data[index];
      ctx.lineTo(xPixel(index), yPixel(item.estimate - item.margin));
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(79, 217, 206, 0.14)";
    ctx.fill();
    ctx.restore();

    line(
      ctx,
      margin.left,
      yPixel(exact),
      margin.left + plotWidth,
      yPixel(exact),
      COLORS.orange,
      1.4,
      [5, 4]
    );

    ctx.beginPath();
    data.forEach((item, index) => {
      const x = xPixel(index);
      const y = yPixel(item.estimate);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#5ce2d6";
    ctx.lineWidth = 2.3;
    ctx.stroke();

    label(ctx, "估计值", margin.left, 12, { color: "rgba(255,255,255,0.5)", size: 9 });
    label(ctx, `参考 ${number(exact, 3)}`, margin.left + plotWidth, 12, {
      color: COLORS.orange,
      size: 9,
      align: "right"
    });
    label(ctx, "运行批次 →", margin.left + plotWidth, height - 5, {
      color: "rgba(255,255,255,0.34)",
      size: 8,
      align: "right"
    });
  }

  function addDisplayPoint(point) {
    const limit = 950;
    if (mcState.points.length < limit) {
      mcState.points.push(point);
      return;
    }
    if (Math.random() < limit / mcState.total) {
      mcState.points[Math.floor(Math.random() * limit)] = point;
    }
  }

  function resetMonteCarlo(keepStatus = false) {
    mcState.runToken += 1;
    mcState.running = false;
    mcState.total = 0;
    mcState.hits = 0;
    mcState.points = [];
    mcState.history = [];
    if (!keepStatus) {
      $("#mcStatus").textContent = "等待运行";
      $(".lab-state").classList.remove("running");
    }
    drawMCCanvas();
    drawMCConvergence();
    updateMCMetrics();
  }

  function runMonteCarlo() {
    resetMonteCarlo(true);
    const token = mcState.runToken;
    const n = Number($("#mcN").value);
    const fn = currentCurve().fn;
    const { lower, upper } = currentInterval();
    const random = mulberry32(20261129 + n + Math.floor(Math.random() * 10000));
    const batchSize = Math.max(90, Math.min(900, Math.ceil(n / 110)));
    mcState.running = true;
    $("#mcStatus").textContent = "随机试验进行中";
    $(".lab-state").classList.add("running");

    function runBatch() {
      if (token !== mcState.runToken) return;
      const target = Math.min(n, mcState.total + batchSize);
      for (let i = mcState.total; i < target; i += 1) {
        const u = random();
        const v = random();
        const hit = u >= lower && u <= upper && v <= fn(u);
        if (hit) mcState.hits += 1;
        mcState.total += 1;
        addDisplayPoint({ x: u, y: v, hit });
      }
      const estimate = mcState.hits / mcState.total;
      const margin = 1.96 * Math.sqrt(Math.max(estimate * (1 - estimate), 0) / mcState.total);
      mcState.history.push({ n: mcState.total, estimate, margin });
      updateMCMetrics();
      drawMCCanvas();
      drawMCConvergence();

      if (mcState.total < n) {
        requestAnimationFrame(runBatch);
      } else {
        mcState.running = false;
        $("#mcStatus").textContent = "实验完成";
        $(".lab-state").classList.remove("running");
      }
    }
    requestAnimationFrame(runBatch);
  }

  function syncMCInputs(changed) {
    let lower = Number($("#mcA").value);
    let upper = Number($("#mcB").value);
    if (lower >= upper) {
      if (changed === "a") {
        lower = Math.max(0, upper - 0.01);
        $("#mcA").value = lower.toFixed(2);
      } else {
        upper = Math.min(1, lower + 0.01);
        $("#mcB").value = upper.toFixed(2);
      }
    }
    $("#mcAValue").textContent = lower.toFixed(2);
    $("#mcBValue").textContent = upper.toFixed(2);
    $("#mcCurveNote").textContent = currentCurve().note;
    resetMonteCarlo();
  }

  // Topic 1: Weibull lifetime interval probability.
  const reliabilityState = {
    seed: 817203,
    data: [],
    lower: 5,
    upper: 8,
    estimate: 0,
    exact: 0,
    margin: 0
  };

  function weibullCdf(x, shape = 2.2, scale = 4.5) {
    if (x <= 0) return 0;
    return 1 - Math.exp(-((x / scale) ** shape));
  }

  function runReliabilitySimulation() {
    let lower = Number($("#reliabilityLower").value);
    let upper = Number($("#reliabilityUpper").value);
    if (lower >= upper) {
      upper = Math.min(12, lower + 0.1);
      if (upper <= lower) lower = Math.max(0.5, upper - 0.1);
    }
    reliabilityState.lower = lower;
    reliabilityState.upper = upper;
    $("#reliabilityLowerValue").textContent = lower.toFixed(1);
    $("#reliabilityUpperValue").textContent = upper.toFixed(1);
    const sampleSize = Number($("#reliabilityN").value);
    reliabilityState.seed += 1289;
    const random = mulberry32(reliabilityState.seed);
    const shape = 2.2;
    const scale = 4.5;
    const values = new Array(sampleSize);
    let hits = 0;
    for (let i = 0; i < sampleSize; i += 1) {
      const value = scale * ((-Math.log(1 - random())) ** (1 / shape));
      values[i] = value;
      if (value >= lower && value <= upper) hits += 1;
    }
    reliabilityState.data = values;
    reliabilityState.estimate = hits / sampleSize;
    reliabilityState.exact = weibullCdf(upper, shape, scale) - weibullCdf(lower, shape, scale);
    reliabilityState.margin = 1.96 * Math.sqrt(
      Math.max(reliabilityState.estimate * (1 - reliabilityState.estimate), 0) / sampleSize
    );
    $("#reliabilityEstimate").textContent = percent(reliabilityState.estimate, 2);
    $("#reliabilityExact").textContent = percent(reliabilityState.exact, 2);
    $("#reliabilityMargin").textContent = `± ${percent(reliabilityState.margin, 2)}`;
    drawReliabilityCanvas();
  }

  function drawReliabilityCanvas() {
    const canvas = $("#reliabilityCanvas");
    const { ctx, width, height } = fitCanvas(canvas);
    const margin = { left: 45, right: 22, top: 30, bottom: 42 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const xMin = 0;
    const xMax = 12;
    const bins = 48;
    const binWidth = (xMax - xMin) / bins;
    const counts = new Array(bins).fill(0);
    reliabilityState.data.forEach((value) => {
      const bin = Math.floor((value - xMin) / binWidth);
      if (bin >= 0 && bin < bins) counts[bin] += 1;
    });
    const maxCount = Math.max(...counts, 1);
    const xPixel = (value) => margin.left + ((value - xMin) / (xMax - xMin)) * plotWidth;
    const yPixel = (count) => margin.top + plotHeight - (count / maxCount) * plotHeight;

    const shadeStart = clamp(xPixel(reliabilityState.lower), margin.left, margin.left + plotWidth);
    const shadeEnd = clamp(xPixel(reliabilityState.upper), margin.left, margin.left + plotWidth);
    ctx.fillStyle = "rgba(32, 185, 173, 0.12)";
    ctx.fillRect(shadeStart, margin.top, shadeEnd - shadeStart, plotHeight);

    for (let i = 0; i <= 6; i += 1) {
      const x = xMin + ((xMax - xMin) * i) / 6;
      const px = xPixel(x);
      line(ctx, px, margin.top, px, margin.top + plotHeight, COLORS.grid);
      label(ctx, x.toFixed(0), px, height - 20, { align: "center", size: 9 });
    }
    for (let i = 0; i <= 4; i += 1) {
      const value = (maxCount * i) / 4;
      const py = yPixel(value);
      line(ctx, margin.left, py, margin.left + plotWidth, py, COLORS.grid);
      label(ctx, Math.round(value).toLocaleString("zh-CN"), margin.left - 9, py + 3, {
        align: "right",
        size: 8
      });
    }

    counts.forEach((count, index) => {
      if (!count) return;
      const x0 = xPixel(index * binWidth) + 1;
      const x1 = xPixel((index + 1) * binWidth) - 1;
      const y = yPixel(count);
      const inInterval = index * binWidth >= reliabilityState.lower && (index + 1) * binWidth <= reliabilityState.upper;
      ctx.fillStyle = inInterval ? COLORS.cyan : "rgba(36,104,242,0.55)";
      roundedRect(ctx, x0, y, Math.max(1, x1 - x0), margin.top + plotHeight - y, 3);
      ctx.fill();
    });

    line(ctx, xPixel(reliabilityState.lower), margin.top, xPixel(reliabilityState.lower), margin.top + plotHeight, COLORS.blue, 1.5, [5, 5]);
    line(ctx, xPixel(reliabilityState.upper), margin.top, xPixel(reliabilityState.upper), margin.top + plotHeight, COLORS.blue, 1.5, [5, 5]);
    label(ctx, `任务区间 [${reliabilityState.lower.toFixed(1)}, ${reliabilityState.upper.toFixed(1)}]`, (shadeStart + shadeEnd) / 2, margin.top - 10, {
      color: COLORS.cyan,
      align: "center",
      size: 10,
      weight: 700
    });
    label(ctx, "寿命 X / 千小时", margin.left + plotWidth, height - 6, {
      align: "right",
      size: 9
    });
    label(ctx, "样本频数", margin.left, 16, { size: 9 });
  }

  // Topic 3: repeated confidence interval coverage.
  const coverageState = {
    seed: 318503,
    intervals: [],
    coverage: 0,
    target: 0.95
  };

  function runCoverageSimulation() {
    const n = Number($("#coverageN").value);
    const confidence = Number($("#coverageConfidence").value);
    const alpha = 1 - confidence;
    const z = inverseNormalCdf(1 - alpha / 2);
    coverageState.target = confidence;
    coverageState.seed += 7717;
    const random = mulberry32(coverageState.seed);
    const normal = makeNormalRandom(random);
    const intervals = [];
    let covered = 0;
    for (let replicate = 0; replicate < 1000; replicate += 1) {
      let sum = 0;
      for (let i = 0; i < n; i += 1) sum += normal();
      const mean = sum / n;
      const margin = z / Math.sqrt(n);
      const lower = mean - margin;
      const upper = mean + margin;
      const covers = lower <= 0 && 0 <= upper;
      if (covers) covered += 1;
      intervals.push({ mean, lower, upper, covers });
    }
    coverageState.intervals = intervals;
    coverageState.coverage = covered / intervals.length;
    $("#coverageValue").textContent = percent(coverageState.coverage, 1);
    const delta = coverageState.coverage - confidence;
    $("#coverageDelta").textContent = `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(1)} 个百分点，目标 ${percent(confidence, 0)}`;
    drawCoverageCanvas();
  }

  function drawCoverageCanvas() {
    const canvas = $("#coverageCanvas");
    const { ctx, width, height } = fitCanvas(canvas);
    const margin = { left: 46, right: 22, top: 20, bottom: 35 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const shown = coverageState.intervals.slice(0, Math.min(64, coverageState.intervals.length));
    const allBounds = shown.flatMap((item) => [item.lower, item.upper]);
    let xMin = Math.min(-0.25, ...allBounds);
    let xMax = Math.max(0.25, ...allBounds);
    const padding = (xMax - xMin) * 0.08;
    xMin -= padding;
    xMax += padding;
    const xPixel = (value) => margin.left + ((value - xMin) / (xMax - xMin)) * plotWidth;

    for (let i = 0; i <= 4; i += 1) {
      const x = xMin + ((xMax - xMin) * i) / 4;
      line(ctx, xPixel(x), margin.top, xPixel(x), margin.top + plotHeight, COLORS.grid);
      label(ctx, x.toFixed(2), xPixel(x), height - 17, { align: "center", size: 8 });
    }
    line(ctx, xPixel(0), margin.top, xPixel(0), margin.top + plotHeight, COLORS.red, 2);
    label(ctx, "真值 μ = 0", xPixel(0) + 6, margin.top + 13, { color: COLORS.red, size: 9, weight: 700 });

    const rowHeight = plotHeight / Math.max(shown.length, 1);
    shown.forEach((item, index) => {
      const y = margin.top + rowHeight * (index + 0.5);
      const color = item.covers ? "rgba(32,185,173,0.82)" : "rgba(216,82,76,0.92)";
      line(ctx, xPixel(item.lower), y, xPixel(item.upper), y, color, 1.5);
      dot(ctx, xPixel(item.mean), y, 1.8, color);
    });

    const legendY = height - 5;
    dot(ctx, margin.left + 4, legendY - 3, 3, COLORS.cyan);
    label(ctx, "覆盖真值", margin.left + 12, legendY, { size: 8 });
    dot(ctx, margin.left + 84, legendY - 3, 3, COLORS.red);
    label(ctx, "未覆盖", margin.left + 92, legendY, { size: 8 });
  }

  // Topic 3: confidence interval for the provided manufacturing data.
  const partData = [
    12.15, 12.12, 12.01, 12.08, 12.09, 12.16, 12.06, 12.13,
    12.07, 12.11, 12.08, 12.01, 12.03, 12.01, 12.03, 12.06
  ];

  const dataState = {
    mode: "known",
    confidence: 0.95
  };

  function calculateDataModel() {
    const mean = partData.reduce((sum, value) => sum + value, 0) / partData.length;
    const centeredSum = partData.reduce((sum, value) => sum + (value - mean) ** 2, 0);
    const known = dataState.mode === "known";
    const df = known ? partData.length : partData.length - 1;
    const sumSquares = known
      ? partData.reduce((sum, value) => sum + (value - 13) ** 2, 0)
      : centeredSum;
    const alpha = 1 - dataState.confidence;
    const chiLow = chiSquareQuantile(alpha / 2, df);
    const chiHigh = chiSquareQuantile(1 - alpha / 2, df);
    const varianceLow = sumSquares / chiHigh;
    const varianceHigh = sumSquares / chiLow;
    return {
      mean,
      centeredSum,
      known,
      df,
      sumSquares,
      chiLow,
      chiHigh,
      varianceLow,
      varianceHigh,
      sdLow: Math.sqrt(varianceLow),
      sdHigh: Math.sqrt(varianceHigh),
      pointVariance: sumSquares / df
    };
  }

  function updateDataLab() {
    const model = calculateDataModel();
    const confidenceLabel = percent(dataState.confidence, 0);
    $("#dataMean").textContent = model.mean.toFixed(3);
    $("#dataSd").textContent = Math.sqrt(model.centeredSum / 15).toFixed(4);
    $("#dataQ").textContent = model.sumSquares.toFixed(4);
    $("#dataDf").textContent = String(model.df);
    $("#dataVarCI").textContent = `[${model.varianceLow.toFixed(3)}, ${model.varianceHigh.toFixed(3)}]`;
    $("#dataSdCI").textContent = `[${model.sdLow.toFixed(3)}, ${model.sdHigh.toFixed(3)}]`;
    $("#dataPoint").textContent = model.pointVariance.toFixed(4);
    $("#dataFormula").textContent = model.known
      ? `Q₀ = Σ(Xᵢ - 13)² = ${model.sumSquares.toFixed(4)}, Q₀/σ² ~ χ²(${model.df})`
      : `Q = Σ(Xᵢ - X̄)² = ${model.sumSquares.toFixed(4)}, Q/σ² ~ χ²(${model.df})`;

    if (model.known) {
      $("#modelWarningText").textContent =
        `样本均值 ${model.mean.toFixed(3)} 与题设均值 13 相差 ${Math.abs(13 - model.mean).toFixed(3)}。主结果仍按题意计算，汇报时应说明这一模型一致性风险。`;
    } else {
      $("#modelWarningText").textContent =
        "当前为诊断对照：均值改用样本估计，自由度从 16 变为 15。它帮助解释均值假设对区间结果的影响，但不替代原题主答案。";
    }

    $("#modeKnown").classList.toggle("active", model.known);
    $("#modeUnknown").classList.toggle("active", !model.known);
    drawDataChiSquare(model);
    updateShortestLab(model);
  }

  function drawDataChiSquare(model) {
    const canvas = $("#dataChiCanvas");
    const { ctx, width, height } = fitCanvas(canvas);
    const margin = { left: 48, right: 25, top: 28, bottom: 38 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const xMax = Math.max(
      model.chiHigh * 1.45,
      chiSquareQuantile(0.995, model.df),
      model.sumSquares * 1.15
    );
    const maxDensity = chiSquareDensity(model.df - 2, model.df);
    const xPixel = (x) => margin.left + (x / xMax) * plotWidth;
    const yPixel = (density) => margin.top + plotHeight - (density / maxDensity) * plotHeight * 0.82;

    for (let i = 0; i <= 5; i += 1) {
      const x = (xMax * i) / 5;
      const px = xPixel(x);
      line(ctx, px, margin.top, px, margin.top + plotHeight, COLORS.grid);
      label(ctx, x.toFixed(0), px, height - 18, { align: "center", size: 8 });
    }

    ctx.save();
    ctx.beginPath();
    for (let i = 0; i <= 260; i += 1) {
      const x = (xMax * i) / 260;
      const y = yPixel(chiSquareDensity(x, model.df));
      if (i === 0) ctx.moveTo(xPixel(x), y);
      else ctx.lineTo(xPixel(x), y);
    }
    ctx.lineTo(xPixel(xMax), margin.top + plotHeight);
    ctx.lineTo(xPixel(0), margin.top + plotHeight);
    ctx.closePath();
    ctx.fillStyle = "rgba(36,104,242,0.055)";
    ctx.fill();
    ctx.restore();

    const shadeStart = xPixel(model.chiLow);
    const shadeEnd = xPixel(model.chiHigh);
    ctx.fillStyle = "rgba(32,185,173,0.24)";
    ctx.fillRect(shadeStart, margin.top, shadeEnd - shadeStart, plotHeight);

    ctx.beginPath();
    for (let i = 0; i <= 260; i += 1) {
      const x = (xMax * i) / 260;
      const y = yPixel(chiSquareDensity(x, model.df));
      if (i === 0) ctx.moveTo(xPixel(x), y);
      else ctx.lineTo(xPixel(x), y);
    }
    ctx.strokeStyle = COLORS.blue;
    ctx.lineWidth = 2.4;
    ctx.stroke();

    line(ctx, shadeStart, margin.top, shadeStart, margin.top + plotHeight, COLORS.cyan, 1.3, [4, 4]);
    line(ctx, shadeEnd, margin.top, shadeEnd, margin.top + plotHeight, COLORS.cyan, 1.3, [4, 4]);
    const observedX = clamp(xPixel(model.sumSquares), margin.left, margin.left + plotWidth);
    line(ctx, observedX, margin.top, observedX, margin.top + plotHeight, COLORS.orange, 2);
    dot(ctx, observedX, margin.top + 12, 4, COLORS.orange, COLORS.white, 2);

    label(ctx, `χ²(${model.df}) 密度`, margin.left, 16, { color: COLORS.blue, size: 9, weight: 700 });
    label(ctx, `区间分位点 ${model.chiLow.toFixed(2)}`, shadeStart, margin.top + plotHeight + 14, {
      color: COLORS.cyan,
      align: "center",
      size: 8
    });
    label(ctx, `${model.chiHigh.toFixed(2)}`, shadeEnd, margin.top + plotHeight + 14, {
      color: COLORS.cyan,
      align: "center",
      size: 8
    });
    label(ctx, `观测 Q = ${model.sumSquares.toFixed(2)}`, observedX + 7, margin.top + 16, {
      color: COLORS.orange,
      size: 8,
      weight: 700
    });
  }

  // Topic 3: numerical comparison of equal-tail and shortest intervals.
  const shortestCache = new Map();
  function findShortestTailShare(df, alpha) {
    const key = `${df}:${alpha}`;
    if (shortestCache.has(key)) return shortestCache.get(key);
    let best = { share: 0.5, inverseWidth: Infinity, lowerQuantile: 0, upperQuantile: 0 };
    for (let i = 5; i <= 995; i += 1) {
      const share = i / 1000;
      const lowerProbability = alpha * share;
      const lowerQuantile = chiSquareQuantile(lowerProbability, df);
      const upperQuantile = chiSquareQuantile(1 - alpha + lowerProbability, df);
      const inverseWidth = 1 / lowerQuantile - 1 / upperQuantile;
      if (inverseWidth < best.inverseWidth) {
        best = { share, inverseWidth, lowerQuantile, upperQuantile };
      }
    }
    shortestCache.set(key, best);
    return best;
  }

  function updateShortestLab(model = calculateDataModel()) {
    const slider = $("#tailShare");
    if (!slider) return;
    const alpha = 1 - dataState.confidence;
    const share = Number(slider.value) / 100;
    const lowerProbability = alpha * share;
    const upperProbability = alpha * (1 - share);
    const lowerQuantile = chiSquareQuantile(lowerProbability, model.df);
    const upperQuantile = chiSquareQuantile(1 - upperProbability, model.df);
    const varianceLow = model.sumSquares / upperQuantile;
    const varianceHigh = model.sumSquares / lowerQuantile;
    const width = varianceHigh - varianceLow;
    const equalLower = chiSquareQuantile(alpha / 2, model.df);
    const equalUpper = chiSquareQuantile(1 - alpha / 2, model.df);
    const equalWidth = model.sumSquares / equalLower - model.sumSquares / equalUpper;
    const best = findShortestTailShare(model.df, alpha);
    const bestWidth = model.sumSquares / best.lowerQuantile - model.sumSquares / best.upperQuantile;

    $("#tailShareValue").textContent = percent(share, 0);
    $("#leftTailValue").textContent = percent(lowerProbability, 2);
    $("#rightTailValue").textContent = percent(upperProbability, 2);
    $("#tailVarCI").textContent = `[${varianceLow.toFixed(3)}, ${varianceHigh.toFixed(3)}]`;
    $("#tailWidth").textContent = width.toFixed(4);
    $("#equalTailWidth").textContent = equalWidth.toFixed(4);
    const badge = $("#shortestBadge");
    const difference = ((width - bestWidth) / bestWidth) * 100;
    if (difference < 0.4) {
      badge.textContent = `接近数值最短方案（节省 ${Math.max(0, difference).toFixed(1)}%）`;
      badge.classList.remove("changed");
    } else {
      badge.textContent = `比最短方案宽 ${difference.toFixed(1)}%`;
      badge.classList.add("changed");
    }
    drawTailChiSquare(model, lowerQuantile, upperQuantile, equalLower, equalUpper);
  }

  function drawTailChiSquare(model, lowerQuantile, upperQuantile, equalLower, equalUpper) {
    const canvas = $("#tailChiCanvas");
    const { ctx, width, height } = fitCanvas(canvas);
    const margin = { left: 40, right: 22, top: 28, bottom: 38 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const xMax = Math.max(chiSquareQuantile(0.997, model.df), upperQuantile * 1.2);
    const maxDensity = chiSquareDensity(model.df - 2, model.df);
    const xPixel = (x) => margin.left + (x / xMax) * plotWidth;
    const yPixel = (density) => margin.top + plotHeight - (density / maxDensity) * plotHeight * 0.8;

    for (let i = 0; i <= 5; i += 1) {
      const x = (xMax * i) / 5;
      line(ctx, xPixel(x), margin.top, xPixel(x), margin.top + plotHeight, COLORS.grid);
      label(ctx, x.toFixed(0), xPixel(x), height - 18, { align: "center", size: 8 });
    }
    ctx.fillStyle = "rgba(32,185,173,0.23)";
    ctx.fillRect(xPixel(lowerQuantile), margin.top, xPixel(upperQuantile) - xPixel(lowerQuantile), plotHeight);

    ctx.beginPath();
    for (let i = 0; i <= 260; i += 1) {
      const x = (xMax * i) / 260;
      const y = yPixel(chiSquareDensity(x, model.df));
      if (i === 0) ctx.moveTo(xPixel(x), y);
      else ctx.lineTo(xPixel(x), y);
    }
    ctx.strokeStyle = COLORS.blue;
    ctx.lineWidth = 2.2;
    ctx.stroke();

    line(ctx, xPixel(lowerQuantile), margin.top, xPixel(lowerQuantile), margin.top + plotHeight, COLORS.cyan, 1.5);
    line(ctx, xPixel(upperQuantile), margin.top, xPixel(upperQuantile), margin.top + plotHeight, COLORS.cyan, 1.5);
    line(ctx, xPixel(equalLower), margin.top, xPixel(equalLower), margin.top + plotHeight, COLORS.orange, 1.1, [4, 4]);
    line(ctx, xPixel(equalUpper), margin.top, xPixel(equalUpper), margin.top + plotHeight, COLORS.orange, 1.1, [4, 4]);
    label(ctx, "青色：当前区间 / 橙色虚线：等尾区间", margin.left, 15, {
      color: COLORS.soft,
      size: 8
    });
    label(ctx, `qL = ${lowerQuantile.toFixed(2)}`, xPixel(lowerQuantile), margin.top + plotHeight + 14, {
      color: COLORS.cyan,
      size: 8,
      align: "center"
    });
    label(ctx, `qU = ${upperQuantile.toFixed(2)}`, xPixel(upperQuantile), margin.top + plotHeight + 14, {
      color: COLORS.cyan,
      size: 8,
      align: "center"
    });
  }

  // Topic 3: approximate sample size for a target relative precision.
  const sampleState = { precision: 0.2 };

  function updateSampleSizeLab() {
    const precision = Number($("#precisionTarget").value) / 100;
    sampleState.precision = precision;
    const z = inverseNormalCdf(0.975);
    const requiredDf = 2 * (z / precision) ** 2;
    const knownN = Math.ceil(requiredDf);
    const unknownN = Math.ceil(requiredDf + 1);
    $("#precisionValue").textContent = `±${(precision * 100).toFixed(0)}%`;
    $("#sampleKnown").textContent = `n ≈ ${knownN}`;
    $("#sampleUnknown").textContent = `n ≈ ${unknownN}`;
    drawSampleSizeChart(knownN, precision, z);
  }

  function drawSampleSizeChart(requiredN, precision, z) {
    const canvas = $("#sampleSizeCanvas");
    const { ctx, width, height } = fitCanvas(canvas);
    const margin = { left: 48, right: 28, top: 28, bottom: 42 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const maxN = Math.max(500, Math.ceil(requiredN * 1.65 / 100) * 100);
    const yMax = Math.max(0.45, z * Math.sqrt(2 / 20));
    const xPixel = (n) => margin.left + (n / maxN) * plotWidth;
    const yPixel = (error) => margin.top + (1 - error / yMax) * plotHeight;

    for (let i = 0; i <= 5; i += 1) {
      const n = (maxN * i) / 5;
      line(ctx, xPixel(n), margin.top, xPixel(n), margin.top + plotHeight, COLORS.grid);
      label(ctx, Math.round(n).toLocaleString("zh-CN"), xPixel(n), height - 19, {
        align: "center",
        size: 8
      });
    }
    for (let i = 0; i <= 4; i += 1) {
      const error = (yMax * i) / 4;
      line(ctx, margin.left, yPixel(error), margin.left + plotWidth, yPixel(error), COLORS.grid);
      label(ctx, `${(error * 100).toFixed(0)}%`, margin.left - 8, yPixel(error) + 3, {
        align: "right",
        size: 8
      });
    }

    ctx.beginPath();
    for (let n = 20; n <= maxN; n += 2) {
      const error = z * Math.sqrt(2 / n);
      if (n === 20) ctx.moveTo(xPixel(n), yPixel(error));
      else ctx.lineTo(xPixel(n), yPixel(error));
    }
    ctx.strokeStyle = COLORS.blue;
    ctx.lineWidth = 2.5;
    ctx.stroke();

    line(ctx, margin.left, yPixel(precision), margin.left + plotWidth, yPixel(precision), COLORS.orange, 1.4, [5, 4]);
    line(ctx, xPixel(requiredN), margin.top, xPixel(requiredN), margin.top + plotHeight, COLORS.cyan, 1.5, [5, 4]);
    dot(ctx, xPixel(requiredN), yPixel(precision), 4.5, COLORS.cyan, COLORS.white, 2);
    label(ctx, `目标 ${percent(precision, 0)}`, margin.left + plotWidth, yPixel(precision) - 6, {
      color: COLORS.orange,
      size: 8,
      align: "right"
    });
    label(ctx, `n ≈ ${requiredN}`, xPixel(requiredN), margin.top - 8, {
      color: COLORS.cyan,
      size: 9,
      align: "center",
      weight: 700
    });
    label(ctx, "样本量 n", margin.left + plotWidth, height - 5, {
      size: 8,
      align: "right"
    });
    label(ctx, "95% 相对误差", margin.left, 15, { size: 8 });
  }

  function populateDataStrip() {
    const strip = $("#dataStrip");
    if (!strip) return;
    strip.innerHTML = "";
    const min = Math.min(...partData);
    const max = Math.max(...partData);
    const span = max - min || 1;
    partData.forEach((value) => {
      const point = document.createElement("span");
      point.className = "data-dot";
      point.style.left = `${((value - min) / span) * 92 + 4}%`;
      point.title = value.toFixed(2);
      strip.appendChild(point);
    });
    const mean = partData.reduce((sum, value) => sum + value, 0) / partData.length;
    const meanLine = document.createElement("span");
    meanLine.className = "mean-line";
    meanLine.style.left = `${((mean - min) / span) * 92 + 4}%`;
    meanLine.title = `样本均值 ${mean.toFixed(3)}`;
    strip.appendChild(meanLine);
  }

  // Presentation mode.
  const presentation = {
    active: false,
    index: 0,
    steps: []
  };

  function updatePresentationControls() {
    $("#presentCurrent").textContent = String(presentation.index + 1);
    $("#presentTotal").textContent = String(presentation.steps.length);
    $("#presentPrev").disabled = presentation.index === 0;
    $("#presentNext").disabled = presentation.index === presentation.steps.length - 1;
  }

  function focusPresentationStep(index, shouldScroll = true) {
    const bounded = clamp(index, 0, presentation.steps.length - 1);
    presentation.steps.forEach((step) => step.classList.remove("present-focus"));
    const target = presentation.steps[bounded];
    target.classList.add("present-focus");
    presentation.index = bounded;
    updatePresentationControls();
    if (shouldScroll) {
      target.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function startPresentation() {
    presentation.active = true;
    presentation.steps = $$("[data-present-step]");
    document.body.classList.add("presentation-mode");
    $("#presentBtn").textContent = "演示中";
    $("#presentControls").setAttribute("aria-hidden", "false");
    focusPresentationStep(0);
    if (document.documentElement.requestFullscreen) {
      document.documentElement.requestFullscreen().catch(() => {});
    }
  }

  function stopPresentation() {
    presentation.active = false;
    document.body.classList.remove("presentation-mode");
    presentation.steps.forEach((step) => step.classList.remove("present-focus"));
    $("#presentBtn").innerHTML = '<span class="present-icon" aria-hidden="true"></span>演示模式';
    $("#presentControls").setAttribute("aria-hidden", "true");
    if (document.fullscreenElement && document.exitFullscreen) {
      document.exitFullscreen().catch(() => {});
    }
  }

  function bindEvents() {
    $$("[data-scroll]").forEach((link) => {
      link.addEventListener("click", (event) => {
        event.preventDefault();
        const target = document.getElementById(link.dataset.scroll);
        if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });

    $("#curveSelect").addEventListener("change", () => syncMCInputs("curve"));
    $("#mcA").addEventListener("input", () => syncMCInputs("a"));
    $("#mcB").addEventListener("input", () => syncMCInputs("b"));
    $("#mcN").addEventListener("input", () => resetMonteCarlo());
    $("#mcRun").addEventListener("click", runMonteCarlo);
    $("#mcReset").addEventListener("click", () => resetMonteCarlo());

    $("#reliabilityLower").addEventListener("input", () => {
      if (Number($("#reliabilityLower").value) >= Number($("#reliabilityUpper").value)) {
        $("#reliabilityUpper").value = String(Math.min(12, Number($("#reliabilityLower").value) + 0.1));
      }
      runReliabilitySimulation();
    });
    $("#reliabilityUpper").addEventListener("input", () => {
      if (Number($("#reliabilityUpper").value) <= Number($("#reliabilityLower").value)) {
        $("#reliabilityLower").value = String(Math.max(0.5, Number($("#reliabilityUpper").value) - 0.1));
      }
      runReliabilitySimulation();
    });
    $("#reliabilityN").addEventListener("change", runReliabilitySimulation);
    $("#reliabilityRun").addEventListener("click", runReliabilitySimulation);

    $("#coverageRun").addEventListener("click", runCoverageSimulation);
    $("#coverageN").addEventListener("change", runCoverageSimulation);
    $("#coverageConfidence").addEventListener("change", runCoverageSimulation);

    $("#modeKnown").addEventListener("click", () => {
      dataState.mode = "known";
      $("#modeKnown").classList.add("active");
      $("#modeUnknown").classList.remove("active");
      updateDataLab();
    });
    $("#modeUnknown").addEventListener("click", () => {
      dataState.mode = "unknown";
      $("#modeUnknown").classList.add("active");
      $("#modeKnown").classList.remove("active");
      updateDataLab();
    });

    $("#tailShare").addEventListener("input", () => updateShortestLab());
    $("#shortestReset").addEventListener("click", () => {
      $("#tailShare").value = "50";
      updateShortestLab();
    });
    $("#shortestFind").addEventListener("click", () => {
      const model = calculateDataModel();
      const best = findShortestTailShare(model.df, 1 - dataState.confidence);
      $("#tailShare").value = String(Math.round(best.share * 100));
      updateShortestLab(model);
    });
    $("#precisionTarget").addEventListener("input", updateSampleSizeLab);

    $("#presentBtn").addEventListener("click", () => {
      if (presentation.active) stopPresentation();
      else startPresentation();
    });
    $("#presentPrev").addEventListener("click", () => focusPresentationStep(presentation.index - 1));
    $("#presentNext").addEventListener("click", () => focusPresentationStep(presentation.index + 1));
    $("#presentExit").addEventListener("click", stopPresentation);
    document.addEventListener("keydown", (event) => {
      if (!presentation.active) return;
      if (event.key === "ArrowRight" || event.key === "PageDown") {
        event.preventDefault();
        focusPresentationStep(presentation.index + 1);
      } else if (event.key === "ArrowLeft" || event.key === "PageUp") {
        event.preventDefault();
        focusPresentationStep(presentation.index - 1);
      } else if (event.key === "Escape") {
        stopPresentation();
      }
    });
  }

  function renderAll() {
    drawMCCanvas();
    drawMCConvergence();
    drawReliabilityCanvas();
    drawCoverageCanvas();
    drawDataChiSquare(calculateDataModel());
    updateShortestLab();
    drawSampleSizeChart(
      Math.ceil(2 * (inverseNormalCdf(0.975) / sampleState.precision) ** 2),
      sampleState.precision,
      inverseNormalCdf(0.975)
    );
  }

  function initialize() {
    populateDataStrip();
    bindEvents();
    updateMCMetrics();
    drawMCCanvas();
    drawMCConvergence();
    runReliabilitySimulation();
    runCoverageSimulation();
    updateDataLab();
    updateSampleSizeLab();

    let resizeTimer;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(renderAll, 120);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initialize);
  } else {
    initialize();
  }
})();
