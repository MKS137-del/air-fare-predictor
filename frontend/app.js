/**
 * Book Now vs. Wait Advisor — Connected to Bachu FastAPI + Random Forest ML Model
 * Pure HTML5 / CSS3 / Vanilla ES6+ JavaScript (Zero external libraries)
 */

function resolveApiBaseUrl() {
  const params = new URLSearchParams(window.location.search);
  const queryApi = params.get("api");
  if (queryApi) {
    const clean = queryApi.replace(/\/+$/, "");
    try {
      sessionStorage.setItem("airfare_custom_api_base", clean);
    } catch {
      // ignore storage errors
    }
    return clean;
  }

  try {
    const savedApi = sessionStorage.getItem("airfare_custom_api_base");
    if (savedApi) return savedApi;
  } catch {
    // ignore storage errors
  }

  const { protocol, origin, port } = window.location;
  if (protocol.startsWith("http") && port !== "5500") {
    return origin;
  }
  return "http://127.0.0.1:8000";
}

const API_BASE_URL = resolveApiBaseUrl();

const CONFIG = {
  API_BASE_URL,
  API_URL: `${API_BASE_URL}/predict`,
  REQUEST_TIMEOUT_MS: 8000,
  STORAGE_KEY: "airfare_advisor_last_prediction_v1",
};

// Exact city sets supported by Bachu/indian_flights.csv & rf_airfare_model.pkl
const SOURCE_CITIES = [
  { city: "Hyderabad", iata: "HYD", label: "Hyderabad (HYD)" },
  { city: "Delhi", iata: "DEL", label: "Delhi (DEL)" },
  { city: "Mumbai", iata: "BOM", label: "Mumbai (BOM)" },
  { city: "Bengaluru", iata: "BLR", label: "Bengaluru (BLR)" },
  { city: "Chennai", iata: "MAA", label: "Chennai (MAA)" },
  { city: "Kolkata", iata: "CCU", label: "Kolkata (CCU)" },
  { city: "Cochin", iata: "COK", label: "Cochin (COK)" },
];

const DEST_CITIES = [
  { city: "Delhi", iata: "DEL", label: "Delhi (DEL)" },
  { city: "Mumbai", iata: "BOM", label: "Mumbai (BOM)" },
  { city: "Bengaluru", iata: "BLR", label: "Bengaluru (BLR)" },
  { city: "Hyderabad", iata: "HYD", label: "Hyderabad (HYD)" },
  { city: "Ahmedabad", iata: "AMD", label: "Ahmedabad (AMD)" },
  { city: "Goa", iata: "GOI", label: "Goa (GOI)" },
  { city: "Cochin", iata: "COK", label: "Cochin (COK)" },
];

const ALL_CITIES = [...SOURCE_CITIES, ...DEST_CITIES];

const INR_FORMATTER = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 0,
});

/* Shared Formatters & Date Helpers
   ========================================================================== */
function getCityMeta(cityName) {
  return (
    ALL_CITIES.find((c) => c.city === cityName) || {
      city: cityName,
      iata: cityName.slice(0, 3).toUpperCase(),
    }
  );
}

function formatINR(value) {
  return INR_FORMATTER.format(Math.round(value));
}

function toIsoDateString(date) {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, "0");
  const d = String(date.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

function computeDaysLeft(travelDateStr) {
  const [year, month, day] = travelDateStr.split("-").map(Number);
  const flightDate = new Date(year, month - 1, day);
  const now = new Date();
  const todayMidnight = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const rawDaysLeft = Math.round((flightDate.getTime() - todayMidnight.getTime()) / (1000 * 60 * 60 * 24));
  return {
    flightDate,
    rawDaysLeft,
    daysLeft: Math.max(1, Math.min(90, rawDaysLeft)),
  };
}

function setStatusIndicator(stateClass, text) {
  const dot = document.getElementById("api-status-dot");
  const label = document.getElementById("api-status-text");
  if (dot) dot.className = `status-dot ${stateClass}`;
  if (label) label.textContent = text;
}

async function checkApiHealth() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 3000);
  const hostLabel = CONFIG.API_BASE_URL.replace(/^https?:\/\//, "");
  try {
    const res = await fetch(`${CONFIG.API_BASE_URL}/health`, {
      headers: { "ngrok-skip-browser-warning": "true" },
      signal: controller.signal,
    });
    if (res.ok) {
      setStatusIndicator("is-online", `ML MODEL ONLINE · ${hostLabel}`);
      return true;
    }
    setStatusIndicator("is-offline", `API ERROR ${res.status}`);
    return false;
  } catch {
    setStatusIndicator("is-offline", `API OFFLINE · ${hostLabel}`);
    return false;
  } finally {
    clearTimeout(timer);
  }
}

/* FastAPI Client (3-Window Parallel ML Inference)
   ========================================================================== */
async function postPredict(payload) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), CONFIG.REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(CONFIG.API_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "ngrok-skip-browser-warning": "true",
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (!response.ok) {
      let detail = `HTTP ${response.status} ${response.statusText}`;
      try {
        const errBody = await response.json();
        if (errBody && errBody.detail) detail = errBody.detail;
      } catch {
        // ignore JSON parse failure on error body
      }
      throw new Error(detail);
    }

    return await response.json();
  } finally {
    clearTimeout(timeoutId);
  }
}

async function fetchThreeWindowPredictions(input) {
  const { daysLeft } = computeDaysLeft(input.travel_date);
  const waitDaysLeft = Math.max(1, daysLeft - 7);
  const earlierDaysLeft = Math.min(90, daysLeft + 7);

  const basePayload = {
    travel_date: input.travel_date,
    source: input.source,
    destination: input.destination,
    cabin_class: input.cabin_class,
    departure_time: input.departure_time,
    total_stops: input.total_stops,
  };

  const todayPayload = { ...basePayload, days_left: daysLeft };
  const waitPayload = { ...basePayload, days_left: waitDaysLeft };
  const earlierPayload = { ...basePayload, days_left: earlierDaysLeft };

  const [todayRes, waitRes, earlierRes] = await Promise.all([
    postPredict(todayPayload),
    postPredict(waitPayload),
    postPredict(earlierPayload),
  ]);

  return {
    input,
    windows: {
      daysLeft,
      waitDaysLeft,
      earlierDaysLeft,
    },
    requests: {
      book_today: todayPayload,
      wait_7_days: waitPayload,
      earlier_7_days: earlierPayload,
    },
    responses: {
      book_today: todayRes,
      wait_7_days: waitRes,
      earlier_7_days: earlierRes,
    },
  };
}

/* Semi-Circular Gauge Renderer (Pure HTML5 <canvas>)
   ========================================================================== */
class SemiCircularGauge {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.currentPos = 0.5;
    this.targetPos = 0.5;
    this.activeZone = "IDLE";
    this.animFrameId = null;

    this.resize();
    window.addEventListener("resize", () => this.resize());
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    const width = Math.max(300, rect.width || 470);
    const height = Math.round(width * 0.54);

    this.canvas.width = width * dpr;
    this.canvas.height = height * dpr;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.logicalWidth = width;
    this.logicalHeight = height;
    this.draw(this.currentPos);
  }

  setTarget(position, zone) {
    this.targetPos = Math.max(0.03, Math.min(0.97, position));
    this.activeZone = zone;

    if (this.animFrameId) cancelAnimationFrame(this.animFrameId);

    const startPos = this.currentPos;
    const delta = this.targetPos - startPos;
    const duration = 680;
    const startTime = performance.now();

    const step = (now) => {
      const elapsed = Math.min(1, (now - startTime) / duration);
      const eased = 1 - Math.pow(1 - elapsed, 3);
      this.currentPos = startPos + delta * eased;
      this.draw(this.currentPos);

      if (elapsed < 1) {
        this.animFrameId = requestAnimationFrame(step);
      } else {
        this.animFrameId = null;
      }
    };

    this.animFrameId = requestAnimationFrame(step);
  }

  draw(pos) {
    const ctx = this.ctx;
    const w = this.logicalWidth;
    const h = this.logicalHeight;
    if (!ctx || !w || !h) return;

    ctx.clearRect(0, 0, w, h);

    const cx = w / 2;
    const cy = h - 22;
    const radius = Math.min(w * 0.39, h - 42);
    const arcWidth = Math.max(20, radius * 0.19);

    ctx.beginPath();
    ctx.arc(cx, cy, radius, Math.PI, Math.PI * 2);
    ctx.strokeStyle = "#e6e3da";
    ctx.lineWidth = arcWidth + 6;
    ctx.lineCap = "butt";
    ctx.stroke();

    const gap = 0.025;
    const zones = [
      {
        start: Math.PI,
        end: Math.PI * 1.333 - gap,
        color: "#1ca36e",
        active: this.activeZone === "WAIT",
      },
      {
        start: Math.PI * 1.333 + gap,
        end: Math.PI * 1.667 - gap,
        color: "#2e6fd8",
        active: this.activeZone === "SWEET_SPOT",
      },
      {
        start: Math.PI * 1.667 + gap,
        end: Math.PI * 2,
        color: "#e04f44",
        active: this.activeZone === "BOOK_NOW",
      },
    ];

    zones.forEach((z) => {
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, radius, z.start, z.end);
      ctx.strokeStyle = z.color;
      ctx.lineWidth = z.active ? arcWidth + 4 : arcWidth;
      ctx.globalAlpha = this.activeZone === "IDLE" || z.active ? 1 : 0.36;
      ctx.lineCap = "butt";
      ctx.stroke();
      ctx.restore();
    });

    const innerR = radius - arcWidth / 2 - 8;
    for (let i = 0; i <= 12; i++) {
      const angle = Math.PI + (i / 12) * Math.PI;
      const isMajor = i % 4 === 0;
      const tickLen = isMajor ? 8 : 4;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(angle) * innerR, cy + Math.sin(angle) * innerR);
      ctx.lineTo(
        cx + Math.cos(angle) * (innerR - tickLen),
        cy + Math.sin(angle) * (innerR - tickLen)
      );
      ctx.strokeStyle = isMajor ? "#5c5b55" : "#b5b2a8";
      ctx.lineWidth = isMajor ? 2 : 1.25;
      ctx.stroke();
    }

    ctx.font = `700 ${Math.max(10, Math.round(radius * 0.082))}px "Cascadia Mono", "Consolas", monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    const labelRadius = radius + arcWidth / 2 + 18;
    [
      { angle: Math.PI * 1.15, text: "WAIT", color: "#12784f" },
      { angle: Math.PI * 1.5, text: "SWEET SPOT", color: "#1f55ad" },
      { angle: Math.PI * 1.85, text: "BOOK NOW", color: "#b72d23" },
    ].forEach((lc) => {
      ctx.fillStyle = lc.color;
      ctx.fillText(
        lc.text,
        cx + Math.cos(lc.angle) * labelRadius,
        cy + Math.sin(lc.angle) * labelRadius
      );
    });

    const needleAngle = Math.PI + pos * Math.PI;
    const needleLen = radius - 4;
    const tailLen = 14;

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(needleAngle);
    ctx.beginPath();
    ctx.moveTo(-tailLen, -3.5);
    ctx.lineTo(needleLen, 0);
    ctx.lineTo(-tailLen, 3.5);
    ctx.closePath();
    ctx.fillStyle = "#1b1b19";
    ctx.shadowColor = "rgba(0, 0, 0, 0.22)";
    ctx.shadowBlur = 8;
    ctx.shadowOffsetY = 3;
    ctx.fill();
    ctx.restore();

    ctx.beginPath();
    ctx.arc(cx, cy, 11, 0, Math.PI * 2);
    ctx.fillStyle = "#1b1b19";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(cx, cy, 5, 0, Math.PI * 2);
    ctx.fillStyle = "#f4bd50";
    ctx.fill();
  }
}

/* Recommendation Engine
   ========================================================================== */
function evaluateRecommendation(todayPrice, waitPrice, earlierPrice, daysLeft) {
  const waitDiff = waitPrice - todayPrice;
  const waitPct = (waitDiff / todayPrice) * 100;
  const inSweetSpot = daysLeft >= 15 && daysLeft <= 45;
  const isCriticalWindow = daysLeft <= 7;

  let zone = "SWEET_SPOT";
  let badgeLabel = "SWEET SPOT / FAIR";
  let headline = "";
  let explanation = "";
  let deltaPillText = "";
  let gaugePos = 0.5;

  if (daysLeft < 15 || waitPct > 3) {
    zone = "BOOK_NOW";
    badgeLabel = isCriticalWindow ? "BOOK NOW · URGENT" : "BOOK NOW";

    if (daysLeft < 15 && waitDiff <= 0) {
      headline = "Book Today — Inside the <15-Day Surge Window";
      deltaPillText = `High volatility · ${daysLeft}d to departure`;
      explanation = `With only ${daysLeft} day${daysLeft === 1 ? "" : "s"} left, Indian domestic fares sit in the last-minute surge zone. Waiting risks sharp price jumps as seat buckets close.`;
      gaugePos = isCriticalWindow ? 0.92 : 0.8;
    } else {
      const riskAmount = Math.max(0, Math.round(waitDiff));
      headline = `Book Now — Save ${formatINR(riskAmount)} Before Fares Rise`;
      deltaPillText = `Wait risk: +${formatINR(riskAmount)} (+${waitPct.toFixed(1)}%)`;
      explanation =
        daysLeft < 15
          ? `Only ${daysLeft} days remain until departure and waiting 7 days is predicted to raise the fare by ${formatINR(riskAmount)} (${waitPct.toFixed(1)}%).`
          : `The ML model predicts waiting 7 days pushes the fare up by ${formatINR(riskAmount)} (${waitPct.toFixed(1)}%).`;
      gaugePos = Math.min(0.95, 0.68 + Math.min(0.27, Math.max(0.05, waitPct / 40)));
    }
  } else if (waitPct < -3) {
    zone = "WAIT";
    badgeLabel = "WAIT 7 DAYS";
    const savings = Math.round(Math.abs(waitDiff));
    headline = `Wait — Projected Drop of ${formatINR(savings)} (${Math.abs(waitPct).toFixed(1)}%)`;
    deltaPillText = `Potential savings: ${formatINR(savings)} if you wait`;
    explanation =
      daysLeft > 45
        ? `At ${daysLeft} days out, you are ahead of India's 15–45 day sweet spot. Waiting 7 days moves into cheaper inventory and saves ~${formatINR(savings)}.`
        : `The ML model projects waiting 7 days lowers the fare by ${formatINR(savings)} (${Math.abs(waitPct).toFixed(1)}%) within the 15–45 day window.`;
    gaugePos = Math.max(0.05, 0.32 - Math.min(0.27, Math.abs(waitPct) / 40));
  } else {
    zone = "SWEET_SPOT";
    badgeLabel = inSweetSpot ? "SWEET SPOT · FAIR" : "FAIR WINDOW";
    const absDiff = Math.round(Math.abs(waitDiff));
    const signLabel = waitDiff >= 0 ? `+${formatINR(absDiff)}` : `−${formatINR(absDiff)}`;
    headline = inSweetSpot
      ? "Inside the 15–45 Day Sweet Spot — Fair Fare to Book"
      : "Stable Pricing — Minimal 7-Day Variance (±3%)";
    deltaPillText = `7-day variance: ${signLabel} (${waitPct >= 0 ? "+" : ""}${waitPct.toFixed(1)}%)`;
    explanation = `The 7-day shift is within ±3% (${signLabel}). ${
      inSweetSpot
        ? `At ${daysLeft} days out, you sit inside India's 15–45 day domestic sweet spot — safe to book today.`
        : `Fares are steady across this window; book now if preferred flight timings matter.`
    }`;
    gaugePos = 0.5 + (waitPct / 3) * 0.13;
  }

  return {
    zone,
    badgeLabel,
    headline,
    explanation,
    deltaPillText,
    gaugePos,
    waitDiff,
    waitPct,
    earlierDiff: earlierPrice - todayPrice,
  };
}

/* Page 1: Input Dashboard Controller (index.html)
   ========================================================================== */
function initDashboardPage() {
  const form = document.getElementById("flight-form");
  const sourceSelect = document.getElementById("source-select");
  const destSelect = document.getElementById("dest-select");
  const sourceIata = document.getElementById("source-iata");
  const destIata = document.getElementById("dest-iata");
  const swapBtn = document.getElementById("swap-route-btn");
  const routeError = document.getElementById("route-error");
  const flightDateInput = document.getElementById("flight-date");
  const dateReadable = document.getElementById("date-readable");
  const leadTimePill = document.getElementById("lead-time-pill");
  const cabinSelect = document.getElementById("cabin-select");
  const stopsSelect = document.getElementById("stops-select");
  const departureTimeSelect = document.getElementById("departure-time-select");
  const airlineSelect = document.getElementById("airline-select");
  const airlineHint = document.getElementById("airline-hint");
  const analyzeBtn = document.getElementById("analyze-btn");
  const analyzeBtnText = document.getElementById("analyze-btn-text");
  const apiAlert = document.getElementById("api-alert");
  const alertTitle = document.getElementById("alert-title");
  const alertMessage = document.getElementById("alert-message");
  const retryApiBtn = document.getElementById("retry-api-btn");

  // Populate Source & Destination from exact model city lists
  sourceSelect.innerHTML = SOURCE_CITIES.map(
    (c) => `<option value="${c.city}" ${c.city === "Hyderabad" ? "selected" : ""}>${c.label}</option>`
  ).join("");
  destSelect.innerHTML = DEST_CITIES.map(
    (c) => `<option value="${c.city}" ${c.city === "Delhi" ? "selected" : ""}>${c.label}</option>`
  ).join("");

  // Default travel_date = today + 25 days (or restore from URL/session if returning)
  const now = new Date();
  const minDate = new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1);
  const maxDate = new Date(now.getFullYear(), now.getMonth(), now.getDate() + 90);
  const defaultDate = new Date(now.getFullYear(), now.getMonth(), now.getDate() + 25);

  flightDateInput.min = toIsoDateString(minDate);
  flightDateInput.max = toIsoDateString(maxDate);
  flightDateInput.value = toIsoDateString(defaultDate);

  // Restore previous search inputs if returning from results.html
  try {
    const saved = sessionStorage.getItem(CONFIG.STORAGE_KEY);
    if (saved) {
      const parsed = JSON.parse(saved);
      if (parsed && parsed.input) {
        const inp = parsed.input;
        if (SOURCE_CITIES.some((c) => c.city === inp.source)) sourceSelect.value = inp.source;
        if (DEST_CITIES.some((c) => c.city === inp.destination)) destSelect.value = inp.destination;
        if (inp.travel_date) flightDateInput.value = inp.travel_date;
        if (inp.cabin_class) cabinSelect.value = inp.cabin_class;
        if (inp.total_stops) stopsSelect.value = inp.total_stops;
        if (inp.departure_time) departureTimeSelect.value = inp.departure_time;
        if (inp.preferred_airline) airlineSelect.value = inp.preferred_airline;
      }
    }
  } catch {
    // ignore storage errors
  }

  function syncAirlineOptionsForCabin() {
    const isBusiness = cabinSelect.value === "Business";
    const current = airlineSelect.value;
    const options = isBusiness
      ? [
          { value: "BEST_VALUE", label: "Best Value (Lowest Predicted Fare)" },
          { value: "Air India", label: "Air India" },
          { value: "Vistara", label: "Vistara" },
        ]
      : [
          { value: "BEST_VALUE", label: "Best Value (Lowest Predicted Fare)" },
          { value: "IndiGo", label: "IndiGo" },
          { value: "Akasa Air", label: "Akasa Air" },
          { value: "SpiceJet", label: "SpiceJet" },
          { value: "Air India", label: "Air India" },
          { value: "Vistara", label: "Vistara" },
        ];

    airlineSelect.innerHTML = options
      .map((o) => `<option value="${o.value}">${o.label}</option>`)
      .join("");
    airlineSelect.value = options.some((o) => o.value === current) ? current : "BEST_VALUE";
    airlineHint.textContent = isBusiness ? "2 Business carriers" : "All 5 carriers compared";
  }

  function syncDashboardUI() {
    const srcMeta = getCityMeta(sourceSelect.value);
    const dstMeta = getCityMeta(destSelect.value);
    sourceIata.textContent = srcMeta.iata;
    destIata.textContent = dstMeta.iata;

    const sameCity = srcMeta.city === dstMeta.city;
    routeError.hidden = !sameCity;
    routeError.textContent = sameCity ? "Origin and destination cities must be different." : "";

    if (flightDateInput.value) {
      const { flightDate, daysLeft } = computeDaysLeft(flightDateInput.value);
      dateReadable.textContent = flightDate.toLocaleDateString("en-IN", {
        weekday: "short",
        day: "2-digit",
        month: "short",
        year: "numeric",
      });
      leadTimePill.textContent = `${daysLeft} DAY${daysLeft === 1 ? "" : "S"} OUT`;
    }
  }

  async function handleAnalyzeSubmit() {
    if (sourceSelect.value === destSelect.value) {
      routeError.hidden = false;
      routeError.textContent = "Please choose two different cities before analyzing.";
      return;
    }

    apiAlert.hidden = true;
    analyzeBtn.disabled = true;
    analyzeBtnText.textContent = "PREDICTING VIA ML MODEL...";

    const input = {
      travel_date: flightDateInput.value,
      source: sourceSelect.value,
      destination: destSelect.value,
      cabin_class: cabinSelect.value,
      departure_time: departureTimeSelect.value,
      total_stops: stopsSelect.value,
      preferred_airline: airlineSelect.value,
    };

    try {
      const bundle = await fetchThreeWindowPredictions(input);
      sessionStorage.setItem(CONFIG.STORAGE_KEY, JSON.stringify(bundle));

      const params = new URLSearchParams(input);
      window.location.href = `./results.html?${params.toString()}`;
    } catch (err) {
      setStatusIndicator("is-offline", "API ERROR · 127.0.0.1:8000");
      const isTimeout = err.name === "AbortError";
      alertTitle.textContent = isTimeout
        ? `FastAPI Request Timed Out (${CONFIG.REQUEST_TIMEOUT_MS}ms)`
        : "FastAPI Backend Error";
      alertMessage.textContent = `${
        isTimeout ? "Timed out" : err.message
      } — Ensure Bachu FastAPI server is running at ${CONFIG.API_BASE_URL}.`;
      apiAlert.hidden = false;
      analyzeBtn.disabled = false;
      analyzeBtnText.textContent = "ANALYZE FARE";
    }
  }

  sourceSelect.addEventListener("change", syncDashboardUI);
  destSelect.addEventListener("change", syncDashboardUI);
  flightDateInput.addEventListener("change", syncDashboardUI);
  cabinSelect.addEventListener("change", syncAirlineOptionsForCabin);

  swapBtn.addEventListener("click", () => {
    const prevSrc = sourceSelect.value;
    const prevDst = destSelect.value;
    if (
      SOURCE_CITIES.some((c) => c.city === prevDst) &&
      DEST_CITIES.some((c) => c.city === prevSrc)
    ) {
      sourceSelect.value = prevDst;
      destSelect.value = prevSrc;
      syncDashboardUI();
    } else {
      routeError.hidden = false;
      routeError.textContent = `Swap unavailable: ${prevDst} or ${prevSrc} is only listed on one direction in the dataset.`;
    }
  });

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    handleAnalyzeSubmit();
  });

  retryApiBtn.addEventListener("click", () => handleAnalyzeSubmit());

  syncAirlineOptionsForCabin();
  syncDashboardUI();
  checkApiHealth();
}

/* Page 2: Prediction Results & Book Now vs. Wait Advisor (results.html)
   ========================================================================== */
function getOfferForFocus(apiResponse, preferredAirline) {
  const offers = (apiResponse && apiResponse.all_airline_offers) || [];
  if (offers.length === 0) return null;

  if (!preferredAirline || preferredAirline === "BEST_VALUE") {
    return offers[0];
  }
  return offers.find((o) => o.airline === preferredAirline) || offers[0];
}

function initResultsPage() {
  const els = {
    resultsAirlineSelect: document.getElementById("results-airline-select"),
    stripMeta: document.getElementById("strip-meta"),
    stripDate: document.getElementById("strip-date"),
    stripSrcCode: document.getElementById("strip-src-code"),
    stripSrcCity: document.getElementById("strip-src-city"),
    stripDstCode: document.getElementById("strip-dst-code"),
    stripDstCity: document.getElementById("strip-dst-city"),
    stripStopsPill: document.getElementById("strip-stops-pill"),
    apiAlert: document.getElementById("api-alert"),
    alertTitle: document.getElementById("alert-title"),
    alertMessage: document.getElementById("alert-message"),
    retryApiBtn: document.getElementById("retry-api-btn"),
    verdictStage: document.getElementById("verdict-stage"),
    verdictAirlineKicker: document.getElementById("verdict-airline-kicker"),
    verdictBadge: document.getElementById("verdict-badge"),
    gaugeCanvas: document.getElementById("fare-gauge"),
    gaugeTodayPrice: document.getElementById("gauge-today-price"),
    gaugeDeltaPill: document.getElementById("gauge-delta-pill"),
    verdictHeadline: document.getElementById("verdict-headline"),
    verdictExplanation: document.getElementById("verdict-explanation"),
    earlierDays: document.getElementById("earlier-days"),
    earlierPrice: document.getElementById("earlier-price"),
    earlierDelta: document.getElementById("earlier-delta"),
    todayDays: document.getElementById("today-days"),
    todayPrice: document.getElementById("today-price"),
    todayDelta: document.getElementById("today-delta"),
    cardWait: document.getElementById("card-wait"),
    waitTag: document.getElementById("wait-tag"),
    waitDays: document.getElementById("wait-days"),
    waitPrice: document.getElementById("wait-price"),
    waitDelta: document.getElementById("wait-delta"),
    sweetspotStatus: document.getElementById("sweetspot-status"),
    sweetspotMarker: document.getElementById("sweetspot-marker"),
    weekendPill: document.getElementById("weekend-pill"),
    offersGrid: document.getElementById("offers-grid"),
    payloadSummary: document.getElementById("payload-summary"),
    toggleInspectorBtn: document.getElementById("toggle-inspector-btn"),
    payloadInspector: document.getElementById("payload-inspector"),
  };

  const gauge = new SemiCircularGauge(els.gaugeCanvas);
  let activeBundle = null;

  function updateSweetSpotBar(daysLeft) {
    let pct = 0;
    if (daysLeft <= 15) {
      pct = (daysLeft / 15) * 20;
    } else if (daysLeft <= 45) {
      pct = 20 + ((daysLeft - 15) / 30) * 40;
    } else {
      pct = 60 + Math.min(38, ((daysLeft - 45) / 35) * 38);
    }
    els.sweetspotMarker.style.left = `${Math.max(2, Math.min(98, pct))}%`;

    let zoneDesc = "Sweet Spot (15–45d)";
    if (daysLeft <= 7) zoneDesc = "Critical Last-Minute (≤7d)";
    else if (daysLeft < 15) zoneDesc = "Surge Zone (<15d)";
    else if (daysLeft > 45) zoneDesc = "Early Window (>45d)";
    els.sweetspotStatus.textContent = `${daysLeft}d left · ${zoneDesc}`;
  }

  function renderBundle(bundle) {
    activeBundle = bundle;
    const { input, windows, requests, responses } = bundle;
    const focusKey = els.resultsAirlineSelect.value || input.preferred_airline || "BEST_VALUE";

    const todayOffer = getOfferForFocus(responses.book_today, focusKey);
    const waitOffer = getOfferForFocus(responses.wait_7_days, focusKey);
    const earlierOffer = getOfferForFocus(responses.earlier_7_days, focusKey);

    if (!todayOffer || !waitOffer || !earlierOffer) {
      throw new Error("Prediction response did not include airline offers.");
    }

    const todayPrice = todayOffer.predicted_fare_inr;
    const waitPrice = waitOffer.predicted_fare_inr;
    const earlierPrice = earlierOffer.predicted_fare_inr;
    const { daysLeft, waitDaysLeft, earlierDaysLeft } = windows;

    // Header & Boarding Strip
    const srcMeta = getCityMeta(input.source);
    const dstMeta = getCityMeta(input.destination);
    const summary = responses.book_today.flight_summary || {};

    els.stripSrcCode.textContent = srcMeta.iata;
    els.stripSrcCity.textContent = srcMeta.city;
    els.stripDstCode.textContent = dstMeta.iata;
    els.stripDstCity.textContent = dstMeta.city;
    els.stripStopsPill.textContent = input.total_stops.toUpperCase();
    els.stripMeta.textContent = `${todayOffer.airline.toUpperCase()} · ${input.cabin_class.toUpperCase()} · ${input.departure_time.toUpperCase()}`;

    const { flightDate } = computeDaysLeft(input.travel_date);
    els.stripDate.textContent = flightDate
      .toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" })
      .toUpperCase();

    els.weekendPill.textContent = summary.is_weekend_surge
      ? `${(summary.day_of_week || "WEEKEND").toUpperCase()} · SURGE DAY`
      : `${(summary.day_of_week || "WEEKDAY").toUpperCase()} · STANDARD`;
    els.weekendPill.className = `weekend-pill ${summary.is_weekend_surge ? "is-surge" : ""}`;

    // Populate Carrier Switcher options
    const offersToday = responses.book_today.all_airline_offers || [];
    els.resultsAirlineSelect.innerHTML = [
      `<option value="BEST_VALUE">Best Value (${offersToday[0]?.airline || "Lowest"})</option>`,
      ...offersToday.map(
        (o) => `<option value="${o.airline}">${o.airline} (${formatINR(o.predicted_fare_inr)})</option>`
      ),
    ].join("");
    els.resultsAirlineSelect.value =
      focusKey === "BEST_VALUE" || offersToday.some((o) => o.airline === focusKey)
        ? focusKey
        : "BEST_VALUE";

    // Verdict & Gauge
    const rec = evaluateRecommendation(todayPrice, waitPrice, earlierPrice, daysLeft);
    const zoneClass =
      rec.zone === "BOOK_NOW"
        ? "is-book-now"
        : rec.zone === "WAIT"
        ? "is-wait"
        : "is-sweet-spot";

    els.verdictAirlineKicker.textContent = `${todayOffer.airline.toUpperCase()} · ${todayOffer.carrier_type.toUpperCase()}`;
    els.verdictBadge.className = `verdict-badge ${zoneClass}`;
    els.verdictBadge.textContent = rec.badgeLabel;
    els.gaugeTodayPrice.textContent = formatINR(todayPrice);
    els.gaugeDeltaPill.className = `gauge-delta-pill ${zoneClass}`;
    els.gaugeDeltaPill.textContent = rec.deltaPillText;
    els.verdictHeadline.textContent = rec.headline;
    els.verdictExplanation.textContent = rec.explanation;

    gauge.setTarget(rec.gaugePos, rec.zone);
    updateSweetSpotBar(daysLeft);

    // 3-Card Comparison Strip
    els.earlierDays.textContent = `${earlierDaysLeft} days out`;
    els.earlierPrice.textContent = formatINR(earlierPrice);
    const earlierDiff = earlierPrice - todayPrice;
    els.earlierDelta.textContent = `${earlierDiff >= 0 ? "+" : "−"}${formatINR(Math.abs(earlierDiff))} vs. today`;
    els.earlierDelta.className = `window-delta ${earlierDiff > 0 ? "is-higher" : earlierDiff < 0 ? "is-lower" : ""}`;

    els.todayDays.textContent = `${daysLeft} day${daysLeft === 1 ? "" : "s"} out`;
    els.todayPrice.textContent = formatINR(todayPrice);
    els.todayDelta.textContent =
      daysLeft >= 15 && daysLeft <= 45
        ? "Inside 15–45d sweet spot"
        : daysLeft < 15
        ? "Last-minute window (<15d)"
        : "Early booking window (>45d)";

    const isWaitFlagged = daysLeft <= 7;
    els.cardWait.classList.toggle("is-flagged", isWaitFlagged);
    els.waitTag.className = `window-tag ${isWaitFlagged ? "window-tag-flag" : ""}`;
    els.waitTag.textContent = isWaitFlagged ? "FLAGGED ≤7D" : "SIMULATION";
    els.waitDays.textContent = isWaitFlagged ? `${waitDaysLeft}d out (clamped)` : `${waitDaysLeft} days out`;
    els.waitPrice.textContent = formatINR(waitPrice);

    const waitSign = rec.waitDiff >= 0 ? "+" : "−";
    const waitPctText = `${rec.waitPct >= 0 ? "+" : ""}${rec.waitPct.toFixed(1)}%`;
    els.waitDelta.textContent = isWaitFlagged
      ? `Too close to wait · ${waitSign}${formatINR(Math.abs(rec.waitDiff))} (${waitPctText})`
      : `${waitSign}${formatINR(Math.abs(rec.waitDiff))} (${waitPctText}) vs. today`;
    els.waitDelta.className = `window-delta ${rec.waitDiff > 0 ? "is-higher" : rec.waitDiff < 0 ? "is-lower" : ""}`;

    // Multi-Carrier Breakdown Cards (clickable to focus gauge!)
    const waitOffersMap = new Map(
      (responses.wait_7_days.all_airline_offers || []).map((o) => [o.airline, o.predicted_fare_inr])
    );

    els.offersGrid.innerHTML = offersToday
      .map((o) => {
        const wPrice = waitOffersMap.get(o.airline) ?? o.predicted_fare_inr;
        const diff = wPrice - o.predicted_fare_inr;
        const diffLabel =
          Math.abs(diff) < 1
            ? "Flat over 7d"
            : `${diff > 0 ? "+" : "−"}${formatINR(Math.abs(diff))} in 7d`;
        const isSelected = o.airline === todayOffer.airline;

        return `
          <button type="button" class="offer-tile ${isSelected ? "is-selected" : ""}" data-airline="${o.airline}">
            <div class="offer-tile-top">
              <span class="offer-rank ${o.rank === 1 ? "is-best" : ""}">${o.rank === 1 ? "#1 BEST" : `#${o.rank}`}</span>
              <span class="offer-tier">${o.carrier_type === "Low-Cost Carrier" ? "LCC" : "FSC"}</span>
            </div>
            <p class="offer-airline">${o.airline}</p>
            <p class="offer-price">${formatINR(o.predicted_fare_inr)}</p>
            <p class="offer-wait-note">${diffLabel}</p>
          </button>
        `;
      })
      .join("");

    els.offersGrid.querySelectorAll(".offer-tile").forEach((tile) => {
      tile.addEventListener("click", () => {
        const chosen = tile.getAttribute("data-airline");
        els.resultsAirlineSelect.value = chosen;
        activeBundle.input.preferred_airline = chosen;
        renderBundle(activeBundle);
      });
    });

    // Payload Inspector
    els.payloadSummary.textContent = `POST ${CONFIG.API_URL} · ${daysLeft}d / ${waitDaysLeft}d / ${earlierDaysLeft}d`;
    els.payloadInspector.textContent = JSON.stringify({ requests, responses }, null, 2);
    setStatusIndicator("is-online", "ML MODEL CONNECTED");
  }

  async function loadResults() {
    els.apiAlert.hidden = true;
    const params = new URLSearchParams(window.location.search);
    const hasQuery = params.has("source") && params.has("destination") && params.has("travel_date");

    // 1. Try sessionStorage if it matches the URL params (avoids duplicate network calls right after redirect)
    try {
      const savedRaw = sessionStorage.getItem(CONFIG.STORAGE_KEY);
      if (savedRaw) {
        const saved = JSON.parse(savedRaw);
        if (
          saved &&
          saved.responses &&
          (!hasQuery ||
            (saved.input.source === params.get("source") &&
              saved.input.destination === params.get("destination") &&
              saved.input.travel_date === params.get("travel_date") &&
              saved.input.cabin_class === params.get("cabin_class") &&
              saved.input.departure_time === params.get("departure_time") &&
              saved.input.total_stops === params.get("total_stops")))
        ) {
          if (hasQuery && params.get("preferred_airline")) {
            saved.input.preferred_airline = params.get("preferred_airline");
          }
          els.resultsAirlineSelect.value = saved.input.preferred_airline || "BEST_VALUE";
          renderBundle(saved);
          return;
        }
      }
    } catch {
      // fall through to live query
    }

    // 2. Otherwise fetch live from FastAPI using URL query parameters (or redirect back if none)
    if (!hasQuery) {
      window.location.replace("./index.html");
      return;
    }

    const input = {
      travel_date: params.get("travel_date"),
      source: params.get("source"),
      destination: params.get("destination"),
      cabin_class: params.get("cabin_class") || "Economy",
      departure_time: params.get("departure_time") || "Morning (6AM-12PM)",
      total_stops: params.get("total_stops") || "non-stop",
      preferred_airline: params.get("preferred_airline") || "BEST_VALUE",
    };

    try {
      els.verdictStage.classList.add("is-loading");
      const bundle = await fetchThreeWindowPredictions(input);
      sessionStorage.setItem(CONFIG.STORAGE_KEY, JSON.stringify(bundle));
      els.resultsAirlineSelect.value = input.preferred_airline;
      renderBundle(bundle);
    } catch (err) {
      setStatusIndicator("is-offline", "API UNREACHABLE");
      els.alertTitle.textContent = "Could Not Load ML Predictions";
      els.alertMessage.textContent = `${err.message} — Make sure FastAPI is running at ${CONFIG.API_BASE_URL}.`;
      els.apiAlert.hidden = false;
      els.verdictBadge.textContent = "API OFFLINE";
      els.verdictHeadline.textContent = "FastAPI backend could not be reached";
      els.verdictExplanation.textContent =
        "Start the Bachu FastAPI server on port 8000 and click Retry API.";
    } finally {
      els.verdictStage.classList.remove("is-loading");
    }
  }

  els.resultsAirlineSelect.addEventListener("change", () => {
    if (activeBundle) {
      activeBundle.input.preferred_airline = els.resultsAirlineSelect.value;
      renderBundle(activeBundle);
    }
  });

  els.retryApiBtn.addEventListener("click", () => {
    sessionStorage.removeItem(CONFIG.STORAGE_KEY);
    loadResults();
  });

  els.toggleInspectorBtn.addEventListener("click", () => {
    const isHidden = els.payloadInspector.hidden;
    els.payloadInspector.hidden = !isHidden;
    els.toggleInspectorBtn.setAttribute("aria-expanded", String(isHidden));
    els.toggleInspectorBtn.textContent = isHidden ? "HIDE JSON" : "INSPECT JSON";
  });

  loadResults();
}

/* Bootstrap
   ========================================================================== */
document.addEventListener("DOMContentLoaded", () => {
  const page = document.body.dataset.page;
  if (page === "dashboard") {
    initDashboardPage();
  } else if (page === "results") {
    initResultsPage();
  }
});
