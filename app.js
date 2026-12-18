"use strict";
// Coefficients from model.json, fit by train_model.py on the MLCC Chicago
// taxi training set (31,694 trips). fare = base + perMile*miles + perMinute*minutes
const MODEL = { base: 3.8413, perMile: 2.0215, perMinute: 0.1503 };

const $ = (id) => document.getElementById(id);
const money = (v) => "$" + v.toFixed(2);
const KM_PER_MILE = 1.60934;
const HOLDOUT_MAE = 1.13; // model.json hold-out MAE, USD
let unit = "mi"; // distance input unit; model itself is miles-based

function estimate() {
  const entered = parseFloat($("miles").value);
  const miles = unit === "km" ? entered / KM_PER_MILE : entered;
  const minutes = parseFloat($("minutes").value);
  const error = $("error");
  const warning = $("warning");

  let message = "";
  if (!Number.isFinite(miles) || !Number.isFinite(minutes)) {
    message = "Please enter both distance and duration as numbers.";
  } else if (miles <= 0 || minutes <= 0) {
    message = "Distance and duration must both be greater than zero.";
  } else if (miles > 100) {
    message = "That is beyond the training data (max ~68 miles). Try 100 miles or less.";
  } else if (minutes > 300) {
    message = "That is beyond the training data (max ~119 minutes). Try 300 minutes or less.";
  }
  error.hidden = !message;
  error.textContent = message;
  $("miles").setAttribute("aria-invalid", message ? "true" : "false");
  $("minutes").setAttribute("aria-invalid", message ? "true" : "false");
  if (message) {
    $("fare").textContent = "$—";
    $("fareRange").textContent = "";
    warning.hidden = true;
    const st = $("api-status");
    if (st) st.textContent = "Fix the input above to see an estimate.";
    return;
  }

  const baseAmt = MODEL.base;
  const milesAmt = MODEL.perMile * miles;
  const minutesAmt = MODEL.perMinute * minutes;
  const total = baseAmt + milesAmt + minutesAmt;

  $("fare").textContent = money(total);
  $("fareRange").textContent =
    "Typical range ±" + money(HOLDOUT_MAE) + " (hold-out MAE): " +
    money(Math.max(0, total - HOLDOUT_MAE)) + " – " + money(total + HOLDOUT_MAE) +
    (unit === "km" ? " · " + entered + " km = " + miles.toFixed(2) + " mi" : "");
  $("baseAmt").textContent = money(baseAmt);
  $("milesAmt").textContent = money(milesAmt);
  $("minutesAmt").textContent = money(minutesAmt);
  $("milesLabel").textContent = `Distance — ${miles} mi × ${money(MODEL.perMile)}/mi`;
  $("minutesLabel").textContent = `Time — ${minutes} min × ${money(MODEL.perMinute)}/min`;
  $("baseBar").style.width = (baseAmt / total * 100) + "%";
  $("milesBar").style.width = (milesAmt / total * 100) + "%";
  $("minutesBar").style.width = (minutesAmt / total * 100) + "%";
  $("formula").textContent =
    `fare = ${MODEL.base} + ${MODEL.perMile} × ${miles} + ${MODEL.perMinute} × ${minutes} = ${money(total)}`;

  const mph = miles / (minutes / 60);
  let warn = "";
  if (mph > 70) warn = `That implies ${mph.toFixed(0)} mph average — faster than any taxi. Check the duration.`;
  else if (mph < 2) warn = `That implies only ${mph.toFixed(1)} mph average — mostly standing still. The estimate leans heavily on the time term.`;
  else if (miles > 30 || minutes > 90) warn = "Longer than 95% of training trips, so treat this as a rough extrapolation.";
  warning.hidden = !warn;
  warning.textContent = warn;
  verifyWithApi(miles, minutes, total);
}

/* Serverless mirror check: JS renders instantly; /api/fare (same
   coefficients) confirms. Any failure keeps the JS estimate, labelled. */
let apiTimer = null, apiSeq = 0, apiAbort = null, lastVerifiedKey = "";
function verifyWithApi(miles, minutes, localTotal) {
  const status = $("api-status");
  if (!status || !window.fetch) return;
  const key = miles.toFixed(4) + "|" + minutes;
  if (key === lastVerifiedKey) return; // same inputs: already verified, no new call
  const seq = ++apiSeq;
  clearTimeout(apiTimer);
  apiTimer = setTimeout(() => {
    if (apiAbort) apiAbort.abort(); // cancel any stale in-flight check
    apiAbort = typeof AbortController !== "undefined" ? new AbortController() : null;
    fetch("/api/fare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ miles, minutes }),
      signal: apiAbort ? apiAbort.signal : undefined
    }).then((r) => r.json().then((b) => ({ ok: r.ok, body: b })))
      .then(({ ok, body }) => {
        if (seq !== apiSeq) return;
        if (ok && body.ok) lastVerifiedKey = key;
        if (ok && body.ok && Math.abs(body.fare_usd - localTotal) < 0.015) {
          status.textContent = "✓ Verified by serverless /api/fare (same coefficients): " + money(body.fare_usd) + ".";
        } else if (ok && body.ok) {
          status.textContent = "Serverless /api/fare returned " + money(body.fare_usd) +
            " (local JS: " + money(localTotal) + ") — showing the local estimate.";
        } else {
          status.textContent = "API rejected the input (" + ((body.errors || []).join("; ") || "unknown") +
            ") — showing the local JS estimate.";
        }
      })
      .catch((err) => {
        if (seq !== apiSeq || (err && err.name === "AbortError")) return;
        status.textContent = "API unavailable — showing local JS estimate (identical coefficients in model.json).";
      });
  }, 400);
}

$("miles").addEventListener("input", estimate);
$("minutes").addEventListener("input", estimate);
document.querySelectorAll(".presets button[data-miles]").forEach((btn) => {
  btn.addEventListener("click", () => {
    setUnit("mi", false);
    $("miles").value = btn.dataset.miles;
    $("minutes").value = btn.dataset.minutes;
    estimate();
  });
});
function setUnit(next, convert) {
  if (next === unit) return;
  const input = $("miles");
  const v = parseFloat(input.value);
  if (convert && Number.isFinite(v)) {
    input.value = (next === "km" ? v * KM_PER_MILE : v / KM_PER_MILE).toFixed(1);
  }
  unit = next;
  $("unitLabel").textContent = next === "km" ? "kilometres" : "miles";
  $("unitMi").setAttribute("aria-pressed", next === "mi" ? "true" : "false");
  $("unitKm").setAttribute("aria-pressed", next === "km" ? "true" : "false");
  input.max = next === "km" ? "161" : "100";
}
$("unitMi").addEventListener("click", () => { setUnit("mi", true); estimate(); });
$("unitKm").addEventListener("click", () => { setUnit("km", true); estimate(); });
estimate();
