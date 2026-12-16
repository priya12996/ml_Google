"use strict";
// Coefficients from model.json, fit by train_model.py on the MLCC Chicago
// taxi training set (31,694 trips). fare = base + perMile*miles + perMinute*minutes
const MODEL = { base: 3.8413, perMile: 2.0215, perMinute: 0.1503 };

const $ = (id) => document.getElementById(id);
const money = (v) => "$" + v.toFixed(2);

function estimate() {
  const miles = parseFloat($("miles").value);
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
  if (message) {
    $("fare").textContent = "$—";
    warning.hidden = true;
    return;
  }

  const baseAmt = MODEL.base;
  const milesAmt = MODEL.perMile * miles;
  const minutesAmt = MODEL.perMinute * minutes;
  const total = baseAmt + milesAmt + minutesAmt;

  $("fare").textContent = money(total);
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
}

$("miles").addEventListener("input", estimate);
$("minutes").addEventListener("input", estimate);
document.querySelectorAll(".presets button").forEach((btn) => {
  btn.addEventListener("click", () => {
    $("miles").value = btn.dataset.miles;
    $("minutes").value = btn.dataset.minutes;
    estimate();
  });
});
estimate();
