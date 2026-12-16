"use strict";
/**
 * POST /api/fare {miles, minutes} — serverless mirror of the JS fare model.
 * Coefficients are identical to model.json / app.js (fit by train_model.py
 * on 31,694 MLCC Chicago taxi trips). The frontend renders instantly from
 * JS, then verifies against this endpoint; if the API is unreachable it
 * keeps the JS estimate and labels it as local-only.
 */
var MODEL = { base: 3.8413, perMile: 2.0215, perMinute: 0.1503 };

function validate(body) {
  var errors = [], d = body || {};
  var miles = Number(d.miles), minutes = Number(d.minutes);
  if (d.miles === undefined || d.miles === null || d.miles === "" || !Number.isFinite(miles))
    errors.push("miles must be a number");
  else if (miles <= 0) errors.push("miles must be greater than zero");
  else if (miles > 100) errors.push("miles must be at most 100 (training data max ~68)");
  if (d.minutes === undefined || d.minutes === null || d.minutes === "" || !Number.isFinite(minutes))
    errors.push("minutes must be a number");
  else if (minutes <= 0) errors.push("minutes must be greater than zero");
  else if (minutes > 300) errors.push("minutes must be at most 300 (training data max ~119)");
  return { errors: errors, miles: miles, minutes: minutes };
}

function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).json({ ok: false, errors: ["Method not allowed — use POST"] });
  }
  var body = req.body;
  if (typeof body === "string") {
    try { body = JSON.parse(body); } catch (e) {
      return res.status(400).json({ ok: false, errors: ["Request body must be valid JSON"] });
    }
  }
  if (!body || typeof body !== "object" || Array.isArray(body))
    return res.status(400).json({ ok: false, errors: ["Request body must be a JSON object {miles, minutes}"] });
  var v = validate(body);
  if (v.errors.length) return res.status(400).json({ ok: false, errors: v.errors });
  var base = MODEL.base, milesAmt = MODEL.perMile * v.miles, minutesAmt = MODEL.perMinute * v.minutes;
  var fare = base + milesAmt + minutesAmt;
  var mph = v.miles / (v.minutes / 60);
  var warning = null;
  if (mph > 70) warning = "Implies " + mph.toFixed(0) + " mph average — check the duration.";
  else if (mph < 2) warning = "Implies only " + mph.toFixed(1) + " mph average — mostly standing still.";
  else if (v.miles > 30 || v.minutes > 90) warning = "Longer than 95% of training trips — rough extrapolation.";
  return res.status(200).json({
    ok: true, miles: v.miles, minutes: v.minutes,
    fare_usd: Math.round(fare * 100) / 100,
    breakdown_usd: {
      base: Math.round(base * 100) / 100,
      distance: Math.round(milesAmt * 100) / 100,
      time: Math.round(minutesAmt * 100) / 100
    },
    formula: "fare = 3.8413 + 2.0215*" + v.miles + " + 0.1503*" + v.minutes,
    warning: warning,
    note: "Meter fare only (no tips/tolls). Hold-out MAE $1.13."
  });
}

module.exports = handler;
module.exports.validate = validate;
module.exports.MODEL = MODEL;
