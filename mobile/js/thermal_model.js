(function (global) {
  "use strict";

  function computeHeatIndexC(tempC, humidityPct) {
    const t = Number(tempC ?? 23);
    const rh = Math.max(0, Math.min(100, Number(humidityPct ?? 50)));
    if (t < 26.7) {
      return Math.round((t + 0.04 * Math.max(0, rh - 50)) * 100) / 100;
    }
    const tF = (t * 9) / 5 + 32;
    const hiF =
      -42.379 +
      2.04901523 * tF +
      10.14333127 * rh -
      0.22475541 * tF * rh -
      0.00683783 * tF * tF -
      0.05481717 * rh * rh +
      0.00122874 * tF * tF * rh +
      0.00085282 * tF * rh * rh -
      0.00000199 * tF * tF * rh * rh;
    return Math.round((((hiF - 32) * 5) / 9) * 100) / 100;
  }

  function evaluateAdaptiveThermal(opts) {
    const liveBody = Number(opts.live_body_temp_c ?? 36.6);
    const liveOutside = Number(opts.live_outside_temp_c ?? 23.0);
    const liveHum = Number(opts.live_humidity_pct ?? 50.0);
    const sqiOk = opts.sqi_adequate !== undefined ? Boolean(opts.sqi_adequate) : true;
    const metMean = Number(opts.met_mean ?? 1.3);

    const liveHi = computeHeatIndexC(liveOutside, liveHum);
    let win = Array.isArray(opts.history_window) && opts.history_window.length > 0
      ? opts.history_window
      : [{ body_temp: liveBody, outside_temp: liveOutside, humidity: liveHum, heat_index: liveHi }];

    const n = win.length;
    const avgBody2h = win.reduce((s, w) => s + Number(w.body_temp ?? liveBody), 0) / n;
    const avgOut2h = win.reduce((s, w) => s + Number(w.outside_temp ?? liveOutside), 0) / n;
    const avgHi2h = win.reduce((s, w) => {
      const hi = w.heat_index !== undefined
        ? Number(w.heat_index)
        : computeHeatIndexC(Number(w.outside_temp ?? liveOutside), Number(w.humidity ?? 50));
      return s + hi;
    }, 0) / n;

    const elevBodyCnt = win.filter((w) => Number(w.body_temp ?? 36.6) >= 37.3).length;
    const feverBodyCnt = win.filter((w) => Number(w.body_temp ?? 36.6) >= 37.8).length;
    const hotEnvCnt = win.filter((w) => Number(w.heat_index ?? 22.0) >= 30.0).length;

    const bodyDelta2h = liveBody - avgBody2h;
    const gradient = liveBody - liveHi;

    const sustainedBodyRise =
      (elevBodyCnt >= 3 && avgBody2h >= 37.15) ||
      (n >= 4 && bodyDelta2h >= 0.45 && liveBody >= 37.3 && elevBodyCnt >= 2);
    const sustainedFever = feverBodyCnt >= 3 || (avgBody2h >= 37.75 && liveBody >= 37.75);
    const sustainedHotEnv = hotEnvCnt >= 3 || avgHi2h >= 30.0;
    const isTransient = liveBody >= 37.4 && !sustainedBodyRise && !sustainedFever && n >= 3;

    let status = "Balanced";
    let level = 0;
    let dehydBoost = 0.0;
    let why = `Body heat (${liveBody.toFixed(1)}°C) is steady relative to your 2-hr average (${avgBody2h.toFixed(1)}°C) and outside weather (${Math.round(liveOutside)}°C).`;
    let action = "No thermal strain detected.";

    if (!sqiOk) {
      status = "Balanced";
      level = 0;
    } else if (metMean >= 3.0 && liveBody < 38.3) {
      status = "Exercise Warmth";
      level = 0;
      why = `Warmth (${liveBody.toFixed(1)}°C) matches active workout exertion.`;
      action = "Cool down and drink water after exercise.";
    } else if (sustainedFever && !sustainedHotEnv) {
      status = "Possible Fever";
      level = 2;
      why = `Body heat stayed elevated (live ${liveBody.toFixed(1)}°C, 2-hr avg ${avgBody2h.toFixed(1)}°C) even though weather is mild (${Math.round(liveOutside)}°C).`;
      action = "Rest, check with an oral thermometer, and monitor for infection symptoms.";
    } else if ((sustainedHotEnv && sustainedBodyRise) || (liveHi >= 34.0 && avgHi2h >= 32.0 && liveBody >= 37.2 && n >= 3)) {
      status = "Heat Strain";
      level = liveHi >= 34.0 || liveBody >= 37.6 ? 2 : 1;
      dehydBoost = level === 2 ? 0.22 : 0.12;
      why = `Sustained heat (${Math.round(liveHi)}°C feels-like, 2-hr avg ${Math.round(avgHi2h)}°C) narrowed cooling and pushed body heat up (${liveBody.toFixed(1)}°C).`;
      action = "Move to shade or AC, cool your skin, and drink water with electrolytes.";
    } else if (sustainedHotEnv && gradient < 6.5 && n >= 3) {
      status = "Hot Weather";
      level = 1;
      dehydBoost = 0.10;
      why = `Outdoor Heat Index stayed near ${Math.round(avgHi2h)}°C over the last 1–2 hours, increasing fluid loss.`;
      action = "Drink fluids regularly and limit direct sun exposure.";
    } else if (isTransient) {
      status = "Balanced";
      level = 0;
      why = `Brief warmth (${liveBody.toFixed(1)}°C) hasn't persisted against your 2-hr average (${avgBody2h.toFixed(1)}°C)—suppressed to avoid false alerts.`;
      action = "No alert needed; system continues watching the 2-hour trend.";
    }

    return {
      status,
      level,
      live_body_temp: Math.round(liveBody * 100) / 100,
      avg_body_temp_2h: Math.round(avgBody2h * 100) / 100,
      live_outside_temp: Math.round(liveOutside * 10) / 10,
      live_humidity: Math.round(liveHum),
      live_heat_index: Math.round(liveHi * 10) / 10,
      avg_heat_index_2h: Math.round(avgHi2h * 10) / 10,
      thermal_gradient: Math.round(gradient * 10) / 10,
      window_samples: n,
      transient_suppressed: isTransient,
      dehydration_boost: dehydBoost,
      why,
      action
    };
  }

  const api = { computeHeatIndexC, evaluateAdaptiveThermal };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    global.HealthThermal = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
