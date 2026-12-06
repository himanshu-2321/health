(function (global) {
  "use strict";

  const CONFIG = {
    sqi: {
      min_sqi_threshold: 0.60,
      kurtosis_bounds: [1.5, 5.0],
      kurtosis_ideal: [2.0, 4.5],
      skewness_bounds: [-0.5, 1.2],
      skewness_ideal: [0.0, 1.2],
      perfusion_min_percent: 0.20,
      motion_variance_norm: 1.5,
      max_missing_ratio_in_window: 0.20
    },
    baseline: {
      mad_scale_factor: 1.4826,
      epsilon_scale: 0.001,
      outlier_modified_z_threshold: 3.5,
      learning_rate_alpha: 0.02,
      freeze_on_fever_temp_c: 37.8,
      freeze_on_severe_risk: 0.70,
      freeze_on_low_sqi: 0.50
    },
    risk_heads: {
      dehydration: { threshold_risk: 0.60, monitor_threshold: 0.35 },
      pots: { threshold_risk: 0.65, monitor_threshold: 0.35 },
      heart_failure: { threshold_risk: 0.65, monitor_threshold: 0.35 }
    },
    gates: {
      confidence_threshold: 0.75,
      adequate_sqi_threshold: 0.60,
      persistence_required: {
        dehydration: 120,
        pots: 3,
        heart_failure: 1440
      }
    },
    safety_disclaimer:
      "Screening support only, not a medical diagnosis. Seek urgent care for chest pain, fainting, or trouble breathing."
  };

  const CONTEXT_NAMES = {
    0: "Sleep",
    1: "Resting",
    2: "Sitting",
    3: "Standing",
    4: "Exercise"
  };

  const FEATURE_LABELS = {
    resting_hr_z: "Resting Pulse Shift",
    stand_hr_delta: "Standing Pulse Jump",
    hrv_rmssd_z: "Heart Variability",
    spo2_pct: "Blood Oxygen",
    body_temp_c: "Body Temp",
    fluid_deficit_ratio: "Low Water Intake",
    hours_without_water: "Time Since Water",
    ambient_temp_c: "Room / Weather Heat",
    step_drop_ratio: "Daily Movement Drop",
    hr_drift_bpm: "Multi-Day Pulse Drift",
    sleep_awakenings: "Night Wakeups",
    met_mean: "Activity Level",
    symptom_dizzy: "Standing Dizziness",
    symptom_breathless: "Night Breathlessness",
    symptom_racing: "Heart Pounding",
    symptom_fatigue: "Heavy Fatigue"
  };

  function sigmoid(x) {
    const c = Math.max(-30, Math.min(30, x));
    return 1.0 / (1.0 + Math.exp(-c));
  }

  function round4(v) {
    return Math.round(v * 10000) / 10000;
  }

  function evaluateSQI(sample) {
    const kurtosis = Number(sample.kurtosis ?? 3.0);
    const skewness = Number(sample.skewness ?? 0.5);
    const pi = Number(sample.perfusion_index_pct ?? 1.2);
    const motionVar = Number(sample.motion_variance ?? 0.08);
    const missingRatio = Number(sample.missing_ratio ?? 0.0);
    const sensorShaky = Boolean(sample.sensor_shaky ?? false);

    if (sensorShaky) {
      return {
        sqi_ppg: 0.18,
        sqi_motion: 0.20,
        sqi_composite: 0.19,
        is_adequate_quality: false,
        reason: "Loose watch strap or too much wrist movement"
      };
    }

    const s = CONFIG.sqi;
    let kScore;
    if (kurtosis >= s.kurtosis_ideal[0] && kurtosis <= s.kurtosis_ideal[1]) kScore = 1.0;
    else if (kurtosis >= s.kurtosis_bounds[0] && kurtosis <= s.kurtosis_bounds[1]) kScore = 0.72;
    else kScore = Math.max(0.0, 1.0 - Math.abs(kurtosis - 3.0) / 3.0);

    let sScore;
    if (skewness >= s.skewness_ideal[0] && skewness <= s.skewness_ideal[1]) sScore = 1.0;
    else if (skewness >= s.skewness_bounds[0] && skewness <= s.skewness_bounds[1]) sScore = 0.75;
    else sScore = Math.max(0.0, 1.0 - Math.abs(skewness - 0.35) / 2.2);

    const piScore = pi < s.perfusion_min_percent ? 0.0 : Math.min(1.0, 0.6 + 0.4 * Math.min(1.0, pi / 1.5));
    const missScore = missingRatio > s.max_missing_ratio_in_window ? 0.0 : Math.max(0.0, 1.0 - missingRatio / Math.max(s.max_missing_ratio_in_window, 1e-6));

    const sqiPpg = Math.max(0.0, Math.min(1.0, 0.35 * kScore + 0.25 * sScore + 0.25 * piScore + 0.15 * missScore));
    const sqiMotion = Math.max(0.0, Math.min(1.0, 1.0 - motionVar / s.motion_variance_norm));

    let sqiComp;
    if (pi < s.perfusion_min_percent || missingRatio > s.max_missing_ratio_in_window) {
      sqiComp = Math.min(0.35, 0.65 * sqiPpg + 0.35 * sqiMotion);
    } else {
      sqiComp = 0.65 * sqiPpg + 0.35 * sqiMotion;
    }
    sqiComp = round4(Math.max(0.0, Math.min(1.0, sqiComp)));
    const adequate = sqiComp >= s.min_sqi_threshold;

    let reason = "Clean watch signal";
    if (!adequate) {
      if (sqiMotion < 0.5) reason = "Too much wrist movement";
      else if (pi < s.perfusion_min_percent) reason = "Watch strap too loose or cold skin";
      else reason = "Unsteady optical pulse wave";
    }

    return {
      sqi_ppg: round4(sqiPpg),
      sqi_motion: round4(sqiMotion),
      sqi_composite: sqiComp,
      is_adequate_quality: adequate,
      reason: reason
    };
  }

  function classifyContext(metMean, posture, isSleep) {
    if (isSleep || metMean < 1.0) return { id: 0, name: CONTEXT_NAMES[0] };
    if (metMean >= 2.5 || posture === "exercise") return { id: 4, name: CONTEXT_NAMES[4] };
    if (posture === "standing" || (metMean >= 1.5 && metMean < 2.5 && posture !== "sitting")) {
      return { id: 3, name: CONTEXT_NAMES[3] };
    }
    if (posture === "supine" || metMean < 1.2) return { id: 1, name: CONTEXT_NAMES[1] };
    return { id: 2, name: CONTEXT_NAMES[2] };
  }

  function computeRobustZ(value, median, mad) {
    const pb = CONFIG.baseline;
    const eps = pb.epsilon_scale * (Math.abs(median) + 1.0);
    const sigmaHat = pb.mad_scale_factor * Math.max(mad, 0.0) + eps;
    const z = (value - median) / sigmaHat;
    const modZ = (0.6745 * (value - median)) / Math.max(mad, eps);
    return {
      z_score: round4(z),
      modified_z: round4(modZ),
      is_outlier: Math.abs(modZ) > pb.outlier_modified_z_threshold
    };
  }

  function shouldFreezeBaseline(bodyTemp, maxRisk, sqiComp) {
    const b = CONFIG.baseline;
    if (bodyTemp >= b.freeze_on_fever_temp_c) return { frozen: true, reason: "Fever detected" };
    if (maxRisk >= b.freeze_on_severe_risk) return { frozen: true, reason: "High risk active" };
    if (sqiComp < b.freeze_on_low_sqi) return { frozen: true, reason: "Noisy signal" };
    return { frozen: false, reason: "Learning baseline" };
  }

  function extractFeatureVector(sample) {
    const baselineHr = Number(sample.baseline_hr ?? 68.0);
    const baselineMad = Number(sample.baseline_hr_mad ?? 3.5);
    const restingHr = Number(sample.resting_hr ?? baselineHr);
    const standingHr = Number(sample.standing_hr ?? restingHr + 10.0);
    const standDelta = Number(sample.stand_hr_delta ?? standingHr - restingHr);

    const sigmaHr = 1.4826 * Math.max(baselineMad, 0.5) + 0.001 * (Math.abs(baselineHr) + 1.0);
    const restingHrZ = (restingHr - baselineHr) / sigmaHr;

    const baselineHrv = Number(sample.baseline_hrv ?? 38.0);
    const hrvRmssd = Number(sample.hrv_rmssd ?? baselineHrv);
    const hrvZ = (hrvRmssd - baselineHrv) / (1.4826 * 6.0);

    const waterMl = Number(sample.water_ml ?? 2200.0);
    const fluidDeficit = Math.max(0.0, Math.min(1.0, (2400.0 - waterMl) / 2400.0));

    const normalSteps = Math.max(500.0, Number(sample.normal_daily_steps ?? 8000.0));
    const stepsToday = Number(sample.steps_today ?? normalSteps);
    const stepDrop = Math.max(-0.5, Math.min(1.0, (normalSteps - stepsToday) / normalSteps));

    return [
      restingHrZ,
      standDelta,
      hrvZ,
      Number(sample.spo2 ?? 98.0),
      Number(sample.body_temp ?? 36.6),
      fluidDeficit,
      Number(sample.hours_without_water ?? 1.5),
      Number(sample.room_temp ?? 23.0),
      stepDrop,
      Number(sample.hr_drift_days ?? 0.0),
      Number(sample.sleep_awakenings ?? 1.0),
      Number(sample.met_mean ?? 1.2),
      sample.dizzy_standing ? 1.0 : 0.0,
      sample.woke_up_breathless ? 1.0 : 0.0,
      sample.heart_racing ? 1.0 : 0.0,
      sample.extreme_fatigue ? 1.0 : 0.0
    ];
  }

  function predictStageD(sample, bundle) {
    const x = extractFeatureVector(sample);
    const mean = bundle.normalization.mean;
    const std = bundle.normalization.std;
    const w = bundle.weights;
    const fNames = bundle.feature_names;

    const xn = x.map((v, i) => (v - mean[i]) / std[i]);

    const g = new Array(xn.length).fill(0);
    for (let j = 0; j < xn.length; j++) {
      let acc = w.b_gate[j];
      for (let i = 0; i < xn.length; i++) acc += xn[i] * w.W_gate[i][j];
      g[j] = sigmoid(acc);
    }
    const xg = xn.map((v, j) => v * (0.5 + g[j]));

    const h1Dim = w.b1.length;
    const h1 = new Array(h1Dim).fill(0);
    for (let j = 0; j < h1Dim; j++) {
      let acc = w.b1[j];
      for (let i = 0; i < xg.length; i++) acc += xg[i] * w.W1[i][j];
      h1[j] = Math.tanh(acc);
    }

    const h2Dim = w.b2.length;
    const h2 = new Array(h2Dim).fill(0);
    for (let j = 0; j < h2Dim; j++) {
      let acc = w.b2[j];
      for (let i = 0; i < h1Dim; i++) acc += h1[i] * w.W2[i][j];
      h2[j] = Math.tanh(acc);
    }

    const probs = new Array(3).fill(0);
    for (let h = 0; h < 3; h++) {
      let acc = w.b_out[h];
      for (let i = 0; i < h2Dim; i++) acc += h2[i] * w.W_out[i][h];
      probs[h] = sigmoid(acc * w.platt_a[h] + w.platt_b[h]);
    }

    const attributions = {};
    const heads = ["dehydration", "pots", "heart_failure"];
    for (let hIdx = 0; hIdx < 3; hIdx++) {
      const dH2 = w.W_out.map((row) => row[hIdx]);
      const dZ2 = dH2.map((v, j) => v * (1.0 - h2[j] * h2[j]));

      const dH1 = new Array(h1Dim).fill(0);
      for (let i = 0; i < h1Dim; i++) {
        let sum = 0;
        for (let j = 0; j < h2Dim; j++) sum += w.W2[i][j] * dZ2[j];
        dH1[i] = sum;
      }
      const dZ1 = dH1.map((v, j) => v * (1.0 - h1[j] * h1[j]));

      const dXg = new Array(xn.length).fill(0);
      for (let i = 0; i < xn.length; i++) {
        let sum = 0;
        for (let j = 0; j < h1Dim; j++) sum += w.W1[i][j] * dZ1[j];
        dXg[i] = sum;
      }

      const items = xn.map((v, i) => {
        const contrib = dXg[i] * (0.5 + g[i]) * v * w.platt_a[hIdx];
        return {
          feature: fNames[i],
          label: FEATURE_LABELS[fNames[i]] || fNames[i],
          contribution: round4(contrib),
          abs_contribution: round4(Math.abs(contrib))
        };
      });
      items.sort((a, b) => b.abs_contribution - a.abs_contribution);
      attributions[heads[hIdx]] = items.slice(0, 5);
    }

    return {
      dehydration: probs[0],
      pots: probs[1],
      heart_failure: probs[2],
      attributions: attributions
    };
  }

  function evaluateAlertGates(riskScore, confidence, sqi, persistenceCount, conditionType) {
    const condCfg = CONFIG.risk_heads[conditionType];
    const gCfg = CONFIG.gates;
    const reqPersist = gCfg.persistence_required[conditionType];

    const gRisk = riskScore >= condCfg.threshold_risk;
    const gConf = confidence >= gCfg.confidence_threshold;
    const gSqi = sqi >= gCfg.adequate_sqi_threshold;
    const gPersist = persistenceCount >= reqPersist;

    let alertLevel = 0;
    let statusLabel = "Normal";
    let shortWord = "Safe";
    if (!gSqi) {
      alertLevel = 0;
      statusLabel = "Suppressed (Poor Signal)";
      shortWord = "Unclear";
    } else if (gRisk && gConf && gSqi && gPersist) {
      alertLevel = 2;
      statusLabel = "High Risk";
      shortWord = "High Risk";
    } else if (riskScore >= condCfg.monitor_threshold && gSqi) {
      alertLevel = 1;
      statusLabel = "Mild Warning";
      shortWord = "Watch";
    }

    return {
      alert_level: alertLevel,
      status_label: statusLabel,
      short_word: shortWord,
      gates: {
        risk_gate: gRisk,
        confidence_gate: gConf,
        sqi_gate: gSqi,
        persistence_gate: gPersist
      },
      thresholds: {
        risk: condCfg.threshold_risk,
        confidence: gCfg.confidence_threshold,
        sqi: gCfg.adequate_sqi_threshold,
        persistence_required: reqPersist
      }
    };
  }

  function evaluateBloodPressure(sample) {
    const sys = Number(sample.systolic_bp ?? 118);
    const dia = Number(sample.diastolic_bp ?? 76);
    const drop = Number(sample.bp_standing_drop ?? 4);

    let label = "Normal BP";
    let level = 0; // 0 normal, 1 elevated, 2 high or ortho-drop
    if (drop >= 20) {
      label = "Standing BP Drop";
      level = 2;
    } else if (sys >= 140 || dia >= 90) {
      label = "High BP";
      level = 2;
    } else if (sys >= 130 || dia >= 85) {
      label = "Elevated BP";
      level = 1;
    } else if (sys < 92) {
      label = "Low BP";
      level = 1;
    }

    return { systolic: Math.round(sys), diastolic: Math.round(dia), standing_drop: Math.round(drop), label, level };
  }

  function buildHumanDetails(sample, res, bp) {
    const restingHr = Math.round(Number(sample.resting_hr ?? 68));
    const standingHr = Math.round(Number(sample.standing_hr ?? 78));
    const standDelta = standingHr - restingHr;
    const waterMl = Math.round(Number(sample.water_ml ?? 2200));
    const hrsNoWater = Number(sample.hours_without_water ?? 1.5);
    const roomTemp = Math.round(Number(sample.room_temp ?? 23));
    const stepsToday = Math.round(Number(sample.steps_today ?? 8000));
    const normalSteps = Math.max(1, Math.round(Number(sample.normal_daily_steps ?? 8000)));
    const hrDrift = Math.round(Number(sample.hr_drift_days ?? 0));
    const stepDropPct = Math.max(0, Math.round(((normalSteps - stepsToday) / normalSteps) * 100));

    // Dehydration
    const dLevel = res.conditions.dehydration.alert_level;
    const dChips = [
      { text: `Water · ${waterMl} ml`, tone: waterMl < 1400 ? "bad" : "ok" },
      { text: `Gap · ${hrsNoWater.toFixed(1)}h`, tone: hrsNoWater >= 4 ? "bad" : "ok" },
      { text: `Heat · ${roomTemp}°C`, tone: roomTemp >= 30 ? "warn" : "ok" },
      { text: `Pulse · ${restingHr} bpm`, tone: restingHr > 82 ? "warn" : "ok" }
    ];
    res.conditions.dehydration.factor_chips = dChips;
    if (!res.sqi.is_adequate_quality) {
      res.conditions.dehydration.why = "Watch moved too much to check hydration pulse.";
      res.conditions.dehydration.action = "Tighten your watch and hold still for 30 seconds.";
    } else if (dLevel === 2) {
      res.conditions.dehydration.why = `Low water (${waterMl} ml) and ${roomTemp}°C heat are making your heart beat faster at rest.`;
      res.conditions.dehydration.action = "Drink water with electrolytes now and rest in a cool spot.";
    } else if (dLevel === 1) {
      res.conditions.dehydration.why = `Fluid intake is a little low (${waterMl} ml) after ${hrsNoWater.toFixed(1)} hours without water.`;
      res.conditions.dehydration.action = "Drink a full glass of water soon and keep sipping.";
    } else {
      res.conditions.dehydration.why = `Water intake (${waterMl} ml) and resting pulse (${restingHr} bpm) look healthy.`;
      res.conditions.dehydration.action = "Keep drinking water steadily today.";
    }

    // POTS
    const pLevel = res.conditions.pots.alert_level;
    const pChips = [
      { text: `Stand Jump · +${standDelta} bpm`, tone: standDelta >= 30 ? "bad" : standDelta >= 20 ? "warn" : "ok" },
      { text: `BP · ${bp.systolic}/${bp.diastolic}`, tone: bp.standing_drop >= 20 ? "bad" : "ok" },
      { text: sample.dizzy_standing ? "Dizzy · Yes" : "Dizzy · No", tone: sample.dizzy_standing ? "bad" : "ok" },
      { text: Number(sample.met_mean ?? 1.2) >= 2.5 ? "Running / Active" : "Quiet Standing", tone: "ok" }
    ];
    res.conditions.pots.factor_chips = pChips;
    if (!res.sqi.is_adequate_quality) {
      res.conditions.pots.why = "Watch reading was too shaky to check your standing jump.";
      res.conditions.pots.action = "Wait for a steady signal, then repeat the standing check.";
    } else if (pLevel === 2) {
      res.conditions.pots.why = `Your pulse jumped +${standDelta} bpm on standing without exercise${bp.standing_drop < 20 ? " and without a BP drop" : ""}.`;
      res.conditions.pots.action = "Sit or lie down safely. Show repeated +30 bpm spikes to a doctor.";
    } else if (pLevel === 1) {
      res.conditions.pots.why = `Your standing pulse rose +${standDelta} bpm, slightly above normal.`;
      res.conditions.pots.action = "Stand slowly, sip water, and recheck after resting.";
    } else {
      res.conditions.pots.why = Number(sample.met_mean ?? 1.2) >= 2.5
        ? "Pulse is high because you are exercising, not from standing intolerance."
        : `Normal standing change (+${standDelta} bpm; healthy is under 20).`;
      res.conditions.pots.action = "Standing heart response looks healthy.";
    }

    // Heart Failure + Blood Pressure Strain
    const hLevel = res.conditions.heart_failure.alert_level;
    const hChips = [
      { text: `BP · ${bp.systolic}/${bp.diastolic}`, tone: bp.level === 2 ? "bad" : bp.level === 1 ? "warn" : "ok" },
      { text: `Pulse Drift · +${hrDrift} bpm`, tone: hrDrift >= 6 ? "bad" : "ok" },
      { text: `Steps · ${stepsToday} (-${stepDropPct}%)`, tone: stepDropPct >= 40 ? "bad" : "ok" },
      { text: sample.woke_up_breathless ? "Night Breathless · Yes" : "Night Breathing · Clear", tone: sample.woke_up_breathless ? "bad" : "ok" }
    ];
    res.conditions.heart_failure.factor_chips = hChips;
    if (!res.sqi.is_adequate_quality) {
      res.conditions.heart_failure.why = "Signal too noisy to check multi-day heart trend.";
      res.conditions.heart_failure.action = "Sit still and retake a clean watch reading.";
    } else if (hLevel === 2) {
      res.conditions.heart_failure.why = `Resting pulse crept up +${hrDrift} bpm over days while steps fell ${stepDropPct}%${sample.woke_up_breathless ? " with night breathlessness" : ""}.`;
      res.conditions.heart_failure.action = "Contact your doctor soon to check fluid retention and heart meds.";
    } else if (bp.level === 2 && hLevel < 2) {
      res.conditions.heart_failure.why = `Blood pressure is high (${bp.systolic}/${bp.diastolic} mmHg), putting extra strain on your heart.`;
      res.conditions.heart_failure.action = "Rest quietly for 5 minutes and recheck BP; consult a doctor if it stays high.";
    } else if (hLevel === 1) {
      res.conditions.heart_failure.why = `Small pulse rise (+${hrDrift} bpm) or lower daily walking (${stepDropPct}% drop).`;
      res.conditions.heart_failure.action = "Watch morning pulse, blood pressure, and breathing over 2 days.";
    } else {
      res.conditions.heart_failure.why = "Resting pulse trend, walking steps, BP, and breathing look steady.";
      res.conditions.heart_failure.action = "No heart strain warning signs found.";
    }
  }

  const thermalHelper =
    typeof global.HealthThermal !== "undefined"
      ? global.HealthThermal
      : typeof require === "function"
        ? require("./thermal_model.js")
        : null;

  function evaluateScreening(sample, bundle) {
    const sqi = evaluateSQI(sample);
    const met = Number(sample.met_mean ?? 1.2);
    const posture = String(sample.posture ?? "sitting");
    const ctx = classifyContext(met, posture, Boolean(sample.is_sleep));

    const restingHr = Number(sample.resting_hr ?? 68.0);
    const standingHr = Number(sample.standing_hr ?? restingHr + 10.0);
    const standDelta = standingHr - restingHr;
    const baselineHr = Number(sample.baseline_hr ?? 68.0);
    const baselineMad = Number(sample.baseline_hr_mad ?? 3.0);
    const zHr = computeRobustZ(restingHr, baselineHr, baselineMad);
    const bp = evaluateBloodPressure(sample);

    const thermal = thermalHelper
      ? thermalHelper.evaluateAdaptiveThermal({
          live_body_temp_c: Number(sample.body_temp ?? 36.6),
          live_outside_temp_c: Number(sample.room_temp ?? 23.0),
          live_humidity_pct: Number(sample.humidity ?? 50.0),
          history_window: sample.thermal_history || null,
          sqi_adequate: sqi.is_adequate_quality,
          met_mean: met
        })
      : { status: "Balanced", level: 0, dehydration_boost: 0, transient_suppressed: false, live_heat_index: 23, avg_body_temp_2h: 36.6, avg_heat_index_2h: 23, thermal_gradient: 13.6, why: "", action: "" };

    const steps = Number(sample.steps_today ?? 8000.0);
    const spo2 = Number(sample.spo2 ?? 98.0);
    const standardWatchAlarm = restingHr > 100.0 || standingHr > 100.0 || spo2 < 92.0 || steps < 2000.0;

    let rawProbs;
    if (!sqi.is_adequate_quality) {
      rawProbs = { dehydration: 0.05, pots: 0.05, heart_failure: 0.05, attributions: {} };
    } else {
      rawProbs = predictStageD(sample, bundle);
      // Context-Exertion Gate: active workout (MET >= 2.5) naturally raises HR & lowers HRV;
      // suppress resting Heart Failure & quiet-standing POTS false alarms during exertion.
      if (ctx.id === 4 && !sample.woke_up_breathless && Number(sample.hr_drift_days ?? 0) < 6.0) {
        rawProbs.heart_failure = Math.min(rawProbs.heart_failure, 0.12);
        rawProbs.pots = Math.min(rawProbs.pots, 0.08);
      }
    }

    const dehydRisk = sqi.is_adequate_quality
      ? Math.min(0.99, rawProbs.dehydration + Number(thermal.dehydration_boost || 0))
      : rawProbs.dehydration;

    // Mildly reflect high BP cardiac strain into HF warning monitor band if resting BP is severely elevated (>=145/95)
    let hfRisk = rawProbs.heart_failure;
    if (sqi.is_adequate_quality && (bp.systolic >= 145 || bp.diastolic >= 95)) {
      hfRisk = Math.max(hfRisk, 0.48);
    }

    const confidence = round4(Math.max(0.15, Math.min(0.98, 0.55 + 0.43 * sqi.sqi_composite)));
    const pDehyd = Number(sample.persistence_dehyd ?? CONFIG.gates.persistence_required.dehydration);
    const pPots = Number(sample.persistence_pots ?? CONFIG.gates.persistence_required.pots);
    const pHf = Number(sample.persistence_hf ?? CONFIG.gates.persistence_required.heart_failure);

    const gateDehyd = evaluateAlertGates(dehydRisk, confidence, sqi.sqi_composite, pDehyd, "dehydration");
    const gatePots = evaluateAlertGates(rawProbs.pots, confidence, sqi.sqi_composite, pPots, "pots");
    const gateHf = evaluateAlertGates(hfRisk, confidence, sqi.sqi_composite, pHf, "heart_failure");

    const maxRisk = Math.max(dehydRisk, rawProbs.pots, hfRisk);
    const freeze = shouldFreezeBaseline(Number(sample.body_temp ?? 36.6), maxRisk, sqi.sqi_composite);

    const overallLevel = Math.max(gateDehyd.alert_level, gatePots.alert_level, gateHf.alert_level, bp.level === 2 ? 1 : 0, thermal.level);
    let overallLabel = "All Clear";
    let heroTitle = "All Good";
    let summary = "Heart, fluids, and blood pressure are in your healthy range.";
    let suppressedFlag = null;

    if (!sqi.is_adequate_quality) {
      overallLabel = "Check Watch";
      heroTitle = "Noisy Reading";
      summary = "Watch strap is loose or moving too much. Hold still and retry.";
      suppressedFlag = "POOR_SIGNAL_QUALITY_ARTIFACT";
    } else if (overallLevel === 2) {
      overallLabel = "Attention";
      const drivers = [];
      if (gateDehyd.alert_level === 2) drivers.push("Dehydration");
      if (gatePots.alert_level === 2) drivers.push("POTS Spike");
      if (gateHf.alert_level === 2) drivers.push("Heart Strain");
      if (thermal.level === 2 && !drivers.length) drivers.push(thermal.status);
      heroTitle = drivers.length > 1 ? drivers.join(" & ") : `${drivers[0] || "Risk"} Flagged`;
      summary = `Watch + context show ${drivers.join(" & ").toLowerCase()}.`;
    } else if (overallLevel === 1) {
      overallLabel = "Watch Closely";
      if (thermal.level >= 1) {
        heroTitle = thermal.status;
        summary = thermal.why;
      } else if (bp.level === 2) {
        heroTitle = "High BP Strain";
        summary = `Blood pressure is high (${bp.systolic}/${bp.diastolic} mmHg). Rest and recheck.`;
      } else if (gateDehyd.alert_level === 1) {
        heroTitle = "Mild Dehydration";
        summary = "Low water intake or heat is nudging your resting pulse up.";
      } else {
        heroTitle = "Mild Change";
        summary = "Small shift from your personal baseline. Keep monitoring.";
      }
    } else if (met >= 2.5) {
      overallLabel = "Active";
      heroTitle = "Healthy Workout";
      summary = "High heart rate matches running/exercise — not a health risk.";
    }

    const result = {
      timestamp: new Date().toISOString(),
      sqi: sqi,
      context: ctx,
      bp: bp,
      thermal: thermal,
      baseline: {
        median_hr: baselineHr,
        mad_hr: baselineMad,
        z_hr: zHr.z_score,
        is_outlier: zHr.is_outlier,
        frozen: freeze.frozen,
        freeze_reason: freeze.reason
      },
      confidence: confidence,
      overall_level: overallLevel,
      overall_label: overallLabel,
      hero_title: heroTitle,
      summary: summary,
      suppressed_flag: suppressedFlag,
      standard_watch: {
        alarm: standardWatchAlarm,
        our_alarm: overallLevel === 2
      },
      conditions: {
        dehydration: {
          risk: round4(dehydRisk),
          risk_percent: Math.round(dehydRisk * 100),
          ...gateDehyd,
          why: "",
          action: "",
          factor_chips: []
        },
        pots: {
          risk: round4(rawProbs.pots),
          risk_percent: Math.round(rawProbs.pots * 100),
          stand_delta_bpm: Math.round(standDelta * 10) / 10,
          ...gatePots,
          why: "",
          action: "",
          factor_chips: []
        },
        heart_failure: {
          risk: round4(hfRisk),
          risk_percent: Math.round(hfRisk * 100),
          ...gateHf,
          why: "",
          action: "",
          factor_chips: []
        }
      },
      attributions: rawProbs.attributions,
      disclaimer: CONFIG.safety_disclaimer
    };

    buildHumanDetails(sample, result, bp);
    return result;
  }

  const SCENARIOS = {
    A: {
      id: "A", name: "Healthy",
      baseline_hr: 68, baseline_hr_mad: 3.0, baseline_hrv: 42,
      resting_hr: 69, standing_hr: 79, hrv_rmssd: 43, body_temp: 36.6, spo2: 98,
      systolic_bp: 118, diastolic_bp: 76, bp_standing_drop: 4,
      water_ml: 2400, hours_without_water: 1.2, room_temp: 22,
      steps_today: 8400, normal_daily_steps: 8200, hr_drift_days: 0, sleep_awakenings: 1,
      met_mean: 1.3, posture: "sitting",
      dizzy_standing: false, woke_up_breathless: false, heart_racing: false, extreme_fatigue: false,
      sensor_shaky: false, kurtosis: 3.1, skewness: 0.6, perfusion_index_pct: 1.4, motion_variance: 0.06,
      persistence_dehyd: 0, persistence_pots: 0, persistence_hf: 0
    },
    LOW_DEHYD: {
      id: "LOW_DEHYD", name: "Mild Dehydration",
      baseline_hr: 68, baseline_hr_mad: 3.0, baseline_hrv: 40,
      resting_hr: 79, standing_hr: 91, hrv_rmssd: 34, body_temp: 36.7, spo2: 98,
      systolic_bp: 112, diastolic_bp: 74, bp_standing_drop: 6,
      water_ml: 1250, hours_without_water: 4.5, room_temp: 29,
      steps_today: 6800, normal_daily_steps: 8000, hr_drift_days: 0.5, sleep_awakenings: 1,
      met_mean: 1.3, posture: "sitting",
      dizzy_standing: false, woke_up_breathless: false, heart_racing: false, extreme_fatigue: false,
      sensor_shaky: false, kurtosis: 3.0, skewness: 0.5, perfusion_index_pct: 1.2, motion_variance: 0.07,
      persistence_dehyd: 140, persistence_pots: 0, persistence_hf: 0
    },
    D: {
      id: "D", name: "High Dehydration",
      baseline_hr: 68, baseline_hr_mad: 3.0, baseline_hrv: 40,
      resting_hr: 86, standing_hr: 100, hrv_rmssd: 29, body_temp: 36.8, spo2: 98,
      systolic_bp: 104, diastolic_bp: 68, bp_standing_drop: 10,
      water_ml: 600, hours_without_water: 10.0, room_temp: 35.5,
      steps_today: 5400, normal_daily_steps: 8000, hr_drift_days: 1.5, sleep_awakenings: 1,
      met_mean: 1.3, posture: "sitting",
      dizzy_standing: false, woke_up_breathless: false, heart_racing: true, extreme_fatigue: true,
      sensor_shaky: false, kurtosis: 3.0, skewness: 0.5, perfusion_index_pct: 1.1, motion_variance: 0.08,
      persistence_dehyd: 180, persistence_pots: 0, persistence_hf: 0
    },
    B: {
      id: "B", name: "POTS Spike",
      baseline_hr: 65, baseline_hr_mad: 3.0, baseline_hrv: 40,
      resting_hr: 65, standing_hr: 104, hrv_rmssd: 33, body_temp: 36.5, spo2: 98,
      systolic_bp: 116, diastolic_bp: 74, bp_standing_drop: 5,
      water_ml: 1900, hours_without_water: 2.0, room_temp: 23,
      steps_today: 6600, normal_daily_steps: 8000, hr_drift_days: 0, sleep_awakenings: 1,
      met_mean: 1.2, posture: "standing",
      dizzy_standing: true, woke_up_breathless: false, heart_racing: true, extreme_fatigue: false,
      sensor_shaky: false, kurtosis: 3.0, skewness: 0.5, perfusion_index_pct: 1.2, motion_variance: 0.08,
      persistence_dehyd: 0, persistence_pots: 3, persistence_hf: 0
    },
    HIGH_BP: {
      id: "HIGH_BP", name: "High BP + Strain",
      baseline_hr: 68, baseline_hr_mad: 3.0, baseline_hrv: 39,
      resting_hr: 82, standing_hr: 94, hrv_rmssd: 30, body_temp: 36.7, spo2: 97,
      systolic_bp: 156, diastolic_bp: 98, bp_standing_drop: 2,
      water_ml: 1800, hours_without_water: 2.5, room_temp: 24,
      steps_today: 4900, normal_daily_steps: 8000, hr_drift_days: 4, sleep_awakenings: 2,
      met_mean: 1.2, posture: "sitting",
      dizzy_standing: false, woke_up_breathless: false, heart_racing: true, extreme_fatigue: true,
      sensor_shaky: false, kurtosis: 3.0, skewness: 0.5, perfusion_index_pct: 1.2, motion_variance: 0.07,
      persistence_dehyd: 0, persistence_pots: 0, persistence_hf: 1440
    },
    E: {
      id: "E", name: "Heart Failure",
      baseline_hr: 58, baseline_hr_mad: 2.8, baseline_hrv: 38,
      resting_hr: 73, standing_hr: 83, hrv_rmssd: 22, body_temp: 36.6, spo2: 94.5,
      systolic_bp: 142, diastolic_bp: 90, bp_standing_drop: 4,
      water_ml: 1600, hours_without_water: 2.5, room_temp: 22,
      steps_today: 2100, normal_daily_steps: 8200, hr_drift_days: 15, sleep_awakenings: 4,
      met_mean: 1.1, posture: "supine",
      dizzy_standing: false, woke_up_breathless: true, heart_racing: false, extreme_fatigue: true,
      sensor_shaky: false, kurtosis: 3.1, skewness: 0.6, perfusion_index_pct: 1.3, motion_variance: 0.05,
      persistence_dehyd: 0, persistence_pots: 0, persistence_hf: 1800
    },
    C: {
      id: "C", name: "Exercise",
      baseline_hr: 66, baseline_hr_mad: 3.2, baseline_hrv: 42,
      resting_hr: 152, standing_hr: 156, hrv_rmssd: 18, body_temp: 37.1, spo2: 98,
      systolic_bp: 138, diastolic_bp: 82, bp_standing_drop: 0,
      water_ml: 2100, hours_without_water: 0.8, room_temp: 24,
      steps_today: 11500, normal_daily_steps: 8000, hr_drift_days: 0, sleep_awakenings: 1,
      met_mean: 7.5, posture: "exercise",
      dizzy_standing: false, woke_up_breathless: false, heart_racing: false, extreme_fatigue: false,
      sensor_shaky: false, kurtosis: 2.8, skewness: 0.4, perfusion_index_pct: 1.1, motion_variance: 0.25,
      persistence_dehyd: 0, persistence_pots: 0, persistence_hf: 0
    },
    F: {
      id: "F", name: "Loose Watch",
      baseline_hr: 68, baseline_hr_mad: 3.0, baseline_hrv: 40,
      resting_hr: 198, standing_hr: 202, hrv_rmssd: 15, body_temp: 36.5, spo2: 90,
      systolic_bp: 120, diastolic_bp: 78, bp_standing_drop: 0,
      water_ml: 2100, hours_without_water: 1.5, room_temp: 23,
      steps_today: 7500, normal_daily_steps: 8000, hr_drift_days: 0, sleep_awakenings: 1,
      met_mean: 1.4, posture: "sitting",
      dizzy_standing: false, woke_up_breathless: false, heart_racing: false, extreme_fatigue: false,
      sensor_shaky: true, kurtosis: 1.05, skewness: -1.8, perfusion_index_pct: 0.12, motion_variance: 1.35,
      persistence_dehyd: 0, persistence_pots: 0, persistence_hf: 0
    }
  };

  const api = {
    CONFIG,
    SCENARIOS,
    evaluateSQI,
    classifyContext,
    computeRobustZ,
    extractFeatureVector,
    predictStageD,
    evaluateAlertGates,
    evaluateBloodPressure,
    evaluateScreening
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    global.HealthAI = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
