(function () {
  "use strict";

  const RING_CIRCUMFERENCE = 201.06;
  let modelBundle = null;
  let appMode = "real"; // "real" | "demo"
  let currentSample = { ...window.HealthAI.SCENARIOS.A };
  let latestEval = null;
  let historyRecords = [];
  let activeXaiHead = "dehydration";
  let standTimerInterval = null;

  const symState = {
    dizzy: false,
    breathless: false,
    racing: false,
    fatigue: false,
    shaky: false
  };

  const watchSync = new window.WatchSyncManager(
    (packet) => handleWatchPacket(packet),
    (mode, label) => updateWatchStatusUI(mode, label)
  );

  async function init() {
    registerServiceWorker();
    setupDialogFallbacks();
    await loadModelBundle();
    historyRecords = await window.HealthStorage.getAllRecords(120);

    const savedMode = localStorage.getItem("healthscreen-mode");
    setAppMode(savedMode === "demo" ? "demo" : "real", false);

    syncFormFromSample(currentSample);
    await evaluateAndRender(currentSample, "init", false);
    if (appMode === "real") {
      refreshRealWeatherQuietly();
    }
    renderGuide("dehydration");
    renderBenchmarks();
    renderHistoryTable();
  }

  async function refreshRealWeatherQuietly() {
    if (appMode !== "real" || !window.HealthWeather) return;
    const w = await window.HealthWeather.fetchLiveOpenMeteoWeather();
    if (w && w.temp_c !== undefined && appMode === "real") {
      currentSample.room_temp = Math.round(w.temp_c * 10) / 10;
      currentSample.humidity = Math.round(w.humidity_pct);
      currentSample.weather_source = w.source;
      currentSample.thermal_history = await window.HealthWeather.getThermalWindow();
      await evaluateAndRender(currentSample, "weather_sync", false);
    }
  }

  function registerServiceWorker() {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("./sw.js").catch(() => {});
    }
  }

  function setupDialogFallbacks() {
    // Light-dismiss polyfill for Safari where closedby="any" isn't supported yet
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e, dlg) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      document.querySelectorAll('dialog[closedby="any"]').forEach((dlg) => {
        let downOut = false;
        dlg.addEventListener("pointerdown", (e) => { downOut = outside(e, dlg); });
        dlg.addEventListener("pointerup", (e) => { if (downOut && outside(e, dlg)) window.closeSheet(dlg.id); });
      });
    }

    document.querySelectorAll("dialog.sheet-dialog").forEach((dlg) => {
      dlg.addEventListener("cancel", (e) => {
        e.preventDefault();
        window.closeSheet(dlg.id);
      });
    });
  }

  let supportsDisplayTrans;
  function canTransitionDisplay() {
    if (supportsDisplayTrans !== undefined) return supportsDisplayTrans;
    if (!window.CSS?.supports?.("transition-behavior", "allow-discrete") || !document.body) return false;
    const probe = document.createElement("div");
    probe.style.cssText = "transition: display 1s allow-discrete !important; display: block;";
    document.body.appendChild(probe);
    getComputedStyle(probe).display;
    probe.style.display = "none";
    supportsDisplayTrans = getComputedStyle(probe).display === "block";
    probe.remove();
    return supportsDisplayTrans;
  }

  window.openSheet = function (id) {
    const dlg = document.getElementById(id);
    if (dlg && !dlg.open) dlg.showModal();
  };

  window.closeSheet = async function (id) {
    const dlg = document.getElementById(id);
    if (!dlg || !dlg.open) return;
    const nativeExit = window.CSS?.supports?.("overlay", "auto") && canTransitionDisplay();
    if (!nativeExit) {
      dlg.setAttribute("data-closing", "");
      const anims = dlg.getAnimations({ subtree: true });
      if (anims.length > 0) {
        await Promise.race([Promise.allSettled(anims.map((a) => a.finished)), new Promise((r) => setTimeout(r, 350))]);
      }
      dlg.removeAttribute("data-closing");
    }
    dlg.close();
  };

  window.toggleColorScheme = function () {
    const meta = document.querySelector('meta[name="color-scheme"]');
    const osDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const current = meta.content === "dark" ? "dark" : meta.content === "light" ? "light" : (osDark ? "dark" : "light");
    const target = current === "dark" ? "light" : "dark";
    const sys = osDark ? "dark" : "light";
    if (target === sys) {
      localStorage.removeItem("healthscreen-color-scheme");
      meta.content = "light dark";
    } else {
      localStorage.setItem("healthscreen-color-scheme", target);
      meta.content = target;
    }
    requestAnimationFrame(() => {
      window.HealthCharts.drawTelemetryChart(document.getElementById("hrChartCanvas"), historyRecords);
      window.HealthCharts.drawRiskTrendChart(document.getElementById("riskChartCanvas"), historyRecords);
    });
  };

  window.setAppMode = function (mode, evaluateNow = true) {
    appMode = mode === "demo" ? "demo" : "real";
    localStorage.setItem("healthscreen-mode", appMode);

    const sw = document.querySelector(".mode-switch");
    const realBtn = document.getElementById("modeRealBtn");
    const demoBtn = document.getElementById("modeDemoBtn");
    const dock = document.getElementById("demoDockWrap");
    const realStrip = document.getElementById("realWatchStrip");
    const contrast = document.getElementById("demoContrastPill");

    sw.classList.toggle("is-demo", appMode === "demo");
    realBtn.classList.toggle("active", appMode === "real");
    demoBtn.classList.toggle("active", appMode === "demo");
    dock.classList.toggle("open", appMode === "demo");
    dock.setAttribute("aria-hidden", appMode !== "demo");
    realStrip.hidden = appMode === "demo";
    contrast.hidden = appMode !== "demo";

    const benchCard = document.getElementById("demoBenchmarkCard");
    const loadModelBtn = document.getElementById("loadModelBtn");
    const activeTag = document.getElementById("activeModelTag");
    if (benchCard) benchCard.hidden = appMode !== "demo";
    if (loadModelBtn) loadModelBtn.hidden = appMode !== "demo";
    if (activeTag) activeTag.textContent = appMode === "demo" ? "Demo Mode" : "Ready";

    if (appMode === "real") {
      watchSync.stopDemoStream();
      refreshRealWeatherQuietly();
    }
    if (evaluateNow && latestEval) {
      renderMonitorTab(currentSample, latestEval);
      renderDashboardTab(latestEval);
    }
  };

  const GLOBAL_BUNDLE_REV = "realdata-colab-v1";

  async function loadModelBundle() {
    const savedRev = await window.HealthStorage.getKV("custom_model_rev");
    const custom = savedRev === GLOBAL_BUNDLE_REV ? await window.HealthStorage.getKV("custom_model_bundle") : null;
    if (custom && custom.weights) {
      modelBundle = custom;
    } else {
      const resp = await fetch("./data/model_bundle.json", { cache: "no-cache" });
      modelBundle = await resp.json();
    }
    const tag = document.getElementById("activeModelTag");
    if (tag) tag.textContent = appMode === "demo" ? "Demo Mode" : "Ready";
  }

  function updateWatchStatusUI(mode, label) {
    const iconCircle = document.getElementById("watchIconCircle");
    const statusLabel = document.getElementById("watchStatusLabel");
    const stripPill = document.getElementById("watchStripPill");
    const demoBtn = document.getElementById("demoStreamBtn");
    const demoText = document.getElementById("demoStreamText");

    if (mode === "ble") {
      iconCircle.classList.add("live");
      statusLabel.textContent = label;
      stripPill.textContent = "Live";
    } else {
      iconCircle.classList.remove("live");
      statusLabel.textContent = "Connect Watch or Band";
      stripPill.textContent = "Bluetooth";
    }

    if (demoBtn && demoText) {
      const streaming = mode === "demo";
      demoBtn.classList.toggle("streaming", streaming);
      demoText.textContent = streaming ? "Live Pulse On" : "Live Pulse";
    }
  }

  function handleWatchPacket(packet) {
    currentSample.resting_hr = packet.hr;
    if (packet.hrv_rmssd) currentSample.hrv_rmssd = packet.hrv_rmssd;
    if (packet.posture) currentSample.posture = packet.posture;
    if (packet.motion_variance !== undefined) currentSample.motion_variance = packet.motion_variance;
    if (currentSample.standing_hr < packet.hr && currentSample.posture !== "standing") {
      currentSample.standing_hr = packet.hr + 10;
    }
    syncFormFromSample(currentSample);
    evaluateAndRender(currentSample, packet.source, true);
  }

  async function evaluateAndRender(sample, source = "manual", persist = true) {
    if (!modelBundle) return;
    if (persist && window.HealthWeather && !sample.thermal_history) {
      sample.thermal_history = await window.HealthWeather.pushThermalSample(
        sample.body_temp ?? 36.6,
        sample.room_temp ?? 23.0,
        sample.humidity ?? 50.0
      );
    }
    const res = window.HealthAI.evaluateScreening(sample, modelBundle);
    latestEval = res;

    if (persist) {
      const rec = { timestamp: res.timestamp, source, sample: { ...sample }, eval: res };
      await window.HealthStorage.saveRecord(rec);
      historyRecords.push(rec);
      if (historyRecords.length > 120) historyRecords.shift();
    }

    renderMonitorTab(sample, res);
    renderDashboardTab(res);
  }

  function renderMonitorTab(sample, res) {
    const hr = Math.round(sample.resting_hr);
    document.getElementById("heroBpm").textContent = hr;

    // Sync heartbeat animation speed to actual BPM (capped smoothly)
    const beatSec = Math.max(0.42, Math.min(1.2, 60 / Math.max(45, hr))).toFixed(2) + "s";
    document.documentElement.style.setProperty("--beat-sec", beatSec);

    const statusKey = !res.sqi.is_adequate_quality ? "sqi" : String(res.overall_level);
    document.getElementById("heroWidget").className = `hero-widget status-${statusKey}`;
    const pill = document.getElementById("heroStatusPill");
    pill.className = `hero-status-pill status-${statusKey}`;
    pill.textContent = res.overall_label;

    document.getElementById("heroTitle").textContent = res.hero_title;
    document.getElementById("heroMeta").textContent = `${res.context.name} · ${res.sqi.is_adequate_quality ? "Clean Signal" : "Noisy Signal"}`;

    // 3 Animated Ring Widgets
    ["dehydration", "pots", "heart_failure"].forEach((key) => {
      const c = res.conditions[key];
      const pct = !res.sqi.is_adequate_quality ? 0 : c.risk_percent;
      const offset = RING_CIRCUMFERENCE * (1 - pct / 100);
      document.getElementById(`ringFill-${key}`).style.strokeDashoffset = offset.toFixed(2);
      document.getElementById(`ringPct-${key}`).textContent = !res.sqi.is_adequate_quality ? "--" : `${pct}%`;

      const wordEl = document.getElementById(`ringWord-${key}`);
      const cls = !res.sqi.is_adequate_quality ? "sqi" : c.alert_level === 2 ? "risk" : c.alert_level === 1 ? "warn" : "ok";
      wordEl.className = `ring-word ${cls}`;
      wordEl.textContent = c.short_word;
    });

    // 6 Bento Metric Widgets
    const delta = Math.round(res.conditions.pots.stand_delta_bpm);
    document.getElementById("bentoStand").innerHTML = `${delta >= 0 ? "+" : ""}${delta} <small>bpm</small>`;
    document.getElementById("bentoStandTag").textContent = delta >= 30 ? "High Spike" : delta >= 20 ? "Mild Rise" : "Normal";

    document.getElementById("bentoBP").textContent = `${res.bp.systolic}/${res.bp.diastolic}`;
    document.getElementById("bentoBPTag").textContent = res.bp.label;

    const waterL = (Number(sample.water_ml) / 1000).toFixed(1);
    const waterPct = Math.max(8, Math.min(95, (Number(sample.water_ml) / 2500) * 100));
    document.getElementById("bentoWater").innerHTML = `${waterL} <small>L</small>`;
    document.getElementById("waterFillBg").style.height = `${waterPct.toFixed(0)}%`;
    document.getElementById("bentoWaterTag").textContent = Number(sample.water_ml) < 1000 ? "Very Low" : Number(sample.water_ml) < 1600 ? "Low" : "Hydrated";

    const steps = Math.round(sample.steps_today);
    const normalSteps = Math.max(1, Number(sample.normal_daily_steps || 8000));
    document.getElementById("bentoSteps").textContent = steps.toLocaleString();
    document.getElementById("bentoStepsBar").style.width = `${Math.min(100, Math.round((steps / normalSteps) * 100))}%`;

    document.getElementById("bentoSpo2").innerHTML = `${Number(sample.spo2).toFixed(0)} <small>%</small>`;
    document.getElementById("bentoTemp").innerHTML = `${Number(sample.body_temp).toFixed(1)} <small>°C</small>`;

    const tempCard = document.getElementById("bentoTempCard");
    const roomTag = document.getElementById("bentoRoomTag");
    const th = res.thermal || { level: 0, status: "Balanced" };
    tempCard.classList.remove("alert-warn", "alert-risk");
    roomTag.classList.remove("warn", "risk");
    if (th.level === 2) {
      tempCard.classList.add("alert-risk");
      roomTag.classList.add("risk");
      roomTag.textContent = th.status;
    } else if (th.level === 1) {
      tempCard.classList.add("alert-warn");
      roomTag.classList.add("warn");
      roomTag.textContent = th.status;
    } else {
      roomTag.textContent = `Outside ${Math.round(sample.room_temp)}°C`;
    }

    // Demo Watch Contrast Pill
    document.getElementById("stdWatchText").textContent = res.standard_watch.alarm ? "Alarm Fired" : "Quiet";
    document.getElementById("ourAiText").textContent = res.overall_label;
  }

  window.openExplainDialog = function (key) {
    if (!latestEval) return;
    const names = { dehydration: "Dehydration", pots: "POTS Orthostatic Check", heart_failure: "Heart Health & Strain" };
    const c = latestEval.conditions[key];
    document.getElementById("explainTitle").textContent = names[key];
    document.getElementById("explainPct").textContent = latestEval.sqi.is_adequate_quality ? `${c.risk_percent}%` : "--";

    const badge = document.getElementById("explainBadge");
    const cls = !latestEval.sqi.is_adequate_quality ? "sqi" : c.alert_level === 2 ? "risk" : c.alert_level === 1 ? "warn" : "ok";
    badge.className = `explain-badge ring-word ${cls}`;
    badge.textContent = c.status_label;

    document.getElementById("explainFactors").innerHTML = (c.factor_chips || [])
      .map((f) => `<span class="f-chip ${f.tone}">${f.text}</span>`)
      .join("");
    document.getElementById("explainWhy").textContent = c.why;
    document.getElementById("explainAction").textContent = c.action;
    document.getElementById("explainDisclaimer").textContent = latestEval.disclaimer;
    window.openSheet("explainDialog");
  };

  window.openThermalDialog = function () {
    if (!latestEval || !latestEval.thermal) return;
    const th = latestEval.thermal;
    document.getElementById("explainTitle").textContent = "Body Heat & Weather";
    document.getElementById("explainPct").textContent = `${th.live_body_temp.toFixed(1)}°C`;

    const badge = document.getElementById("explainBadge");
    const cls = th.level === 2 ? "risk" : th.level === 1 ? "warn" : "ok";
    badge.className = `explain-badge ring-word ${cls}`;
    badge.textContent = th.status;

    const chips = [
      { text: `2-Hr Avg Body · ${th.avg_body_temp_2h.toFixed(1)}°C`, tone: th.avg_body_temp_2h >= 37.3 ? "warn" : "ok" },
      { text: `Outside · ${Math.round(th.live_outside_temp)}°C`, tone: th.live_outside_temp >= 32 ? "warn" : "ok" },
      { text: `Feels Like · ${Math.round(th.live_heat_index)}°C`, tone: th.live_heat_index >= 32 ? "bad" : "ok" },
      { text: `Humidity · ${th.live_humidity}%`, tone: "ok" }
    ];
    document.getElementById("explainFactors").innerHTML = chips
      .map((f) => `<span class="f-chip ${f.tone}">${f.text}</span>`)
      .join("");
    document.getElementById("explainWhy").textContent = th.why;
    document.getElementById("explainAction").textContent = th.action;
    document.getElementById("explainDisclaimer").textContent = latestEval.disclaimer;
    window.openSheet("explainDialog");
  };

  window.openManualDialog = function () {
    document.getElementById("m_rest_hr").value = Math.round(currentSample.resting_hr);
    document.getElementById("m_stand_hr").value = Math.round(currentSample.standing_hr);
    document.getElementById("m_sys_bp").value = Math.round(currentSample.systolic_bp ?? 118);
    document.getElementById("m_dia_bp").value = Math.round(currentSample.diastolic_bp ?? 76);
    document.getElementById("m_body_temp").value = Number(currentSample.body_temp ?? 36.6).toFixed(1);
    document.getElementById("m_room_temp").value = Math.round(currentSample.room_temp);
    document.getElementById("m_humidity").value = Math.round(currentSample.humidity ?? 50);
    document.getElementById("m_water").value = Math.round(currentSample.water_ml);
    document.getElementById("m_steps").value = Math.round(currentSample.steps_today);
    document.getElementById("m_drift").value = currentSample.hr_drift_days;
    document.getElementById("m_dizzy").checked = Boolean(currentSample.dizzy_standing);
    document.getElementById("m_breathless").checked = Boolean(currentSample.woke_up_breathless);
    document.getElementById("m_fatigue").checked = Boolean(currentSample.extreme_fatigue);
    document.getElementById("m_sustained_2h").checked = false;
    document.getElementById("m_exercise").checked = currentSample.posture === "exercise";
    document.getElementById("m_shaky").checked = Boolean(currentSample.sensor_shaky);
    window.openSheet("manualDialog");
  };

  window.applyManualDialog = async function () {
    watchSync.stopDemoStream();
    const isEx = document.getElementById("m_exercise").checked;
    const isShaky = document.getElementById("m_shaky").checked;
    const bodyTemp = Number(document.getElementById("m_body_temp").value || 36.6);
    const outTemp = Number(document.getElementById("m_room_temp").value || 23);
    const humidity = Number(document.getElementById("m_humidity").value || 50);
    const sustained2h = document.getElementById("m_sustained_2h").checked;

    let thermalHistory = null;
    if (sustained2h && window.HealthThermal) {
      const hi = window.HealthThermal.computeHeatIndexC(outTemp, humidity);
      thermalHistory = Array.from({ length: 5 }, () => ({
        body_temp: bodyTemp,
        outside_temp: outTemp,
        humidity: humidity,
        heat_index: hi
      }));
    } else if (window.HealthThermal) {
      // Single live spike against calm 2-hour history to demonstrate anti-fuss suppression
      thermalHistory = [
        { body_temp: 36.6, outside_temp: 23, humidity: 50, heat_index: 23 },
        { body_temp: 36.6, outside_temp: 23, humidity: 50, heat_index: 23 },
        { body_temp: 36.7, outside_temp: 24, humidity: 50, heat_index: 24 },
        { body_temp: bodyTemp, outside_temp: outTemp, humidity: humidity, heat_index: window.HealthThermal.computeHeatIndexC(outTemp, humidity) }
      ];
    }

    currentSample = {
      ...currentSample,
      resting_hr: Number(document.getElementById("m_rest_hr").value || 70),
      standing_hr: Number(document.getElementById("m_stand_hr").value || 80),
      systolic_bp: Number(document.getElementById("m_sys_bp").value || 118),
      diastolic_bp: Number(document.getElementById("m_dia_bp").value || 76),
      body_temp: bodyTemp,
      humidity: humidity,
      thermal_history: thermalHistory,
      water_ml: Number(document.getElementById("m_water").value || 2000),
      hours_without_water: Number(document.getElementById("m_water").value || 2000) < 1200 ? 6.5 : 1.5,
      room_temp: outTemp,
      steps_today: Number(document.getElementById("m_steps").value || 8000),
      hr_drift_days: Number(document.getElementById("m_drift").value || 0),
      dizzy_standing: document.getElementById("m_dizzy").checked,
      woke_up_breathless: document.getElementById("m_breathless").checked,
      extreme_fatigue: document.getElementById("m_fatigue").checked,
      posture: isEx ? "exercise" : "sitting",
      met_mean: isEx ? 7.2 : 1.3,
      sensor_shaky: isShaky,
      kurtosis: isShaky ? 1.05 : 3.0,
      skewness: isShaky ? -1.8 : 0.5,
      perfusion_index_pct: isShaky ? 0.12 : 1.2,
      motion_variance: isShaky ? 1.35 : (isEx ? 0.25 : 0.07),
      persistence_dehyd: 180,
      persistence_pots: 3,
      persistence_hf: 1800
    };
    syncFormFromSample(currentSample);
    await evaluateAndRender(currentSample, "manual_demo", true);
    window.closeSheet("manualDialog");
  };

  function renderDashboardTab(res) {
    const freezeBadge = document.getElementById("baselineFreezeBadge");
    if (res.baseline.frozen) {
      freezeBadge.textContent = res.baseline.freeze_reason === "Fever detected"
        ? "Paused · Fever"
        : res.baseline.freeze_reason === "Noisy signal"
          ? "Paused · Watch Shaky"
          : "Paused · Risk Active";
    } else {
      freezeBadge.textContent = "Tracking Normal";
    }

    document.getElementById("sqiInspectorRow").innerHTML = `
      <span class="sqi-chip">Watch Signal: ${res.sqi.is_adequate_quality ? "Clear" : "Shaky"}</span>
      <span class="sqi-chip">Activity: ${res.context.name}</span>
      <span class="sqi-chip">Usual Pulse: ${res.baseline.median_hr} bpm</span>
      <span class="sqi-chip">Blood Pressure: ${res.bp.systolic}/${res.bp.diastolic}</span>
    `;

    const names = { dehydration: "Dehydration", pots: "POTS", heart_failure: "Heart Health" };
    document.getElementById("gatesMatrix").innerHTML = ["dehydration", "pots", "heart_failure"].map((k) => {
      const c = res.conditions[k];
      const statusCls = !res.sqi.is_adequate_quality ? "sqi" : c.alert_level === 2 ? "risk" : c.alert_level === 1 ? "warn" : "ok";
      const statusWord = !res.sqi.is_adequate_quality
        ? "Hold Still"
        : c.alert_level === 2
          ? "Needs Attention"
          : c.alert_level === 1
            ? "Watch Closely"
            : "Clear";
      const signalNote = c.gates.sqi_gate ? "Signal steady" : "Watch shaky";
      const trendNote = c.gates.persistence_gate ? "Confirmed pattern" : "Brief check";
      return `
        <div class="gate-box">
          <div class="gate-box-top">
            <h3>${names[k]}</h3>
            <span class="ring-word ${statusCls}">${statusWord}</span>
          </div>
          <div class="gate-tags">
            <span class="g-tag">${signalNote}</span>
            <span class="g-tag">${trendNote}</span>
          </div>
        </div>`;
    }).join("");

    window.HealthCharts.renderXAIBars(document.getElementById("xaiBarsContainer"), res.attributions, activeXaiHead);
    window.HealthCharts.drawTelemetryChart(document.getElementById("hrChartCanvas"), historyRecords);
    window.HealthCharts.drawRiskTrendChart(document.getElementById("riskChartCanvas"), historyRecords);
    renderHistoryTable();
  }

  function renderBenchmarks() {
    if (!modelBundle || !modelBundle.benchmarks) return;
    const b = modelBundle.benchmarks;
    const s = b.stages;
    document.getElementById("benchCohortMeta").textContent = `${b.test_subjects} People · ${b.test_patient_days} Days`;

    const rows = [
      { name: "Standard Watch (Fixed Limit)", m: s.stage_a_standard_watch, hl: false },
      { name: "General Population", m: s.stage_b_population_ml, hl: false },
      { name: "Personal Range", m: s.stage_c_personal_linear, hl: false },
      { name: "Smart Multi-Signal (Ours)", m: s.stage_d_multimodal_ai, hl: true }
    ].filter((r) => r.m);

    document.querySelector("#benchmarkTable tbody").innerHTML = rows.map((r) => `
      <tr class="${r.hl ? "highlight" : ""}">
        <td>${r.name}</td>
        <td>${(r.m.sensitivity * 100).toFixed(1)}%</td>
        <td>${(r.m.specificity * 100).toFixed(1)}%</td>
        <td>${(r.m.f1 * 100).toFixed(0)}%</td>
        <td>${r.m.far_per_day.toFixed(2)}</td>
      </tr>
    `).join("");
  }

  function humanSourceName(src) {
    if (!src) return "Check";
    if (src === "ble") return "Watch";
    if (src === "demo") return "Live Pulse";
    if (src === "watch_file") return "Imported File";
    if (src === "check") return "Self Check";
    if (src === "manual_demo") return "Manual Test";
    if (src.startsWith("demo_")) return "Demo Preset";
    return "Check";
  }

  function renderHistoryTable() {
    const tbody = document.querySelector("#historyTable tbody");
    if (!tbody) return;
    const recent = [...historyRecords].reverse().slice(0, 20);
    tbody.innerHTML = recent.map((r) => `
      <tr>
        <td>${new Date(r.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}</td>
        <td>${humanSourceName(r.source)}</td>
        <td>${Math.round(r.sample.resting_hr)} / ${Math.round(r.sample.standing_hr)} bpm</td>
        <td>${Math.round(r.sample.systolic_bp ?? 118)}/${Math.round(r.sample.diastolic_bp ?? 76)}</td>
        <td>${r.eval?.overall_label || ""}</td>
      </tr>
    `).join("");
  }

  function syncFormFromSample(s) {
    document.getElementById("in_resting_hr").value = Math.round(s.resting_hr);
    document.getElementById("in_standing_hr").value = Math.round(s.standing_hr);
    document.getElementById("in_sys_bp").value = Math.round(s.systolic_bp ?? 118);
    document.getElementById("in_dia_bp").value = Math.round(s.diastolic_bp ?? 76);
    document.getElementById("in_water_ml").value = Math.round(s.water_ml);
    document.getElementById("in_hours_no_water").value = s.hours_without_water;
    document.getElementById("in_room_temp").value = s.room_temp;
    document.getElementById("in_steps_today").value = Math.round(s.steps_today);
    document.getElementById("in_normal_steps").value = Math.round(s.normal_daily_steps);
    document.getElementById("in_hr_drift").value = s.hr_drift_days;
    document.getElementById("in_spo2").value = s.spo2;
    document.getElementById("in_activity_mode").value = s.posture === "exercise" ? "exercise" : s.posture === "standing" ? "standing" : s.posture === "supine" ? "supine" : "resting";

    setSym("dizzy", Boolean(s.dizzy_standing));
    setSym("breathless", Boolean(s.woke_up_breathless));
    setSym("racing", Boolean(s.heart_racing));
    setSym("fatigue", Boolean(s.extreme_fatigue));
    setSym("shaky", Boolean(s.sensor_shaky));
  }

  function readFormIntoSample() {
    const mode = document.getElementById("in_activity_mode").value;
    const metMap = { resting: 1.3, standing: 1.4, supine: 1.1, exercise: 7.2 };
    const s = {
      ...currentSample,
      resting_hr: Number(document.getElementById("in_resting_hr").value || 69),
      standing_hr: Number(document.getElementById("in_standing_hr").value || 79),
      systolic_bp: Number(document.getElementById("in_sys_bp").value || 118),
      diastolic_bp: Number(document.getElementById("in_dia_bp").value || 76),
      water_ml: Number(document.getElementById("in_water_ml").value || 2000),
      hours_without_water: Number(document.getElementById("in_hours_no_water").value || 1.5),
      room_temp: Number(document.getElementById("in_room_temp").value || 23),
      steps_today: Number(document.getElementById("in_steps_today").value || 8000),
      normal_daily_steps: Number(document.getElementById("in_normal_steps").value || 8000),
      hr_drift_days: Number(document.getElementById("in_hr_drift").value || 0),
      spo2: Number(document.getElementById("in_spo2").value || 98),
      posture: mode === "resting" ? "sitting" : mode,
      met_mean: metMap[mode] || 1.3,
      dizzy_standing: symState.dizzy,
      woke_up_breathless: symState.breathless,
      heart_racing: symState.racing,
      extreme_fatigue: symState.fatigue,
      sensor_shaky: symState.shaky,
      persistence_dehyd: 180,
      persistence_pots: 3,
      persistence_hf: 1800
    };
    if (!s.sensor_shaky) {
      s.kurtosis = 3.0;
      s.skewness = 0.5;
      s.perfusion_index_pct = 1.2;
      s.motion_variance = mode === "exercise" ? 0.25 : 0.08;
    }
    currentSample = s;
    return s;
  }

  window.switchTab = function (tabName) {
    document.querySelectorAll(".tab-panel").forEach((el) => el.classList.remove("active"));
    document.getElementById(`tab-${tabName}`).classList.add("active");
    document.querySelectorAll(".nav-btn").forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === tabName));
    if (tabName === "dashboard" && latestEval) renderDashboardTab(latestEval);
  };

  window.setSym = function (key, val) {
    symState[key] = val;
    document.getElementById(`tog_${key}_no`).classList.toggle("active", !val);
    document.getElementById(`tog_${key}_yes`).classList.toggle("active", val);
  };

  window.runManualCheck = async function () {
    const s = readFormIntoSample();
    await evaluateAndRender(s, "check", true);
    window.switchTab("monitor");
  };

  window.applyScenario = async function (id) {
    watchSync.stopDemoStream();
    currentSample = { ...window.HealthAI.SCENARIOS[id] };
    document.querySelectorAll(".demo-chips .chip").forEach((b) => b.classList.toggle("active", b.dataset.sc === id));
    syncFormFromSample(currentSample);
    await evaluateAndRender(currentSample, `demo_${id}`, true);
  };

  window.selectXaiHead = function (head) {
    activeXaiHead = head;
    ["dehydration", "pots", "heart_failure"].forEach((k) => {
      document.getElementById(`xai_btn_${k}`).classList.toggle("active", k === head);
    });
    if (latestEval) {
      window.HealthCharts.renderXAIBars(document.getElementById("xaiBarsContainer"), latestEval.attributions, activeXaiHead);
    }
  };

  window.startStandTest = function (seconds) {
    if (standTimerInterval) clearInterval(standTimerInterval);
    const baseline = Number(document.getElementById("in_resting_hr").value || currentSample.resting_hr);
    document.getElementById("standBaselineDisplay").textContent = `${Math.round(baseline)} bpm`;
    let remaining = seconds;
    let peakStand = baseline + 10;

    document.getElementById("standTimerDisplay").textContent = `${remaining}s`;
    standTimerInterval = setInterval(async () => {
      remaining -= 1;
      const liveHr = watchSync.mode === "ble" || watchSync.mode === "demo"
        ? watchSync.lastLiveReading.hr
        : Number(document.getElementById("in_standing_hr").value || baseline + 12);
      peakStand = Math.max(peakStand, liveHr);
      document.getElementById("standPeakDisplay").textContent = `${Math.round(peakStand)} bpm`;
      document.getElementById("standDeltaDisplay").textContent = `+${Math.round(peakStand - baseline)} bpm`;

      if (remaining <= 0) {
        clearInterval(standTimerInterval);
        standTimerInterval = null;
        document.getElementById("standTimerDisplay").textContent = "Done";
        document.getElementById("in_standing_hr").value = Math.round(peakStand);
        document.getElementById("in_activity_mode").value = "standing";
        await window.runManualCheck();
      } else {
        document.getElementById("standTimerDisplay").textContent = `${remaining}s`;
      }
    }, 1000);
  };

  window.enablePhoneMotion = async function () {
    try {
      await watchSync.enablePhoneSensors();
      document.getElementById("standTimerDisplay").textContent = "Motion On";
    } catch (err) {
      alert(err.message);
    }
  };

  window.openWatchDialog = function () {
    const note = document.getElementById("bleSupportNote");
    note.textContent = watchSync.isBluetoothSupported()
      ? "Supports standard Bluetooth watches and chest straps broadcasting Heart Rate (0x180D)."
      : "Bluetooth pairing requires Chrome or Edge over HTTPS / localhost. Watch file import works on every browser.";
    window.openSheet("watchDialog");
  };

  window.pairRealBLEWatch = async function () {
    try {
      await watchSync.connectBLEWatch();
      window.closeSheet("watchDialog");
    } catch (err) {
      alert(err.message);
    }
  };

  window.toggleDemoStream = function () {
    if (watchSync.mode === "demo") {
      watchSync.stopDemoStream();
    } else {
      watchSync.startDemoStream(() => currentSample);
    }
  };

  window.handleWatchFileImport = function (event) {
    const file = event.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const imported = watchSync.parseWatchExportFile(file.name, reader.result);
        currentSample = { ...currentSample, ...imported };
        syncFormFromSample(currentSample);
        await evaluateAndRender(currentSample, "watch_file", true);
        window.switchTab("monitor");
      } catch (err) {
        alert(`Could not read watch file: ${err.message}`);
      }
    };
    reader.readAsText(file);
  };

  window.handleModelBundleImport = function (event) {
    const file = event.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const parsed = JSON.parse(reader.result);
        if (!parsed.weights || !parsed.normalization) throw new Error("Invalid model_bundle.json");
        modelBundle = parsed;
        await window.HealthStorage.setKV("custom_model_bundle", parsed);
        await window.HealthStorage.setKV("custom_model_rev", GLOBAL_BUNDLE_REV);
        document.getElementById("activeModelTag").textContent = "Custom Model Loaded";
        renderBenchmarks();
        await evaluateAndRender(currentSample, "colab_model", true);
        alert("Updated screening model loaded for offline use.");
      } catch (err) {
        alert(`Invalid model file: ${err.message}`);
      }
    };
    reader.readAsText(file);
  };

  window.exportCSV = () => window.HealthExport.downloadCSV(historyRecords);
  window.exportJSON = () => window.HealthExport.downloadJSON(historyRecords, modelBundle);
  window.exportPDF = () => window.HealthExport.printReport(historyRecords[historyRecords.length - 1]);
  window.clearHistory = async () => {
    await window.HealthStorage.clearRecords();
    historyRecords = [];
    renderHistoryTable();
    if (latestEval) renderDashboardTab(latestEval);
  };

  window.renderGuide = function (key) {
    const g = window.HealthGuideData[key];
    ["dehydration", "pots", "heart_failure"].forEach((k) => {
      document.getElementById(`gtab_${k}`).classList.toggle("active", k === key);
    });
    document.getElementById("guideContentCard").innerHTML = `
      <div class="card-head">
        <h2>${g.title}</h2>
        <span class="badge-pill">${g.badge}</span>
      </div>
      <div class="guide-section"><h3>What It Is</h3><p>${g.whatIsIt}</p></div>
      <div class="guide-section"><h3>Watch &amp; Body Signs</h3><ul>${g.watchSigns.map((i) => `<li>${i}</li>`).join("")}</ul></div>
      <div class="guide-section"><h3>Daily Precautions</h3><ul>${g.precautions.map((i) => `<li>${i}</li>`).join("")}</ul></div>
      <div class="guide-section guide-urgent"><h3>When to Get Medical Help</h3><ul>${g.seekCare.map((i) => `<li>${i}</li>`).join("")}</ul></div>
    `;
  };

  document.addEventListener("DOMContentLoaded", init);
})();
