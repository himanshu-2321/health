(function (global) {
  "use strict";

  function isDarkActive() {
    const meta = document.querySelector('meta[name="color-scheme"]');
    const content = meta ? meta.getAttribute("content") : "light dark";
    if (content === "dark") return true;
    if (content === "light") return false;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  }

  function themeColors() {
    const dark = isDarkActive();
    return dark
      ? {
          ink: "#F5F5F7",
          muted: "#98989D",
          accent: "#0A84FF",
          ok: "#30D158",
          warn: "#FF9F0A",
          risk: "#FF453A",
          border: "rgba(255, 255, 255, 0.12)"
        }
      : {
          ink: "#111827",
          muted: "#6B7280",
          accent: "#007AFF",
          ok: "#248A3D",
          warn: "#C96A00",
          risk: "#D70015",
          border: "rgba(15, 23, 42, 0.08)"
        };
  }

  function drawTelemetryChart(canvas, records) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 320;
    const h = canvas.clientHeight || 185;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const tc = themeColors();
    const pad = { top: 14, right: 14, bottom: 22, left: 34 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    if (!records || records.length === 0) {
      ctx.fillStyle = tc.muted;
      ctx.font = "12px -apple-system, sans-serif";
      ctx.fillText("Your heart rate history will appear here.", pad.left, h / 2);
      return;
    }

    const hrs = records.map((r) => Number(r.sample?.resting_hr ?? 68));
    const bases = records.map((r) => Number(r.eval?.baseline?.median_hr ?? 68));
    const mads = records.map((r) => Number(r.eval?.baseline?.mad_hr ?? 3.0));
    const upper = bases.map((b, i) => b + 2 * 1.4826 * mads[i]);
    const lower = bases.map((b, i) => b - 2 * 1.4826 * mads[i]);

    const allVals = hrs.concat(upper, lower);
    const minY = Math.floor(Math.min(...allVals) - 6);
    const maxY = Math.ceil(Math.max(...allVals) + 6);
    const spanY = Math.max(10, maxY - minY);

    const xAt = (i) => pad.left + (records.length === 1 ? pw / 2 : (i / (records.length - 1)) * pw);
    const yAt = (v) => pad.top + ph - ((v - minY) / spanY) * ph;

    ctx.strokeStyle = tc.border;
    ctx.lineWidth = 1;
    ctx.fillStyle = tc.muted;
    ctx.font = "10px -apple-system, sans-serif";
    for (let k = 0; k <= 3; k++) {
      const val = minY + (spanY * k) / 3;
      const y = yAt(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(w - pad.right, y);
      ctx.stroke();
      ctx.fillText(Math.round(val), 4, y + 3);
    }

    // Usual Pulse Range Band
    ctx.fillStyle = "rgba(0, 122, 255, 0.14)";
    if (records.length === 1) {
      const yTop = yAt(upper[0]);
      const yBot = yAt(lower[0]);
      ctx.fillRect(pad.left, yTop, pw, Math.max(4, yBot - yTop));
      ctx.strokeStyle = tc.accent;
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(pad.left, yAt(bases[0]));
      ctx.lineTo(w - pad.right, yAt(bases[0]));
      ctx.stroke();
      ctx.setLineDash([]);
    } else {
      ctx.beginPath();
      upper.forEach((v, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(v)) : ctx.lineTo(xAt(i), yAt(v))));
      for (let i = lower.length - 1; i >= 0; i--) ctx.lineTo(xAt(i), yAt(lower[i]));
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = tc.accent;
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      bases.forEach((v, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(v)) : ctx.lineTo(xAt(i), yAt(v))));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.strokeStyle = tc.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    hrs.forEach((v, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(v)) : ctx.lineTo(xAt(i), yAt(v))));
    ctx.stroke();

    records.forEach((r, i) => {
      const lvl = r.eval?.overall_level ?? 0;
      const sqiOk = r.eval?.sqi?.is_adequate_quality ?? true;
      ctx.fillStyle = !sqiOk ? tc.muted : lvl === 2 ? tc.risk : lvl === 1 ? tc.warn : tc.ok;
      ctx.beginPath();
      ctx.arc(xAt(i), yAt(hrs[i]), 3.5, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  function drawRiskTrendChart(canvas, records) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 320;
    const h = canvas.clientHeight || 185;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const tc = themeColors();
    const pad = { top: 14, right: 14, bottom: 22, left: 36 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    if (!records || records.length === 0) {
      ctx.fillStyle = tc.muted;
      ctx.font = "12px -apple-system, sans-serif";
      ctx.fillText("Risk trends will appear after your first check.", pad.left, h / 2);
      return;
    }

    const xAt = (i) => pad.left + (records.length === 1 ? pw / 2 : (i / (records.length - 1)) * pw);
    const yAt = (pct) => pad.top + ph - (pct / 100) * ph;

    ctx.strokeStyle = tc.border;
    ctx.lineWidth = 1;
    [0, 50, 100].forEach((v) => {
      ctx.beginPath();
      ctx.moveTo(pad.left, yAt(v));
      ctx.lineTo(w - pad.right, yAt(v));
      ctx.stroke();
    });

    ctx.strokeStyle = "rgba(255, 69, 58, 0.4)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.left, yAt(65));
    ctx.lineTo(w - pad.right, yAt(65));
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = tc.muted;
    ctx.font = "10px -apple-system, sans-serif";
    [0, 50, 100].forEach((v) => ctx.fillText(`${v}%`, 4, yAt(v) + 3));

    const series = [
      { key: "dehydration", color: "#007AFF" },
      { key: "pots", color: "#AF52DE" },
      { key: "heart_failure", color: "#FF2D55" }
    ];

    series.forEach((s) => {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      records.forEach((r, i) => {
        const val = Number(r.eval?.conditions?.[s.key]?.risk_percent ?? 0);
        if (i === 0) ctx.moveTo(xAt(i), yAt(val));
        else ctx.lineTo(xAt(i), yAt(val));
      });
      ctx.stroke();
    });
  }

  function renderXAIBars(container, attributions, conditionKey) {
    if (!container) return;
    const items = (attributions && attributions[conditionKey]) || [];
    if (items.length === 0) {
      container.innerHTML = `<p class="sheet-note">Waiting for a steady watch reading.</p>`;
      return;
    }
    const maxAbs = Math.max(0.05, ...items.map((i) => i.abs_contribution));
    container.innerHTML = items.map((item) => {
      const pct = Math.max(10, Math.min(100, Math.round((item.abs_contribution / maxAbs) * 100)));
      const raising = item.contribution > 0.05;
      const dirText = raising ? "Raising risk" : "Keeping steady";
      const dirCls = raising ? "up" : "down";
      return `
        <div class="xai-row">
          <div class="xai-label">${item.label}</div>
          <div class="xai-track">
            <div class="xai-fill ${dirCls}" style="width:${pct}%"></div>
          </div>
          <span class="dir-pill ${dirCls}">${dirText}</span>
        </div>`;
    }).join("");
  }

  global.HealthCharts = {
    drawTelemetryChart,
    drawRiskTrendChart,
    renderXAIBars
  };
})(typeof window !== "undefined" ? window : globalThis);
