(function (global) {
  "use strict";

  function triggerDownload(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }, 150);
  }

  function downloadCSV(records) {
    const headers = [
      "timestamp", "source", "context", "sqi_composite", "sqi_adequate",
      "resting_hr", "standing_hr", "stand_delta", "hrv_rmssd", "spo2", "body_temp",
      "water_ml", "room_temp", "steps_today", "hr_drift_days",
      "baseline_hr", "z_hr", "dehydration_pct", "pots_pct", "hf_pct",
      "overall_level", "overall_label", "standard_watch_alarm", "suppressed_flag"
    ];
    const lines = [headers.join(",")];
    for (const r of records) {
      const s = r.sample || {};
      const e = r.eval || {};
      const c = e.conditions || {};
      const row = [
        e.timestamp || r.timestamp || "",
        r.source || "manual",
        e.context?.name || "",
        e.sqi?.sqi_composite ?? "",
        e.sqi?.is_adequate_quality ?? "",
        s.resting_hr ?? "",
        s.standing_hr ?? "",
        c.pots?.stand_delta_bpm ?? "",
        s.hrv_rmssd ?? "",
        s.spo2 ?? "",
        s.body_temp ?? "",
        s.water_ml ?? "",
        s.room_temp ?? "",
        s.steps_today ?? "",
        s.hr_drift_days ?? "",
        e.baseline?.median_hr ?? "",
        e.baseline?.z_hr ?? "",
        c.dehydration?.risk_percent ?? "",
        c.pots?.risk_percent ?? "",
        c.heart_failure?.risk_percent ?? "",
        e.overall_level ?? "",
        `"${(e.overall_label || "").replace(/"/g, '""')}"`,
        e.standard_watch?.alarm ?? "",
        e.suppressed_flag || ""
      ];
      lines.push(row.join(","));
    }
    const stamp = new Date().toISOString().slice(0, 10);
    triggerDownload(`healthscreen_telemetry_${stamp}.csv`, lines.join("\n"), "text/csv;charset=utf-8");
  }

  function downloadJSON(records, bundleInfo) {
    const payload = {
      exported_at: new Date().toISOString(),
      model: {
        name: bundleInfo?.model_name,
        trained_on: bundleInfo?.trained_on,
        benchmarks: bundleInfo?.benchmarks
      },
      record_count: records.length,
      records: records
    };
    const stamp = new Date().toISOString().slice(0, 10);
    triggerDownload(`healthscreen_archive_${stamp}.json`, JSON.stringify(payload, null, 2), "application/json");
  }

  function printReport(latestRecord) {
    if (!latestRecord) {
      window.print();
      return;
    }
    const box = document.getElementById("printReportArea");
    if (box) {
      const s = latestRecord.sample || {};
      const e = latestRecord.eval || {};
      const c = e.conditions || {};
      box.innerHTML = `
        <div class="print-sheet">
          <h1>HealthScreen — Personal Health Summary</h1>
          <p><strong>Generated:</strong> ${new Date(e.timestamp || Date.now()).toLocaleString()}</p>
          <p><strong>Overall Status:</strong> ${e.overall_label} — ${e.summary}</p>
          <hr />
          <h3>Vitals &amp; Measurements</h3>
          <p>Resting Pulse: ${s.resting_hr} bpm (Usual Pulse: ${e.baseline?.median_hr} bpm) |
             Standing Pulse: ${s.standing_hr} bpm (&Delta; +${c.pots?.stand_delta_bpm} bpm) |
             Blood Pressure: ${e.bp?.systolic ?? 118}/${e.bp?.diastolic ?? 76} mmHg |
             Oxygen: ${s.spo2}% | Temp: ${s.body_temp}&deg;C | Steps: ${s.steps_today} | Water: ${s.water_ml} ml</p>
          <h3>Health Check Breakdown</h3>
          <ul>
            <li><strong>Dehydration (${c.dehydration?.risk_percent}% — ${c.dehydration?.status_label}):</strong> ${c.dehydration?.why} <em>Next step:</em> ${c.dehydration?.action}</li>
            <li><strong>POTS (${c.pots?.risk_percent}% — ${c.pots?.status_label}):</strong> ${c.pots?.why} <em>Next step:</em> ${c.pots?.action}</li>
            <li><strong>Heart Health (${c.heart_failure?.risk_percent}% — ${c.heart_failure?.status_label}):</strong> ${c.heart_failure?.why} <em>Next step:</em> ${c.heart_failure?.action}</li>
          </ul>
          <p class="print-disclaimer">${e.disclaimer || ""}</p>
        </div>`;
    }
    window.print();
  }

  global.HealthExport = { downloadCSV, downloadJSON, printReport };
})(typeof window !== "undefined" ? window : globalThis);
