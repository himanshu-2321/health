(function (global) {
  "use strict";

  class WatchSyncManager {
    constructor(onUpdate, onStatus) {
      this.onUpdate = onUpdate;
      this.onStatus = onStatus;
      this.bleDevice = null;
      this.bleHrChar = null;
      this.demoTimer = null;
      this.mode = "manual"; // manual | ble | demo
      this.rrBuffer = [];
      this.phonePosture = null;
      this.phoneMotionVar = 0.06;
      this.lastLiveReading = {
        hr: 70,
        hrv_rmssd: 41,
        battery: null,
        deviceName: null
      };
    }

    isBluetoothSupported() {
      return typeof navigator !== "undefined" && Boolean(navigator.bluetooth);
    }

    async connectBLEWatch() {
      if (!this.isBluetoothSupported()) {
        throw new Error("Web Bluetooth requires Chrome/Edge over HTTPS or localhost (not available in iOS Safari).");
      }
      this.stopDemoStream();
      this.onStatus("scanning", "Scanning for BLE Watch...");

      const device = await navigator.bluetooth.requestDevice({
        filters: [{ services: ["heart_rate"] }],
        optionalServices: ["battery_service"]
      });

      this.bleDevice = device;
      device.addEventListener("gattserverdisconnected", () => {
        this.mode = "manual";
        this.onStatus("disconnected", "Watch disconnected");
      });

      const server = await device.gatt.connect();
      const hrService = await server.getPrimaryService("heart_rate");
      const hrChar = await hrService.getCharacteristic("heart_rate_measurement");
      this.bleHrChar = hrChar;

      hrChar.addEventListener("characteristicvaluechanged", (event) => {
        const parsed = this._parseHeartRatePacket(event.target.value);
        this.lastLiveReading.hr = parsed.hr;
        if (parsed.hrvRmssd !== null) this.lastLiveReading.hrv_rmssd = parsed.hrvRmssd;
        this.lastLiveReading.deviceName = device.name || "BLE Watch";
        this.onUpdate({
          source: "ble",
          deviceName: this.lastLiveReading.deviceName,
          hr: parsed.hr,
          hrv_rmssd: this.lastLiveReading.hrv_rmssd,
          battery: this.lastLiveReading.battery,
          posture: this.phonePosture,
          motion_variance: this.phoneMotionVar
        });
      });

      await hrChar.startNotifications();

      try {
        const battSvc = await server.getPrimaryService("battery_service");
        const battChar = await battSvc.getCharacteristic("battery_level");
        const battVal = await battChar.readValue();
        this.lastLiveReading.battery = battVal.getUint8(0);
      } catch (_) {
        this.lastLiveReading.battery = null;
      }

      this.mode = "ble";
      this.onStatus("ble", `${device.name || "BLE Watch"} Live`);
      return device.name || "BLE Watch";
    }

    disconnectBLE() {
      if (this.bleDevice && this.bleDevice.gatt && this.bleDevice.gatt.connected) {
        this.bleDevice.gatt.disconnect();
      }
      this.bleDevice = null;
      this.mode = "manual";
      this.onStatus("manual", "Manual / Ready");
    }

    _parseHeartRatePacket(dataView) {
      const flags = dataView.getUint8(0);
      const is16Bit = (flags & 0x01) !== 0;
      const hasEnergy = (flags & 0x08) !== 0;
      const hasRR = (flags & 0x10) !== 0;

      let offset = 1;
      let hr = 70;
      if (is16Bit) {
        hr = dataView.getUint16(offset, true);
        offset += 2;
      } else {
        hr = dataView.getUint8(offset);
        offset += 1;
      }
      if (hasEnergy) offset += 2;

      if (hasRR) {
        while (offset + 1 < dataView.byteLength) {
          // BLE GATT RR-Interval units are 1/1024 seconds -> convert to ms
          const rrMs = (dataView.getUint16(offset, true) / 1024.0) * 1000.0;
          if (rrMs >= 300 && rrMs <= 2000) {
            this.rrBuffer.push(rrMs);
            if (this.rrBuffer.length > 24) this.rrBuffer.shift();
          }
          offset += 2;
        }
      }

      let hrvRmssd = null;
      if (this.rrBuffer.length >= 4) {
        let sumSq = 0;
        for (let i = 1; i < this.rrBuffer.length; i++) {
          const diff = this.rrBuffer[i] - this.rrBuffer[i - 1];
          sumSq += diff * diff;
        }
        hrvRmssd = Math.round(Math.sqrt(sumSq / (this.rrBuffer.length - 1)) * 10) / 10;
      }
      return { hr, hrvRmssd };
    }

    async enablePhoneSensors() {
      if (typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
        const resp = await DeviceOrientationEvent.requestPermission();
        if (resp !== "granted") throw new Error("Motion permission denied");
      }
      window.addEventListener("deviceorientation", (ev) => {
        if (ev.beta !== null) {
          this.phonePosture = Math.abs(ev.beta) > 55 ? "standing" : "sitting";
        }
      });
      window.addEventListener("devicemotion", (ev) => {
        const a = ev.accelerationIncludingGravity;
        if (a && a.x !== null) {
          const mag = Math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
          const dev = Math.abs(mag - 9.81);
          this.phoneMotionVar = Math.round(Math.min(1.4, dev / 4.5) * 1000) / 1000;
        }
      });
      return true;
    }

    startDemoStream(baseSampleGetter) {
      this.disconnectBLE();
      this.stopDemoStream();
      this.mode = "demo";
      this.onStatus("demo", "Demo Watch Live (1 Hz)");
      let tick = 0;
      this.demoTimer = setInterval(() => {
        tick += 1;
        const base = baseSampleGetter();
        const jitter = Math.sin(tick * 0.6) * 1.4 + (Math.random() - 0.5) * 1.2;
        const hr = Math.round(Math.max(42, Math.min(210, Number(base.resting_hr) + jitter)));
        const hrv = Math.round(Math.max(10, Number(base.hrv_rmssd) + (Math.random() - 0.5) * 2.2) * 10) / 10;
        this.lastLiveReading = { hr, hrv_rmssd: hrv, battery: 88, deviceName: "Virtual Watch" };
        this.onUpdate({
          source: "demo",
          deviceName: "Virtual Watch",
          hr,
          hrv_rmssd: hrv,
          battery: 88,
          posture: base.posture,
          motion_variance: base.motion_variance
        });
      }, 1000);
    }

    stopDemoStream() {
      if (this.demoTimer) {
        clearInterval(this.demoTimer);
        this.demoTimer = null;
      }
      if (this.mode === "demo") {
        this.mode = "manual";
        this.onStatus("manual", "Manual / Ready");
      }
    }

    parseWatchExportFile(filename, text) {
      const lower = filename.toLowerCase();
      if (lower.endsWith(".json")) {
        const obj = JSON.parse(text);
        const row = Array.isArray(obj) ? obj[obj.length - 1] : (obj.records ? obj.records[obj.records.length - 1]?.sample || obj.records[obj.records.length - 1] : obj);
        return this._normalizeImportedRow(row);
      }
      if (lower.endsWith(".xml")) {
        // Apple Health export.xml quick parser for latest HR, Resting HR, SpO2, Steps
        const extractLast = (type) => {
          const re = new RegExp(`type="${type}"[^>]*value="([0-9.]+)"`, "g");
          let m, last = null;
          while ((m = re.exec(text)) !== null) last = parseFloat(m[1]);
          return last;
        };
        const hr = extractLast("HKQuantityTypeIdentifierHeartRate");
        const restHr = extractLast("HKQuantityTypeIdentifierRestingHeartRate") || hr;
        const spo2 = extractLast("HKQuantityTypeIdentifierOxygenSaturation");
        const steps = extractLast("HKQuantityTypeIdentifierStepCount");
        const hrv = extractLast("HKQuantityTypeIdentifierHeartRateVariabilitySDNN");
        return this._normalizeImportedRow({
          resting_hr: restHr,
          standing_hr: hr && restHr ? Math.max(hr, restHr + 10) : undefined,
          spo2: spo2 !== null ? (spo2 <= 1 ? spo2 * 100 : spo2) : undefined,
          steps_today: steps,
          hrv_rmssd: hrv
        });
      }
      // CSV (Health Connect / Fitbit / Garmin / HealthScreen export)
      const lines = text.trim().split(/\r?\n/).filter(Boolean);
      if (lines.length < 2) throw new Error("CSV file has no data rows.");
      const cols = lines[0].split(",").map((c) => c.trim().replace(/^"|"$/g, "").toLowerCase());
      const vals = lines[lines.length - 1].split(",").map((c) => c.trim().replace(/^"|"$/g, ""));
      const map = {};
      cols.forEach((c, idx) => { map[c] = vals[idx]; });
      return this._normalizeImportedRow(map);
    }

    _normalizeImportedRow(raw) {
      const num = (keys) => {
        for (const k of keys) {
          if (raw[k] !== undefined && raw[k] !== "" && !isNaN(Number(raw[k]))) return Number(raw[k]);
        }
        return undefined;
      };
      const out = {};
      const rHr = num(["resting_hr", "restingheartrate", "heart_rate", "hr", "bpm"]);
      const sHr = num(["standing_hr", "standingheartrate", "peak_hr"]);
      const hrv = num(["hrv_rmssd", "hrv", "rmssd"]);
      const spo2 = num(["spo2", "spo2_pct", "blood_oxygen"]);
      const temp = num(["body_temp", "skin_temp", "temperature"]);
      const water = num(["water_ml", "water", "hydration_ml"]);
      const steps = num(["steps_today", "steps", "step_count"]);
      if (rHr !== undefined) out.resting_hr = rHr;
      if (sHr !== undefined) out.standing_hr = sHr;
      if (hrv !== undefined) out.hrv_rmssd = hrv;
      if (spo2 !== undefined) out.spo2 = spo2;
      if (temp !== undefined) out.body_temp = temp;
      if (water !== undefined) out.water_ml = water;
      if (steps !== undefined) out.steps_today = steps;
      return out;
    }
  }

  global.WatchSyncManager = WatchSyncManager;
})(typeof window !== "undefined" ? window : globalThis);
