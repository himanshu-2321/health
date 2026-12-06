(function (global) {
  "use strict";

  const TWO_HOURS_MS = 2 * 60 * 60 * 1000;
  const CACHE_TTL_MS = 15 * 60 * 1000;

  async function getDeviceCoords() {
    if (typeof navigator === "undefined" || !navigator.geolocation) {
      throw new Error("Location unavailable");
    }
    return new Promise((resolve, reject) => {
      navigator.geolocation.getCurrentPosition(
        (pos) => resolve({ lat: pos.coords.latitude, lon: pos.coords.longitude }),
        (err) => reject(err),
        { enableHighAccuracy: false, timeout: 6000, maximumAge: 10 * 60 * 1000 }
      );
    });
  }

  async function fetchLiveOpenMeteoWeather() {
    const cached = await global.HealthStorage.getKV("cached_weather");
    const now = Date.now();
    if (cached && now - cached.fetched_at < CACHE_TTL_MS) {
      return { ...cached, source: "cache" };
    }
    if (typeof navigator !== "undefined" && !navigator.onLine) {
      return cached ? { ...cached, source: "offline_cache" } : null;
    }

    try {
      const coords = await getDeviceCoords();
      const url = `https://api.open-meteo.com/v1/forecast?latitude=${coords.lat.toFixed(4)}&longitude=${coords.lon.toFixed(4)}&current=temperature_2m,relative_humidity_2m`;
      const resp = await fetch(url);
      if (!resp.ok) throw new Error("Weather fetch failed");
      const json = await resp.json();
      const cur = json.current || {};
      if (cur.temperature_2m === undefined) return cached || null;

      const weather = {
        temp_c: Number(cur.temperature_2m),
        humidity_pct: Number(cur.relative_humidity_2m ?? 50),
        fetched_at: now,
        source: "open_meteo_live"
      };
      await global.HealthStorage.setKV("cached_weather", weather);
      return weather;
    } catch (_) {
      return cached ? { ...cached, source: "offline_cache" } : null;
    }
  }

  async function pushThermalSample(bodyTemp, outsideTemp, humidity) {
    const now = Date.now();
    let buf = (await global.HealthStorage.getKV("thermal_2h_window")) || [];
    buf = buf.filter((item) => now - item.ts <= TWO_HOURS_MS);
    buf.push({
      ts: now,
      body_temp: Number(bodyTemp),
      outside_temp: Number(outsideTemp),
      humidity: Number(humidity),
      heat_index: global.HealthThermal.computeHeatIndexC(outsideTemp, humidity)
    });
    if (buf.length > 60) buf = buf.slice(-60);
    await global.HealthStorage.setKV("thermal_2h_window", buf);
    return buf;
  }

  async function getThermalWindow() {
    const now = Date.now();
    const buf = (await global.HealthStorage.getKV("thermal_2h_window")) || [];
    return buf.filter((item) => now - item.ts <= TWO_HOURS_MS);
  }

  global.HealthWeather = {
    fetchLiveOpenMeteoWeather,
    pushThermalSample,
    getThermalWindow
  };
})(typeof window !== "undefined" ? window : globalThis);
