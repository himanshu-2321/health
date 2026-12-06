(function (global) {
  "use strict";

  const DB_NAME = "HealthScreenOfflineDB";
  const DB_VERSION = 1;

  function openDB() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = (e) => {
        const db = e.target.result;
        if (!db.objectStoreNames.contains("history")) {
          db.createObjectStore("history", { keyPath: "id", autoIncrement: true });
        }
        if (!db.objectStoreNames.contains("kv")) {
          db.createObjectStore("kv", { keyPath: "key" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function saveRecord(record) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction("history", "readwrite");
      const store = tx.objectStore("history");
      store.add(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async function getAllRecords(limit = 120) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction("history", "readonly");
      const store = tx.objectStore("history");
      const req = store.getAll();
      req.onsuccess = () => {
        const rows = req.result || [];
        resolve(rows.slice(-limit));
      };
      req.onerror = () => reject(req.error);
    });
  }

  async function clearRecords() {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction("history", "readwrite");
      tx.objectStore("history").clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async function setKV(key, value) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction("kv", "readwrite");
      tx.objectStore("kv").put({ key, value });
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async function getKV(key) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction("kv", "readonly");
      const req = tx.objectStore("kv").get(key);
      req.onsuccess = () => resolve(req.result ? req.result.value : null);
      req.onerror = () => reject(req.error);
    });
  }

  global.HealthStorage = {
    saveRecord,
    getAllRecords,
    clearRecords,
    setKV,
    getKV
  };
})(typeof window !== "undefined" ? window : globalThis);
