/* Typed fetch & EventSource client for VerifOpt WebUI backend (`webui/server.py`). */

export class ApiError extends Error {
  constructor(status, code, message) {
    super(message || code || `HTTP ${status}`);
    this.status = status;
    this.code = code || "internal_error";
  }
}

async function request(url, opts = {}) {
  let res;
  try {
    res = await fetch(url, {
      headers: { Accept: "application/json", ...(opts.body ? { "Content-Type": "application/json" } : {}) },
      ...opts,
    });
  } catch (err) {
    throw new ApiError(0, "network", err?.message || "Network error");
  }

  let data = null;
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) {
    try {
      data = await res.json();
    } catch { /* fallback below */ }
  }

  if (!res.ok) {
    const d = data?.detail;
    if (d && typeof d === "object" && !Array.isArray(d)) {
      throw new ApiError(res.status, d.code || "internal_error", d.message || res.statusText);
    }
    if (Array.isArray(d) && d.length > 0) {
      const msg = d.map((item) => `${(item.loc || []).slice(1).join(".")}: ${item.msg}`).join("; ");
      throw new ApiError(res.status, "invalid_config", msg);
    }
    throw new ApiError(res.status, "internal_error", typeof d === "string" ? d : res.statusText);
  }
  return data;
}

export function getSysinfo() {
  return request("/api/sysinfo");
}

export function browse(path = "", filter = "all") {
  const params = new URLSearchParams();
  if (path) params.set("path", path);
  if (filter) params.set("filter", filter);
  return request(`/api/browse?${params.toString()}`);
}

export function inspectModel(path) {
  return request("/api/inspect", { method: "POST", body: JSON.stringify({ path }) });
}

export function previewCli(payload) {
  return request("/api/preview-cli", { method: "POST", body: JSON.stringify(payload) });
}

export function createJob(payload) {
  return request("/api/jobs", { method: "POST", body: JSON.stringify(payload) });
}

export function listJobs() {
  return request("/api/jobs");
}

export function getJob(jobId) {
  return request(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export function cancelJob(jobId) {
  return request(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
}

export function certificateUrl(jobId) {
  return `/api/jobs/${encodeURIComponent(jobId)}/certificate`;
}

export function verifyModel(payload) {
  return request("/api/verify", { method: "POST", body: JSON.stringify(payload) });
}

export function subscribeJobEvents(jobId, handlers) {
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
  const parse = (ev) => {
    try {
      return JSON.parse(ev.data);
    } catch {
      return {};
    }
  };
  let closed = false;
  const finish = () => {
    closed = true;
    es.close();
  };

  es.addEventListener("progress", (ev) => handlers.onProgress?.(parse(ev)));
  es.addEventListener("log", (ev) => handlers.onLog?.(parse(ev)));
  es.addEventListener("complete", (ev) => {
    finish();
    handlers.onComplete?.(parse(ev));
  });
  es.addEventListener("cancelled", (ev) => {
    finish();
    handlers.onCancelled?.(parse(ev));
  });
  es.addEventListener("error", (ev) => {
    if (ev.data) {
      finish();
      handlers.onError?.(parse(ev));
    } else if (!closed && es.readyState === EventSource.CLOSED) {
      handlers.onStreamClosed?.();
    }
  });
  return { close: finish };
}
