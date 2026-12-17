(function (global) {
  "use strict";

  async function apiFetch(url, options) {
    const resp = await fetch(url, options || {});
    let data = null;
    try {
      data = await resp.json();
    } catch (e) {
      data = null;
    }
    if (!resp.ok || (data && data.ok === false)) {
      const msg = (data && (data.message || data.error)) || ("HTTP " + resp.status);
      const err = new Error(msg);
      err.status = resp.status;
      err.code = data && data.error ? data.error : ("HTTP_" + resp.status);
      err.errorFields = (data && Array.isArray(data.error_fields)) ? data.error_fields : [];
      throw err;
    }
    return data;
  }

  async function uploadMultipart(url, formData) {
    return apiFetch(url, {
      method: "POST",
      body: formData
    });
  }

  function applyFieldErrors(containerEl, errorFields) {
    if (!containerEl) return;
    containerEl.querySelectorAll(".field-invalid").forEach(function (el) {
      el.classList.remove("field-invalid");
    });
    containerEl.querySelectorAll(".field-error-note").forEach(function (el) {
      el.remove();
    });
    if (!Array.isArray(errorFields) || errorFields.length === 0) return;

    errorFields.forEach(function (item) {
      if (!item || !item.field) return;
      const target =
        containerEl.querySelector('[data-studio-field="' + item.field + '"]') ||
        containerEl.querySelector('[name="studio_' + item.field + '"]') ||
        containerEl.querySelector('[name="' + item.field + '"]');
      if (!target) return;
      target.classList.add("field-invalid");
      const note = document.createElement("div");
      note.className = "field-error-note";
      note.textContent = item.reason || "参数无效";
      if (target.parentNode) {
        target.parentNode.appendChild(note);
      }
    });
  }

  function monitorJob(jobId, opts) {
    opts = opts || {};
    const onProgress = typeof opts.onProgress === "function" ? opts.onProgress : function () {};
    const onComplete = typeof opts.onComplete === "function" ? opts.onComplete : function () {};
    const onError = typeof opts.onError === "function" ? opts.onError : function () {};

    let closed = false;
    let timer = null;
    let evtSrc = null;

    function finishTerminal(job) {
      if (closed) return;
      closed = true;
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
      if (evtSrc) {
        try { evtSrc.close(); } catch (e) {}
        evtSrc = null;
      }
      if (global.WorkbenchStore) global.WorkbenchStore.upsertJob(job);
      onProgress(job);
      onComplete(job);
    }

    function startPolling() {
      let delay = 350;
      const tick = async function () {
        if (closed) return;
        try {
          const data = await apiFetch("/api/jobs/" + encodeURIComponent(jobId));
          const job = data.job || {};
          if (global.WorkbenchStore) global.WorkbenchStore.upsertJob(job);
          onProgress(job);
          if (job.status === "succeeded" || job.status === "failed" || job.status === "cancelled") {
            finishTerminal(job);
            return;
          }
          delay = Math.min(1000, delay + 100);
          timer = setTimeout(tick, delay);
        } catch (err) {
          closed = true;
          onError(err);
        }
      };
      timer = setTimeout(tick, 250);
    }

    if (typeof global.EventSource === "function" && !opts.forcePolling) {
      try {
        evtSrc = new global.EventSource("/api/jobs/" + encodeURIComponent(jobId) + "/stream");
        evtSrc.addEventListener("progress", function (ev) {
          try {
            const payload = JSON.parse(ev.data);
            const job = payload.job || {};
            if (global.WorkbenchStore) global.WorkbenchStore.upsertJob(job);
            onProgress(job);
            if (job.status === "succeeded" || job.status === "failed" || job.status === "cancelled") {
              finishTerminal(job);
            }
          } catch (parseErr) {}
        });
        evtSrc.addEventListener("done", function (ev) {
          try {
            const payload = JSON.parse(ev.data);
            finishTerminal(payload.job || {});
          } catch (parseErr2) {}
        });
        evtSrc.onerror = function () {
          if (closed) return;
          try { evtSrc.close(); } catch (e) {}
          evtSrc = null;
          startPolling();
        };
      } catch (e2) {
        startPolling();
      }
    } else {
      startPolling();
    }

    return function stopMonitor() {
      closed = true;
      if (timer) clearTimeout(timer);
      if (evtSrc) {
        try { evtSrc.close(); } catch (e) {}
      }
    };
  }

  async function refreshJobsList() {
    try {
      const data = await apiFetch("/api/jobs");
      if (global.WorkbenchStore && Array.isArray(data.jobs)) {
        global.WorkbenchStore.setJobs(data.jobs);
      }
      return data.jobs || [];
    } catch (e) {
      return [];
    }
  }

  async function cancelJob(jobId) {
    const data = await apiFetch("/api/jobs/" + encodeURIComponent(jobId) + "/cancel", {
      method: "POST"
    });
    if (global.WorkbenchStore && data.job) {
      global.WorkbenchStore.upsertJob(data.job);
    }
    return data.job;
  }

  global.WorkbenchApi = {
    apiFetch: apiFetch,
    uploadMultipart: uploadMultipart,
    applyFieldErrors: applyFieldErrors,
    monitorJob: monitorJob,
    refreshJobsList: refreshJobsList,
    cancelJob: cancelJob
  };
})(window);
