(function (global) {
  "use strict";

  const _listeners = {};
  const _state = {
    wbMode: "presets",
    projects: [],
    activeProjectId: null,
    activeProject: null,
    artifacts: [],
    activeStage: 0,
    activeSubView: "config",
    jobs: [],
    pinnedRuns: [],
    drawerOpen: false,
    stageOutputs: {}
  };

  function clone(v) {
    return v;
  }

  function emit(topic) {
    const list = _listeners[topic] || [];
    for (let i = 0; i < list.length; i += 1) {
      try {
        list[i](_state);
      } catch (err) {
        if (global.console && global.console.error) {
          global.console.error("WorkbenchStore subscriber error (" + topic + "):", err);
        }
      }
    }
    const all = _listeners["*"] || [];
    for (let j = 0; j < all.length; j += 1) {
      try {
        all[j](_state, topic);
      } catch (err2) {
        if (global.console && global.console.error) {
          global.console.error("WorkbenchStore wildcard error:", err2);
        }
      }
    }
  }

  function subscribe(topic, fn) {
    if (typeof topic === "function") {
      fn = topic;
      topic = "*";
    }
    if (!_listeners[topic]) _listeners[topic] = [];
    _listeners[topic].push(fn);
    return function unsubscribe() {
      const arr = _listeners[topic] || [];
      const idx = arr.indexOf(fn);
      if (idx >= 0) arr.splice(idx, 1);
    };
  }

  function getState() {
    return clone(_state);
  }

  function setWbMode(mode) {
    const next = mode === "studio" ? "studio" : "presets";
    if (_state.wbMode === next) return;
    _state.wbMode = next;
    emit("wbMode");
  }

  function setProjects(projects) {
    _state.projects = Array.isArray(projects) ? projects : [];
    emit("projects");
  }

  function setActiveProject(project) {
    _state.activeProject = project || null;
    _state.activeProjectId = project && project.project_id ? project.project_id : null;
    emit("activeProject");
  }

  function setArtifacts(artifacts) {
    _state.artifacts = Array.isArray(artifacts) ? artifacts : [];
    emit("artifacts");
  }

  function getLatestArtifact(kind) {
    for (let i = _state.artifacts.length - 1; i >= 0; i -= 1) {
      if (_state.artifacts[i] && _state.artifacts[i].kind === kind) {
        return _state.artifacts[i];
      }
    }
    return null;
  }

  function setActiveStage(stageIdx) {
    const s = Math.max(0, Math.min(4, Number(stageIdx) || 0));
    _state.activeStage = s;
    emit("activeStage");
  }

  function setJobs(jobs) {
    _state.jobs = Array.isArray(jobs) ? jobs : [];
    emit("jobs");
  }

  function upsertJob(job) {
    if (!job || !job.job_id) return;
    const list = _state.jobs.slice();
    let replaced = false;
    for (let i = 0; i < list.length; i += 1) {
      if (list[i].job_id === job.job_id) {
        list[i] = job;
        replaced = true;
        break;
      }
    }
    if (!replaced) list.unshift(job);
    _state.jobs = list.slice(0, 50);
    emit("jobs");
  }

  function pinRun(runEntry) {
    if (!runEntry || !runEntry.run_key) return;
    const next = _state.pinnedRuns.filter(function (r) {
      return r.run_key !== runEntry.run_key;
    });
    next.unshift(runEntry);
    _state.pinnedRuns = next.slice(0, 4);
    emit("pinnedRuns");
  }

  function unpinRun(runKey) {
    _state.pinnedRuns = _state.pinnedRuns.filter(function (r) {
      return r.run_key !== runKey;
    });
    emit("pinnedRuns");
  }

  function setDrawerOpen(open) {
    _state.drawerOpen = Boolean(open);
    emit("drawerOpen");
  }

  function setStageOutput(stageKey, payload) {
    _state.stageOutputs[stageKey] = payload;
    emit("stageOutputs");
  }

  global.WorkbenchStore = {
    getState: getState,
    subscribe: subscribe,
    setWbMode: setWbMode,
    setProjects: setProjects,
    setActiveProject: setActiveProject,
    setArtifacts: setArtifacts,
    getLatestArtifact: getLatestArtifact,
    setActiveStage: setActiveStage,
    setJobs: setJobs,
    upsertJob: upsertJob,
    pinRun: pinRun,
    unpinRun: unpinRun,
    setDrawerOpen: setDrawerOpen,
    setStageOutput: setStageOutput
  };
})(window);
