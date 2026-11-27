/* SplatPilot Interactive Driving Simulator: browser client.
 *
 * REST: scene list / load / unload.  WebSocket /ws: the server pushes one binary message per
 * rendered frame (4-byte big-endian header length, UTF-8 JSON header {type, generation,
 * telemetry}, JPEG bytes) and JSON text messages for state changes and errors; the client
 * sends the set of pressed keys whenever it changes (and every 500 ms as a keep-alive) plus
 * control messages (pause, reset, view, speed scale, JPEG quality).
 */
(() => {
  const $ = (id) => document.getElementById(id);
  const CAMERA_LABELS = {
    front_left_camera: "Front-left", front_camera: "Front", front_right_camera: "Front-right",
    left_camera: "Left", back_camera: "Back", right_camera: "Right", cockpit: "Front + strip", surround: "All six (2×3)",
  };
  const CAMERA_ORDER = ["front_left_camera", "front_camera", "front_right_camera", "left_camera", "back_camera", "right_camera", "cockpit", "surround"];
  const HIDDEN_VIEWS = ["custom"]; // API-only view (camera selection); not offered on the page
  const KEY_DIGITS = { "1": "front_left_camera", "2": "front_camera", "3": "front_right_camera", "4": "left_camera", "5": "back_camera", "6": "right_camera", "9": "cockpit", "0": "surround" };
  const BASE_MAX_SPEED_KPH = 54; // KinematicConfig.max_forward_speed 15 m/s

  const state = {
    socket: null, pressed: new Set(), session: null, views: [], view: null,
    streamTimes: [], lastBlobUrl: null, lastFrameId: 0, paused: false, generation: null,
  };

  // ------------------------------------------------------------------ REST
  async function api(path, options) {
    const response = await fetch(path, Object.assign({ headers: { "Content-Type": "application/json" } }, options || {}));
    const text = await response.text();
    let body = null;
    try { body = text ? JSON.parse(text) : null; } catch (e) { body = { detail: text }; }
    if (!response.ok) throw new Error((body && body.detail) || response.statusText);
    return body;
  }

  async function refreshScenes() {
    const select = $("scene-select");
    const previous = select.value;
    select.innerHTML = "";
    const data = await api("/api/scenes");
    for (const scene of data.scenes) {
      const option = document.createElement("option");
      option.value = scene.id;
      option.textContent = scene.label;
      select.appendChild(option);
    }
    if (data.scenes.length === 0) {
      const option = document.createElement("option");
      option.textContent = "no renderer assets found under " + data.roots.join(", ");
      option.disabled = true;
      select.appendChild(option);
    }
    if (previous && [...select.options].some((o) => o.value === previous)) select.value = previous;
    $("problems").textContent = data.problems.length
      ? "Skipped " + data.problems.length + " invalid asset(s):\n" + data.problems.map((p) => p.path + ": " + p.error).join("\n")
      : "";
    $("load-button").disabled = data.scenes.length === 0;
  }

  async function loadScene() {
    const select = $("scene-select");
    if (!select.value) return;
    setStatus("loading", "loading " + select.value);
    try {
      const data = await api("/api/scenes/" + encodeURIComponent(select.value) + "/load", {
        method: "POST", body: JSON.stringify({ end_policy: $("end-policy").value }),
      });
      applySession(data.session);
      $("viewport").focus();
    } catch (error) {
      setStatus("error", String(error.message || error));
    }
  }

  async function unloadScene() {
    try {
      const data = await api("/api/session/unload", { method: "POST" });
      applySession(data.session);
      $("view").removeAttribute("src");
      $("overlay").classList.remove("hidden");
    } catch (error) {
      setStatus("error", String(error.message || error));
    }
  }

  async function resetAll() {
    // back to the initial step: no scene on the GPU, default sliders and time policy, nothing pressed
    state.pressed.clear(); sendKeys(true);
    try {
      const data = await api("/api/session/unload", { method: "POST" });
      applySession(data.session);
    } catch (error) {
      setStatus("error", String(error.message || error));
    }
    $("view").removeAttribute("src");
    $("overlay").classList.remove("hidden");
    $("end-policy").value = "loop";
    $("speed-scale").value = 1; $("speed-scale-label").textContent = BASE_MAX_SPEED_KPH + " km/h";
    $("quality").value = 85; $("quality-label").textContent = "85";
    state.streamTimes = [];
  }

  // ------------------------------------------------------------- WebSocket
  function connect() {
    const protocol = location.protocol === "https:" ? "wss" : "ws";
    const socket = new WebSocket(protocol + "://" + location.host + "/ws");
    socket.binaryType = "arraybuffer";
    socket.onopen = () => { state.socket = socket; sendKeys(true); };
    socket.onmessage = (event) => {
      if (typeof event.data === "string") {
        const message = JSON.parse(event.data);
        if (message.type === "state") {
          if (typeof message.generation === "number") state.generation = message.generation;
          applySession(message.session);
        } else if (message.type === "error") setStatus("error", message.message);
        return;
      }
      const view = new DataView(event.data);
      const headerLength = view.getUint32(0);
      const header = JSON.parse(new TextDecoder().decode(new Uint8Array(event.data, 4, headerLength)));
      if (typeof state.generation === "number" && header.generation < state.generation) return; // stale scene
      showFrame(event.data.slice(4 + headerLength), header.telemetry);
    };
    socket.onclose = () => { state.socket = null; setTimeout(connect, 1000); };
    socket.onerror = () => socket.close();
  }

  function send(payload) {
    if (state.socket && state.socket.readyState === WebSocket.OPEN) state.socket.send(JSON.stringify(payload));
  }

  function sendKeys(force) {
    const keys = [...state.pressed].sort();
    const signature = keys.join("");
    if (!force && signature === state.lastKeySignature) return;
    state.lastKeySignature = signature;
    send({ keys });
    for (const element of document.querySelectorAll("#keys span")) {
      element.classList.toggle("down", state.pressed.has(element.dataset.key));
    }
  }

  // ---------------------------------------------------------------- frames
  function showFrame(buffer, telemetry) {
    const blob = new Blob([buffer], { type: "image/jpeg" });
    const url = URL.createObjectURL(blob);
    const image = $("view");
    const previous = state.lastBlobUrl;
    image.onload = () => { if (previous) URL.revokeObjectURL(previous); };
    image.src = url;
    state.lastBlobUrl = url;
    $("overlay").classList.add("hidden");
    const now = performance.now();
    state.streamTimes.push(now);
    while (state.streamTimes.length && now - state.streamTimes[0] > 2000) state.streamTimes.shift();
    if (telemetry) applyTelemetry(telemetry);
  }

  function applyTelemetry(t) {
    const streamFps = state.streamTimes.length > 1
      ? (state.streamTimes.length - 1) / ((state.streamTimes[state.streamTimes.length - 1] - state.streamTimes[0]) / 1000) : 0;
    $("hud-render-fps").textContent = t.render_fps.toFixed(1);
    $("hud-stream-fps").textContent = streamFps.toFixed(1);
    $("hud-speed").textContent = t.speed_kph.toFixed(1);
    $("hud-time").textContent = t.scene_time.toFixed(2);
    $("hud-state").textContent = t.status;
    $("t-position").textContent = t.position.map((v) => v.toFixed(2)).join(", ");
    $("t-yaw").textContent = t.yaw_deg.toFixed(1) + "°";
    $("t-input").textContent = t.throttle.toFixed(0) + " / " + t.steering.toFixed(0) + "  [" + (t.keys.join("") || "–") + "]";
    $("t-latency").textContent = t.render_ms.toFixed(1) + " ms / " + t.encode_ms.toFixed(1) + " ms (" + (t.jpeg_bytes / 1024).toFixed(0) + " kB)";
    $("t-range").textContent = t.scene_time.toFixed(2) + " of [" + t.scene_time_range[0].toFixed(2) + ", " + t.scene_time_range[1].toFixed(2) + "]" + (t.clock_stopped ? " (stopped)" : "");
    $("t-gpu").textContent = t.gpu_memory_mb == null ? "n/a" : t.gpu_memory_mb.toFixed(0) + " MB";
    $("t-frame").textContent = "#" + t.frame_id + " " + t.image_width + "×" + t.image_height;
    setStatus(t.status, (t.status === "ready" ? "ready · press W/A/S/D" : t.status) + " · " + t.view.replace("_camera", ""));
    if (t.view !== state.view) { state.view = t.view; renderCameraButtons(); }
    state.paused = t.status === "paused";
    $("pause-button").textContent = state.paused ? "Resume" : "Pause";
  }

  // --------------------------------------------------------------- session
  function applySession(session) {
    state.session = session;
    if (!session) {
      setStatus("idle", "no scene");
      state.views = []; state.view = null; renderCameraButtons();
      $("t-scene").textContent = "–"; $("t-actors").textContent = "–"; $("t-load").textContent = "–";
      return;
    }
    $("t-scene").textContent = session.scene_id;
    $("t-actors").textContent = session.actor_ids.length + (session.actor_ids.length ? " (" + session.actor_ids.join(", ") + ")" : "");
    $("t-load").textContent = session.load_seconds == null ? "loading…" : session.load_seconds.toFixed(1) + " s";
    state.views = session.views || [];
    state.view = session.view;
    state.paused = !!session.paused;
    $("pause-button").textContent = state.paused ? "Resume" : "Pause";
    $("speed-scale").value = session.speed_scale;
    $("speed-scale-label").textContent = Math.round(BASE_MAX_SPEED_KPH * session.speed_scale) + " km/h";
    $("quality").value = session.jpeg_quality;
    $("quality-label").textContent = session.jpeg_quality;
    renderCameraButtons();
    if (session.status === "error") setStatus("error", session.error || "error");
    else if (session.status === "loading") setStatus("loading", "loading " + session.scene_id);
    else setStatus(session.status, session.status);
  }

  function setStatus(kind, text) {
    const pill = $("status-pill");
    pill.className = "pill " + (["idle", "loading", "running", "ready", "paused", "stopped", "error"].includes(kind) ? kind : "idle");
    pill.textContent = text;
  }

  function renderCameraButtons() {
    const container = $("camera-buttons");
    container.innerHTML = "";
    const views = CAMERA_ORDER.filter((name) => state.views.includes(name)).concat(state.views.filter((name) => !CAMERA_ORDER.includes(name) && !HIDDEN_VIEWS.includes(name)));
    for (const name of views) {
      const button = document.createElement("button");
      button.textContent = CAMERA_LABELS[name] || name;
      if (name === "surround" || name === "cockpit") button.classList.add("wide");
      if (name === state.view) button.classList.add("active");
      button.onclick = () => { send({ view: name }); $("viewport").focus(); };
      container.appendChild(button);
    }
  }

  // -------------------------------------------------------------- keyboard
  function keyFromEvent(event) {
    const key = event.key.toLowerCase();
    if (key === "arrowup") return "w";
    if (key === "arrowdown") return "s";
    if (key === "arrowleft") return "a";
    if (key === "arrowright") return "d";
    return key;
  }

  window.addEventListener("keydown", (event) => {
    if (event.target.tagName === "INPUT" || event.target.tagName === "SELECT") return;
    const key = keyFromEvent(event);
    if ("wasd".includes(key) && key.length === 1) {
      event.preventDefault();
      if (!state.pressed.has(key)) { state.pressed.add(key); sendKeys(false); }
    } else if (key === " ") {
      event.preventDefault(); if (!event.repeat) togglePause();
    } else if (key === "r") {
      if (!event.repeat) send({ reset: true });
    } else if (KEY_DIGITS[key] && state.views.includes(KEY_DIGITS[key])) {
      send({ view: KEY_DIGITS[key] });
    }
  });
  window.addEventListener("keyup", (event) => {
    const key = keyFromEvent(event);
    if (state.pressed.delete(key)) sendKeys(false);
  });
  window.addEventListener("blur", () => { state.pressed.clear(); sendKeys(true); });
  setInterval(() => sendKeys(true), 500);

  function togglePause() { send({ paused: !state.paused }); }

  // ------------------------------------------------------------------ wiring
  $("load-button").onclick = loadScene;
  $("unload-button").onclick = unloadScene;
  $("refresh-button").onclick = () => refreshScenes().catch((e) => setStatus("error", e.message));
  $("pause-button").onclick = togglePause;
  $("reset-button").onclick = () => send({ reset: true });
  $("reset-all-button").onclick = resetAll;
  refreshScenes().then(() => api("/api/session")).then((data) => applySession(data.session)).catch((e) => setStatus("error", e.message));
  connect();
})();
