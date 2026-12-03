/* FacePilot 主窗口：轮询引擎状态并渲染。所有文字均由 Python 端或本页提供中文。 */
(() => {
  "use strict";
  const SVG = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);
  const ARC = 2 * Math.PI * 23;
  const GRID_X = [160, 390, 620];
  const GRID_Y = [230, 390, 560];

  const el = {
    body: document.body,
    kind: $("tag-kind"), mode: $("tag-mode"),
    arena: $("arena"), grid: $("grid"), target: $("target"), ripples: $("ripples"),
    dragDestination: $("drag-destination"),
    pointer: $("pointer"), stats: $("targets-stats"),
    viewTargets: $("view-targets"), viewIdle: $("view-idle"), viewControl: $("view-control"),
    idleTime: $("idle-time"), idleClicks: $("idle-clicks"), idleBar: $("idle-bar"),
    controlAction: $("control-action"), controlPause: $("control-pause-hint"),
    desk: $("desk"), deskDot: $("desk-dot"),
    calib: $("calib"), calibStep: $("calib-step"), calibText: $("calib-text"), calibBar: $("calib-bar"),
    done: $("done"), doneText: $("done-text"),
    img: $("camera-img"), camEmpty: $("camera-empty"), camTitle: $("camera-title"), camSub: $("camera-sub"),
    statusLabel: $("status-label"), statusBar: $("status-bar"),
    mouthValue: $("mouth-value"), mouthBar: $("mouth-bar"), thresholds: $("thresholds"),
    tickOpen: $("tick-open"), tickClose: $("tick-close"),
    fps: $("fps"), tracking: $("tracking"),
    hintSelect: $("hint-select"), hintPause: $("hint-pause"),
    dictPanel: $("dict-panel"), dictState: $("dict-state"), dictHint: $("dict-hint"),
    dictLevel: $("dict-level"), dictText: $("dict-text"), dictButton: $("btn-dictate"),
    controlDict: $("control-dict-hint"),
    message: $("message"),
  };
  const DICT_STATES = { IDLE: "待命", WAITING: "请说话", LISTENING: "听写中", FINISHING: "正在识别" };
  let lastSelection = null;
  let configured = false;

  const pct = (v) => `${Math.max(0, Math.min(1, v)) * 100}%`;
  const fixed = (v, n = 2) => Number(v).toFixed(n);
  const setText = (node, text) => { if (node.textContent !== text) node.textContent = text; };

  function configure(s) {
    const [ax, ay, aw, ah] = s.practice.area;
    el.arena.setAttribute("viewBox", `${ax} ${ay} ${aw} ${ah}`);
    for (const x of GRID_X) for (const y of GRID_Y) {
      const dot = document.createElementNS(SVG, "circle");
      dot.setAttribute("class", "dot");
      dot.setAttribute("cx", x); dot.setAttribute("cy", y); dot.setAttribute("r", 4);
      el.grid.appendChild(dot);
    }
    el.pointer.querySelector(".arc").setAttribute("stroke-dasharray", `0 ${ARC}`);

    if (s.control) {
      el.kind.textContent = "系统鼠标";
      el.kind.classList.add("live");
    } else if (s.simulated) {
      el.kind.textContent = "模拟输入 · 无摄像头";
      el.kind.classList.add("warn");
      setText(el.camTitle, "无摄像头");
      setText(el.camSub, "合成信号");
    }
    const drag = s.practice.task === "drag";
    el.mode.textContent = drag ? "三连眨抓取 · 短张嘴放下" : `方式：${s.mode_label}`;
    if (drag) setText($("arena-title"), "把圆形拖进虚线圈");
    el.viewTargets.hidden = s.control;
    el.viewIdle.hidden = s.control || s.practice.task !== "idle";
    el.viewControl.hidden = !s.control;
    el.body.classList.toggle("is-idle", !s.control && s.practice.task === "idle");
    el.controlAction.textContent = s.action_label;
    el.controlPause.textContent = `持续张嘴 ${s.pause_hold_s} 秒可暂停或恢复。`;
    const [, , bw, bh] = s.bounds;
    if (bw > 0 && bh > 0) el.desk.style.aspectRatio = `${bw} / ${bh}`;
    el.hintSelect.textContent = s.mode === "dwell"
      ? `停稳 ${s.dwell_s} 秒：选择`
      : (s.mode === "mouth" ? "短暂张嘴再闭嘴：选择" : "停稳后短暂张嘴再闭嘴：选择");
    if (drag) el.hintSelect.textContent = "在圆内连续眨眼三次：抓取";
    el.hintPause.textContent = `持续张嘴 ${s.pause_hold_s} 秒：暂停 / 恢复`;
    for (const button of document.querySelectorAll("[data-cmd=recenter],[data-cmd=recalibrate_mouth]")) {
      button.disabled = s.simulated;
    }
    document.querySelector("[data-cmd=recalibrate_blink]").hidden = s.simulated || !(drag || s.control);
    const dict = s.dictation;
    el.dictPanel.hidden = el.dictButton.hidden = !dict;
    el.controlDict.hidden = !(dict && dict.auto);
    if (dict) setText(el.dictHint, dict.auto ? "点进输入框自动开始" : "按 D 开始 / 结束");
    configured = true;
  }

  function renderTarget(p) {
    const show = ["targets", "drag"].includes(p.task) && !p.done;
    const drag = show && p.task === "drag";
    el.dragDestination.toggleAttribute("hidden", !drag);
    el.target.style.display = show ? "" : "none";
    if (!show) return;
    if (drag) {
      el.dragDestination.setAttribute("cx", p.destination[0]);
      el.dragDestination.setAttribute("cy", p.destination[1]);
      el.dragDestination.setAttribute("r", p.destination_radius);
    }
    const [x, y] = drag ? p.object : p.target;
    const halo = el.target.querySelector(".halo");
    const disc = el.target.querySelector(".disc");
    const num = el.target.querySelector(".num");
    halo.setAttribute("cx", x); halo.setAttribute("cy", y); halo.setAttribute("r", p.radius + 8);
    disc.setAttribute("cx", x); disc.setAttribute("cy", y); disc.setAttribute("r", p.radius);
    num.setAttribute("x", x); num.setAttribute("y", y);
    setText(num, String(p.hits + 1));
  }

  function renderPointer(s) {
    const show = !s.control && s.point !== null;
    el.pointer.style.display = show ? "" : "none";
    if (!show) return;
    el.pointer.setAttribute("transform", `translate(${s.point[0]} ${s.point[1]})`);
    const ring = ["DWELLING", "ARMED", "MOUTH_OPEN", "DRAG_READY", "DRAGGING"].includes(s.state);
    const arc = el.pointer.querySelector(".arc");
    const length = ring ? Math.max(0.02, s.progress) * ARC : 0;
    arc.setAttribute("stroke-dasharray", `${length} ${ARC}`);
    el.pointer.classList.toggle("emph", s.emphasis);
    el.target.classList.toggle("dragging", !!s.dragging);
  }

  function renderSelection(s) {
    const sel = s.selection;
    const id = sel ? sel.id : 0;
    if (lastSelection === null) { lastSelection = id; return; }
    if (!sel || id === lastSelection) return;
    lastSelection = id;
    if (s.control) return;
    const c = document.createElementNS(SVG, "circle");
    c.setAttribute("cx", sel.point[0]); c.setAttribute("cy", sel.point[1]); c.setAttribute("r", 14);
    c.setAttribute("class", `ripple ${sel.hit === true ? "hit" : sel.hit === false ? "miss" : "neutral"}`);
    el.ripples.appendChild(c);
    setTimeout(() => c.remove(), 700);
  }

  function renderPractice(s) {
    const p = s.practice;
    if (p.task === "targets" || p.task === "drag") {
      const unit = p.task === "drag" ? "次拖拽" : "个目标";
      setText(el.stats, `${p.hits}/${p.trials} ${unit} · 失误 ${p.misses} · 有效用时 ${fixed(p.elapsed, 1)} 秒`);
    } else {
      setText(el.idleTime, `${fixed(p.elapsed, 1)} / ${Math.round(p.duration)} 秒`);
      setText(el.idleClicks, String(p.clicks));
      el.idleBar.style.width = pct(p.elapsed / p.duration);
    }
    el.done.hidden = !(p.done && !s.control);
    if (p.done) {
      setText(el.doneText, p.task === "idle"
        ? `观察结束：非预期选择 ${p.clicks} 次。按 Esc 结束本轮。`
        : `${p.task === "drag" ? "完成拖拽" : "命中"} ${p.hits}/${p.trials}，失误 ${p.misses}，有效用时 ${fixed(p.elapsed, 1)} 秒。按 Esc 结束本轮。`);
    }
  }

  function renderControl(s) {
    if (!s.control) return;
    const show = s.point !== null;
    el.deskDot.hidden = !show;
    if (!show) return;
    const [bx, by, bw, bh] = s.bounds;
    el.deskDot.style.left = pct((s.point[0] - bx) / bw);
    el.deskDot.style.top = pct((s.point[1] - by) / bh);
    el.deskDot.style.borderColor = s.paused ? "var(--muted)" : s.emphasis ? "var(--gold)" : "var(--ink)";
  }

  function renderSide(s) {
    setText(el.statusLabel, s.label);
    el.statusLabel.classList.toggle("emph", s.emphasis);
    el.statusBar.parentElement.classList.toggle("emph", s.emphasis);
    el.statusBar.style.width = pct(s.progress);

    setText(el.mouthValue, fixed(s.mouth));
    el.mouthBar.style.width = pct(s.mouth);
    el.tickOpen.hidden = el.tickClose.hidden = !s.show_thresholds;
    el.tickOpen.style.left = pct(s.mouth_open);
    el.tickClose.style.left = pct(s.mouth_close);
    setText(el.thresholds, s.show_thresholds
      ? `张开 ${fixed(s.mouth_open)} / 闭合 ${fixed(s.mouth_close)}` : "校准后显示阈值");

    setText(el.fps, `${fixed(s.fps, 1)} 帧/秒`);
    setText(el.tracking, s.tracking_label || "—");
    el.tracking.classList.toggle("bad", !s.tracking);
    setText(el.message, s.message);

    const calibrating = s.calibration !== null;
    el.calib.hidden = !calibrating;
    if (calibrating) {
      setText(el.calibStep, s.label);
      setText(el.calibText, s.message);
      el.calibBar.style.width = pct(s.calibration);
    }
    const pause = document.querySelector("[data-cmd=toggle_pause]");
    pause.disabled = calibrating || s.practice.done;
  }

  function renderDictation(s) {
    const d = s.dictation;
    if (!d) return;
    const on = d.state !== "IDLE";
    el.dictPanel.classList.toggle("on", on);
    setText(el.dictState, DICT_STATES[d.state] || d.state);
    el.dictLevel.style.width = pct(on ? d.level : 0);
    setText(el.dictText, d.text);
  }

  function render(s) {
    if (!s) return;
    if (!configured) configure(s);
    renderTarget(s.practice);
    renderPointer(s);
    renderSelection(s);
    renderPractice(s);
    renderControl(s);
    renderSide(s);
    renderDictation(s);
  }

  // ---- 与 Python 通信 ----
  const api = () => (window.pywebview && window.pywebview.api) || null;
  function send(command) {
    const a = api();
    if (a) a.command(command).catch(() => {});
  }
  document.addEventListener("click", (event) => {
    const button = event.target.closest("[data-cmd]");
    if (button && !button.disabled) send(button.dataset.cmd);
  });
  document.addEventListener("keydown", (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey || event.repeat) return;
    const key = event.key.toLowerCase();
    const map = { p: "toggle_pause", c: "recenter", m: "recalibrate_mouth", b: "recalibrate_blink",
      d: "dictate", q: "quit", escape: "quit" };
    if (map[key]) { event.preventDefault(); send(map[key]); }
  });

  async function stateLoop() {
    const a = api();
    try {
      if (a) render(await a.state());
    } catch (err) { /* 引擎关闭时调用会失败，忽略 */ }
    setTimeout(() => requestAnimationFrame(stateLoop), 12);
  }

  let frameSeq = 0;
  async function frameLoop() {
    const a = api();
    try {
      const f = a ? await a.frame(frameSeq) : null;
      if (f && f.src) {
        frameSeq = f.seq;
        el.img.src = f.src;
        el.img.hidden = false;
        el.camEmpty.hidden = true;
      }
    } catch (err) { /* 忽略 */ }
    setTimeout(frameLoop, 60);
  }

  if (window.FACEPILOT_PREVIEW) {
    // 静态预览（--render-preview）：渲染一次固定状态，不连接引擎。
    render(window.FACEPILOT_PREVIEW);
  } else {
    const start = () => { stateLoop(); frameLoop(); };
    if (api()) start(); else window.addEventListener("pywebviewready", start, { once: true });
  }
})();
