// Loaded only when the local gateway advertises multi-task support.
const style = document.createElement("style");
style.textContent = `  #parallelPanel { display: grid; gap: 9px; }
  #parallelPanel header, #taskToolbar { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  #parallelPanel header { justify-content: space-between; }
  #parallelPanel button { font-size: 13px; padding: 6px 10px; }
  #parallelPanel select { min-width: 0; width: 100%; }
  #taskList { display: grid; gap: 5px; max-height: 200px; overflow-y: auto; }
  #taskList button { text-align: left; display: flex; justify-content: space-between; gap: 8px; }
  #taskList button[aria-pressed=true] { box-shadow: inset 0 0 0 1px #83c1fa; background: #243d56; }
  #taskList span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  #taskList small { flex-shrink: 0; color: #aad8ff; }
  #taskList small[data-state=succeeded] { color: #96dfba; }
  #taskList small[data-state=failed] { color: #ffb2ab; }
  #taskNotice { margin: 0; font-size: 12px; color: #b4c5d7; }
  .paired #subtitle { position:static; max-height:20vh; margin-top:12px; }
  #pairForm { display:grid; gap:9px; padding:12px; background:#151b22; border-radius:9px; }
  #pairForm label { display:grid; gap:6px; font-size:13px; color:#b9c7d8; }
  #pairForm textarea, #pairForm select { font:inherit; width:100%; resize:vertical; border:1px solid #465465; border-radius:7px; background:#0f141a; padding:8px; color:#edf3fa; }
  #pairForm footer { display:flex; gap:6px; }
  #pairForm #runPair { background:#88c6ff; color:#0f2438; flex:1; font-weight:650; }
  #dual { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; }
  #dual .pane { background:#191f27; padding:0; overflow:hidden; min-width:0; text-align:left; }
  #dual .pane[aria-pressed=true] { border-color:#83c1fa; }
  .pane header { display:flex; padding:12px; align-items:center; gap:8px; }
  .pane strong,.pane p { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .pane small { margin-left:auto; color:#9fd3ff; white-space:nowrap; }
  .pane time { font-variant-numeric:tabular-nums; color:#bdc7d2; white-space:nowrap; }
  .pane .feed { display:grid; place-items:center; height:clamp(180px,54vh,650px); color:#92a6bb; background:#0c1015; }
  .feed img { width:100%; height:100%; min-height:0; object-fit:contain; }
  .pane p { margin:10px 12px; font-size:13px; }
  .pane .activity { color:#a8c6df; }
  #pairSummary { color:#b5c6d6; margin:12px 0 0; font-size:13px; font-variant-numeric:tabular-nums; }
  @media(max-width:820px) { .pane .feed {height:28vh} .pane header {flex-wrap:wrap} .pane time {font-size:11px} }
`;
document.head.append(style);
$("stage").insertAdjacentHTML("beforebegin", `  <div id="dual" hidden></div>
  <p id="pairSummary" role="status" hidden></p>
`);
$("textform").insertAdjacentHTML("beforebegin", `  <section class="card" id="parallelPanel" hidden data-aria-label="parallelTasks">
    <header><h2 id="taskCount" data-text="tasks"></h2><button id="pairButton" data-text="pairTasks"></button><button id="newTask" data-text="newTask"></button></header>
    <form id="pairForm" hidden>
      <label><span data-text="taskA"></span><select id="targetA" data-aria-label="windowA" hidden></select><textarea rows="2" id="goalA" data-aria-label="instructionA" required maxlength="10000"></textarea></label>
      <label><span data-text="taskB"></span><select id="targetB" data-aria-label="windowB" hidden></select><textarea rows="2" id="goalB" data-aria-label="instructionB" required maxlength="10000"></textarea></label>
      <footer><button type="button" id="splitPair" data-text="splitPair"></button><button id="runPair" type="submit" data-text="startPair"></button></footer>
    </form>
    <div id="taskList"></div>
    <div id="taskToolbar">
      <button id="pauseTask" disabled data-text="pauseTask"></button><button id="cancelTask" disabled data-text="cancelTask"></button>
      <button id="reloadTargets" hidden data-text="refreshWindows"></button>
    </div>
    <select id="taskTarget" hidden data-aria-label="taskWindow"></select>
    <p id="taskNotice" role="status" data-text="firstTask"></p>
  </section>
`);
Object.assign(TEXTS.zh, {
    parallelTasks: "并行任务",
    tasks: "任务",
    pairTasks: "双任务",
    newTask: "＋ 新任务",
    taskA: "任务 A",
    taskB: "任务 B",
    windowA: "任务 A 窗口",
    windowB: "任务 B 窗口",
    instructionA: "任务 A 指令",
    instructionB: "任务 B 指令",
    firstInstruction: "输入第一项指令",
    secondInstruction: "输入第二项指令",
    splitPair: "拆分一句话",
    startPair: "同时开始",
    pauseTask: "暂停",
    cancelTask: "停止此任务",
    refreshWindows: "刷新窗口",
    taskWindow: "新任务的目标窗口",
    firstTask: "输入指令创建第一个任务",
    resumeTask: "继续",
    followUpTask: "下一条文字指令会新建任务",
    taskEnded: "任务已结束",
    waitingForAction: "等待操作",
    browserName: "浏览器",
    rechecking: "正在重新观察",
    pairHint: "可在 A 输入整句，用「同时」分隔两个任务。",
    splitHint: "请在 A 输入用「同时」连接的两项任务，并留空 B。",
    verifyPair: "请核对指令和目标后同时开始。",
    invalidPair: "请输入两项指令，并选择两个不同应用的窗口。",
    stopAllHint: "停止全部任务",
    foregroundTarget: "前台桌面 · 独占键鼠",
    missingWindow: "原窗口已关闭 · 请重新选择",
    chooseWindow: "选择应用窗口",
    needsForeground: "此操作需要前台控制，任务已暂停。请停止此任务，选择前台桌面后新建任务。",
    disconnected: "已断开",
    taskStates: {queued:"排队中", running:"执行中", paused:"已暂停", waiting_user:"等你回复", succeeded:"已完成", failed:"失败", cancelled:"已停止"},
    taskCount: (count, limit) => `进行中 ${count} · 并行上限 ${limit}`,
    taskRecipient: number => `当前指令发送给任务 ${number}`,
    pairTiming: (delta, overlap) => `启动相差 ${delta} ms · 任务用时重叠 ${overlap} 秒 · 含等待时间`,
    windowPreview: name => `${name} 窗口预览`,
});
Object.assign(TEXTS.en, {
    parallelTasks: "Parallel tasks",
    tasks: "Tasks",
    pairTasks: "Pair tasks",
    newTask: "+ New task",
    taskA: "Task A",
    taskB: "Task B",
    windowA: "Task A window",
    windowB: "Task B window",
    instructionA: "Task A instruction",
    instructionB: "Task B instruction",
    firstInstruction: "Enter the first instruction",
    secondInstruction: "Enter the second instruction",
    splitPair: "Split sentence",
    startPair: "Start together",
    pauseTask: "Pause",
    cancelTask: "Stop this task",
    refreshWindows: "Refresh windows",
    taskWindow: "Target window for the new task",
    firstTask: "Enter a command to start a task",
    resumeTask: "Resume",
    followUpTask: "The next command starts a new task.",
    taskEnded: "Task ended",
    waitingForAction: "Waiting for action",
    browserName: "Browser",
    rechecking: "Checking again",
    pairHint: "Enter both instructions in A, separated by “while” or “in parallel”.",
    splitHint: "Separate the two instructions in A with “while” or “in parallel” and leave B empty.",
    verifyPair: "Check both instructions and targets before starting.",
    invalidPair: "Enter two instructions and select windows from different apps.",
    stopAllHint: "Stop all tasks",
    foregroundTarget: "Foreground desktop · exclusive mouse and keyboard",
    missingWindow: "Window closed · choose another",
    chooseWindow: "Choose a window",
    needsForeground: "Task paused. Stop this task and start a new one on the foreground desktop to continue.",
    disconnected: "Disconnected",
    taskStates: {queued:"Queued", running:"Running", paused:"Paused", waiting_user:"Waiting for you", succeeded:"Completed", failed:"Failed", cancelled:"Stopped"},
    taskCount: (count, limit) => `${count} active · limit ${limit}`,
    taskRecipient: number => `Sending commands to task ${number}`,
    pairTiming: (delta, overlap) => `Start gap ${delta} ms · Overlap ${overlap} s · Includes waiting time`,
    windowPreview: name => `${name} window preview`,
});
function placeholders() {
  $("goalA").placeholder = texts.firstInstruction;
  $("goalB").placeholder = texts.secondInstruction;
}
function disconnected() {
  if (activePair) {
    clearInterval(pairTimer);
    lastFrames.clear();
    for (const [id,view] of panes) if (!complete(jobs.get(id))) showText(view.state, () => texts.disconnected);
  }
}
const PAIR_SEPARATOR = /\s*[，,。；;]?\s*(?:同时|\bwhile\b|\bin parallel\b)\s*[，,]?\s*/i;
let taskLimit = 1, selectedTask = null;
const jobs = new Map();
const complete = job => !job || ["succeeded","failed","cancelled"].includes(job.state);
function prepare(event) {
  if (taskLimit > 1 && ["text","question_response","confirm"].includes(event.type)) {
    if (event.type === "text" && complete(jobs.get(selectedTask))) {
      event.new_task = true;
      if (!$("taskTarget").hidden) event.target = JSON.parse($("taskTarget").value || "{}");
    } else {
      event.task_id = selectedTask;
    }
  }
}
function showTasks() {
  const selected = jobs.get(selectedTask);
  const count = [...jobs.values()].filter(job => !complete(job)).length;
  showText($("taskCount"), () => texts.taskCount(count, taskLimit));
  $("cancelTask").disabled = complete(selected);
  $("pauseTask").disabled = !selected || !["running","paused"].includes(selected.state);
  showText($("pauseTask"), () => selected?.state === "paused" ? texts.resumeTask : texts.pauseTask);
  $("taskList").replaceChildren();
  for (const [id,job] of jobs) {
    const button = document.createElement("button");
    button.setAttribute("aria-pressed", String(id === selectedTask));
    const label = document.createElement("span"), state = document.createElement("small");
    label.textContent = id.slice(1) + " · " + job.text;
    showText(state, () => texts.taskStates[job.state]);
    state.dataset.state = job.state;
    button.append(label, state);
    button.onclick = () => selectTask(id);
    $("taskList").append(button);
  }
}
function selectTask(id) {
  const previous = jobs.get(selectedTask);
  if (previous) previous.draft = {text:$("text").value, bound:draftBound, question:draftQuestionId};
  selectedTask = id;
  clearSubtitle();
  clearAgentPoint();
  $("screen").hidden = true;
  $("screen").removeAttribute("src");
  $("screenPlaceholder").hidden = false;
  $("tabs").replaceChildren();
  $("confirm").style.display = "none";
  $("activity").replaceChildren();
  $("activityEmpty").hidden = false;
  $("taskResult").hidden = true;
  pendingAction = null;
  taskActive = false;
  subtitlesBlocked = false;
  const job = jobs.get(id);
  showPair(job?.pair || null);
  actionRows.clear();
  taskRoute = job?.route || "";
  dictating = Boolean(job?.dictating);
  showText($("voiceState"), () => dictating ? texts.dictating : texts.waitingForCommand);
  $("text").value = job?.draft?.text || "";
  draftBound = job?.draft?.bound || false;
  draftQuestionId = job?.draft?.question ?? null;
  if (!job) send({type:"task_select", task_id:null});
  $("task").textContent = job?.text || "—";
  $("heard").textContent = job?.text || "—";
  showText($("taskNotice"), () => complete(job) ? texts.followUpTask : texts.taskRecipient(id.slice(1)));
  setTaskState("idle", () => job ? texts.taskStates[job.state] : texts.waitingForTask);
  if (job?.notice) showText($("taskNotice"), job.notice);
  if (job) {
    taskActive = !complete(job);
    if (taskActive) send({type:"task_select", task_id:id});
    else send({type:"task_select", task_id:null, pair:job.pair});
    if (job.question) lastQuestionId = job.question.id - 1;
    for (const event of [job.question, job.confirm, job.result]) if (event) displayEvent(event);
  }
  showTasks();
}
$("newTask").onclick = () => { selectTask(null); $("text").focus(); };
$("cancelTask").onclick = () => send({type:"stop", task_id:selectedTask});
$("pauseTask").onclick = () => send({type:jobs.get(selectedTask).state === "paused" ? "task_resume" : "task_pause", task_id:selectedTask});
$("reloadTargets").onclick = () => send({type:"task_targets"});
$("taskTarget").onchange = () => send({type:"task_target", target:JSON.parse($("taskTarget").value)});
let pairTimer, activePair = null;
const panes = new Map(), lastFrames = new Map();
function clearFeeds() {
  lastFrames.clear();
  for (const view of panes.values()) {
    view.image.removeAttribute("src");
    view.image.hidden = true;
    view.placeholder.hidden = false;
    showText(view.placeholder, () => texts.previewPaused);
  }
}
function updatePair() {
  const times = [];
  for (const [id, view] of panes) {
    const job = jobs.get(id);
    view.panel.setAttribute("aria-pressed", String(id === selectedTask));
    showText(view.state, () => texts.taskStates[job.state]);
    if (job.start == null) continue;
    const end = job.end ?? job.start + performance.now() - job.clock;
    view.time.textContent = (Math.max(0,end-job.start)/1000).toFixed(1) + " s";
    times.push([job.start,end]);
  }
  if (times.length === 2) {
    const delta = Math.abs(times[1][0]-times[0][0]);
    const overlap = Math.max(0,Math.min(times[0][1],times[1][1])-Math.max(times[0][0],times[1][0]));
    showText($("pairSummary"), () => texts.pairTiming(delta.toFixed(1), (overlap/1000).toFixed(2)));
  }
  if ([...panes.keys()].every(id => complete(jobs.get(id)))) clearInterval(pairTimer);
}
function showPair(pair) {
  if (pair === activePair) return;
  activePair = pair;
  clearInterval(pairTimer);
  panes.clear();
  $("dual").replaceChildren();
  showText($("pairSummary"), () => "");
  $("dual").hidden = $("pairSummary").hidden = !pair;
  $("stage").hidden = Boolean(pair);
  $("main").classList.toggle("paired", Boolean(pair));
  (pair ? $("main") : $("stage")).append($("subtitle"));
  if (!pair) return;
  for (const [id, job] of jobs) {
    if (job.pair !== pair) continue;
    const panel = document.createElement("button");
    panel.className = "pane";
    panel.innerHTML = '<header><strong></strong><small></small><time></time></header><div class="feed"><span></span><img hidden></div><p></p><p class="activity"></p>';
    const get = selector => panel.querySelector(selector);
    const view = {panel, image:get("img"), placeholder:get("span"), state:get("small"), time:get("time"), activity:get(".activity")};
    showText(view.placeholder, () => texts.waitingForScreen);
    showText(get("strong"), () => {
      const name = job.label || texts.browserName;
      view.image.alt = texts.windowPreview(name);
      return id.slice(1) + " · " + name;
    });
    if (lastFrames.has(id)) {
      view.image.src = lastFrames.get(id);
      view.image.hidden = false;
      view.placeholder.hidden = true;
    } else if (complete(job)) {
      showText(view.placeholder, () => texts.taskEnded);
    }
    get("p").textContent = get("p").title = job.text;
    showText(view.activity, job.latest || (() => texts.waitingForAction));
    panel.onclick = () => selectTask(id);
    $("dual").append(panel);
    panes.set(id, view);
  }
  $("main").scrollIntoView({block:"start"});
  pairTimer = setInterval(updatePair, 200);
  updatePair();
}
function pairEvent(e, job) {
  if (e.type === "task_state" && e.state === "running" && job.start == null) {
    job.start = e.session_ms;
    job.clock = performance.now();
  }
  if (e.type === "task_state" && complete(job)) job.end = e.session_ms;
  if (e.type === "assistant_message" && e.kind === "question") job.latest = () => e.text;
  if (e.type === "action") job.latest = () => (texts.statuses[e.status] || e.status) + " · " + describe(e.action);
  if (e.type === "action_started") job.latest = () => describe(e.action);
  if (e.type === "action_feedback" && e.status === "skipped") job.latest = () => texts.rechecking + " · " + describe(e.action);
  if (e.type === "error") job.latest = () => e.message;
  if (e.type === "done" && e.answer) job.latest = () => e.answer;
  const view = panes.get(e.task_id);
  if (!view) return;
  if (e.type === "frame" && previewEnabled && !complete(job)) {
    view.image.src = "data:image/jpeg;base64," + e.jpeg;
    lastFrames.set(e.task_id, view.image.src);
    if (lastFrames.size > 2) lastFrames.delete(lastFrames.keys().next().value);
    view.image.hidden = false;
    view.placeholder.hidden = true;
  }
  if (job.latest && e.type !== "frame") showText(view.activity, job.latest);
  if (e.type === "task_state") updatePair();
}
$("pairButton").onclick = () => {
  $("pairForm").hidden = !$("pairForm").hidden;
  if (!$("pairForm").hidden) {
    if (!$("taskTarget").hidden) send({type:"task_targets"});
    if ($("text").value.trim()) $("goalA").value = $("text").value;
    $("goalA").focus();
    showText($("taskNotice"), () => texts.pairHint);
  }
};
$("splitPair").onclick = () => {
  const parts = $("goalA").value.split(PAIR_SEPARATOR);
  if (parts.length !== 2 || parts.some(s => !s.trim()) || $("goalB").value.trim()) {
    showText($("taskNotice"), () => texts.splitHint);
    return;
  }
  [$("goalA").value,$("goalB").value] = parts.map(s => s.trim());
  showText($("taskNotice"), () => texts.verifyPair);
};
$("pairForm").onsubmit = event => {
  event.preventDefault();
  const tasks = ["A","B"].map(key => ({
    text:$("goal"+key).value.trim(),
    target:JSON.parse($("target"+key).value || "{}")
  }));
  if (tasks.some(task => !task.text) || (!$("taskTarget").hidden && (!tasks[0].target.pid || !tasks[1].target.pid || tasks[0].target.pid === tasks[1].target.pid))) {
    showText($("taskNotice"), () => texts.invalidPair);
    return;
  }
  if (!connected()) return;
  $("runPair").disabled = true;
  send({type:"task_batch",tasks});
};
function targetOption(label, value) {
  const option = new Option("", value);
  showText(option, label);
  return option;
}
function taskEvent(e) {
  if (e.type === "ready" && e.max_active_tasks > 1) {
    taskLimit = e.max_active_tasks;
    $("parallelPanel").hidden = false;
    $("stop").dataset.title = "stopAllHint";
    $("stop").title = texts.stopAllHint;
    send({type:"hello", multi_task:true, frames:previewEnabled});
    if (e.screen === "desktop") {
      $("reloadTargets").hidden = $("taskTarget").hidden = false;
      send({type:"task_targets"});
    }
    showTasks();
  }
  if (e.type === "task_targets") {
    const previousTarget = $("taskTarget").value;
    $("taskTarget").replaceChildren(targetOption(() => texts.foregroundTarget, "{}"));
    for (const w of e.windows) $("taskTarget").add(new Option(w.name + " · " + w.window, JSON.stringify({pid:w.pid, window:w.window})));
    if (previousTarget && previousTarget !== "{}") {
      if (![...$("taskTarget").options].some(o => o.value === previousTarget)) {
        $("taskTarget").add(targetOption(() => texts.missingWindow, previousTarget));
      }
      $("taskTarget").value = previousTarget;
    }
    for (const selector of [$("targetA"),$("targetB")]) {
      const previous = selector.value;
      selector.hidden = false;
      selector.replaceChildren(targetOption(() => texts.chooseWindow, ""));
      for (const w of e.windows) selector.add(new Option(w.name + " · " + w.window, JSON.stringify({pid:w.pid, window:w.window})));
      selector.value = previous;
    }
    $("taskTarget").onchange();
    return true;
  }
  if (e.type === "task_error") { $("runPair").disabled = false; showText($("taskNotice"), () => e.message); return true; }
  if (!e.task_id) return false;
  if (e.type === "task_created") {
    const label = e.target?.window && [...$("taskTarget").options].find(o=>JSON.parse(o.value).window === e.target.window)?.label;
    jobs.set(e.task_id, {text:e.text, state:e.state, pair:e.pair, label});
    if (e.pair) {
      if (e.pair === e.task_id) return true;
      $("pairForm").hidden = true;
      $("runPair").disabled = false;
    }
    selectTask(e.task_id);
    return true;
  }
  const job = jobs.get(e.task_id);
  if (!job) return true;
  if (e.type === "task_state") {
    job.state = e.state;
    if (e.state !== "waiting_user") job.notice = null;
    if (complete(job)) job.question = job.confirm = null;
    showTasks();
    if (complete(job) && e.task_id === selectedTask) {
      showText($("taskNotice"), () => texts.followUpTask);
      $("confirm").style.display = "none";
      if (pendingQuestionId !== null) clearSubtitle();
      if (taskActive) finishTask(e.state, () => texts.taskStates[e.state]);
    }
  }
  if (job.pair) {
    pairEvent(e,job);
    if (e.type === "frame") return true;
  }
  if (e.type === "needs_foreground") {
    job.notice = () => texts.needsForeground;
    if (e.task_id === selectedTask) showText($("taskNotice"), job.notice);
    return true;
  }
  if (e.type === "ended" && job.dictating && e.task_id === selectedTask) {
    showText($("voiceState"), () => texts.dictating);
  }
  if (e.type === "task") job.route = e.route || "look";
  if (e.type === "dictation") {
    job.dictating = e.on;
    job.route = e.on ? "dictation" : "";
  }
  if (e.type === "confirm_request") job.confirm = e;
  if (e.type === "assistant_message" && e.kind === "question") job.question = e;
  if (e.type === "question_answered") job.question = null;
  if (["action","declined","stopped","done"].includes(e.type)) job.confirm = null;
  if (["done","error","declined","stopped"].includes(e.type)) job.result = e;
  return e.task_id !== selectedTask;
}
export function mount() {
  useLanguage(document.documentElement.lang);
  placeholders();
  return {prepare, taskEvent, clearFeeds, disconnected, placeholders};
}
