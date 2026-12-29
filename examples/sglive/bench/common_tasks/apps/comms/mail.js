const LABEL_COLORS = ["#d64545", "#2e8b74", "#5b6fd6", "#b7762b", "#7a5bc0"];
const UNREAD = 5;

const messages = MESSAGES.map(([id, name, address, subject, time, body, file]) => ({
  id, name, subject, time, file, body: [body].flat(), folder: "inbox", labels: [],
  email: address.includes("@") ? `${address}.example.com` : `${address}@example.com`,
}));
const state = {
  messages, sent: [], drafts: [], unread: new Set(messages.slice(0, UNREAD).map(message => message.id)),
  folder: "inbox", query: "", selected: [], open: null, menu: false,
};
// The window to write in: written() gives what its fields hold if that is not saved, close() puts it away.
let composer = null;

const judged = () => state.messages.map(({id, folder, labels}) => ({id, folder, labels: [...labels]}));
const START = judged();

function appState() {
  // Note (Jiaxin Deng): a draft opened again only to look at it is still a saved draft, not a message being written.
  const compose = composer && composer.written();
  return {
    changes: changes(START, judged()), sent: state.sent, drafts: state.drafts.filter(draft => !compose || draft !== composer.stored), compose,
    view: {folder: state.folder, query: state.query, selected: state.selected, open: state.open, menu: state.menu},
  };
}

const messageOf = id => state.messages.find(message => message.id === id);
/** The messages the toolbar works on: the open one, or those with a tick. */
const targets = () => state.open ? [messageOf(state.open)] : state.selected.map(messageOf);

function go(view) {
  Object.assign(state, {selected: [], open: null, menu: false}, view);
  draw();
  scrollTo(0, 0);
}

function move(folder) {
  const moved = targets();
  for (const message of moved) message.folder = folder;
  go({});
  toast(TEXT.moved[folder](moved.length));
}

function tag(label) {
  return make("span", {className: "tag", textContent: label});
}

function drawNav() {
  const counts = {inbox: state.messages.filter(message => message.folder === "inbox" && state.unread.has(message.id)).length, drafts: state.drafts.length};
  find("nav").replaceChildren(
    button(TEXT.compose, () => openComposer({kind: "new"}), {className: "primary"}),
    ...Object.entries(TEXT.folders).map(([folder, name]) => {
      const entry = button("", () => { find("search").value = ""; go({folder, query: ""}); }, {className: folder === state.folder ? "current" : ""});
      entry.append(make("span", {textContent: name}), make("span", {className: "muted", textContent: counts[folder] || ""}));
      return entry;
    }),
  );
}

function drawToolbar() {
  const some = targets().length > 0;
  const holder = make("div", {className: "holder"}, button(`${TEXT.label} ▾`, () => { state.menu = !state.menu; draw(); }, {disabled: !some}));
  if (state.menu && some) {
    holder.append(make("div", {className: "menu"}, ...TEXT.labelNames.map((label, i) => {
      const applied = targets().every(message => message.labels.includes(label));
      const entry = button("", () => {
        for (const message of targets())
          message.labels = TEXT.labelNames.filter(name => name === label ? !applied : message.labels.includes(name));
        draw();
      });
      const dot = make("span", {className: "dot"});
      dot.style.background = LABEL_COLORS[i];
      entry.append(dot, make("span", {className: "grow", textContent: label}), applied ? "✓" : "");
      return entry;
    })));
  }
  find("toolbar").replaceChildren(
    ...(state.open ? [button(`← ${TEXT.back}`, () => go({}))] : []),
    button(TEXT.archive, () => move("archive"), {disabled: !some}),
    button(TEXT.remove, () => move("trash"), {disabled: !some}),
    holder,
    make("span", {className: "grow"}),
    make("span", {className: "muted", textContent: state.open ? "" : state.selected.length ? TEXT.selected(state.selected.length) : TEXT.count(listed().length)}),
  );
}

/** The messages of the folder in view, or all that contain the words searched for. */
function listed() {
  const words = state.query.toLowerCase().split(/\s+/).filter(Boolean);
  const text = message => [message.name, message.subject, ...message.body].join(" ").toLowerCase();
  if (words.length) return state.messages.filter(message => message.folder !== "trash" && words.every(word => text(message).includes(word)));
  if (state.folder === "drafts") return state.drafts;
  if (state.folder === "sent") return state.sent;
  return state.messages.filter(message => message.folder === state.folder);
}

function drawRow({margin, who, tags = [], subject, body, time = "", onclick}) {
  return make("div", {className: "row", onclick}, margin,
    make("span", {className: "who", textContent: who}),
    make("span", {className: "line grow"}, ...tags.map(tag), subject || TEXT.noSubject,
      make("span", {className: "muted", textContent: ` - ${[body].flat().join(" ")}`})),
    make("time", {className: "muted", textContent: time}));
}

function drawReceived(message) {
  const box = make("input", {type: "checkbox", ariaLabel: TEXT.select, checked: state.selected.includes(message.id)});
  box.onchange = () => {
    state.selected = box.checked ? [...state.selected, message.id] : state.selected.filter(id => id !== message.id);
    draw();
  };
  const row = drawRow({
    margin: make("label", {onclick: event => event.stopPropagation()}, box),
    who: message.name, subject: message.subject, body: message.body, time: message.time,
    tags: [...message.labels, ...(state.query && message.folder !== "inbox" ? [TEXT.folders[message.folder]] : [])],
    onclick: () => { state.unread.delete(message.id); go({open: message.id}); },
  });
  row.classList.toggle("selected", box.checked);
  row.classList.toggle("unread", state.unread.has(message.id));
  return row;
}

function drawWritten(message) {
  const {to, subject, body} = message;
  const margin = make("span", {className: "margin"});
  if (state.folder === "sent")
    return drawRow({margin, who: `${TEXT.to}: ${to.map(nameOf).join(", ")}`, subject, body, time: TEXT.now});
  return drawRow({margin, who: TEXT.draft, subject, body, onclick: () => { if (composer?.stored !== message) openComposer(message, message); }});
}

function drawMessage(message) {
  const answers = state.sent.filter(one => one.kind === "reply" && one.original === message.id);
  const answer = {kind: "reply", original: message.id, to: [message.email], subject: TEXT.replyMark + message.subject};
  return make("article", {},
    make("h1", {}, `${message.subject} `, ...message.labels.map(tag)),
    make("div", {className: "sender"}, avatar(message.name),
      make("div", {className: "grow"}, make("b", {textContent: message.name}), make("span", {className: "muted", textContent: `  ${message.email}`}),
        make("div", {className: "muted", textContent: TEXT.toMe})),
      make("span", {className: "muted", textContent: message.time})),
    ...message.body.map(text => make("p", {textContent: text})),
    ...(message.file ? [make("div", {className: "file", textContent: message.file})] : []),
    ...answers.reverse().map(one => make("div", {className: "written"},
      make("div", {className: "sender"}, avatar(ME.name), make("b", {className: "grow", textContent: ME.name}), make("span", {className: "muted", textContent: TEXT.now})),
      make("p", {textContent: one.body}))),
    make("div", {className: "actions"},
      button(TEXT.reply, () => openComposer(answer)),
      button(TEXT.forward, () => openComposer({kind: "forward", original: message.id, subject: TEXT.forwardMark + message.subject}))));
}

function draw() {
  drawNav();
  drawToolbar();
  const rows = listed();
  find("view").replaceChildren(...(state.open ? [drawMessage(messageOf(state.open))]
    : rows.length ? rows.map(message => message.id ? drawReceived(message) : drawWritten(message)) : [make("p", {className: "nothing muted", textContent: TEXT.empty})]));
}

/** Opens the window to write in; stored: the draft it comes from, which stays until it is saved again, sent or discarded. */
function openComposer(draft, stored = null) {
  if (composer && !composer.close()) return;
  const to = peoplePicker(TEXT.to, draft.to), cc = peoplePicker(TEXT.cc, draft.cc);
  const subject = make("input", {type: "text", ariaLabel: TEXT.subject, value: draft.subject || "", autocomplete: "off"});
  const body = make("textarea", {ariaLabel: TEXT.body, placeholder: TEXT.body, value: draft.body || ""});
  const error = make("p", {className: "error", hidden: true});
  const copy = make("div", {className: "line", hidden: !cc.chosen().length}, make("span", {textContent: TEXT.cc}), cc.root);
  const addCopy = button(TEXT.cc, () => { copy.hidden = false; addCopy.hidden = true; cc.input.focus(); }, {className: "plain", hidden: !copy.hidden});
  const original = draft.original && messageOf(draft.original);
  const read = () => ({
    kind: draft.kind, original: draft.original || null, to: to.chosen(), cc: cc.chosen(),
    loose: [to.loose(), cc.loose()].filter(Boolean).join(", "), subject: subject.value, body: body.value,
  });
  const blank = JSON.stringify(read());

  const shut = () => { composer = null; find("compose").hidden = true; find("compose").replaceChildren(); draw(); return true; };
  const drop = () => { state.drafts = state.drafts.filter(one => one !== stored); };
  const complain = text => { error.textContent = text; error.hidden = false; return false; };
  const store = () => {
    const {loose, ...message} = read();
    if (loose) return complain(TEXT.loose(loose));
    drop();
    state.drafts.unshift(message);
    shut();
    toast(TEXT.saved);
    return true;
  };
  const written = () => JSON.stringify(read()) === blank ? null : read();
  const close = () => written() ? store() : shut();
  const send = () => {
    const {loose, ...message} = read();
    if (loose) return complain(TEXT.loose(loose));
    if (!message.to.length) return complain(TEXT.noPerson);
    drop();
    state.sent.unshift(message);
    shut();
    toast(TEXT.sent);
  };

  composer = {written, close, stored};
  find("compose").replaceChildren(
    make("div", {className: "head"}, make("b", {textContent: TEXT.heads[draft.kind]}), button("×", close, {className: "plain", ariaLabel: TEXT.close})),
    make("div", {className: "line"}, make("span", {textContent: TEXT.to}), to.root, addCopy),
    copy,
    make("div", {className: "line"}, make("span", {textContent: TEXT.subject}), subject),
    body,
    ...(draft.kind === "forward" ? [make("div", {className: "quote"}, make("b", {textContent: TEXT.forwarded}),
      make("div", {textContent: `${TEXT.from}: ${original.name}　${original.subject}${original.file ? `　${original.file}` : ""}`}))] : []),
    error,
    make("div", {className: "actions"},
      button(TEXT.send, send, {className: "primary"}), button(TEXT.save, store), button(TEXT.discard, () => { drop(); shut(); }, {className: "plain"})),
  );
  find("compose").hidden = false;
  (to.chosen().length ? body : to.input).focus();
}

document.title = find("brand").textContent = TEXT.title;
find("search").placeholder = TEXT.search;
find("search").setAttribute("aria-label", TEXT.search);
find("search").oninput = () => go({query: find("search").value.trim()});
find("me").replaceWith(avatar(ME.name));
document.addEventListener("click", event => {
  if (state.menu && !event.target.closest(".holder")) { state.menu = false; draw(); }
});
draw();
