// Note (Jiaxin Deng): drawn here, because emoji look different on every system or are missing.
const ICONS = {
  thumb: '<g fill="#e9a820"><rect x="2" y="10" width="4.5" height="11" rx="1"/><path d="M8 20V11l4.5-8c1.6 0 2.6 1.1 2.6 2.7L14.5 9H20c1.4 0 2.3 1.2 2 2.5l-1.6 6.9c-.2 1-1.1 1.6-2 1.6z"/></g>',
  heart: '<path fill="#e0445c" d="M12 20.5C5 15.5 2.5 12 2.5 8.5 2.5 5.8 4.6 4 7 4c2 0 4 1.2 5 3 1-1.8 3-3 5-3 2.4 0 4.5 1.8 4.5 4.5 0 3.5-2.5 7-9.5 12z"/>',
  smile: '<circle cx="12" cy="12" r="10" fill="#f6c945"/><circle cx="8.5" cy="9.5" r="1.4"/><circle cx="15.5" cy="9.5" r="1.4"/><path d="M7 14c2.5 4 7.5 4 10 0" fill="none" stroke="#1f2430" stroke-width="1.8" stroke-linecap="round"/>',
  star: '<path fill="#7d62d6" d="m12 2 3 6.6 7 .8-5.2 4.8 1.5 7L12 17.6 5.7 21.2l1.5-7L2 9.4l7-.8z"/>',
  check: '<rect x="2" y="2" width="20" height="20" rx="4" fill="#2e8b57"/><path d="m7 12.5 3.5 3.5L17 8.5" fill="none" stroke="#fff" stroke-width="2.5" stroke-linecap="round"/>',
  react: '<g fill="none" stroke="#667085" stroke-width="1.7" stroke-linecap="round"><circle cx="12" cy="12" r="9.5"/><path d="M8 14.5c2 3 6 3 8 0M9 9.5h.01M15 9.5h.01"/></g>',
};

const state = {messages: [], current: null, thread: null, menu: null, picker: null, editing: null, drafts: {}};
for (const kind of ["channels", "people"])
  for (const [conversation, posts] of Object.entries(CONVERSATIONS[kind]))
    for (const [id, author, time, text, reactions = {}, replies = []] of posts) {
      const post = {conversation, parent: null, id, author, time, text, original: text, reactions, kept: false};
      const answers = replies.map(([id, author, time, text]) => ({...post, parent: post.id, id, author, time, text, original: text, reactions: {}}));
      state.messages.push(...structuredClone([post, ...answers]));
    }

// Note (Jiaxin Deng): never reuse the id of a deleted message, or changes() shows one of two new messages.
let posted = 0;
let lastSend = null, identicalChatSends = 0;
const judged = () => state.messages.map(({id, conversation, parent, author, text, reactions, kept}) => ({id, conversation, parent, author, text, reactions, kept}));
const START = structuredClone(judged());

function appState() {
  const editing = document.querySelector("#edited");
  return {
    identicalChatSends,
    changes: changes(START, judged()), current: state.current, drafts: {...state.drafts, [state.current]: find("text").value},
    thread: state.thread && {id: state.thread, text: find("answerText").value, also: find("also").checked},
    editing: state.editing && {id: state.editing, text: editing.value}, menu: state.menu, picker: state.picker,
  };
}

const isChannel = conversation => conversation in CONVERSATIONS.channels;
const nameOfAuthor = author => author === "me" ? ME.name : author;

function icon(name) {
  const box = make("span");
  box.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${ICONS[name]}</svg>`;
  return box.firstChild;
}

function open(conversation) {
  if (state.current) state.drafts[state.current] = find("text").value;
  Object.assign(state, {current: conversation, thread: null, menu: null, picker: null, editing: null});
  find("text").value = state.drafts[conversation] || "";
  draw();
  scrollTo(0, document.body.scrollHeight);
}

function post(text, parent) {
  const id = `new${++posted}`;
  const send = JSON.stringify([state.current, parent, text]);
  if (send === lastSend) identicalChatSends++;
  lastSend = send;
  state.messages.push({id, conversation: state.current, parent, author: "me", time: TEXT.now, text, original: text, reactions: {}, kept: false});
}

function react(message, kind) {
  const names = message.reactions[kind] || [];
  message.reactions[kind] = names.includes("me") ? names.filter(name => name !== "me") : [...names, "me"];
  if (!message.reactions[kind].length) delete message.reactions[kind];
  state.picker = null;
  draw();
}

function toggle(kind, id) {
  const next = state[kind] === id ? null : id;
  Object.assign(state, {menu: null, picker: null, [kind]: next});
  draw();
}

function drawText(message) {
  if (state.editing !== message.id)
    return make("p", {}, message.text, make("span", {className: "muted", textContent: message.text === message.original ? "" : ` ${TEXT.edited}`}));
  const field = make("input", {type: "text", id: "edited", value: message.text, autocomplete: "off", ariaLabel: TEXT.edit});
  const form = make("form", {}, field, make("button", {className: "primary", textContent: TEXT.save}), button(TEXT.cancel, () => { state.editing = null; draw(); }));
  form.onsubmit = event => {
    event.preventDefault();
    if (field.value.trim()) message.text = field.value.trim();
    state.editing = null;
    draw();
  };
  return form;
}

function drawMenu(message) {
  const entries = [button(message.kept ? TEXT.dropKept : TEXT.keep, () => { message.kept = !message.kept; toggle("menu", null); })];
  if (message.author === "me") entries.unshift(
    button(TEXT.edit, () => { state.editing = message.id; toggle("menu", null); find("edited").focus(); }),
    button(TEXT.remove, () => { state.messages = state.messages.filter(one => one.id !== message.id && one.parent !== message.id); toggle("menu", null); }));
  return make("div", {className: "menu"}, ...entries);
}

/** A message; in the thread it is shown without its tools. */
function drawPost(message, tools = true) {
  const replies = state.messages.filter(one => one.parent === message.id);
  const below = Object.entries(message.reactions).map(([kind, names]) => {
    const chip = button("", () => react(message, kind), {className: names.includes("me") ? "mine" : "", ariaLabel: `${TEXT.reactions[kind]} ${names.length}`});
    chip.append(icon(kind), String(names.length));
    return chip;
  });
  if (tools && replies.length) below.push(button(TEXT.replies(replies.length), () => openThread(message.id)));
  const row = make("div", {className: "message", role: "listitem"}, avatar(nameOfAuthor(message.author)),
    make("div", {className: "grow"}, make("b", {textContent: nameOfAuthor(message.author)}), make("time", {className: "muted", textContent: message.time}),
      ...(message.kept ? [make("span", {className: "muted", textContent: ` · ${TEXT.kept}`})] : []),
      drawText(message), ...(below.length ? [make("div", {className: "below"}, ...below)] : [])));
  if (!tools) return row;
  const smiley = button("", () => toggle("picker", message.id), {className: "plain", ariaLabel: TEXT.react});
  smiley.append(icon("react"));
  row.append(make("div", {className: "tools"}, smiley,
    ...(isChannel(message.conversation) ? [button(TEXT.reply, () => openThread(message.id), {className: "plain"})] : []),
    button("⋯", () => toggle("menu", message.id), {className: "plain", ariaLabel: TEXT.more})));
  if (state.menu === message.id) row.append(drawMenu(message));
  if (state.picker === message.id) row.append(make("div", {className: "menu row"}, ...Object.entries(TEXT.reactions).map(([kind, name]) => {
    const choice = button("", () => react(message, kind), {ariaLabel: name});
    choice.append(icon(kind));
    return choice;
  })));
  return row;
}

function openThread(id) {
  Object.assign(state, {thread: id, menu: null, picker: null});
  find("answerText").value = "";
  find("also").checked = false;
  draw();
  find("answerText").focus();
}

function draw() {
  const title = isChannel(state.current) ? `# ${state.current}` : state.current;
  const entry = (conversation, name) => button(name, () => open(conversation), {className: conversation === state.current ? "current" : ""});
  find("nav").replaceChildren(make("b", {textContent: TEXT.title}),
    make("h2", {textContent: TEXT.channels}), ...Object.keys(CONVERSATIONS.channels).map(channel => entry(channel, `# ${channel}`)),
    make("h2", {textContent: TEXT.people}), ...Object.keys(CONVERSATIONS.people).map(person => entry(person, person)));
  find("name").textContent = title;
  find("text").placeholder = TEXT.write(title);
  const posts = state.messages.filter(message => message.conversation === state.current && !message.parent).map(message => drawPost(message));
  if (posts.length > 2) posts.at(-1).classList.add("near-end");
  find("messages").replaceChildren(...posts);
  const original = state.messages.find(message => message.id === state.thread);
  document.body.classList.toggle("threaded", !!original);
  find("thread").hidden = !original;
  if (original) {
    find("original").replaceChildren(drawPost(original, false));
    find("replies").replaceChildren(...state.messages.filter(message => message.parent === original.id).map(message => drawPost(message, false)));
  } else state.thread = null;
}

find("write").onsubmit = event => {
  event.preventDefault();
  const text = find("text").value.trim();
  if (!text) return;
  post(text, null);
  find("text").value = "";
  draw();
  scrollTo(0, document.body.scrollHeight);
};
find("answer").onsubmit = event => {
  event.preventDefault();
  const text = find("answerText").value.trim();
  if (!text) return;
  post(text, state.thread);
  if (find("also").checked) post(text, null);
  find("answerText").value = "";
  find("also").checked = false;
  draw();
};
find("shut").onclick = () => { state.thread = null; draw(); };
document.addEventListener("click", event => {
  if ((state.menu || state.picker) && !event.target.closest(".menu, .tools")) { state.menu = state.picker = null; draw(); }
});
document.title = TEXT.title;
find("send").textContent = find("answerSend").textContent = TEXT.send;
find("heading").textContent = TEXT.thread;
find("answerText").placeholder = TEXT.answer;
find("alsoLabel").textContent = TEXT.also;
find("shut").setAttribute("aria-label", TEXT.close);
open(Object.keys(CONVERSATIONS.channels)[0]);
