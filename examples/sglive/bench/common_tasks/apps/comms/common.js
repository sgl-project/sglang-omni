// Shared by the mail, chat and calendar pages.
const LANG = new URLSearchParams(location.search).get("lang") === "zh" ? "zh" : "en";
document.documentElement.lang = LANG === "zh" ? "zh-CN" : "en";

const ME = {en: {name: "Jordan Lee", email: "jordan.lee@example.com"}, zh: {name: "许安", email: "xu.an@example.com"}}[LANG];
const PEOPLE = {
  en: [
    ["Alex Moreno", "Operations"], ["Alex Morgan", "Sales"], ["Alexa Moreau", "Design"], ["Dana Whitaker", "Sales"],
    ["Dana Whitfield", "Accounting"], ["Elena Ruiz", "Design"], ["Marcus Bell", "Engineering"], ["Mia Thornton", "Legal"],
    ["Mia Torres", "Finance"], ["Nora Quinn", "People"], ["Omar Haddad", "Operations"], ["Priya Nair", "Office"],
    ["Sam Okafor", "Marketing"], ["Tom Becker", "Engineering"],
  ].map(([name, team]) => ({name, team, email: `${name.toLowerCase().replace(" ", ".")}@example.com`})),
  zh: [
    ["李静", "li.jing", "朋友"], ["李静怡", "li.jingyi", "读书会"], ["王磊", "wang.lei", "销售部"], ["王涛", "wang.tao", "朋友"],
    ["王韬", "tao.wang", "羽毛球"], ["赵雨", "zhao.yu", "法务部"], ["周敏", "zhou.min", "设计部"], ["周明", "zhou.ming", "技术部"],
    ["孙悦", "sun.yue", "市场部"], ["陈老师", "chen.laoshi", "学校"],
  ].map(([name, address, team]) => ({name, team, email: `${address}@example.com`})),
}[LANG];
const COLORS = ["#5b6fd6", "#c2577a", "#2e8b74", "#b7762b", "#7a5bc0", "#3b82a8", "#9a5a3c"];

const find = id => document.getElementById(id);

function make(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function button(textContent, onclick, props = {}) {
  return make("button", {type: "button", textContent, onclick, ...props});
}

function avatar(name) {
  const letters = LANG === "zh" ? name.slice(0, 1) : name.split(" ").slice(0, 2).map(word => word[0]).join("");
  const color = COLORS[[...name].reduce((sum, letter) => sum + letter.codePointAt(0), 0) % COLORS.length];
  const node = make("span", {className: "avatar", textContent: letters, ariaHidden: "true"});
  node.style.background = color;
  return node;
}

/** What differs from the start, by id: the fields that changed, every field of what is new, null for what is gone. */
function changes(start, now) {
  const before = new Map(start.map(one => [one.id, one]));
  const found = {};
  for (const one of now) {
    const old = before.get(one.id) || {};
    const fields = Object.entries(one).filter(([key, value]) => JSON.stringify(value) !== JSON.stringify(old[key]));
    if (fields.length) found[one.id] = Object.fromEntries(fields);
    before.delete(one.id);
  }
  for (const id of before.keys()) found[id] = null;
  return found;
}

/** A field for people: the chosen ones as chips, then a text input that suggests the others by name or address. */
function peoplePicker(label, chosen = []) {
  chosen = [...chosen];
  const input = make("input", {type: "text", autocomplete: "off", ariaLabel: label});
  const menu = make("div", {className: "menu", hidden: true});
  const root = make("div", {className: "picker"}, input, menu);
  const typed = () => input.value.trim().toLowerCase();
  /** The address of a person typed in full, by name or address; it counts even while the field has the focus. */
  const full = () => PEOPLE.find(one => [one.name, one.email].some(form => form.toLowerCase() === typed()))?.email
    || typed().match(/^\S+@\S+\.\w+$/)?.[0];
  const matches = () => PEOPLE.filter(person =>
    typed() && !chosen.includes(person.email) && `${person.name} ${person.email}`.toLowerCase().includes(typed()));

  function suggest() {
    menu.replaceChildren(...matches().slice(0, 5).map(person => {
      const option = button("", () => { add(person.email); input.focus(); });
      option.append(make("b", {textContent: person.name}), make("span", {className: "muted", textContent: `${person.email} · ${person.team}`}));
      // Note (Jiaxin Deng): the field keeps the focus, or its text would be settled before the click arrives.
      option.onmousedown = event => event.preventDefault();
      return option;
    }));
    menu.hidden = !menu.childElementCount;
  }

  function draw() {
    for (const chip of root.querySelectorAll(".chip")) chip.remove();
    input.before(...chosen.map(email => {
      const name = nameOf(email);
      const clear = button("×", () => { chosen.splice(chosen.indexOf(email), 1); draw(); }, {ariaLabel: LANG === "zh" ? `清除 ${name}` : `Clear ${name}`});
      return make("span", {className: "chip"}, name, clear);
    }));
    menu.hidden = true;
  }

  function add(email) {
    if (!chosen.includes(email)) chosen.push(email);
    input.value = "";
    draw();
  }

  /** Turns a full name or address into a chip; with the Enter key also the first suggestion. */
  function settle(first) {
    const email = full() || (first && matches()[0]?.email);
    if (email) add(email);
    menu.hidden = true;
  }

  input.oninput = suggest;
  input.onblur = () => settle(false);
  input.onkeydown = event => {
    if (event.key === "Enter") settle(true);
    if (event.key === "Backspace" && !input.value && chosen.length) { chosen.pop(); draw(); }
  };
  root.onclick = event => { if (event.target === root) input.focus(); };
  draw();
  return {root, input, chosen: () => [...new Set([...chosen, full()])].filter(Boolean), loose: () => full() ? "" : input.value.trim()};
}

function nameOf(email) {
  return [...PEOPLE, ME].find(person => person.email === email)?.name || email;
}

/** A short notice that stays until the next click or key, so the page comes to rest by itself. */
function toast(text) {
  find("toast").textContent = text;
  find("toast").hidden = false;
}
for (const kind of ["pointerdown", "keydown"]) document.addEventListener(kind, () => { find("toast").hidden = true; }, true);
