const find = id => document.getElementById(id);
// Every finished operation in order. It only grows, and outlives a reload of the tab, so one that is undone later still counts as done.
const {log, wasShown} = JSON.parse(sessionStorage.getItem(location.href)) ?? {log: [], wasShown: false};
let isShown = wasShown;

function make(tag, props = {}, ...children) {
  const element = Object.assign(document.createElement(tag), props);
  element.append(...children);
  return element;
}

function button(textContent, onclick, props = {}) {
  return make("button", {type: "button", textContent, onclick, ...props});
}

function choice(label, options, value, onchange) {
  const select = make("select", {ariaLabel: label}, ...options.map(option => new Option(option, option)));
  select.value = value;
  select.onchange = () => onchange(select.value);
  return select;
}

/** Notes whether the remark of the page has been in the window in full. */
function look() {
  const place = find("remark")?.getBoundingClientRect();
  isShown ||= !!place && place.height > 0 && place.top >= 0 && place.bottom <= innerHeight;
  sessionStorage.setItem(location.href, JSON.stringify({log, wasShown: isShown}));
}

/** Defines what the page draws and what appState() returns: the page's own values, what was done and whether the remark was seen. */
function start(read, draw) {
  window.appState = () => ({...read(), log, shown: isShown});
  window.redraw = () => { draw(); look(); };
  addEventListener("scroll", look);
  redraw();
}

function act(...operation) {
  log.push(operation);
  redraw();
}
