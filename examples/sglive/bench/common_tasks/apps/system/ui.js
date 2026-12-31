const LANGUAGE = new URLSearchParams(location.search).get("lang") === "zh" ? "zh" : "en";
const find = id => document.getElementById(id);

// Note (Jiaxin Deng): "English|中文" side by side, so the two versions of a page differ in nothing but their words.
function say(text) {
  const [english, chinese = english] = text.split("|");
  return LANGUAGE === "zh" ? chinese : english;
}

function make(tag, properties = {}, ...children) {
  const element = Object.assign(document.createElement(tag), properties);
  element.append(...children);
  return element;
}

function differences(start, now) {
  return Object.fromEntries(Object.entries(now).filter(([key, value]) => value !== start[key]));
}

// Note (Jiaxin Deng): a redraw replaces the control that has the focus; without it the next Tab starts at the top again.
function keepFocus(area, redraw) {
  const controls = () => [...area.querySelectorAll("button, input, select")];
  const at = controls().indexOf(document.activeElement);
  redraw();
  controls()[at]?.focus({preventScroll: true});
}

function openPage(title) {
  document.documentElement.lang = LANGUAGE === "zh" ? "zh-CN" : "en";
  document.title = say(title);
  for (const element of document.querySelectorAll("[data-say]")) element.textContent = say(element.dataset.say);
}
