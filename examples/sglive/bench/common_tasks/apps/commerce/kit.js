"use strict";

const find = id => document.getElementById(id);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name.includes("-") || name === "role") node.setAttribute(name, value);
    else node[name] = value;
  }
  node.append(...children.flat(Infinity).filter(child => child !== undefined && child !== false));
  return node;
}

/** Replaces what is inside a node and gives the focus back to the element with the same id. */
function show(root, ...children) {
  const focused = root.contains(document.activeElement) ? document.activeElement.id : "";
  root.replaceChildren(...children.flat(Infinity).filter(Boolean));
  const again = focused && find(focused);
  if (!again) return;
  again.focus({preventScroll: true});
  if (again.type === "text") again.setSelectionRange(again.value.length, again.value.length);
}

/** Minus, the number, plus. With `editable` the number can be typed as well. */
function stepper({id, name, value, min = 0, max = 9, editable = false, onChange}) {
  const step = (sign, by, blocked) => el("button", {
    type: "button", id: `${id}-${by > 0 ? "more" : "less"}`, textContent: sign, disabled: blocked,
    "aria-label": `${sign} ${name}`, onclick: () => onChange(value + by),
  });
  const number = editable
    ? el("input", {type: "text", id: `${id}-count`, value, autocomplete: "off", "aria-label": name})
    : el("output", {textContent: value});
  if (editable) {
    number.oninput = () => {
      if (/^\d+$/.test(number.value)) onChange(Math.min(Math.max(Number(number.value), min), max));
    };
    // Note (Jiaxin Deng): left empty or with letters in it, the field would show another number than the cart holds.
    number.onblur = () => { number.value = value; };
  }
  return el("div", {className: "stepper"}, step("−", -1, value <= min), number, step("+", 1, value >= max));
}

/** A radio button or checkbox with its text, clickable as a whole. */
function option({id, type, group = "", label, extra = "", checked, disabled = false, onChange}) {
  const box = el("input", {type, id, name: group, checked, disabled, onchange: () => onChange(box.checked)});
  return el("label", {className: "option", htmlFor: id}, box, el("span", {textContent: label}),
    extra && el("small", {textContent: extra}));
}

function dropdown({id, name, options, value, onChange}) {
  const list = el("select", {id, "aria-label": name}, options.map(([key, label]) => new Option(label, key)));
  list.value = value;
  list.onchange = () => onChange(list.value);
  return list;
}

const SHAPES = {
  mug: c => `<path d="M24 30h42v36a11 11 0 0 1-11 11H35a11 11 0 0 1-11-11z" fill="${c}"/><path d="M66 38h6a11 11 0 0 1 0 23h-6" fill="none" stroke="${c}" stroke-width="6"/>`,
  desklamp: c => `<path d="M32 80h34M48 80 36 52l22-20" fill="none" stroke="#475467" stroke-width="5"/><path d="M50 22 78 38 62 54z" fill="${c}"/>`,
  floorlamp: c => `<path d="M50 42v42M36 86h28" stroke="#475467" stroke-width="5"/><path d="M38 12h24l10 30H28z" fill="${c}"/>`,
  bottle: c => `<rect x="40" y="12" width="20" height="14" rx="4" fill="#475467"/><path d="M36 28h28l4 12v40a8 8 0 0 1-8 8H40a8 8 0 0 1-8-8V40z" fill="${c}"/>`,
  glass: c => `<path d="M30 20h40l-6 62H36z" fill="${c}" opacity=".55"/><path d="M33 46h34l-3.5 36h-27z" fill="${c}"/>`,
  kettle: c => `<path d="M34 34h32l8 44H26z" fill="${c}"/><path d="M40 34a10 10 0 0 1 20 0M74 44c14 0 12 24 2 26" fill="none" stroke="#475467" stroke-width="5"/>`,
  bowl: c => `<path d="M18 44h64a32 32 0 0 1-22 32H40a32 32 0 0 1-22-32z" fill="${c}"/>`,
  board: c => `<rect x="24" y="22" width="52" height="60" rx="8" fill="${c}"/><circle cx="50" cy="32" r="4" fill="#fff"/>`,
  bag: c => `<path d="M28 24h44l6 60H22z" fill="${c}"/><path d="M28 24h44v10H28z" fill="#475467"/><rect x="38" y="48" width="24" height="18" rx="3" fill="#fff" opacity=".8"/>`,
  box: c => `<path d="M20 36 50 22l30 14v34L50 84 20 70z" fill="${c}"/><path d="M20 36 50 50l30-14M50 50v34" fill="none" stroke="#fff" stroke-width="3"/>`,
  slippers: c => `<path d="M26 26c12 0 16 12 14 28s-4 28-13 28-13-12-13-28 2-28 12-28zM74 26c-12 0-16 12-14 28s4 28 13 28 13-12 13-28-2-28-12-28z" fill="${c}"/>`,
  towel: c => `<rect x="24" y="22" width="52" height="58" rx="6" fill="${c}"/><path d="M24 62h52M24 69h52" stroke="#fff" stroke-width="3"/>`,
  candle: c => `<rect x="34" y="44" width="32" height="38" rx="4" fill="${c}"/><path d="M50 44v-8" stroke="#475467" stroke-width="3"/><path d="M50 16c8 10 6 18 0 20-6-2-8-10 0-20z" fill="#f59e0b"/>`,
  pizza: c => `<circle cx="50" cy="50" r="36" fill="#d9a05b"/><circle cx="50" cy="50" r="30" fill="${c}"/><g fill="#fff7e0"><circle cx="40" cy="40" r="6"/><circle cx="62" cy="44" r="5"/><circle cx="48" cy="62" r="6"/></g>`,
  noodles: c => `<path d="M14 46h72a36 30 0 0 1-24 32H38a36 30 0 0 1-24-32z" fill="${c}"/><path d="M26 46c4-12 10-4 14-12s10 4 14-2 12 2 20 14" fill="none" stroke="#e8b45a" stroke-width="5"/>`,
  rice: c => `<path d="M14 50h72a36 30 0 0 1-24 30H38a36 30 0 0 1-24-30z" fill="#667085"/><path d="M20 50a30 22 0 0 1 60 0z" fill="#f4efe6"/><path d="M50 30a28 20 0 0 1 28 20H50z" fill="${c}"/>`,
  drink: c => `<path d="M30 30h40l-5 54H35z" fill="${c}"/><path d="M26 24h48v7H26z" fill="#475467"/><path d="M54 24 60 6" stroke="#475467" stroke-width="4"/>`,
  plate: c => `<ellipse cx="50" cy="56" rx="38" ry="22" fill="#e4e7ec"/><ellipse cx="50" cy="52" rx="25" ry="14" fill="${c}"/>`,
};

function picture(shape, color) {
  const holder = el("div", {className: "picture"});
  holder.innerHTML = `<svg viewBox="0 0 100 100" aria-hidden="true">${SHAPES[shape](color)}</svg>`;
  return holder;
}
