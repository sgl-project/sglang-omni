const find = id => document.getElementById(id);

function make(tag, props = {}, ...children) {
  const element = Object.assign(document.createElement(tag), props);
  element.append(...children);
  return element;
}

// A dark bar at the bottom of the window that says what was just done; an empty text takes it away.
function toast(text) {
  const bar = find("toast") || document.body.appendChild(make("div", {id: "toast", role: "status"}));
  bar.textContent = text;
  bar.hidden = !text;
}

// A "More" button with a menu under it; items are [label, action], and a label that changes is a function.
function moreMenu(label, items) {
  const list = make("div", {className: "menu", hidden: true}, ...items.map(([, action]) =>
    make("button", {type: "button", onclick: () => { list.hidden = true; action(); }})));
  const button = make("button", {type: "button", className: "more", textContent: "⋯", ariaLabel: label, onclick: () => {
    const open = list.hidden;
    for (const other of document.querySelectorAll(".menu")) other.hidden = true;
    items.forEach(([name], i) => { list.children[i].textContent = typeof name === "function" ? name() : name; });
    list.hidden = !open;
  }});
  return make("div", {className: "menu-holder"}, button, list);
}

document.addEventListener("click", event => {
  if (!event.target.closest(".menu-holder")) for (const menu of document.querySelectorAll(".menu")) menu.hidden = true;
});
