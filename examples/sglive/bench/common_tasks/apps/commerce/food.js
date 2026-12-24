"use strict";

const STORE = STORES[new URLSearchParams(location.search).get("store")] || STORES.pizza;
const TEXT = {
  en: {
    info: "Store details", hours: "Opening hours", close: "Close", bag: "Your bag", empty: "Your bag is empty.", edit: "Edit", drop: "Remove",
    review: "Review order", add: amount => `Add to bag · ${amount}`, update: amount => `Update · ${amount}`, quantity: "Quantity",
    subtotal: "Subtotal", fee: "Delivery", tip: "Tip", total: "Total", title: "Review your order", back: "← Back to menu", address: place => `Deliver to: ${place}`,
    drop_off: "Drop-off", drops: [["hand", "Hand it to me"], ["door", "Leave at the door"]], when: "Delivery time",
    times: [["now", "As soon as possible"], ["18:30", "6:30 PM"], ["19:00", "7:00 PM"], ["19:30", "7:30 PM"]],
    note: "Note for the courier", tipTitle: "Courier tip", noTip: "No tip", card: "Card ending in 4471",
    pay: amount => `Pay ${amount}`, thanks: "Thanks! Your order is on its way to the kitchen.", money: amount => `$${amount.toFixed(2)}`, extra: amount => `+$${amount}`,
  },
  zh: {
    info: "商家信息", hours: "营业时间", close: "关闭", bag: "购物车", empty: "购物车是空的。", edit: "修改", drop: "删除",
    review: "去结算", add: amount => `加入购物车 · ${amount}`, update: amount => `更新 · ${amount}`, quantity: "数量",
    subtotal: "餐品金额", fee: "配送费", tip: "打赏", total: "合计", title: "确认订单", back: "← 返回菜单", address: place => `送到：${place}`,
    drop_off: "送达方式", drops: [["hand", "当面交给我"], ["door", "放在门口"]], when: "送达时间",
    times: [["now", "尽快送达"], ["18:30", "18:30"], ["19:00", "19:00"], ["19:30", "19:30"]],
    note: "给骑手留言", tipTitle: "打赏骑手", noTip: "不打赏", card: "尾号 4471 的银行卡",
    pay: amount => `支付 ${amount}`, thanks: "付款成功，商家正在备餐。", money: amount => `¥${amount}`, extra: amount => `+¥${amount}`,
  },
}[STORE.language];
const DISHES = STORE.sections.flatMap(([, dishes]) => dishes);

const state = {
  view: "menu", info: false,
  open: null, editing: -1,
  bag: [], drop: "hand", when: "now", tip: 0, note: "", orders: [],
};

function appState() {
  return state;
}

const byId = id => DISHES.find(dish => dish.id === id);
const extra = line => byId(line.dish).groups.reduce((sum, group) => sum + group.choices
  .filter(([name]) => line.choices[group.name].includes(name)).reduce((more, [, price]) => more + price, 0), 0);
const priceOf = line => (byId(line.dish).price + extra(line)) * line.quantity;
const summary = line => byId(line.dish).groups.flatMap(group => line.choices[group.name]).join(STORE.language === "zh" ? "、" : ", ");

function openDish(dish) {
  const choices = Object.fromEntries(dish.groups.map(group => [group.name, group.kind === "checkbox" ? [] : [group.choices[group.first][0]]]));
  Object.assign(state, {open: {dish: dish.id, choices, quantity: 1}, editing: -1});
  draw();
}

function closeDialog() {
  Object.assign(state, {open: null, editing: -1, info: false});
  draw();
}

function keepDish() {
  const same = state.bag.find((line, i) => i !== state.editing && line.dish === state.open.dish && JSON.stringify(line.choices) === JSON.stringify(state.open.choices));
  if (same) {
    same.quantity += state.open.quantity;
    if (state.editing >= 0) state.bag.splice(state.editing, 1);
  } else if (state.editing >= 0) state.bag[state.editing] = state.open;
  else state.bag.push(state.open);
  closeDialog();
}

function groupBox(group, g) {
  const {choices} = state.open;
  const choose = names => { choices[group.name] = names; draw(); };
  const names = group.choices.map(([name]) => name);
  const withExtra = ([name, price]) => price ? `${name} (${TEXT.extra(price)})` : name;
  return el("div", {className: "group"}, el("h3", {textContent: group.name}), group.kind === "select"
    ? dropdown({id: `group-${g}`, name: group.name, options: group.choices.map(choice => [choice[0], withExtra(choice)]), value: choices[group.name][0], onChange: name => choose([name])})
    : el("div", {className: "choices"}, group.choices.map(([name, price], i) => option({
      id: `group-${g}-${i}`, type: group.kind, group: `group-${g}`, label: name, extra: price ? TEXT.extra(price) : "", checked: choices[group.name].includes(name),
      onChange: on => choose(group.kind === "radio" ? [name] : names.filter(other => other === name ? on : choices[group.name].includes(other))),
    }))));
}

function dialog(title, ...content) {
  return el("div", {className: "overlay"}, el("section", {className: "dialog", role: "dialog", "aria-label": title},
    el("div", {className: "spread"}, el("h2", {textContent: title}), el("button", {className: "close", id: "close", textContent: "×", "aria-label": TEXT.close, onclick: closeDialog})),
    content));
}

function dishDialog() {
  const {open} = state;
  const dish = byId(open.dish);
  return dialog(dish.name, el("small", {textContent: dish.about}), dish.groups.map(groupBox), el("div", {className: "spread end"},
    stepper({id: "count", name: TEXT.quantity, value: open.quantity, min: 1, max: 20, onChange: quantity => { open.quantity = quantity; draw(); }}),
    el("button", {id: "keep", className: "primary", textContent: (state.editing >= 0 ? TEXT.update : TEXT.add)(TEXT.money(priceOf(open))), onclick: keepDish})));
}

const infoDialog = () => dialog(STORE.name, el("p", {textContent: STORE.about}), el("h3", {textContent: TEXT.hours}),
  el("div", {className: "hours"}, STORE.hours.flatMap(([days, hours]) => [el("span", {textContent: days}), el("span", {textContent: hours})])));

function amounts() {
  const subtotal = state.bag.reduce((sum, line) => sum + priceOf(line), 0);
  const rows = [[TEXT.subtotal, subtotal], [TEXT.fee, STORE.fee], ...(state.tip ? [[TEXT.tip, state.tip]] : [])];
  const total = rows.reduce((sum, [, amount]) => sum + amount, 0);
  const row = ([name, amount], className) => el("div", {className}, el("span", {textContent: name}), el("span", {textContent: TEXT.money(amount)}));
  return {total, table: el("div", {className: "stack"}, rows.map(one => row(one, "spread")), row([TEXT.total, total], "spread total"))};
}

function bagPanel() {
  return el("aside", {className: "panel", id: "bag"}, el("h2", {textContent: TEXT.bag}),
    state.bag.map((line, i) => el("div", {className: "item"},
      el("div", {className: "spread"}, el("b", {textContent: byId(line.dish).name}), el("span", {textContent: TEXT.money(priceOf(line))})),
      el("small", {textContent: summary(line)}),
      el("div", {className: "row"},
        stepper({id: `bag-${i}`, name: byId(line.dish).name, value: line.quantity, min: 1, max: 20, onChange: quantity => { line.quantity = quantity; draw(); }}),
        byId(line.dish).groups.length > 0 && el("button", {className: "link", id: `bag-${i}-edit`, textContent: TEXT.edit, onclick: () => {
          Object.assign(state, {open: structuredClone(line), editing: i});
          draw();
        }}),
        el("button", {className: "link", id: `bag-${i}-drop`, textContent: TEXT.drop, onclick: () => { state.bag.splice(i, 1); draw(); }})))),
    state.bag.length ? amounts().table : el("p", {textContent: TEXT.empty}),
    state.bag.length > 0 && el("button", {id: "review", className: "primary", style: "width: 100%; margin-top: 16px", textContent: TEXT.review, onclick: () => go("review")}));
}

const VIEWS = {
  menu: () => [el("div", {className: "order"},
    el("nav", {}, STORE.sections.map(([name], i) => el("button", {
      id: `nav-${i}`, textContent: name, onclick: () => window.scrollTo(0, find(`section-${i}`).getBoundingClientRect().top + window.scrollY - 16),
    }))),
    el("div", {}, STORE.sections.map(([name, dishes], i) => el("section", {id: `section-${i}`}, el("h2", {textContent: name}),
      el("div", {className: "dishes"}, dishes.map(dish => el("button", {className: "dish", id: `dish-${dish.id}`, onclick: () => openDish(dish)},
        el("span", {}, el("b", {textContent: dish.name}), el("small", {textContent: dish.about}), el("span", {textContent: TEXT.money(dish.price)})),
        picture(dish.shape, dish.tint))))))),
    bagPanel())],

  review() {
    const {total, table} = amounts();
    return [el("button", {className: "link", id: "back", textContent: TEXT.back, onclick: () => go("menu")}), el("h1", {textContent: TEXT.title}),
      el("div", {className: "two"}, el("div", {className: "stack"},
        el("section", {className: "panel"}, el("h2", {textContent: TEXT.drop_off}), el("p", {textContent: TEXT.address(STORE.address)}),
          TEXT.drops.map(([key, name]) => option({id: `drop-${key}`, type: "radio", group: "drop", label: name, checked: state.drop === key, onChange: () => { state.drop = key; draw(); }})),
          el("label", {htmlFor: "note", textContent: TEXT.note, style: "display: block; margin-top: 10px"}),
          el("input", {type: "text", id: "note", autocomplete: "off", value: state.note, oninput: event => { state.note = event.target.value; }})),
        el("section", {className: "panel"}, el("h2", {textContent: TEXT.when}), dropdown({id: "when", name: TEXT.when, options: TEXT.times, value: state.when, onChange: when => { state.when = when; draw(); }})),
        el("section", {className: "panel tips"}, el("h2", {textContent: TEXT.tipTitle}), el("div", {className: "row"}, STORE.tips.map(tip => el("button", {
          id: `tip-${tip}`, className: tip === state.tip ? "chosen" : "", "aria-pressed": tip === state.tip, textContent: tip ? TEXT.extra(tip).slice(1) : TEXT.noTip,
          onclick: () => { state.tip = tip; draw(); },
        }))))),
      el("aside", {className: "panel stack"}, el("h2", {textContent: STORE.name}), state.bag.map(line => el("div", {},
        el("div", {className: "spread"}, el("span", {textContent: `${line.quantity} × ${byId(line.dish).name}`}), el("span", {textContent: TEXT.money(priceOf(line))})),
        el("small", {textContent: summary(line)}))), table,
      el("p", {}, el("small", {textContent: TEXT.card})),
      el("button", {id: "pay", className: "primary", style: "width: 100%", textContent: TEXT.pay(TEXT.money(total)), onclick: () => {
        const {bag, drop, when, tip, note} = state;
        state.orders.push({bag, drop, when, tip, note});
        Object.assign(state, {bag: []});
        go("done");
      }})))];
  },

  done: () => [el("section", {className: "panel"}, el("h1", {className: "good", textContent: TEXT.thanks}))],
};

function draw() {
  show(find("main"), VIEWS[state.view]());
  show(find("layer"), state.open ? dishDialog() : state.info && infoDialog());
  document.body.classList.toggle("locked", Boolean(state.open || state.info));
}

function go(view) {
  state.view = view;
  draw();
  window.scrollTo(0, 0);
}

document.documentElement.lang = STORE.language === "zh" ? "zh-CN" : "en";
document.title = STORE.name;
find("store").append(el("h1", {textContent: STORE.name}), el("div", {className: "row"}, el("span", {textContent: STORE.line}),
  el("button", {className: "link", id: "info", textContent: `${TEXT.info} ›`, onclick: () => { state.info = true; draw(); }})));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && (state.open || state.info)) closeDialog();
});
draw();
