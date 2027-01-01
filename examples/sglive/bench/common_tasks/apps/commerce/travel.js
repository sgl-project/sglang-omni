"use strict";

const QUERY = new URLSearchParams(location.search);
const LANGUAGE = QUERY.get("lang") === "zh" ? "zh" : "en";
const TEXT = {
  en: {
    brand: "Wayfinch Flights", slogan: "Fares include taxes and one carry-on bag", round: "Round trip", oneWay: "One way",
    from: "From", to: "To", cityHint: "City or airport", dates: "Dates", date: "Date", pickDates: "Choose dates", passengers: "Passengers",
    kinds: {adults: ["Adults", "12 and older"], children: ["Children", "2 to 11"], infants: ["Infants", "under 2"]},
    count: ({adults, children, infants}) => [[adults, "adult", "adults"], [children, "child", "children"], [infants, "infant", "infants"]]
      .filter(([n]) => n).map(([n, one, many]) => `${n} ${n === 1 ? one : many}`).join(", "),
    done: "Done", search: "Search flights", noCity: "Pick a city from the list for From and To.", noDate: "Choose your dates.",
    months: ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"],
    month: (year, name) => `${name} ${year}`, week: ["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"],
    day: (week, month, day) => `${["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][week]}, ${month.slice(0, 3)} ${day}`,
    perks: [["Free changes for 24 hours", "Plans move. Change your flight at no cost on the day you book."],
      ["Seats at no extra charge", "Pick seats together while you book, or later."], ["Help day and night", "Call or write to us at help@example.com."]],
    stops: ["Nonstop", "1 stop", "2 stops"], stopsTitle: "Stops", airline: "Airlines", sort: "Sort by",
    sorts: [["best", "Recommended"], ["cheap", "Cheapest first"], ["fast", "Fastest first"]],
    found: n => `${n} flight${n === 1 ? "" : "s"}`, empty: "No flights match these filters.", out: "Out", back: "Return",
    time: minutes => `${Math.floor(minutes / 60)} h ${minutes % 60} min`, each: "per person", select: "Select", money: amount => `$${amount}`,
    seatsTitle: "Choose seats", seatsNote: "Seats on the way out", toResults: "← Back to flights",
    traveler: (kind, n) => `${{adults: "Adult", children: "Child", infants: "Infant"}[kind]} ${n}`, noSeat: "No seat yet",
    legend: ["Available", "Taken", "Selected"], seat: (name, free) => `Seat ${name}, ${free ? "available" : "taken"}`,
    next: "Continue", skip: "You can also choose seats later.", review: "Review your trip", pay: amount => `Pay ${amount}`,
    toSeats: "← Back to seats", booked: "Your trip is booked.",
    change: "Change seat", trip: "Denver to Austin, Thu, May 6, 9:20 AM", code: "Booking ZK4P2M", passenger: "Robin Hale",
    current: seat => `Current seat: ${seat}`, fresh: seat => `New seat: ${seat}`, save: "Save seat", saved: seat => `Saved. You are now in seat ${seat}.`,
  },
  zh: {
    brand: "远山机票", slogan: "票价已含税费和一件随身行李", round: "往返", oneWay: "单程",
    from: "出发地", to: "目的地", cityHint: "城市或机场代码", dates: "日期", date: "日期", pickDates: "选择日期", passengers: "乘客",
    kinds: {adults: ["成人", "12 岁及以上"], children: ["儿童", "2 到 11 岁"], infants: ["婴儿", "2 岁以下"]},
    count: ({adults, children, infants}) => [[adults, "成人"], [children, "儿童"], [infants, "婴儿"]].filter(([n]) => n).map(([n, name]) => `${n} ${name}`).join("，"),
    done: "完成", search: "搜索航班", noCity: "请从列表里选择出发地和目的地。", noDate: "请选择日期。",
    months: Array.from({length: 12}, (_, i) => `${i + 1}月`), month: (year, name) => `${year}年${name}`, week: ["日", "一", "二", "三", "四", "五", "六"],
    day: (week, month, day) => `${month}${day}日 周${"日一二三四五六"[week]}`,
    perks: [["24 小时内免费改签", "预订当天改航班不收手续费。"], ["选座不加价", "预订时就能选到相邻座位，也可以之后再选。"], ["全天客服", "有问题请写信到 help@example.com。"]],
    stops: ["直飞", "中转 1 次", "中转 2 次"], stopsTitle: "中转", airline: "航空公司", sort: "排序",
    sorts: [["best", "推荐"], ["cheap", "价格从低到高"], ["fast", "用时最短"]],
    found: n => `共 ${n} 个航班`, empty: "没有符合筛选条件的航班。", out: "去程", back: "返程",
    time: minutes => `${Math.floor(minutes / 60)}小时${minutes % 60}分`, each: "每人", select: "选择", money: amount => `¥${amount}`,
    seatsTitle: "选择座位", seatsNote: "去程座位", toResults: "← 返回航班列表",
    traveler: (kind, n) => `${{adults: "成人", children: "儿童", infants: "婴儿"}[kind]} ${n}`, noSeat: "未选座",
    legend: ["可选", "已占", "已选"], seat: (name, free) => `座位 ${name}，${free ? "可选" : "已占"}`,
    next: "继续", skip: "也可以之后再选座。", review: "核对行程", pay: amount => `支付 ${amount}`,
    toSeats: "← 返回选座", booked: "预订成功。",
    change: "更换座位", trip: "贵阳到厦门，5月6日 周四 09:20", code: "订单 ZK4P2M", passenger: "何若宁",
    current: seat => `当前座位：${seat}`, fresh: seat => `新座位：${seat}`, save: "保存座位", saved: seat => `已保存，您的座位是 ${seat}。`,
  },
}[LANGUAGE];
const YEAR = 2027;
const COLORS = ["#2457c5", "#b4533c", "#2d7d5a", "#7c4fb0"];
const AIRLINES = [...new Set(FLIGHTS[LANGUAGE].map(one => one.airline))].sort();

const state = {
  view: QUERY.get("view") === "seat" ? "change" : "search",
  form: {trip: "round", from: null, to: null, depart: null, back: null, adults: 1, children: 0, infants: 0},
  open: "", marked: 0, month: 4, problem: "",
  searched: null, stops: [], airlines: [], sort: "best",
  chosen: null, seats: [], traveler: 0, booked: [],
  seat: "19E", newSeat: "", saved: false,
};

function appState() {
  const {open, marked, month, problem, ...rest} = state;
  return {...rest, typed: {from: find("from").value, to: find("to").value}};
}

const label = city => `${city[0]} (${city[1]})`;
const dayName = date => TEXT.day(new Date(YEAR, date[0] - 1, date[1]).getDay(), TEXT.months[date[0] - 1], date[1]);
const order = date => date[0] * 100 + date[1];

function matching(text) {
  const typed = text.trim().toLowerCase();
  if (!typed) return [];
  return CITIES[LANGUAGE].filter(([name, code, , spelled = ""]) => {
    const names = [name.toLowerCase(), code.toLowerCase(), spelled].filter(Boolean);
    return names.some(one => one.startsWith(typed) || (typed.startsWith(one) && one.length > 1 && one !== code.toLowerCase()));
  });
}

function cityField(which) {
  const input = el("input", {type: "text", id: which, placeholder: TEXT.cityHint, autocomplete: "off", "aria-label": TEXT[which]});
  input.oninput = () => {
    Object.assign(state, {open: which, marked: 0});
    state.form[which] = null;
    drawPopovers();
  };
  input.onkeydown = event => {
    const found = state.open === which ? matching(input.value) : [];
    if (event.key === "Enter" && found.length) pickCity(which, found[state.marked]);
    else if (event.key.startsWith("Arrow") && found.length > 1 && /Up|Down/.test(event.key)) {
      event.preventDefault();
      state.marked = (state.marked + (event.key === "ArrowDown" ? 1 : found.length - 1)) % found.length;
      drawPopovers();
    }
  };
  input.onfocus = () => {
    Object.assign(state, {open: state.form[which] ? "" : which, marked: 0});
    drawPopovers();
  };
  return el("div", {className: "field"}, el("span", {textContent: TEXT[which]}), input, el("div", {id: `${which}-list`}));
}

function pickCity(which, city) {
  state.form[which] = city[1];
  find(which).value = label(city);
  state.open = "";
  drawPopovers();
}

function cityList(which) {
  const found = matching(find(which).value);
  return found.length > 0 && el("div", {className: "popover cities", role: "listbox"}, found.map((city, i) => el("button", {
    type: "button", id: `${which}-${city[1]}`, role: "option", className: i === state.marked ? "marked" : "",
    onclick: () => pickCity(which, city),
  }, el("span", {textContent: `${city[0]}, ${city[2]}`}), el("small", {textContent: city[1]}))));
}

function pickDay(date) {
  const {form} = state;
  if (form.trip === "one") Object.assign(form, {depart: date, back: null});
  else if (!form.depart || form.back || order(date) < order(form.depart)) Object.assign(form, {depart: date, back: null});
  else form.back = date;
  if (form.trip === "one" || form.back) state.open = "";
  drawPlanner();
}

function month(number) {
  const {depart, back} = state.form;
  const lead = new Date(YEAR, number - 1, 1).getDay();
  const days = new Date(YEAR, number, 0).getDate();
  return el("div", {className: "month"}, el("h3", {textContent: TEXT.month(YEAR, TEXT.months[number - 1])}), el("div", {className: "days"},
    TEXT.week.map(name => el("span", {textContent: name})),
    Array.from({length: lead}, () => el("span")),
    Array.from({length: days}, (_, i) => {
      const date = [number, i + 1], at = order(date);
      const edge = [depart, back].some(one => one && order(one) === at);
      const between = depart && back && at > order(depart) && at < order(back);
      return el("button", {
        type: "button", id: `day-${number}-${i + 1}`, textContent: i + 1, className: edge ? "edge" : between ? "between" : "",
        "aria-label": dayName(date), onclick: () => pickDay(date),
      });
    })));
}

function calendar() {
  const turn = (sign, by, side, blocked) => el("button", {
    type: "button", className: "turn", id: `month-${by}`, textContent: sign, style: `${side}: 16px`, disabled: blocked, onclick: () => { state.month += by; drawPopovers(); },
  });
  return el("div", {className: "popover calendar"}, turn("‹", -1, "left", state.month <= 3), turn("›", 1, "right", state.month >= 11),
    el("div", {className: "months"}, month(state.month), month(state.month + 1)));
}

function passengers() {
  const limits = {adults: [1, 6], children: [0, 4], infants: [0, 2]};
  return el("div", {className: "popover passengers"}, Object.entries(TEXT.kinds).map(([kind, [name, ages]]) => el("div", {className: "spread"},
    el("div", {}, el("div", {textContent: name}), el("small", {textContent: ages})),
    stepper({
      id: kind, name, value: state.form[kind], min: limits[kind][0], max: limits[kind][1],
      onChange: count => { state.form[kind] = count; drawPlanner(); },
    }))), el("button", {type: "button", id: "passengers-done", className: "primary", textContent: TEXT.done, onclick: () => { state.open = ""; drawPopovers(); }}));
}

function drawPopovers() {
  show(find("from-list"), state.open === "from" && cityList("from"));
  show(find("to-list"), state.open === "to" && cityList("to"));
  show(find("dates-list"), state.open === "dates" && calendar());
  show(find("people-list"), state.open === "people" && passengers());
}

function buildPlanner() {
  const toggle = name => () => { state.open = state.open === name ? "" : name; drawPopovers(); };
  const field = (id, title) => el("div", {className: "field"}, el("span", {id: `${id}-title`, textContent: title}),
    el("button", {type: "button", id, onclick: toggle(id)}), el("div", {id: `${id}-list`}));
  const trip = kind => option({
    id: `trip-${kind}`, type: "radio", group: "trip", label: kind === "one" ? TEXT.oneWay : TEXT.round, checked: state.form.trip === kind,
    onChange: () => { state.form.trip = kind; if (kind === "one") state.form.back = null; drawPlanner(); },
  });
  find("planner").append(el("div", {className: "row"}, trip("round"), trip("one")),
    el("div", {className: "fields"}, cityField("from"), cityField("to"), field("dates", TEXT.dates), field("people", TEXT.passengers),
      el("button", {type: "button", id: "search", className: "primary", textContent: TEXT.search, onclick: search})),
    el("p", {id: "problem", className: "problem", hidden: true}));
}

function drawPlanner() {
  const {trip, depart, back} = state.form;
  find("dates-title").textContent = trip === "one" ? TEXT.date : TEXT.dates;
  find("dates").textContent = depart ? [depart, ...(trip === "round" ? [back] : [])].map(date => date ? dayName(date) : "…").join(" – ") : TEXT.pickDates;
  find("people").textContent = TEXT.count(state.form);
  find("problem").textContent = state.problem;
  find("problem").hidden = !state.problem;
  drawPopovers();
}

function search() {
  const {form} = state;
  state.open = "";
  state.problem = !form.from || !form.to ? TEXT.noCity : !form.depart || (form.trip === "round" && !form.back) ? TEXT.noDate : "";
  if (!state.problem) Object.assign(state, {searched: {...form}, view: "results"});
  drawPlanner();
  draw();
}

const isRound = () => state.searched.trip === "round";
const legs = one => isRound() ? [one.out, one.back] : [one.out];
const stopsOf = one => Math.max(...legs(one).map(part => part.stops));
const minutesOf = one => legs(one).reduce((sum, part) => sum + part.minutes, 0);
// Note (Jiaxin Deng): fares differ from day to day, so a list for another date is visibly another list.
const priceOf = one => (isRound() ? one.round : one.single) + state.searched.depart[1] % 7;
const travelers = () => Object.keys(TEXT.kinds).flatMap(kind => Array.from({length: state.searched[kind]}, (_, i) => TEXT.traveler(kind, i + 1)));

function flights() {
  const {stops, airlines, sort} = state;
  const found = FLIGHTS[LANGUAGE].filter(one => (!stops.length || stops.includes(stopsOf(one))) && (!airlines.length || airlines.includes(one.airline)));
  const by = {cheap: priceOf, fast: minutesOf}[sort];
  return by ? found.sort((a, b) => by(a) - by(b)) : found;
}

function searchedLine() {
  const {from, to, depart, back} = state.searched;
  const name = code => CITIES[LANGUAGE].find(city => city[1] === code)[0];
  return [`${name(from)} → ${name(to)}`, [depart, back].filter(Boolean).map(dayName).join(" – "), TEXT.count(state.searched)].join(" · ");
}

function flightCard(one, withButton) {
  return el("article", {className: "panel flight", id: `flight-${one.id}`},
    el("div", {className: "airline"}, el("i", {textContent: one.airline[0], style: `background: ${COLORS[AIRLINES.indexOf(one.airline)]}`}),
      el("div", {}, el("b", {textContent: one.airline}), el("div", {}, el("small", {textContent: one.id})))),
    el("div", {}, legs(one).map((part, i) => el("div", {className: "leg"}, el("small", {textContent: i ? TEXT.back : TEXT.out}),
      el("b", {textContent: `${part.departs} – ${part.arrives}`}), el("span", {textContent: TEXT.stops[part.stops]}), el("small", {textContent: TEXT.time(part.minutes)})))),
    el("div", {className: "fare"}, el("b", {textContent: TEXT.money(priceOf(one))}), el("small", {textContent: TEXT.each}),
      withButton && el("div", {}, el("button", {id: `select-${one.id}`, className: "primary", textContent: TEXT.select, onclick: () => {
        go("seats", {chosen: {flight: one.id, ...state.searched}, seats: travelers().map(() => ""), traveler: 0});
      }}))));
}

function seatMap(mine, pick) {
  const seat = name => el("button", {
    type: "button", id: `seat-${name}`, disabled: TAKEN.includes(name), textContent: mine.includes(name) ? "✓" : "",
    className: TAKEN.includes(name) ? "taken" : mine.includes(name) ? "mine" : "", "aria-label": TEXT.seat(name, !TAKEN.includes(name)), onclick: () => pick(name),
  });
  const across = (cell, middle) => [...COLUMNS.slice(0, 3).map(cell), middle, ...COLUMNS.slice(3).map(cell)];
  const colors = ["#dbe7fd", "#d0d5dd", "#2457c5"];
  return el("section", {className: "panel"}, el("div", {className: "seats"},
    across(column => el("span", {textContent: column}), el("span")),
    ROWS.flatMap(row => across(column => seat(`${row}${column}`), el("span", {textContent: row})))),
  el("div", {className: "legend"}, TEXT.legend.map((name, i) => el("span", {}, el("i", {style: `background: ${colors[i]}`}), name))));
}

function pickSeat(name) {
  const {seats} = state;
  if (seats.includes(name)) seats[seats.indexOf(name)] = "";
  else seats[state.traveler] = name;
  const free = seats.indexOf("");
  if (free >= 0) state.traveler = free;
  draw();
}

const chosenFlight = () => FLIGHTS[LANGUAGE].find(one => one.id === state.chosen.flight);

const VIEWS = {
  search: () => [el("div", {className: "perks"}, TEXT.perks.map(([title, text]) => el("section", {className: "panel"}, el("h3", {textContent: title}), el("small", {textContent: text}))))],

  results() {
    const found = flights();
    const boxes = (name, all, labels, field) => el("section", {}, el("h3", {textContent: name}), all.map((value, i) => option({
      id: `${field}-${i}`, type: "checkbox", label: labels[i], checked: state[field].includes(value),
      onChange: on => { state[field] = all.filter(one => one === value ? on : state[field].includes(one)); draw(); },
    })));
    return [el("div", {className: "found"},
      el("aside", {className: "panel"}, boxes(TEXT.stopsTitle, [0, 1, 2], TEXT.stops, "stops"), boxes(TEXT.airline, AIRLINES, AIRLINES, "airlines")),
      el("section", {}, el("h2", {id: "searched", textContent: searchedLine()}),
        el("div", {className: "spread sorting", style: "margin-bottom: 12px"}, el("small", {textContent: TEXT.found(found.length)}),
          el("label", {className: "row", htmlFor: "sort"}, el("span", {textContent: TEXT.sort, style: "white-space: nowrap"}), dropdown({
            id: "sort", name: TEXT.sort, options: TEXT.sorts, value: state.sort, onChange: sort => { state.sort = sort; draw(); },
          }))),
        found.length ? found.map(one => flightCard(one, true)) : el("p", {textContent: TEXT.empty})))];
  },

  seats: () => [
    el("button", {className: "link", id: "back", textContent: TEXT.toResults, onclick: () => go("results", {chosen: null, seats: []})}),
    el("h1", {textContent: TEXT.seatsTitle}), el("div", {className: "cabin"}, seatMap(state.seats, pickSeat),
      el("aside", {className: "panel"}, el("h2", {textContent: TEXT.seatsNote}), el("p", {textContent: searchedLine()}),
        travelers().map((name, i) => el("button", {
          type: "button", id: `traveler-${i}`, className: `traveler${i === state.traveler ? " chosen" : ""}`, onclick: () => { state.traveler = i; draw(); },
        }, el("span", {textContent: name}), el("span", {textContent: state.seats[i] || TEXT.noSeat}))),
        el("p", {}, el("small", {textContent: TEXT.skip})),
        el("button", {id: "next", className: "primary", textContent: TEXT.next, onclick: () => go("review")}))),
  ],

  review: () => [
    el("button", {className: "link", id: "back", textContent: TEXT.toSeats, onclick: () => go("seats")}),
    el("h1", {textContent: TEXT.review}), el("h2", {textContent: searchedLine()}), flightCard(chosenFlight(), false),
    el("section", {className: "panel stack"},
      travelers().map((name, i) => el("div", {className: "spread"}, el("span", {textContent: name}), el("span", {textContent: state.seats[i] || TEXT.noSeat}))),
      el("button", {
        id: "pay", className: "primary", textContent: TEXT.pay(TEXT.money(priceOf(chosenFlight()) * travelers().length)),
        onclick: () => go("done", {booked: [...state.booked, {...state.chosen, seats: state.seats}]}),
      })),
  ],

  done: () => [el("section", {className: "panel"}, el("h1", {className: "good", textContent: TEXT.booked}))],

  change: () => [
    el("h1", {textContent: TEXT.change}), el("div", {className: "cabin"},
      seatMap([state.newSeat || state.seat], name => { Object.assign(state, {newSeat: name === state.seat ? "" : name, saved: false}); draw(); }),
      el("aside", {className: "panel stack"}, el("h2", {textContent: TEXT.trip}), el("p", {textContent: `${TEXT.code} · ${TEXT.passenger}`}),
        el("p", {textContent: TEXT.current(state.seat)}), state.newSeat && el("p", {}, el("b", {textContent: TEXT.fresh(state.newSeat)})),
        el("button", {id: "save", className: "primary", textContent: TEXT.save, disabled: !state.newSeat, onclick: () => {
          Object.assign(state, {seat: state.newSeat, newSeat: "", saved: true});
          draw();
        }}), state.saved && el("p", {className: "good", textContent: TEXT.saved(state.seat)}))),
  ],
};

function draw() {
  find("planner").hidden = !["search", "results"].includes(state.view);
  show(find("view"), VIEWS[state.view]());
}

function go(view, changes = {}) {
  Object.assign(state, changes, {view});
  draw();
  window.scrollTo(0, 0);
}

document.documentElement.lang = LANGUAGE === "zh" ? "zh-CN" : "en";
document.title = find("brand").textContent = TEXT.brand;
find("slogan").textContent = TEXT.slogan;
document.addEventListener("mousedown", event => {
  if (state.open && !event.target.closest(".popover") && !event.target.closest(".field")) {
    state.open = "";
    drawPopovers();
  }
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && state.open) {
    state.open = "";
    drawPopovers();
  }
});
buildPlanner();
drawPlanner();
draw();
