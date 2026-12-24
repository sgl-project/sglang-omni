const FIRST = 8 * 60, LAST = 18 * 60, STEP = 30, STEP_PX = 30, TODAY = 1;
const TIMES = Array.from({length: (LAST - FIRST) / STEP + 1}, (_, i) => FIRST + i * STEP);
const EVENT_COLORS = ["#1f7a68", "#b25a2b", "#7a4fb5", "#2f6fb0", "#a63d62"];

const calendars = Object.keys(EVENTS);
const state = {
  shown: [ME.email], open: null, dialog: null, asking: false,
  events: calendars.flatMap(calendar => EVENTS[calendar].map(([id, title, day, start, end, place = "", guests = {}]) => ({
    id, calendar, title, day, start: start * 60, end: end * 60, place, reminder: 10,
    guests: Object.entries(guests).map(([address, answer]) => ({email: `${address}@example.com`, answer})),
  }))),
};
// Note (Jiaxin Deng): the click that ends a drag must not open what lies under the pointer.
let dropped = false;
// Note (Jiaxin Deng): never reuse the id of a deleted event, or changes() shows one of two new events.
let created = 0;

const START = structuredClone(state.events);

function appState() {
  return {changes: changes(START, state.events), shown: state.shown, open: state.open, dialog: state.dialog && state.dialog.read(), asking: state.asking};
}

function clock(minutes) {
  const hour = Math.floor(minutes / 60), rest = String(minutes % 60).padStart(2, "0");
  return LANG === "zh" ? `${hour}:${rest}` : `${(hour + 11) % 12 + 1}:${rest} ${hour < 12 ? "AM" : "PM"}`;
}

/** From when to when; two times of one half of the day name it once. */
function span(event) {
  const [start, end] = [clock(event.start), clock(event.end)];
  return `${start.slice(-2) === end.slice(-2) ? start.replace(/ [AP]M/, "") : start} – ${end}`;
}

/** Events that overlap stand side by side: each gets a lane, and the number of lanes of its group. */
function lanes(events) {
  const places = new Map();
  let group = [], ends = [];
  for (const event of [...events].sort((a, b) => a.start - b.start || b.end - a.end)) {
    if (ends.every(end => end <= event.start)) { group = []; ends = []; }
    let lane = ends.findIndex(end => end <= event.start);
    if (lane < 0) lane = ends.length;
    ends[lane] = event.end;
    group.push(event);
    places.set(event, {lane});
    for (const one of group) places.get(one).count = ends.length;
  }
  return places;
}

function drawEvent(event, {lane, count}) {
  const block = make("div", {className: "event", role: "button", tabIndex: 0},
    make("b", {textContent: event.title}), make("span", {textContent: span(event), hidden: event.end - event.start < 60}));
  Object.assign(block.style, {
    top: `${(event.start - FIRST) / STEP * STEP_PX}px`, height: `${(event.end - event.start) / STEP * STEP_PX}px`,
    left: `${lane / count * 100}%`, width: `calc(${100 / count}% - 4px)`, background: EVENT_COLORS[calendars.indexOf(event.calendar)],
  });
  block.onclick = () => { state.open = event.id; drawDialogs(); };
  block.onkeydown = pressed => { if (pressed.key === "Enter") block.onclick(); };
  if (event.calendar === ME.email) block.onpointerdown = down => {
    const shift = move => [move.clientX - down.clientX, move.clientY - down.clientY];
    let moving = false;
    block.setPointerCapture(down.pointerId);
    block.onpointermove = move => {
      moving ||= Math.hypot(...shift(move)) > 5;
      if (!moving) return;
      block.classList.add("dragged");
      block.style.transform = `translate(${shift(move).map(distance => `${distance}px`).join(",")})`;
    };
    block.onpointerup = up => {
      block.onpointermove = block.onpointerup = null;
      if (moving) drop(event, up.clientX, shift(up)[1]);
    };
  };
  return block;
}

/** Moves an event to the day under the pointer, and by as many half hours as it was moved up or down. */
function drop(event, x, dy) {
  dropped = true;
  const columns = [...document.querySelectorAll(".column")].map(column => column.getBoundingClientRect());
  const day = columns.findIndex(column => x >= column.left && x < column.right);
  const length = event.end - event.start;
  const start = Math.min(Math.max(event.start + Math.round(dy / STEP_PX) * STEP, FIRST), LAST - length);
  if (day >= 0 && (day !== event.day || start !== event.start)) {
    Object.assign(event, {day, start, end: start + length});
    toast(TEXT.moved(event.title, `${TEXT.longDays[day]} ${clock(start)}`));
  }
  draw();
}

function draw() {
  const box = calendar => {
    const input = make("input", {type: "checkbox", checked: state.shown.includes(calendar)});
    input.style.accentColor = EVENT_COLORS[calendars.indexOf(calendar)];
    input.onchange = () => {
      state.shown = calendars.filter(one => one === calendar ? input.checked : state.shown.includes(one));
      draw();
    };
    return make("label", {}, input, calendar === ME.email ? TEXT.mine : nameOf(calendar));
  };
  find("nav").replaceChildren(button(TEXT.create, () => openDialog({day: TODAY, start: 9 * 60, end: 10 * 60}), {className: "primary"}),
    box(ME.email), make("h2", {textContent: TEXT.others}), ...calendars.slice(1).map(box));
  find("days").replaceChildren(make("span"), ...TEXT.days.map((day, i) => make("div", {className: i === TODAY ? "today" : ""}, day, make("b", {textContent: 8 + i}))));
  find("grid").replaceChildren(
    make("div", {id: "hours"}, ...TIMES.slice(0, -1).filter(time => time % 60 === 0).map(time => make("div", {textContent: clock(time).replace(":00 ", " ")}))),
    ...TEXT.days.map((_, day) => {
      const column = make("div", {className: `column${day === TODAY ? " today" : ""}`}, ...TIMES.slice(0, -1).map(start => {
        const slot = make("div", {className: "slot", onclick: () => openDialog({day, start, end: Math.min(start + 60, LAST)})});
        slot.dataset.slot = `${day} ${start / 60}`;
        return slot;
      }));
      const places = lanes(state.events.filter(event => event.day === day && state.shown.includes(event.calendar)));
      column.append(...[...places].map(([event, place]) => drawEvent(event, place)));
      return column;
    }));
}

function field(name, input) {
  return make("div", {className: "field"}, make("span", {textContent: name}), input);
}

/** The window to fill in an event; one without an id is new. */
function openDialog(event) {
  const title = make("input", {type: "text", ariaLabel: TEXT.name, value: event.title || "", autocomplete: "off"});
  const place = make("input", {type: "text", ariaLabel: TEXT.place, value: event.place || "", autocomplete: "off"});
  const day = make("select", {ariaLabel: TEXT.day}, ...TEXT.longDays.map((name, i) => new Option(name, i)));
  const start = make("select", {ariaLabel: TEXT.start}, ...TIMES.slice(0, -1).map(time => new Option(clock(time), time)));
  const end = make("select", {ariaLabel: TEXT.end});
  const reminder = make("select", {ariaLabel: TEXT.reminder}, ...Object.entries(TEXT.reminders).map(([minutes, name]) => new Option(name, minutes)));
  const answers = new Map((event.guests || []).map(guest => [guest.email, guest.answer]));
  const guests = peoplePicker(TEXT.guests, [...answers.keys()]);
  const uninvited = () => guests.chosen().filter(email => !answers.get(email));
  const error = make("p", {className: "error", hidden: true});
  const drawEnds = chosen => {
    end.replaceChildren(...TIMES.filter(time => time > +start.value).map(time => new Option(clock(time), time)));
    end.value = Math.min(chosen, LAST);
  };
  let length = event.end - event.start;
  day.value = event.day;
  start.value = event.start;
  reminder.value = event.reminder ?? 10;
  drawEnds(event.end);
  start.onchange = () => drawEnds(+start.value + length);
  end.onchange = () => { length = end.value - start.value; };
  const read = () => ({
    id: event.id || null, title: title.value, day: +day.value, start: +start.value, end: +end.value, place: place.value,
    reminder: +reminder.value, guests: guests.chosen(), loose: guests.loose(),
  });
  const close = () => { Object.assign(state, {dialog: null, asking: false}); drawDialogs(); };
  const complain = text => { error.textContent = text; error.hidden = false; };
  const store = invite => {
    const {loose, ...entry} = read();
    entry.guests = entry.guests.map(email => ({email, answer: answers.get(email) || (invite ? "open" : null)}));
    if (event.id) Object.assign(state.events.find(one => one.id === event.id), entry);
    else state.events.push({...entry, calendar: ME.email, id: `new${++created}`});
    close();
    draw();
    toast(TEXT.saved(entry.title));
  };
  const save = () => {
    const entry = read();
    if (!entry.title.trim()) return complain(TEXT.noTitle);
    if (entry.loose) return complain(TEXT.loose(entry.loose));
    if (!uninvited().length) return store(false);
    state.asking = true;
    drawDialogs();
  };
  state.dialog = {
    read, store, uninvited,
    node: make("div", {className: "dialog", role: "dialog"}, make("h2", {textContent: event.id ? TEXT.editing : TEXT.create}),
      field(TEXT.name, title), field(TEXT.day, day),
      field(TEXT.start, make("div", {className: "times"}, start, make("span", {className: "muted", textContent: TEXT.end}), end)),
      field(TEXT.place, place), field(TEXT.guests, guests.root), field(TEXT.reminder, reminder), error,
      make("div", {className: "buttons"}, button(TEXT.cancel, close), button(TEXT.save, save, {className: "primary"}))),
  };
  state.open = null;
  drawDialogs();
  title.focus();
}

function drawDetails(event) {
  const close = () => { state.open = null; drawDialogs(); };
  const own = [
    button(TEXT.remove, () => { state.events.splice(state.events.indexOf(event), 1); close(); draw(); }),
    button(TEXT.edit, () => openDialog(event)),
  ];
  return make("div", {className: "dialog", role: "dialog"}, make("h2", {textContent: event.title}),
    make("p", {textContent: `${TEXT.longDays[event.day]}, ${span(event)}`}),
    ...(event.place ? [make("p", {textContent: `${TEXT.place}: ${event.place}`})] : []),
    ...(event.calendar === ME.email ? [make("p", {textContent: `${TEXT.reminder}: ${TEXT.reminders[event.reminder]}`})] : []),
    ...(event.guests.length ? [make("p", {className: "muted", textContent: `${TEXT.guests} (${event.guests.length})`})] : []),
    ...event.guests.map(guest => make("div", {className: "guest"}, avatar(nameOf(guest.email)), make("span", {className: "grow", textContent: nameOf(guest.email)}),
      make("span", {className: "muted", textContent: TEXT.answers[guest.answer] || TEXT.notInvited}))),
    make("div", {className: "buttons"}, ...(event.calendar === ME.email ? own : []), button(TEXT.close, close, {className: "primary"})));
}

function drawDialogs() {
  const shade = node => make("div", {className: "shade"}, node);
  const layers = [];
  if (state.open) layers.push(shade(drawDetails(state.events.find(event => event.id === state.open))));
  if (state.dialog) layers.push(shade(state.dialog.node));
  if (state.asking) layers.push(shade(make("div", {className: "dialog small", role: "dialog"},
    make("h2", {textContent: TEXT.ask(state.dialog.uninvited().map(nameOf))}), make("p", {textContent: TEXT.askMore}),
    make("div", {className: "buttons"}, button(TEXT.back, () => { state.asking = false; drawDialogs(); }),
      button(TEXT.quiet, () => state.dialog.store(false)), button(TEXT.invite, () => state.dialog.store(true), {className: "primary"})))));
  find("dialogs").replaceChildren(...layers);
}

document.addEventListener("pointerdown", () => { dropped = false; }, true);
document.addEventListener("click", event => { if (dropped) event.stopPropagation(); dropped = false; }, true);
document.title = find("brand").textContent = TEXT.title;
find("week").textContent = TEXT.week;
find("me").replaceWith(avatar(ME.name));
draw();
