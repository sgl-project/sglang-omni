const TEXT = {
  en: {
    choose: "Choose one", day: "Pick a date", optional: "(optional)", previous: "Previous month", next: "Next month", week: ["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"],
    month: (year, month) => `${MONTHS[month - 1]} ${year}`, date: (year, month, day) => `${MONTHS[month - 1]} ${day}, ${year}`,
    trouble: n => (n === 1 ? "One field needs your attention." : `${n} fields need your attention.`), missing: "This field is required.",
  },
  zh: {
    choose: "请选择", day: "选择日期", optional: "（选填）", previous: "上个月", next: "下个月", week: ["日", "一", "二", "三", "四", "五", "六"],
    month: (year, month) => `${year}年${month}月`, date: (year, month, day) => `${year}年${month}月${day}日`,
    trouble: n => `有 ${n} 处需要修改。`, missing: "此项必填。",
  },
};
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

const leave = {
  lang: "zh", app: "员工自助", title: "请假申请", about: "申请人：陈可，市场部", month: "2026-06", button: "提交申请", receipt: "已提交，单号 LV-2041",
  fields: [
    {key: "type", label: "请假类型", kind: "select", options: ["年假", "调休", "事假", "病假"], wide: true},
    {key: "start", label: "开始日期", kind: "date"},
    {key: "end", label: "结束日期", kind: "date", notBefore: "start", error: "结束日期不能早于开始日期。"},
    {key: "part", label: "时段", kind: "radio", options: ["全天", "仅上午", "仅下午"], wide: true},
    {key: "reason", label: "事由", kind: "textarea", wide: true},
    {key: "cover", label: "工作交接给", kind: "select", options: ["周林", "周宁", "郑宁", "何悦"]},
    {key: "extension", label: "分机号", kind: "text", rule: /^\d{4}$/, error: "请填写四位分机号。"},
    {key: "note", label: "备注", kind: "textarea", optional: true, wide: true},
  ],
};
const FORMS = {
  leave,
  draft: {...leave, values: {type: "事假", start: "2026-06-15", end: "2026-06-15", part: "全天", cover: "何悦", extension: "6215"}},
  visit: {
    lang: "en", app: "Homecare", title: "Your repair visit", about: "Dishwasher, visit number 7730", month: "2026-06", button: "Save changes", receipt: "Your changes are saved.",
    fields: [
      {key: "visit", label: "Visit date", kind: "date"},
      {key: "backup", label: "Backup date", kind: "date"},
      {key: "part", label: "Time of day", kind: "radio", options: ["Morning", "Afternoon", "Evening"], wide: true},
      {key: "street", label: "Street address", kind: "text"},
      {key: "phone", label: "Phone", kind: "text"},
      {key: "note", label: "Note for the technician", kind: "textarea", optional: true, wide: true},
    ],
    values: {visit: "2026-06-11", backup: "2026-06-25", part: "Morning", street: "18 Alder Court", phone: "503-555-0171", note: "Please ring the side door bell."},
  },
  workshop: {
    lang: "en", app: "Community Studio", title: "Pottery workshop registration", about: "Two hours at the wheel, clay and glaze included.", month: "2026-06", button: "Submit registration",
    receipt: "Registration received, number 3187.", tried: true,
    fields: [
      {key: "name", label: "Full name", kind: "text"},
      {key: "email", label: "Email", kind: "text", rule: /^\S+@\S+\.\S+$/, error: "Enter a complete email address."},
      {key: "phone", label: "Phone", kind: "text", rule: /^\D*(\d\D*){10}$/, error: "Enter all 10 digits."},
      {key: "zip", label: "ZIP code", kind: "text", rule: /^\d{5}$/, error: "Enter a 5-digit ZIP code."},
      {key: "way", label: "How will you join?", kind: "radio", options: ["In person", "Online"], error: "Choose one.", wide: true},
      {key: "date", label: "Workshop date", kind: "date", error: "Pick a date."},
      {key: "apron", label: "Apron size", kind: "select", options: ["Small", "Medium", "Large", "Extra large"], error: "Choose a size."},
      {key: "note", label: "Anything we should know?", kind: "textarea", optional: true, wide: true},
      {key: "news", label: "Email me about future workshops", kind: "tick", wide: true},
    ],
    values: {name: "Robin Hale", email: "robin@example.com", phone: "503-555-01", zip: "9720"},
  },
};
const FORM = FORMS[new URLSearchParams(location.search).get("form")];
const T = TEXT[FORM.lang];
const make = (tag, properties, ...children) => {
  const element = Object.assign(document.createElement(tag), properties);
  element.append(...children);
  return element;
};
const values = Object.fromEntries(FORM.fields.map(({key, kind}) => [key, FORM.values?.[key] ?? (kind === "tick" ? false : "")]));
const submitted = [];
let errors = {}, calendar = null;

// Read by the benchmark; nothing on the page shows it.
function appState() {
  return {values, submitted, errors: Object.keys(errors), calendar: calendar && {key: calendar.key, month: calendar.month}};
}

function mistakes() {
  const found = {};
  for (const field of FORM.fields) {
    const value = String(values[field.key]).trim();
    if (field.optional || field.kind === "tick") continue;
    if (!value) found[field.key] = field.error && !field.notBefore ? field.error : T.missing;
    else if ((field.rule && !field.rule.test(value)) || value < values[field.notBefore]) found[field.key] = field.error;
  }
  return found;
}

function showErrors() {
  const count = Object.keys(errors).length;
  document.getElementById("trouble").hidden = !count;
  document.getElementById("trouble").textContent = T.trouble(count);
  for (const {key} of FORM.fields) {
    const box = boxes[key];
    box.classList.toggle("bad", key in errors);
    box.querySelector(".error").textContent = errors[key] ?? "";
    box.querySelector(".error").hidden = !(key in errors);
  }
}

function set(key, value) {
  values[key] = value;
  document.getElementById("receipt").textContent = "";
  if (!(key in errors)) return;
  const now = mistakes();
  if (key in now) errors[key] = now[key];
  else delete errors[key];
  showErrors();
}

const dayText = value => T.date(...value.split("-").map(Number));
function showDay(key) {
  const button = boxes[key].querySelector(".date");
  button.textContent = values[key] ? dayText(values[key]) : T.day;
  button.classList.toggle("blank", !values[key]);
}

function closeCalendar() {
  calendar?.element.remove();
  calendar = null;
}

function openCalendar(field, month) {
  closeCalendar();
  month ??= (values[field.key] || values[field.notBefore] || FORM.month).slice(0, 7);
  const [year, number] = month.split("-").map(Number);
  const pad = n => String(n).padStart(2, "0");
  const turn = step => () => {
    const other = new Date(year, number - 1 + step, 1);
    openCalendar(field, `${other.getFullYear()}-${pad(other.getMonth() + 1)}`);
  };
  const arrow = (text, name, step) => {
    const button = make("button", {type: "button", textContent: text, onclick: turn(step)});
    button.setAttribute("aria-label", name);
    return button;
  };
  const days = Array.from({length: new Date(year, number, 0).getDate()}, (_, i) => {
    const value = `${month}-${pad(i + 1)}`;
    const button = make("button", {type: "button", textContent: i + 1, onclick: () => {
      set(field.key, value);
      showDay(field.key);
      closeCalendar();
    }});
    button.setAttribute("aria-pressed", value === values[field.key]);
    return button;
  });
  days[0].style.gridColumnStart = new Date(year, number - 1, 1).getDay() + 1;
  const element = make("div", {className: "calendar pop"},
    make("div", {className: "month"}, arrow("‹", T.previous, -1), make("span", {textContent: T.month(year, number)}), arrow("›", T.next, 1)),
    make("div", {className: "days"}, ...T.week.map(day => make("span", {textContent: day})), ...days));
  boxes[field.key].append(element);
  element.classList.toggle("above", element.getBoundingClientRect().bottom > innerHeight);
  calendar = {key: field.key, month, element};
}

function control(field) {
  const {key, kind} = field, value = values[key];
  const typed = event => set(key, event.target.value);
  if (kind === "select") {
    const select = make("select", {id: key, onchange: typed}, new Option(T.choose, ""), ...field.options.map(option => new Option(option, option)));
    select.value = value;
    return select;
  } else if (kind === "radio") {
    return make("div", {className: "choices"}, ...field.options.map(option =>
      make("label", {}, make("input", {type: "radio", name: key, value: option, checked: option === value, onchange: typed}), option)));
  } else if (kind === "date") {
    return make("button", {type: "button", id: key, className: "date", onclick: () => (calendar?.key === key ? closeCalendar() : openCalendar(field))});
  } else if (kind === "tick") {
    return make("label", {className: "tick"}, make("input", {type: "checkbox", id: key, onchange: event => set(key, event.target.checked)}), field.label);
  } else {
    return make(kind === "textarea" ? "textarea" : "input", {id: key, value, spellcheck: false, oninput: typed});
  }
}

const boxes = Object.fromEntries(FORM.fields.map(field => {
  const box = make("div", {className: field.wide ? "field wide" : "field"});
  if (field.kind !== "tick") {
    const label = make(field.kind === "radio" ? "span" : "label", {className: "label"}, field.label, " ", make("i", {textContent: field.optional ? T.optional : ""}));
    if (field.kind !== "radio") label.htmlFor = field.key;
    box.append(label);
  }
  box.append(control(field), make("p", {className: "error", hidden: true}));
  return [field.key, box];
}));

document.querySelector("form").onsubmit = event => {
  event.preventDefault();
  closeCalendar();
  errors = mistakes();
  showErrors();
  const [first] = Object.keys(errors);
  if (first) return boxes[first].scrollIntoView({block: "center"});
  submitted.push({...values});
  document.getElementById("receipt").textContent = FORM.receipt;
};
document.addEventListener("mousedown", event => {
  if (calendar && !boxes[calendar.key].contains(event.target)) closeCalendar();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape") closeCalendar();
});

document.documentElement.lang = FORM.lang === "zh" ? "zh-CN" : "en";
document.title = document.querySelector("h1").textContent = FORM.title;
document.querySelector(".app").textContent = FORM.app;
document.querySelector(".about").textContent = FORM.about;
document.querySelector(".end button").textContent = FORM.button;
document.querySelector(".fields").append(...Object.values(boxes));
FORM.fields.filter(field => field.kind === "date").forEach(field => showDay(field.key));
if (FORM.tried) errors = mistakes();
showErrors();
