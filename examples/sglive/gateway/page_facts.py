"""What a browser page knows about itself and a screenshot shows badly, as lines of the executor's prompt.

Only the page's own document is read. Controls inside frames and shadow roots are left to the screenshot.
"""

import re

from playwright.async_api import Page

MAX_SHOWN = 60
MAX_OUTSIDE = 15
MAX_MESSAGES = 10
MAX_AREAS = 10
READ_MS = 300
# Note (Jiaxin Deng): a script of the page can replace what the reader calls, such as JSON.stringify, and so write lines
# of its own. Of what comes back, only quoted text without line breaks and the reader's own small letters are taken.
QUOTED = r'"(?:[^"\\\s]| |\\["\\])*"'
NOTE = re.compile(f"(?:message|dialog): {QUOTED}")
CONTROL = re.compile(f"(?:[a-z ,=]|INVALID|{QUOTED})*")
FACTS_JS = r"""
([gridWidth, gridHeight, maxShown, maxOutside, readMs]) => {
  const deadline = performance.now() + readMs;
  const stopIfLate = () => {
    if (performance.now() > deadline) throw new Error("the page is too large to read in time");
  };
  const BOXES = "input[type=checkbox],input[type=radio]";
  const INPUT_BUTTONS = "input[type=button],input[type=submit],input[type=reset],input[type=image]";
  const EDITABLE = "[contenteditable]:not([contenteditable=false])";
  const ROLES = [
    "button", "link", "checkbox", "radio", "switch", "tab", "menuitem", "menuitemradio", "menuitemcheckbox",
    "option", "combobox", "slider", "spinbutton", "textbox", "gridcell", "treeitem",
  ];
  const CONTROLS = [
    "a[href]", "button", "input:not([type=hidden])", "select", "textarea", "summary", EDITABLE,
    ...ROLES.map((role) => `[role=${role}]`),
    "[onclick]", "[draggable=true]", "[tabindex]:not([tabindex^='-'])",
  ].join();
  const KINDS = [...ROLES, "columnheader", "img", "listbox", "listitem", "row", "searchbox"];
  const INPUT_KINDS = {
    checkbox: "checkbox", radio: "radio", range: "slider", date: "date field", time: "time field",
    button: "button", submit: "button", reset: "button", image: "button",
  };
  const ROWS = "li,tr,[role=row],[role=listitem]";
  const MESSAGES = "[role=alert],[role=status],[aria-live=polite],[aria-live=assertive]";
  const DIALOGS = "dialog[open],[role=dialog],[role=alertdialog]";
  const SECRETS = /\b(current-password|new-password|one-time-code|cc-(number|csc|exp|exp-month|exp-year))\b/i;
  const SECRET_NAMES = new RegExp(
    "passw|pwd|passcode|passphrase|(^|[^a-z])(pin|t?otp|2fa|mfa)([^a-z]|$)|cvv|cvc|(credit|debit|bank) ?card" +
      "|(card|cc).?(num|no([^a-z]|$))|(^| )mm ?/ ?yy|code (we|sent|from|in your) " +
      "|(one.?time|verification|security|authenticat\\w*|login|sms|access|digit).?code" +
      "|密码|口令|验证码|校验码|动态码|安全码|卡号",
    "i",
  );
  const NAME_LENGTH = 50;

  const page = document.scrollingElement;
  const elements = [...document.querySelectorAll("body *")];

  // Note (Jiaxin Deng): every text of the page passes here. A line break in one could forge a line of the prompt, the
  // user cannot see format (Cf) or ignorable (DI) characters, and half an emoji, which a cut can leave, cannot be sent.
  const cut = (text, limit) => {
    const line = String(text ?? "").replace(/[\p{Cf}\p{DI}]/gu, "").replace(/[\s\p{Cc}]+/gu, " ").trim();
    return (line.length > limit ? line.slice(0, limit) + "…" : line).toWellFormed();
  };
  const firstText = (limit, ...texts) => texts.map((text) => cut(text, limit)).find(Boolean) || "";
  const quoted = (text) => JSON.stringify(text);

  // Note (Jiaxin Deng): control.labels searches the whole page for each control, 4 s on one with 15000 of them.
  const labels = Map.groupBy(document.querySelectorAll("label"), (label) => label.control);
  const labelsOf = (control) => labels.get(control) || [];
  const isVisible = (element) => element.checkVisibility({ opacityProperty: true, visibilityProperty: true });
  const isField = (element) =>
    element.matches(`input,textarea,[role=textbox],${EDITABLE}`) && !element.matches(`${BOXES},${INPUT_BUTTONS}`);
  const holdsValue = (control) => isField(control) || control.matches("select");
  const isMasked = (element) => getComputedStyle(element).webkitTextSecurity !== "none";
  // Note (Jiaxin Deng): a code often has a box for each digit, and a card number tells itself in any language.
  const isSecret = (field) => {
    const names = [nameOf(field), field.placeholder, field.title, field.name, field.id].join(" ");
    return (
      (field.type ?? field.getAttribute("type")) === "password" ||
      field.maxLength === 1 ||
      SECRETS.test(field.getAttribute("autocomplete")) ||
      SECRET_NAMES.test(names.replace(/([a-z])([A-Z])/g, "$1 $2")) ||
      /^\d{14,19}$/.test(String(field.value ?? field.innerText).replace(/[ -]/g, "")) ||
      isMasked(field)
    );
  };

  const onScreen = (rect) => {
    const left = Math.max(rect.left, 0);
    const top = Math.max(rect.top, 0);
    const width = Math.min(rect.right, innerWidth) - left;
    const height = Math.min(rect.bottom, innerHeight) - top;
    return { left, top, width, height };
  };

  const scrolls = (element) => {
    stopIfLate();
    const overflow = (scroller) => getComputedStyle(scroller).overflowY;
    if (element.scrollHeight - element.clientHeight <= 20) return false;
    // Note (Jiaxin Deng): the window takes the body's overflow over, unless <html> has one of its own.
    if (element === document.body && overflow(document.documentElement) === "visible" && element !== page) return false;
    if (element !== page) return /auto|scroll/.test(overflow(element));
    return !/hidden|clip/.test(overflow(document.documentElement) + overflow(document.body));
  };
  const readArea = (element) => {
    const isPage = element === page;
    const rect = isPage ? new DOMRect(0, 0, innerWidth, innerHeight) : element.getBoundingClientRect();
    const { left, top, width, height } = onScreen(rect);
    const x = left + width / 2;
    const y = top + height / 2;
    const isReachable = width > 0 && height > 0 && (isPage || element.contains(document.elementFromPoint(x, y)));
    const screen = isPage ? innerHeight : element.clientHeight;
    const above = element.scrollTop;
    const below = element.scrollHeight - screen - above;
    return { element, isPage, rect, x, y, isReachable, screen, above, below };
  };
  const areas = [...new Set([page, document.body, ...elements])]
    .filter((element) => element && scrolls(element))
    .map(readArea)
    .filter((area) => area.isReachable);

  const labelledBy = (element, attribute) =>
    (element.getAttribute(attribute) || "")
      .split(/\s+/)
      .map((id) => textIn(document.getElementById(id)))
      .join(" ");
  const secretFields = new Set();
  // Note (Jiaxin Deng): innerText, unlike data, gives a masked text as dots.
  const textOf = (node, isLeftOut) => {
    stopIfLate();
    if (node instanceof Text) return isMasked(node.parentElement) || isLeftOut(node, node.data) ? " " : node.data;
    if (!(node instanceof HTMLElement) || !isVisible(node)) return "";
    const text = node.childElementCount
      ? [...node.childNodes].map((child) => textOf(child, isLeftOut)).join("")
      : node.innerText;
    if (node.localName === "br" || secretFields.has(node) || isLeftOut(node, text)) return " ";
    return getComputedStyle(node).display.startsWith("inline") ? text : ` ${text} `;
  };
  // Note (Jiaxin Deng): the text of a message, a label or a button includes that of a field inside it.
  const textIn = (element) =>
    [...secretFields].some((field) => element?.contains(field)) ? textOf(element, () => false) : element?.innerText;
  const rowNames = new Map();
  const rowNameOf = (control) => {
    const row = control.closest(ROWS);
    if (row && !rowNames.has(row)) {
      const isRest = (part) => part !== row && part.matches?.(`button,[role=button],${ROWS}`);
      rowNames.set(row, firstText(NAME_LENGTH, textOf(row, isRest), textOf(row, () => false)));
    }
    return rowNames.get(row) || "";
  };
  const boxesOfRow = Map.groupBy(document.querySelectorAll(BOXES), (box) => box.closest(ROWS));
  const nameOf = (control) => {
    const label = firstText(
      NAME_LENGTH,
      labelledBy(control, "aria-labelledby"),
      control.getAttribute("aria-label"),
      // Note (Jiaxin Deng): the text of a label around a dropdown includes all its options.
      labelsOf(control).map((label) => textIn(label).replace(control.innerText, "")).join(" "),
    );
    if (label) return label;
    if (holdsValue(control)) return firstText(NAME_LENGTH, control.placeholder, control.title, control.name);
    const inside = (attribute) => control.querySelector(`[${attribute}]`)?.getAttribute(attribute);
    const isOnlyBox = control.matches(BOXES) && boxesOfRow.get(control.closest(ROWS)).length === 1;
    return firstText(
      NAME_LENGTH,
      textIn(control),
      isOnlyBox ? control.title || rowNameOf(control) : "",
      // Note (Jiaxin Deng): only an input shows this. In another element it may be a token or a password.
      control.matches("input") ? control.getAttribute("value") : "",
      control.title,
      inside("alt"),
      inside("aria-label"),
      inside("title"),
    );
  };
  for (const field of document.querySelectorAll(`textarea,[role=textbox],${EDITABLE}`)) {
    stopIfLate();
    if (isSecret(field)) secretFields.add(field);
  }
  const kindOf = (control) => {
    const role = control.getAttribute("role")?.match(/^[a-z]+/)?.[0];
    const tag = control.localName;
    if (KINDS.includes(role)) return role;
    if (tag === "a") return "link";
    if (tag === "select") return "dropdown";
    if (tag === "input") return INPUT_KINDS[control.type] || "text field";
    if (tag === "textarea" || control.isContentEditable) return "text field";
    return tag === "button" || tag === "summary" ? "button" : "item";
  };

  const valueOf = (control) => {
    if (control.matches("select")) {
      const labels = [...control.options].slice(0, 12).map((option) => cut(option.label, 24));
      const more = control.options.length > 12 ? " / …" : "";
      const value = isSecret(control) ? "filled" : `= ${quoted(cut(control.selectedOptions[0]?.label, 40))}`;
      return `${value}, of ${quoted(labels.join(" / ") + more)}`;
    }
    if (control.indeterminate) return "partly checked";
    if (control.matches(BOXES)) return control.checked ? "checked" : "not checked";
    if (!isField(control)) return "";
    const value = cut(control.value ?? control.innerText, 60);
    if (!value) return "empty";
    return isSecret(control) ? "filled" : `= ${quoted(value)}`;
  };
  const isDisabled = (control) => control.matches(":disabled") || control.getAttribute("aria-disabled") === "true";
  const stateOf = (control) => {
    const aria = (attribute) => control.getAttribute(`aria-${attribute}`);
    const either = (attribute, yes, no, mixed) => ({ __proto__: null, true: yes, false: no, mixed })[aria(attribute)];
    const value = aria("valuenow") && !isSecret(control) && cut(aria("valuetext") || aria("valuenow"), 20);
    const error = firstText(60, labelledBy(control, "aria-errormessage"), labelledBy(control, "aria-describedby"));
    return [
      valueOf(control),
      either("checked", "checked", "not checked", "partly checked"),
      either("pressed", "on", ""),
      either("selected", "selected", ""),
      either("expanded", "open", "closed"),
      value && `= ${quoted(value)}`,
      aria("current") && aria("current") !== "false" && "current",
      isDisabled(control) && "disabled",
      aria("invalid") === "true" && `INVALID ${error && quoted(error)}`.trim(),
      control === document.activeElement && "focused",
    ].filter(Boolean).join(", ");
  };

  const pointsIn = (rect) => {
    const { left, top, width, height } = onScreen(rect);
    if (width < 3 || height < 3) return [];
    return [[0.5, 0.5], [0.25, 0.5], [0.75, 0.5], [0.5, 0.25], [0.5, 0.75]].map(([across, down]) => [
      left + width * across,
      top + height * down,
    ]);
  };
  const clickPoint = (control, places) => {
    const isHit = (point) => {
      const hit = document.elementFromPoint(...point);
      return (
        control.contains(hit) ||
        labelsOf(control).some((label) => label.contains(hit) && !hit.closest("a,button")) ||
        // Note (Jiaxin Deng): a disabled control often lets the pointer through to its parent.
        (isDisabled(control) && hit === control.parentElement)
      );
    };
    // Note (Jiaxin Deng): no point of the whole may be on a link that wraps onto a second line, so its pieces follow.
    const rects = places.flatMap((place) => [place.getBoundingClientRect(), ...place.getClientRects()]);
    return rects.flatMap(pointsIn).find(isHit);
  };
  // Note (Jiaxin Deng): no scrolling reaches what a page parks above its top, such as a link for screen readers, what
  // it pins to the window, or what a closed box cuts off.
  const isUnreachable = (element) => {
    stopIfLate();
    const { position, overflowY } = getComputedStyle(element);
    return position === "fixed" || (overflowY !== "visible" && element.offsetHeight === 0);
  };
  const unreachable = new Set(elements.filter(isUnreachable));
  const sideOf = (control, rect) => {
    const area = areas.findLast(({ element }) => element.contains(control));
    if (!area) return "";
    for (let box = control; box !== area.element; box = box.parentElement) if (unreachable.has(box)) return "";
    const { top, bottom } = area.rect;
    if (rect.top >= bottom - 3 && rect.top < bottom + area.below) return "below";
    return rect.bottom <= top + 3 && rect.bottom > top - area.above ? "above" : "";
  };
  // Note (Jiaxin Deng): many pages make a checkbox transparent or hide it, and draw one of their own in its label.
  const placesOf = (control) =>
    control.matches(BOXES) && isVisible(control.parentElement)
      ? [control, ...labelsOf(control)]
      : [control].filter(isVisible);
  const readControl = (control) => {
    stopIfLate();
    const places = placesOf(control);
    const isInput = isField(control) || control.matches("input,select");
    const isPart = control.parentElement.closest("a[href],button,[role=button],[role=option],[role=menuitem]");
    if (!places.length || (isPart && !isInput)) return [];
    const point = clickPoint(control, places);
    const rect = places
      .filter(isVisible)
      .map((place) => place.getBoundingClientRect())
      .find(({ width, height }) => width && height);
    const side = point ? "shown" : rect ? sideOf(control, rect) : "";
    const own = nameOf(control);
    const name = own || (holdsValue(control) ? "" : rowNameOf(control));
    return side && (name || (point && isInput)) ? [{ control, point, side, own, name, kind: kindOf(control) }] : [];
  };
  // Note (Jiaxin Deng): a script makes a control of any element, and often only the cursor over it tells.
  const hasHand = (element) => /pointer|grab|move/.test(getComputedStyle(element).cursor);
  const looksPressable = (element) => {
    stopIfLate();
    return hasHand(element) && !hasHand(element.parentElement) && !element.matches("label,svg,path");
  };
  const entries = elements
    .filter((element) => element.matches(CONTROLS) || looksPressable(element))
    .flatMap(readControl);

  const twins = Map.groupBy(entries, ({ kind, name }) => `${kind} ${name}`);
  const repeated = [...twins.values()].filter((group) => group.length > 1).flat();
  const repeatedNames = new Map(repeated.map(({ control, name }) => [control, name]));
  const controlsNamed = Map.groupBy(repeatedNames.keys(), (control) => repeatedNames.get(control));
  const texts = new Map();
  const textBeside = (node) => {
    // Note (Jiaxin Deng): the picture and the title of a card are often two links of one name, which no other row has.
    const isOfOtherRows = (name) => controlsNamed.get(name)?.some((control) => !node.parentNode.contains(control));
    const isLeftOut = (part, text) =>
      part.matches?.(ROWS) || isOfOtherRows(repeatedNames.get(part) ?? cut(text, NAME_LENGTH));
    if (!texts.has(node)) texts.set(node, textOf(node, isLeftOut));
    return texts.get(node);
  };
  const lookOf = (node) => `${node.localName} ${node.className}`;
  const isStacked = (one, other) => {
    const [rect, otherRect] = [one, other].map((box) => box.getBoundingClientRect());
    return rect.bottom <= otherRect.top + 3 || otherRect.bottom <= rect.top + 3;
  };
  // Note (Jiaxin Deng): boxes that look the same and stand one above the other are rows too. Without a class they may
  // also be the lines of one card, so then only those beside the control's own box count.
  const rowsBeside = (own) =>
    [...Map.groupBy(own.parentElement.childNodes, lookOf).values()]
      .filter((alike) => (alike[0].className || alike.includes(own)) && isStacked(alike[0], alike.at(-1)))
      .flat();
  const wordsAround = (entry) => {
    const group = twins.get(`${entry.kind} ${entry.name}`);
    const place = group.indexOf(entry);
    const neighbours = [group[place - 1], group[place + 1]].filter(Boolean);
    if (!entry.name || !neighbours.length) return "";
    let text = " ";
    for (let own = entry.control, box = own.parentElement; box !== document.body; own = box, box = box.parentElement) {
      // Note (Jiaxin Deng): a box with a twin in it holds several rows, and its words may be those of another one.
      if (neighbours.some((twin) => box.contains(twin.control))) return "";
      const rows = new Set(rowsBeside(own));
      const parts = [...box.childNodes].map((node) => (node === own ? text : rows.has(node) ? " " : textBeside(node)));
      text = ` ${parts.join("")} `.replace(/\s+/g, " ");
      if (text.length > 400) return "";
      const words = cut(text, 45);
      if (/[\p{L}\p{N}]{2}/u.test(words)) return words;
    }
    return "";
  };
  const ownNames = [];
  const places = [];
  const titleOf = (entry) => {
    const words = wordsAround(entry);
    const name = words ? `${entry.name} (${words})` : entry.name;
    if (repeatedNames.has(entry.control) || entry.own !== entry.name) ownNames.push([name, entry.own]);
    const { left, top, right, bottom } = entry.control.getBoundingClientRect();
    if (words && entry.point) places.push([name, [...entry.point, left, top, right, bottom]]);
    return `${entry.kind} ${quoted(name)}`;
  };

  const readNote = (element) => {
    stopIfLate();
    return element.matches(DIALOGS)
      ? ["dialog", firstText(60, labelledBy(element, "aria-labelledby"), element.getAttribute("aria-label"),
          textIn(element.querySelector("h1,h2,h3")))]
      : ["message", cut(textIn(element), 120)];
  };
  const notes = [...document.querySelectorAll(`${MESSAGES},${DIALOGS}`)]
    .filter((element) => isVisible(element) && element.getClientRects().length)
    .map(readNote)
    .filter(([, text]) => text)
    .map(([kind, text]) => `${kind}: ${quoted(text)}`);

  const onSide = (side) => entries.filter((entry) => entry.side === side);
  const toGrid = (x, y) => [(x / innerWidth) * gridWidth, (y / innerHeight) * gridHeight];
  const outside = (side) => ({ count: onSide(side).length, titles: onSide(side).slice(0, maxOutside).map(titleOf) });
  return {
    notes,
    shownCount: onSide("shown").length,
    shown: onSide("shown").slice(0, maxShown).map((entry) => [
      ...toGrid(...entry.point),
      `${titleOf(entry)} ${stateOf(entry.control)}`.trim(),
    ]),
    areas: areas.map(({ isPage, x, y, screen, above, below }) => [
      isPage, ...toGrid(x, y), above / screen, below / screen, screen,
    ]),
    above: outside("above"),
    below: outside("below"),
    ownNames,
    places,
  };
}
"""


async def page_facts(
    page: Page, grid: tuple[int, int]
) -> tuple[str, dict[str, str], list[tuple[str, list[float]]]]:
    """The facts as lines of the prompt, with every place on a grid of this width and height.

    Also the own names of the controls listed with words of their row, and for each of those on the screen its listed
    name with the point to click and the left, top, right and bottom of its box, in pixels.
    """
    facts = await page.evaluate(FACTS_JS, [*grid, MAX_SHOWN, MAX_OUTSIDE, READ_MS])
    controls = [control for _, _, control in facts["shown"]]
    controls += facts["above"]["titles"] + facts["below"]["titles"]
    if not (
        all(map(NOTE.fullmatch, facts["notes"]))
        and all(map(CONTROL.fullmatch, controls))
    ):
        raise ValueError("A script of the page has changed what was read")
    else:
        pass
    lines = facts["notes"][:MAX_MESSAGES]
    lines += [f"{x:.0f} {y:.0f} {control}" for x, y, control in facts["shown"]]
    if facts["shownCount"] > MAX_SHOWN:
        lines.append(f"and {facts['shownCount'] - MAX_SHOWN} more on the screen")
    else:
        pass
    for is_page, x, y, above, below, screen in facts["areas"][:MAX_AREAS]:
        if above > 0.03 or below > 0.03:
            where = "the page" if is_page else f"the area at {x:.0f} {y:.0f}"
            lines.append(
                f"{where} continues: {above:.1f} screens above, {below:.1f} screens below (one screen is scroll {screen:.0f})"
            )
        else:
            pass
    for side in ("above", "below"):
        count, titles = facts[side]["count"], facts[side]["titles"]
        if titles:
            more = f" and {count - MAX_OUTSIDE} more" if count > MAX_OUTSIDE else ""
            lines.append(
                f"{side} the screen, scroll to reach: {'; '.join(titles)}{more}"
            )
        else:
            pass
    return "\n".join(lines), dict(facts["ownNames"]), facts["places"]
