const FADE_MS_PER_CHARACTER = 180;

function normalizeInterruptFadeChars(value) {
  if (value === null || value === undefined || String(value).trim() === "") return 1;
  const chars = Number(value);
  return Number.isInteger(chars * 2) && chars >= 0 && chars <= 2 ? chars : 1;
}

export function initInterruptFade(select, search) {
  const params = new URLSearchParams(search);
  const chars = normalizeInterruptFadeChars(params.get("interruptFadeChars"));
  if (select) select.value = String(chars);
  return () => normalizeInterruptFadeChars(select?.value ?? chars) * FADE_MS_PER_CHARACTER;
}
