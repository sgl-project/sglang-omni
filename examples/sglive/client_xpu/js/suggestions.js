// Websites to open with one click, and requests that fit the page in front.

export const SITES = [
  { name: "Sign-up form (local test)", url: "" },
  { name: "Wikipedia", url: "https://en.wikipedia.org" },
  { name: "GitHub: SGLang", url: "https://github.com/sgl-project/sglang" },
  { name: "SGLang docs", url: "https://docs.sglang.io" },
  { name: "Bing", url: "https://www.bing.com" },
];

const FORM = [
  "Fill in the form: name Ada Lovelace, email ada@example.com, track Agents, vegetarian lunch, then submit it",
  "Choose the Training track",
  "Clear the email and type grace@example.com",
];
const ANY_PAGE = ["Summarize this page", "What can I do on this page?", "Scroll down", "Go back"];
const BY_SITE = [
  [/(^|\.)wikipedia\.org$/, ["Search for Intel Arc and open the article", "Summarize this page"]],
  [/(^|\.)github\.com$/, ["Open the Issues tab", "How many stars does this project have?"]],
  [/(^|\.)bing\.com$/, ["Search for SGLang", "Open the first result"]],
];

export function suggestionsFor({ url, home }) {
  if (home) return FORM;
  const host = URL.canParse(url) ? new URL(url).hostname : "";
  const own = BY_SITE.find(([site]) => site.test(host))?.[1] ?? [];
  return [...new Set([...own, ...ANY_PAGE])].slice(0, 5);
}
