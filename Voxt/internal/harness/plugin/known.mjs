// Which addresses and words a task did not make up itself, and where it read private content: the user's selection, a
// Mac app, a page behind their sign-in or an earlier process. Only the browser asks this. Files and commands are not
// watched.
const page = (raw) => {
  try {
    return new URL(raw).href;
  } catch {}
};

export function createKnown() {
  const addresses = new Set(), named = new Set(), paths = new Set(), sources = new Set(), changing = new Set();
  let words = '';
  const bare = (url) => page(url)?.replace(/[?#].*$/, '');
  const path = (url) => url.origin + url.pathname.replace(/\/+$/, '');
  const only = (source) => [...sources].every((one) => one === source);
  const inWords = (text) => !!text?.trim() && words.includes(text.trim());
  const said = (url) => !!page(url) && (page(url) === new URL(url).origin + '/' || named.has(page(url)));
  return {
    more({ words: text = '', selection }) {
      words += '\n' + text;
      for (const [found] of text.matchAll(/https?:\/\/[^\s"'<>，。！？、；：）】」》]+/gi)) named.add(page(found.replace(/[.,;:!?)\]}]+$/, '')));
      if (selection) sources.add('selection');
    },
    // Private content came from source. For a page that is its origin, a space and the account.
    saw: (source) => { sources.add(source); },
    // Whether all private content came from this one place.
    only,
    // An address that was opened, or that a page listed.
    add: (url) => { addresses.add(page(url)); paths.add(bare(url)); },
    // The user wrote this address. The front page of a site says nothing.
    said,
    address: (url) => said(url) || addresses.has(page(url)),
    // The same page as one of them, whatever it is asked for.
    visited: (url) => !!page(url) && paths.has(bare(url)),
    // An address that a page named as something that acts, such as "Cancel order", also if it is listed as harmless elsewhere.
    acting: (raw) => { const url = new URL(raw); changing.add(url.hash ? url.href : path(url) + url.search); },
    acts: (url) => [url.href, path(url) + url.search, path(url)].some((one) => changing.has(one)),
    // Whether the user wrote this very text.
    inWords,
    // Whether typing text at source tells nothing private to another place.
    text: (text, source) => only(source) || inWords(text),
  };
}
