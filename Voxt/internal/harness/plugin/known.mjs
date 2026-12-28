// Which addresses and words a task did not make up itself, and where it read private content: the user's selection, a
// Mac app, a page behind their sign-in or an earlier process. Only the browser asks this. Files and commands are not
// watched.
const page = (raw) => {
  try {
    return new URL(raw).href;
  } catch {}
};

export function createKnown() {
  const addresses = new Set(), sources = new Set();
  let words = '';
  const only = (source) => [...sources].every((one) => one === source);
  return {
    more({ words: text = '', selection }) {
      words += '\n' + text;
      for (const [found] of text.matchAll(/https?:\/\/[^\s"'<>，。！？、；：）】」》]+/gi)) addresses.add(page(found.replace(/[.,;:!?)\]}]+$/, '')));
      if (selection) sources.add('selection');
    },
    // Private content came from source. For a page that is its origin, a space and the account.
    saw: (source) => { sources.add(source); },
    // Whether all private content came from this one place.
    only,
    // An address that was opened, or that a page listed.
    add: (url) => { addresses.add(page(url)); },
    // The front page of a site says nothing.
    address: (url) => !!page(url) && (page(url) === new URL(url).origin + '/' || addresses.has(page(url))),
    // Whether typing text at source tells nothing private to another place.
    text: (text, source) => only(source) || !!text?.trim() && words.includes(text.trim()),
  };
}
