// The pages that Voxt has open in this Chrome. A session is one task, with one tab for each site, behind the tab that the
// user has in front. The host has checked what the user allowed. Here a request only ever touches a tab that Voxt opened,
// while that tab shows the site it was opened for and the user has not taken over. To look at it is not to take over.
const functions = new Set(['probe', 'settled', 'forget', 'read', 'facts', 'preview', 'act']);
const files = ['browser-world.js', 'takeover.js'];
// Runs in the page, which can have become another one since the last look at it.
const run = (origin, name, args) => {
    if (location.origin !== origin) return { error: 'Another site' };
    return globalThis.voxtPage?.[name](...args);
};
// The host ends the work of all tasks at a message above 4 MiB. Chrome can write a character as six bytes.
const largest = 650000;

export function makeTasks(api, wait = { step: 100, load: 10000 }) {
    const sessions = new Map(); // by the session: { pages, taken: the tab in which the user took over }
    const stopped = new Set(); // the sessions that the user ended
    const own = new Set(); // the windows that Voxt opened, in a Chrome without any
    const paused = (s) => !!s.taken;
    const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
    const all = () => [...sessions.values()];
    const find = (id) => {
        for (const [session, s] of sessions) for (const [origin, page] of s.pages) if (page.id === id) return { session, s, origin, page };
    };

    function show() {
        api.action.setBadgeText({ text: !sessions.size ? '' : all().some(paused) ? 'II' : 'ON' }).catch(() => {});
        // Not a tab group: Chrome keeps each one in the user's bookmarks bar.
        for (const s of all()) for (const [origin, page] of s.pages) mark(s, origin, page);
    }

    // Says on the page itself who has it.
    async function mark(s, origin, page) {
        const { url } = page.id !== undefined && await api.tabs.get(page.id).catch(() => {}) || {};
        if (!url || new URL(url).origin !== origin) return;
        await api.scripting.executeScript({ target: { tabId: page.id }, files: files.slice(1), injectImmediately: true }).catch(() => {});
        if (s.pages.get(origin) !== page) return unmark(page);
        await inPage(page, (origin, paused) => { if (location.origin === origin) globalThis.voxtMark?.(paused); }, [origin, paused(s)]).catch(() => {});
    }
    const unmark = (page) => inPage(page, () => { globalThis.voxtMark?.(); }).catch(() => {});

    async function tabOf(s, origin, page) {
        const tab = page.id !== undefined && s.pages.get(origin) === page && await api.tabs.get(page.id).catch(() => {});
        if (!tab || s.pages.get(origin) !== page) throw Error('closed');
        return tab;
    }

    // A tab in the window that the user had last, behind the one they see: a window of its own would come to the front
    // if Chrome is in full screen. Only a Chrome without any window gets one.
    async function add(url) {
        const { id } = await api.windows.getLastFocused({ windowTypes: ['normal'] }).catch(() => ({}));
        if (id !== undefined) return api.tabs.create({ windowId: id, url, active: false });
        const window = await api.windows.create({ url, focused: false });
        own.add(window.id);
        return window.tabs[0];
    }

    async function open(session, origin, url) {
        let s = sessions.get(session);
        if (!s) sessions.set(session, s = { pages: new Map() });
        if (paused(s)) throw Error('paused');
        let page = s.pages.get(origin);
        if (page) {
            page.asked = false;
            const { version } = page;
            await tabOf(s, origin, page);
            if (paused(s)) throw Error('paused');
            if (page.version !== version) throw Error('changed'); // they took it over and gave it back meanwhile
            await api.tabs.update(page.id, { url });
        } else {
            s.pages.set(origin, page = { version: 0 });
            let tab;
            try {
                tab = await add(url);
            } catch (error) {
                if (s.pages.get(origin) === page) s.pages.delete(origin);
                if (!s.pages.size && sessions.get(session) === s) sessions.delete(session); // else the badge stays on
                throw error;
            }
            page.id = tab.id;
            if (s.pages.get(origin) !== page) { // closed meanwhile
                await api.tabs.remove(page.id).catch(() => {});
                throw Error('closed');
            }
            // Chrome drops tabs that nobody looks at, with all that was filled in there.
            await api.tabs.update(page.id, { autoDiscardable: false }).catch(() => {});
            show();
        }
        for (const end = Date.now() + wait.load; ; await pause(wait.step)) {
            const tab = await tabOf(s, origin, page);
            const loaded = tab.status === 'complete' && !tab.pendingUrl;
            if (!loaded && Date.now() < end) continue;
            if (loaded) return;
            if (tab.pendingUrl) throw Error('slow'); // the tab still shows the page before it
            return;
        }
    }

    // The user is asked to sign in there. What they do in it for that is not taking it over.
    async function bring(s, origin, page) {
        const { windowId } = await tabOf(s, origin, page);
        page.asked = true;
        s.taken = undefined;
        show();
        await api.tabs.update(page.id, { active: true });
        await api.windows.update(windowId, { focused: true });
    }

    // Where a page is. Of another site it tells no more than its name.
    async function where(s, origin, page) {
        const { url } = await tabOf(s, origin, page), at = url ? new URL(url) : undefined;
        const here = at?.origin === origin;
        const hidden = here && (await inPage(page, () => document.hidden).catch(() => {})) !== false;
        return { href: here ? at.href : at ? at.origin + '/' : 'about:blank', version: page.version, hidden, paused: paused(s) };
    }

    const inPage = async (page, func, args = []) => (await api.scripting.executeScript({ target: { tabId: page.id }, func, args }))[0]?.result;

    async function call(s, origin, page, name, args = []) {
        if (!functions.has(name)) throw Error('unknown function');
        const tab = await tabOf(s, origin, page), forget = name === 'forget';
        if (!forget) {
            if (paused(s)) throw Error('paused');
            if (tab.pendingUrl) return { error: 'Page changed' };
            if (name === 'read') page.asked = false;
        }
        try {
            await api.scripting.executeScript({ target: { tabId: page.id }, files });
        } catch {
            return { error: 'Page changed' };
        }
        // Nothing may come between this look and the page's own.
        if (s.pages.get(origin) !== page) throw Error('closed');
        if (!forget && paused(s)) throw Error('paused');
        const result = await inPage(page, run, [origin, name, args]).catch(() => {}) ?? { error: 'Page changed' };
        return result;
    }

    // Closes a page of Voxt's. One that the user went to stays with them.
    async function close(session, origin) {
        const s = sessions.get(session), page = s?.pages.get(origin);
        if (!page) return;
        s.pages.delete(origin);
        if (!s.pages.size) sessions.delete(session);
        show();
        const tab = page.id !== undefined && await api.tabs.get(page.id).catch(() => {});
        if (!tab) return;
        const theirs = tab.active && (!own.has(tab.windowId) || (await api.windows.get(tab.windowId).catch(() => ({}))).focused);
        if (!theirs) return api.tabs.remove(page.id).catch(() => {});
        await api.tabs.update(page.id, { autoDiscardable: true }).catch(() => {});
        await unmark(page);
    }

    const end = (session) => Promise.all([...sessions.get(session)?.pages.keys() ?? []].map((origin) => close(session, origin)));
    function stop(session) {
        stopped.add(session);
        return end(session);
    }

    // The user has all pages of the task. What was read there no longer holds.
    function take(s, tab) {
        s.taken = tab;
        for (const page of s.pages.values()) {
            page.version++;
            if (page.id !== undefined) inPage(page, () => { globalThis.voxtControls = undefined; }).catch(() => {});
        }
        show();
    }

    async function answer({ session, origin, action, url, name, args }) {
        if (action === 'close') return close(session, origin);
        if (stopped.has(session)) throw Error('closed');
        if (action === 'open') return open(session, origin, url);
        const s = sessions.get(session), page = s?.pages.get(origin);
        if (!page) throw Error('closed');
        if (action === 'where') return where(s, origin, page);
        if (action === 'show') return bring(s, origin, page);
        if (action === 'call') return call(s, origin, page, name, args);
        throw Error('unknown action');
    }

    return {
        request: (message) => answer(message).then(
            (result = null) => JSON.stringify(result).length > largest
                ? { id: message.id, ok: false, error: 'too large' }
                : { id: message.id, ok: true, result },
            (error) => ({ id: message.id, ok: false, error: String(error?.message ?? error) }),
        ),
        state: () => ({ sites: all().flatMap((s) => [...s.pages.keys()]), paused: all().some(paused) }),
        stop: () => Promise.all([...sessions.keys()].map(stop)),
        disconnect: () => Promise.all([...sessions.keys()].map(end)),
        // Only a tab that Voxt did not close itself is still known here.
        removed(id) {
            const found = find(id);
            if (!found) return;
            found.s.pages.delete(found.origin);
            return stop(found.session);
        },
        changed(id, { status, url }) {
            const { s, origin, page } = find(id) ?? {};
            if (!page) return;
            if (status) mark(s, origin, page);
            if (status === 'loading' || (url && url !== page.href)) page.version++;
            if (url) page.href = url;
        },
        // The user went to another window, or to another tab of the same one. Those who had taken over give it back so.
        async left(window, tab) {
            for (const s of all()) {
                const { taken } = s, now = taken && await api.tabs.get(taken.id).catch(() => {}); // they can have moved it
                if (!taken || s.taken !== taken || (now && (tab === undefined ? now.windowId === window : now.active))) continue;
                s.taken = undefined;
                show();
            }
        },
        // What the user does in a page: they take it over, give it back or end the task's work.
        async used({ action }, sender) {
            const { session, s, origin, page } = find(sender.tab?.id) ?? {};
            if (!s || sender.origin !== origin) return;
            if (action === 'takeover' && !s.taken && !page.asked) {
                take(s, sender.tab);
                if (!sender.tab.active) action = 'resume'; // a busy page tells it late, and they are elsewhere by now
            }
            if (action === 'stop') await stop(session);
            if (action !== 'resume' || !s.taken) return;
            s.taken = undefined;
            show();
        },
    };
}
