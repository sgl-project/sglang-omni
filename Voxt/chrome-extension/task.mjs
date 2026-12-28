import { page } from './page.mjs';

const uuid = /^[\da-f]{8}-[\da-f]{4}-4[\da-f]{3}-[89ab][\da-f]{3}-[\da-f]{12}$/;
const mailbox = new Set(['mail.google.com', 'outlook.live.com', 'outlook.office.com', 'outlook.office365.com']);

export function destination(raw) {
    if (typeof raw !== 'string' || raw.length > 2048 || !raw.startsWith('https://') || /[\s\\\x00-\x1f\x7f]/.test(raw)) return;
    try {
        const url = new URL(raw);
        if (url.username || url.password || url.port || url.search || (url.hash && url.hash !== '#inbox') || !/^(?:[a-z\d][a-z\d-]*\.)+[a-z]{2,63}$/.test(url.hostname) ||
            /\.(local|internal|lan|home|localhost)$/.test(url.hostname)) return;
        if (/(^|[.\/?#&=_-])(accounts|log-?in|sign-?in|oauth2?|auth|password|token|sso|code|secret|logout|signout|unsubscribe|delete)([.\/?#&=_-]|$)/i.test(decodeURIComponent(url.href))) return;
        return url;
    } catch { return; }
}

export function allowedPage(requested, actual) {
    const url = destination(actual);
    if (!url || requested.origin !== url.origin) return false;
    if (requested.href === url.href) return true;
    // Gmail and Outlook add the signed-in account and inbox route on load.
    return mailbox.has(url.hostname) && [requested, url].every(u => !u.search &&
        /^\/(?:mail(?:\/u\/\d+|\/inbox)?\/?|owa\/?)?$/.test(u.pathname) && (!u.hash || u.hash === '#inbox'));
}

export function makeTasks(api) {
    let task;
    const label = name => api.i18n.getMessage(name);
    const check = (t, phase) => {
        if (task !== t || t.phase !== phase) throw Error('Task stopped or paused.');
    };
    const badge = text => api.action.setBadgeText({ text }).catch(() => {});
    const execute = async (t, action) => {
        const target = { tabId: t.tab };
        if (t.doc) target.documentIds = [t.doc];
        const [r] = await api.scripting.executeScript({ target, func: page, args: [action, t.href] });
        if (!r?.result || !r.documentId || (t.doc && t.doc !== r.documentId) || r.frameId !== 0)
            throw Error('Cannot read this page. Stop and ask the user.');
        t.doc = r.documentId;
        return r.result;
    };
    async function end(t, close) {
        if (!t || task !== t) return;
        task = undefined;
        clearTimeout(t.timer);
        t.answer?.(false);
        badge('');
        // If grouping is still in flight, open releases the group when Chrome returns its ID.
        if (t.group !== undefined) await release(t, close);
    }
    async function release(t, close) {
        try {
            let tab = await api.tabs.get(t.tab);
            if (tab.groupId !== t.group) return;
            const owned = tab => !tab.active && !tab.pendingUrl && tab.url === t.href;
            if (close && t.phase === 'ready' && owned(tab) && await execute(t, 'check').catch(() => false)) {
                // Activation can happen while Chrome checks the document.
                tab = await api.tabs.get(t.tab);
                if (tab.groupId !== t.group) return;
                if (owned(tab)) return await api.tabs.remove(t.tab);
            }
            await api.tabs.ungroup(t.tab);
        } catch { /* Tab already closed or moved. */ }
    }
    async function open(id, session, url) {
        if (task) throw Error('Another task is active. Stop it first.');
        const t = task = { id, session, url, revision: 0, pattern: url.origin + '/*', phase: 'pending', approval: crypto.randomUUID() };
        badge('?');
        const accepted = await new Promise(resolve => {
            t.answer = resolve;
            t.timer = setTimeout(() => resolve(false), 45000);
        });
        clearTimeout(t.timer);
        check(t, 'pending');
        if (!accepted) throw Error('Task declined or timed out. Stop here.');
        t.phase = 'opening';
        if (!await api.permissions.contains({ origins: [t.pattern] })) throw Error('Missing site permission.');
        check(t, 'opening');
        const tab = await api.tabs.create({ url: url.href, active: false });
        check(t, 'opening');
        if (tab.active) throw Error('Task tab selected.');
        t.tab = tab.id;
        t.group = await api.tabs.group({ tabIds: [t.tab] });
        if (task !== t) {
            await release(t, false);
            throw Error('Task stopped.');
        }
        await api.tabGroups.update(t.group, { title: label('reading'), color: 'yellow' });
        check(t, 'opening');
        badge('ON');
        for (let i = 0; i < 80; i++) {
            check(t, 'opening');
            const current = await api.tabs.get(t.tab);
            check(t, 'opening');
            if (current.groupId !== t.group) throw Error('Task tab moved.');
            if (!current.pendingUrl && current.status === 'complete') {
                if (!allowedPage(url, current.url)) throw Error('Redirect or sign-in. Stop and ask the user.');
                t.href = current.url;
                await execute(t, 'arm');
                check(t, 'opening');
                t.phase = 'ready';
                return 'Navigation started. Read the requested URL separately.';
            }
            await new Promise(resolve => setTimeout(resolve, 125));
        }
        throw Error('Task tab did not load. Stop here.');
    }
    async function read(session, url) {
        const t = task;
        if (!t || session !== t.session || url.href !== t.url.href || t.busy)
            throw Error('No matching approved task.');
        check(t, 'ready');
        const revision = t.revision;
        t.busy = true;
        try {
            const tab = await api.tabs.get(t.tab);
            if (tab.groupId !== t.group || tab.pendingUrl || tab.url !== t.href || tab.status !== 'complete' ||
                !await api.permissions.contains({ origins: [t.pattern] })) throw Error('Page or permission changed.');
            check(t, 'ready');
            const result = await execute(t, 'read');
            check(t, 'ready');
            if (revision !== t.revision) throw Error('Task was paused.');
            return JSON.stringify(result);
        } finally { t.busy = false; }
    }
    async function request(msg) {
        const { id, session, action, url } = msg ?? {};
        if (typeof id !== 'string' || !uuid.test(id) || typeof session !== 'string' || !uuid.test(session)) return;
        const fail = error => ({ id, session, ok: false, error });
        const close = action === 'close';
        if (Object.keys(msg).length !== (close ? 3 : 4) ||
            (!close && (!['read','open'].includes(action) || !destination(url)))) return fail('Invalid browser request.');
        const before = task;
        try {
            let result = 'Closed';
            if (close) {
                if (task?.session === session) await end(task, true);
            } else if (action === 'open') result = await open(id, session, destination(url));
            else result = await read(session, destination(url));
            return { id, session, ok: true, result };
        } catch {
            if (action === 'open' && !before && task?.id === id && task.session === session) await end(task, false);
            return fail('Voxt cannot access the requested page. Stop here and ask the user.');
        }
    }
    function state() {
        if (!task) return {};
        return { approval: task.approval, phase: task.phase, url: task.url.href, origin: task.url.origin };
    }
    async function control(action, approval) {
        const t = task;
        if (!t || approval !== t.approval) return;
        // Chrome may close the popup during the site prompt. Keep the request
        // in the worker and recheck the original task token after the dialog.
        if (action === 'grant' && t.phase === 'pending') {
            const ok = await api.permissions.request({ origins: [t.pattern] }).catch(() => false);
            return control(ok ? 'approve' : 'stop', approval);
        }
        if (action === 'stop') return end(t, false);
        if (action === 'approve' && t.phase === 'pending') t.answer(true);
        if (action === 'pause' && t.phase === 'ready') {
            t.revision++;
            t.phase = 'paused';
            badge('II');
            await api.tabGroups.update(t.group, { title: label('paused'), color: 'grey' });
        }
        if (action === 'resume' && t.phase === 'paused') {
            await execute(t, 'resume');
            check(t, 'paused');
            t.phase = 'ready';
            badge('ON');
            await api.tabGroups.update(t.group, { title: label('reading'), color: 'yellow' });
        }
    }
    return {
        request, state, control,
        disconnect: () => end(task, true),
        activated(id) {
            if (!task || task.tab !== id) return;
            // The user selected the new tab before a document could be armed.
            if (task.phase === 'opening') return end(task, false);
            return control('pause', task.approval);
        },
        removed: id => task?.tab === id && end(task, false),
        revoke: origins => origins?.includes(task?.pattern) && end(task, false),
        takeover(sender) {
            if (task && task.doc && sender.tab?.id === task.tab && sender.documentId === task.doc && sender.frameId === 0)
                return control('pause', task.approval);
        },
        changed(id, info) {
            if (!task || task.tab !== id || task.href === undefined) return;
            if (info.status === 'loading' || (info.url && info.url !== task.href) ||
                (info.groupId !== undefined && info.groupId !== task.group)) return end(task, false);
        },
    };
}
