// Chrome serializes this into the task tab's isolated world before navigation.
// The page can change its DOM, so the decoration alone never grants access.
export function markTask(origin, labels) {
    if (window !== top || !['http:', 'https:'].includes(location.protocol)) return;
    const host = document.createElement('div');
    host.style.cssText = 'all:initial!important;position:fixed!important;inset:0!important;pointer-events:none!important;z-index:2147483647!important';
    const shadow = host.attachShadow({ mode: 'closed' });
    const frame = document.createElement('div');
    frame.style.cssText = 'position:absolute;inset:0;border:4px solid;pointer-events:none';
    const badge = document.createElement('div');
    badge.style.cssText = 'position:absolute;bottom:0;left:50%;transform:translateX(-50%);width:max-content;max-width:95%;overflow-wrap:anywhere;padding:6px 14px;border-radius:10px 10px 0 0;color:white;font:600 14px/20px system-ui;text-align:center;direction:ltr';
    frame.append(badge);
    shadow.append(frame);
    let active = false, prefix = '';
    let stopped = false, lastRepair = -Infinity, repairs = 0, pending = null;
    const invalidate = () => {
        active = false;
        globalThis.voxtControls = undefined;
    };
    const paint = () => {
        const state = location.origin !== origin ? labels.outside : active ? labels.active : labels.paused;
        const color = active ? '#006459' : '#863b08';
        frame.style.borderColor = badge.style.backgroundColor = color;
        badge.textContent = 'Voxt AI · ' + state + ' · ' + labels.site + ' ' + origin;
        return '[Voxt AI · ' + state + ']';
    };
    const stop = () => {
        stopped = true;
        invalidate();
        observer.disconnect();
        clearTimeout(pending);
        // Leave a paused badge if possible, without fighting the page again.
        try {
            const paused = paint();
            if (prefix && prefix !== paused && document.title.startsWith(prefix))
                document.title = paused + document.title.slice(prefix.length);
        } catch {
            // Control is already disabled even if the decoration cannot be updated.
        }
    };
    const render = (attach = false) => {
        if (stopped) return;
        observer.disconnect();
        try {
            const root = document.documentElement;
            if (!host.isConnected) invalidate();
            if (attach && root && !host.isConnected) {
                root.append(host);
                if (!host.isConnected) return stop();
            }
            const next = paint();
            const head = document.head;
            if (head) {
                const title = document.title;
                if (!title.startsWith(next)) {
                    const plain = prefix ? title.replaceAll(prefix, '').trimStart() : title;
                    document.title = next + ' ' + plain;
                }
                if (!document.title.startsWith(next)) return stop();
            }
            prefix = next;
            // Watch replacements along the path to the title, never body content.
            for (const node of [document, root, head]) {
                if (node) observer.observe(node, { childList: true });
            }
            const title = head?.querySelector('title');
            if (title) observer.observe(title, { childList: true, subtree: true, characterData: true });
        } catch {
            stop();
        }
    };
    const observer = new MutationObserver(() => {
        // Yield to the event loop even when a page immediately undoes every write.
        if (stopped || pending !== null) return;
        observer.disconnect();
        if (!host.isConnected) invalidate();
        const observed = performance.now();
        pending = setTimeout(() => {
            pending = null;
            if (stopped) return;
            try {
                const missing = !host.isConnected || (document.head && !document.title.startsWith(prefix));
                if (missing) {
                    // A quiet mailbox gets a new budget. Continuous conflicts still stop.
                    if (observed - lastRepair > 10000) repairs = 0;
                    lastRepair = performance.now();
                    if (++repairs > 5) return stop();
                }
                render(true);
            } catch {
                stop();
            }
        }, 500);
    });
    const pause = () => {
        const wasActive = active;
        invalidate();
        if (wasActive) render();
    };
    globalThis.voxtPause = pause;
    window.addEventListener('focus', pause);
    window.addEventListener('pagehide', pause);
    document.addEventListener('visibilitychange', () => {
        if (!document.hidden) pause();
    });
    // At document start the parser may not have created even the root yet.
    document.addEventListener('DOMContentLoaded', () => render(true), { once: true });
    render(true);
    globalThis.voxtBackground = (start) => {
        if (stopped || location.origin !== origin || !document.hidden || document.hasFocus() || !host.isConnected) {
            pause();
            return false;
        }
        if (start && !active) {
            active = true;
            render();
        }
        return active;
    };
}
