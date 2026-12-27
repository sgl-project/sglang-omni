// This function is serialized into Chrome's isolated world, main frame only.
// Page code cannot set the per-document flag. Never return form data or HTML.
export function page(action, expected) {
    if (window !== top || location.href !== expected || location.origin !== self.origin ||
        document.readyState !== 'complete' || !document.body ||
        document.querySelector('input[type=password],input[autocomplete="one-time-code"],input[autocomplete=username]')) return null;
    if (action === 'arm') {
        const state = globalThis.voxtRead = { expected, paused: false };
        const takeOver = event => {
            if (!event.isTrusted || state.paused) return;
            state.paused = true;
            chrome.runtime.sendMessage({ action: 'takeover' }).catch(() => {});
        };
        for (const name of ['keydown', 'pointerdown', 'wheel', 'touchstart', 'pagehide', 'hashchange', 'popstate'])
            window.addEventListener(name, takeOver, { capture: true, passive: true });
        return true;
    }
    const state = globalThis.voxtRead;
    if (state?.expected !== expected) return null;
    if (action === 'resume') state.paused = false;
    if (state.paused) return null;
    if (action !== 'read') return true;
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let text = '', visited = 0;
    for (let node; (node = walker.nextNode());) {
        if (++visited > 10000 || text.length > 4096) break;
        const el = node.parentElement;
        if (!el || el.closest('form,textarea,select,button,input,script,style,iframe,noscript,template,svg,pre,code,[contenteditable],[hidden],[aria-hidden="true"],[role=textbox]')) continue;
        const value = node.textContent.slice(0, 4097).trim();
        if (!value || !el.getClientRects().length || getComputedStyle(el).visibility !== 'visible') continue;
        text += (text ? '\n' : '') + value;
    }
    if (!text || /(?:one.time (?:pass|code)|verification code|security code|验证码|动态口令|recovery (?:key|code)|BEGIN .*PRIVATE KEY|api[_ -]?key|access[_ -]?token|bearer\s+\S+|\b(?:sk-|gh[pousr]_|rxinf_)[a-z\d_-]{10,})/i.test(text)) return null;
    return { text: text.slice(0, 4096), controls: [], truncated: text.length > 4096 || visited > 10000 };
}
