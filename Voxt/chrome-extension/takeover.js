// Runs in the same isolated world as browser-world.js. The user takes a page over by clicking or typing in it: what the
// task read of it ends here at once, before the extension hears of it, so that a click on its way finds nothing to press.
// To look at the page or to scroll it does not stop the task. A frame says who has the page, and has the way back.
if (!globalThis.voxtMark) {
    const host = document.createElement('div');
    const tell = (action) => {
        try {
            chrome.runtime.sendMessage({ action }).catch(() => {});
        } catch {
            host.remove(); // the extension was reloaded or removed, and nobody works here now
        }
    };
    const take = (event) => {
        if (!event.isTrusted || ['Shift', 'Control', 'Alt', 'Meta'].includes(event.key)) return;
        globalThis.voxtControls = undefined;
        if (event.target !== host) tell('takeover');
    };
    // Frames do not pass their events on. Those of this site are listened to as well. One of another site tells only
    // that it got the focus.
    globalThis.voxtWatch = (view = window) => {
        for (const name of ['pointerdown', 'keydown']) view.addEventListener(name, take, { capture: true, passive: true });
        for (const frame of view.document.querySelectorAll('iframe, frame')) if (frame.contentDocument) globalThis.voxtWatch(frame.contentWindow);
    };
    let watching;
    const inFrame = (event) => {
        let at = document.activeElement;
        while (at?.shadowRoot?.activeElement) at = at.shadowRoot.activeElement;
        if (!['IFRAME', 'FRAME'].includes(at?.nodeName)) return;
        if (at.contentDocument) globalThis.voxtWatch(at.contentWindow); // one that came later, or in a shadow root
        else {
            // A page can move the focus there itself, as Gmail does. What the user does in the frame activates this page too.
            clearInterval(watching);
            watching = setInterval(() => {
                if (at.getRootNode().activeElement !== at) clearInterval(watching);
                else if (navigator.userActivation.isActive) {
                    clearInterval(watching);
                    take(event);
                }
            }, 100);
        }
    };
    window.addEventListener('blur', inFrame);
    inFrame({ isTrusted: true }); // a frame can have the focus already

    host.style.cssText = 'all:initial!important;position:fixed!important;inset:0!important;pointer-events:none!important;z-index:2147483647!important';
    const frame = document.createElement('div'), badge = document.createElement('div'), dot = document.createElement('span'), text = document.createElement('span');
    // Frosted glass: light enough under dark text to be read on any page. Solid for a user who wants less transparency.
    const glass = matchMedia('(prefers-reduced-transparency: reduce)').matches ? 'background:#f4f6f6'
        : 'background:linear-gradient(#ffffffb8,#ffffff94);backdrop-filter:blur(20px) saturate(180%)';
    frame.style.cssText = 'position:absolute;inset:0;color:#006459;border:3px solid;box-shadow:inset 0 0 0 1px #ffffff80,inset 0 0 22px';
    badge.style.cssText = 'position:absolute;bottom:16px;left:50%;transform:translateX(-50%);box-sizing:border-box;width:max-content;max-width:95%;display:flex;align-items:center;gap:9px;padding:7px 8px 7px 15px;border:1px solid #ffffffa6;border-radius:22px;color:#17211f;font:500 13px/20px system-ui;box-shadow:0 8px 28px #0003,0 0 0 .5px #0003,inset 0 1px #ffffffb3;' + glass;
    dot.style.cssText = 'flex:none;width:8px;height:8px;box-sizing:border-box;border-radius:50%;border:2px solid #006459';
    text.setAttribute('role', 'status');
    const button = (key, action) => {
        const e = document.createElement('button');
        e.textContent = chrome.i18n.getMessage(key);
        e.style.cssText = 'pointer-events:auto;cursor:pointer;flex:none;margin:0;border:1px solid #ffffffb3;border-radius:14px;padding:3px 12px;background:#ffffff80;color:inherit;font:inherit;box-shadow:0 1px 3px #0003,inset 0 1px #ffffffcc';
        e.addEventListener('click', (event) => { if (event.isTrusted) tell(action); });
        return e;
    };
    const resume = button('continue', 'resume');
    badge.append(dot, text, resume, button('stop', 'stop'));
    frame.append(badge);
    host.attachShadow({ mode: 'closed' }).append(frame);
    // paused is undefined once the page is the user's alone.
    globalThis.voxtMark = (paused) => {
        if (paused === undefined) return host.remove();
        dot.style.background = paused ? 'none' : '#006459';
        text.textContent = chrome.i18n.getMessage(paused ? 'pageTaken' : 'pageUsing');
        resume.hidden = !paused;
        if (!host.isConnected) document.documentElement?.append(host);
    };
}
globalThis.voxtWatch();
