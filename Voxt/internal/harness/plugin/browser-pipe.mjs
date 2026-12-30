import { readFileSync } from 'node:fs';
import { markTask } from './marker.mjs';

// How long to wait for a page before looking again. Tests shorten it.
export const wait = { ms: 500, user: 60000 };
export const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// A private remote-debugging pipe, never a connection to a running browser.
export function connectPipe(child, releaseProfile, navigate) {
    let closed = false,
        next = 0,
        buffer = '',
        sessionId;
    const calls = new Map();
    const input = child.stdio[3], output = child.stdio[4];
    let resolveCleaned, cleaning = false;
    const cleaned = new Promise(resolve => { resolveCleaned = resolve; });
    // A descendant may inherit the pipe. Once the browser itself has exited,
    // do not wait for every inherited descriptor to close before releasing its profile.
    const finish = () => {
        if (cleaning) return;
        cleaning = true;
        close();
        input?.destroy();
        output?.destroy();
        releaseProfile().catch(() => console.error('Could not release task browser profile')).then(resolveCleaned);
    };
    const running = () => child.pid && child.exitCode === null && !child.signalCode;
    const close = () => {
        if (closed) return cleaned;
        closed = true;
        for (const call of calls.values()) call.reject(Error('Task browser closed'));
        calls.clear();
        // Ask only the browser on our private pipe to quit. Bound shutdown
        // even if Chrome is hung or its pipe is already gone.
        if (running()) {
            if (input?.writable) input.write(JSON.stringify({ id: ++next, method: 'Browser.close' }) + '\0');
            setTimeout(() => { if (running()) child.kill('SIGTERM'); }, 1000).unref();
            setTimeout(() => { if (running()) child.kill('SIGKILL'); }, 2500).unref();
        }
        return cleaned;
    };
    child.on('error', close);
    child.once('exit', finish);
    child.once('close', finish);
    output?.once('end', close);
    input?.on('error', close);
    output?.on('error', close);
    output?.setEncoding('utf8');
    output?.on('data', (chunk) => {
        buffer += chunk;
        if (buffer.length > 8000000) return close();
        let i;
        while ((i = buffer.indexOf('\0')) >= 0) {
            let msg;
            try {
                msg = JSON.parse(buffer.slice(0, i));
            } catch {
                return close();
            }
            buffer = buffer.slice(i + 1);
            if (sessionId && msg.method === 'Target.detachedFromTarget' && msg.params?.sessionId === sessionId)
                return close();
            if (sessionId && msg.sessionId === sessionId) {
                if (msg.method === 'Page.frameNavigated' && !msg.params.frame.parentId)
                    navigate(msg.params.frame.url + (msg.params.frame.urlFragment ?? ''), msg.params.frame.id);
                if (msg.method === 'Page.navigatedWithinDocument')
                    navigate(msg.params.url, msg.params.frameId, true);
            }
            const pending = calls.get(msg.id);
            if (!pending) continue;
            calls.delete(msg.id);
            if (msg.error) pending.reject(Error('Page changed or browser command failed. Read the page again.'));
            else pending.resolve(msg.result);
        }
    });
    const request = (method, params = {}) =>
        new Promise((resolve, reject) => {
            if (closed) return reject(Error('Task browser closed'));
            const id = ++next;
            calls.set(id, { resolve: result => {
                if (method === 'Target.attachToTarget') sessionId = result.sessionId;
                resolve(result);
            }, reject });
            input.write(JSON.stringify({ id, method, params, sessionId }) + '\0');
        });
    return { request, close };
}

const world = readFileSync(new URL('./browser-world.js', import.meta.url), 'utf8');

// Drives the one tab of a Chrome that Voxt started. Another driver has the same open, where, call, draw, close, loaded
// and gesture, and calls changed whenever what was read may no longer hold. labels are for a window the user can see:
// only that has mark and hide, and the user takes it back by restoring it.
export function pipeDriver(child, releaseProfile, labels) {
    let attached, mainFrame, lastHref, version = 0, context, marker, hidden = false;
    const { request, close } = connectPipe(child, releaseProfile, (href, frame, sameDocument) => {
        if (sameDocument && frame !== mainFrame) return;
        mainFrame = frame;
        if (!sameDocument) context = undefined;
        // A page may set its own address again without changing it.
        if (!sameDocument || href !== lastHref) {
            version++;
            driver.changed?.();
        }
        lastHref = href;
    });
    const attach = async () => {
        if (attached) return;
        let tab;
        // A Chrome that restores its session answers before it has a tab.
        for (let i = 0; i < 50 && !tab; i++) {
            if (i) await pause(100);
            const { targetInfos } = await request('Target.getTargets');
            tab = targetInfos.find((t) => t.type === 'page' && t.url === 'about:blank');
        }
        if (!tab) throw Error('No blank task browser tab');
        await request('Target.attachToTarget', { targetId: tab.targetId, flatten: true });
        await request('Page.enable');
        await request('Browser.setDownloadBehavior', { behavior: 'deny' });
        attached = true;
    };
    const frame = async () => {
        const { frameTree } = await request('Page.getFrameTree');
        mainFrame = frameTree.frame.id;
        return frameTree.frame;
    };
    const evaluate = async (expression) => (await request('Runtime.evaluate', { expression, returnByValue: true })).result?.value;
    const driver = {
        gesture: true, // a click can count as the user's own
        close,
        async open(url) {
            await attach();
            const { errorText } = await request('Page.navigate', { url });
            if (errorText) throw Error('Navigation failed: ' + errorText);
            await driver.loaded();
        },
        // Give a page a moment to load, so that it can be read in the same step.
        async loaded() {
            for (let i = 0; i < 30 && ['loading', 'interactive'].includes(await evaluate('document.readyState')); i++) await pause(100);
        },
        // version changes with each navigation. hidden says that Chrome may not draw all of the page.
        async where() {
            const paused = !!labels && !(hidden && (await request('Browser.getWindowForTarget')).bounds.windowState === 'minimized');
            const { url, urlFragment = '' } = await frame();
            // Chrome reports the fragment apart from the address.
            return { href: new URL(url + urlFragment).href, version, hidden, paused };
        },
        async call(name, args = [], gesture = false) {
            try {
                if (!context) {
                    const { executionContextId } = await request('Page.createIsolatedWorld', { frameId: (await frame()).id, worldName: 'voxt-task' });
                    await request('Runtime.callFunctionOn', { executionContextId, functionDeclaration: 'function(){' + world + '\n}' });
                    context = executionContextId;
                }
                const { result, exceptionDetails } = await request('Runtime.callFunctionOn', {
                    executionContextId: context,
                    userGesture: gesture,
                    returnByValue: true,
                    functionDeclaration: function (name, args, marked) {
                        // The marker must be on the page while the task uses it.
                        if (marked && !globalThis.voxtBackground(name === 'read')) return { error: 'Paused' };
                        return globalThis.voxtPage[name](...args);
                    }.toString(),
                    arguments: [name, args, !!labels && ['read', 'facts', 'preview', 'act'].includes(name)].map((value) => ({ value })),
                });
                return exceptionDetails ? { error: 'Page changed' } : result.value;
            } catch (error) {
                context = undefined;
                throw error;
            }
        },
        // Chrome stops drawing a minimized window, and many pages add the rows of a
        // list only as they are drawn. A picture makes it draw. Nobody keeps it.
        // On Windows Chrome takes no picture of a minimized window and does not
        // answer: the page is read as it is, which where() says may be partial.
        async draw() {
            for (let i = 0, last; labels && i < 8; i++) {
                const picture = request('Page.captureScreenshot', { format: 'jpeg', quality: 1 });
                if (process.platform === 'win32') {
                    picture.catch(() => {});
                    if (!await Promise.race([picture.then(() => true, () => false), pause(1500).then(() => false)])) return;
                } else await picture;
                await pause(wait.ms / 2);
                const length = await evaluate('document.body?.innerText.length');
                if (i > 1 && length === last) return;
                last = length;
            }
        },
        // Names the site in the window. The page can change that, so it never grants access.
        async mark(origin) {
            await attach();
            if (marker) await request('Page.removeScriptToEvaluateOnNewDocument', { identifier: marker });
            ({ identifier: marker } = await request('Page.addScriptToEvaluateOnNewDocument', {
                worldName: 'voxt-task',
                source: '(' + markTask.toString() + ')(' + JSON.stringify(origin) + ',' + JSON.stringify(labels) + ')',
            }));
        },
        // Puts the window away for the task, or gives it back to the user.
        async hide(on = true) {
            const { windowId } = await request('Browser.getWindowForTarget');
            await request('Browser.setWindowBounds', { windowId, bounds: { windowState: on ? 'minimized' : 'normal' } });
            hidden = false;
            // macOS can acknowledge minimization before the window has finished moving.
            for (let i = 0; on && i < 30; i++) {
                const now = await request('Browser.getWindowForTarget');
                if (now.windowId !== windowId) return false;
                if (now.bounds.windowState === 'minimized') return hidden = true;
                await pause(50);
            }
            if (on) throw Error('Task browser paused. Stop and ask the user to check the task window.');
            return false;
        },
    };
    return driver;
}
