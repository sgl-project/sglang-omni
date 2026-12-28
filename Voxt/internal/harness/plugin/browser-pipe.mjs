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
