// One connection and one new extension-owned tab per foreground task.
// Disconnect is also a cancellation signal to the native host.
import { randomUUID } from 'node:crypto';
import { lstat, realpath } from 'node:fs/promises';
import { createConnection } from 'node:net';
import { homedir } from 'node:os';
import { join } from 'node:path';

const unavailable = 'Connect the Voxt extension in Chrome, then start a new task.';
const refused = 'The Chrome task was blocked, paused or stopped. Ask the user before trying again.';

// Use the same checks before showing a Voxt prompt and again at dispatch.
export function checkAction({ action, url: raw }, target) {
    const url = new URL(raw);
    if (url.protocol !== 'https:' || url.port || url.username || url.password || url.search ||
        (url.hash && url.hash !== '#inbox') || url.href.length > 2048 ||
        !(action === 'open' && !target || action === 'read' && url.href === target)) {
        throw Error('Chrome extension tasks can only open and read one approved HTTPS page.');
    }
}

export async function extensionBrowser(onDisconnect) {
    const root = join(await realpath(homedir()), 'Library/Application Support/Voxt/ChromeBridge');
    const path = join(root, 'bridge.sock');
    try {
        const dir = await lstat(root);
        const sock = await lstat(path);
        if (!dir.isDirectory() || !sock.isSocket() || await realpath(root) !== root ||
            [dir, sock].some(stat => stat.uid !== process.getuid() || (stat.mode & 0o077))) throw Error();
    } catch {
        throw Error(unavailable);
    }
    const session = randomUUID();
    const socket = createConnection(path);
    let target, pending, closed = false;
    function close() {
        if (closed) return;
        closed = true;
        onDisconnect?.();
        socket.destroy();
        pending?.finish(Error(refused));
    }
    socket.on('end', close);
    socket.on('error', close);
    socket.on('close', close);
    socket.setEncoding('utf8');
    socket.on('data', part => {
        if (!pending) return close();
        pending.text += part;
        if (Buffer.byteLength(pending.text) > 65536) return close();
        if (!pending.text.includes('\n')) return;
        try {
            const response = JSON.parse(pending.text);
            if (response.id !== pending.id || response.session !== session || response.ok !== true ||
                typeof response.result !== 'string') return close();
            if (pending.action === 'read') {
                const result = JSON.parse(response.result);
                if (typeof result.text !== 'string' || result.text.length > 4096 || !Array.isArray(result.controls) ||
                    result.controls.length !== 0 || typeof result.truncated !== 'boolean') return close();
                pending.finish(null, JSON.stringify({ text: result.text, controls: [], truncated: result.truncated }));
            } else {
                pending.finish(null, 'Navigation started. Read the requested URL separately.');
            }
        } catch { close(); }
    });
    async function run(args, signal) {
        signal.throwIfAborted();
        check(args);
        const action = args.action;
        target = new URL(args.url).href;
        return new Promise((resolve, reject) => {
            const id = randomUUID();
            const timer = setTimeout(close, action === 'open' ? 65000 : 20000);
            signal.addEventListener('abort', close, { once: true });
            pending = { action, id, text: '', finish(error, result) {
                clearTimeout(timer);
                signal.removeEventListener('abort', close);
                pending = undefined;
                if (error) reject(error);
                else resolve(result);
            }};
            socket.write(JSON.stringify({ session, id, action, url: target }) + '\n');
        });
    }
    function check(args) {
        if (closed || pending) throw Error(refused);
        checkAction(args, target);
    }
    return { run, check, close() {
        // Host cleanup after a completed task is not a refusal.
        onDisconnect = undefined;
        close();
    } };
}
