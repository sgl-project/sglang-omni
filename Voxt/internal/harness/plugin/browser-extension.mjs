// Drives one page in the user's own Chrome, through the Voxt extension and its host. The page has a connection of its
// own, whose end closes it. Voxt grants each step to the host: nothing here can.
import { lstat, realpath } from 'node:fs/promises';
import { createConnection } from 'node:net';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { pause, wait } from './browser-pipe.mjs';

const why = {
    paused: 'Task browser paused. The user took over its page in their Chrome. Stop and ask them to choose Continue there when they are done.',
    closed: 'The user or Voxt closed this page in the user’s Chrome. Do not open it again in any browser. Tell the user.',
    slow: 'The page did not load in time, and nothing of it was read. Open it again or tell the user.',
    'not granted': 'Voxt did not allow this step in the user’s Chrome. Tell the user.',
};

export async function extensionDriver(session, origin) {
    let socket;
    try {
        const root = join(await realpath(homedir()), 'Library/Application Support/Voxt/ChromeBridge'), path = join(root, 'bridge.sock');
        const dir = await lstat(root), sock = await lstat(path);
        if (!dir.isDirectory() || !sock.isSocket() || await realpath(root) !== root ||
            [dir, sock].some((stat) => stat.uid !== process.getuid() || (stat.mode & 0o077))) throw Error();
        socket = createConnection(path);
    } catch {
        throw missing();
    }
    let closed = false, opened = false, version = 0, waiting, last = Promise.resolve();
    const close = async () => {
        closed = true;
        socket.destroy();
        waiting?.reject(Error('Task browser closed'));
        waiting = undefined;
    };
    for (const event of ['error', 'close', 'end']) socket.on(event, close);
    createInterface({ input: socket }).on('error', close).on('line', (line) => {
        waiting?.resolve(line);
        waiting = undefined;
    });
    // One request at a time, as the host answers them.
    const ask = (message) => last = last.catch(() => {}).then(async () => {
        if (closed) throw Error('Task browser closed');
        const reply = JSON.parse(await new Promise((resolve, reject) => {
            waiting = { resolve, reject };
            socket.write(JSON.stringify(message) + '\n');
        }));
        if (!reply.ok) throw Object.assign(Error(why[reply.error] ?? 'Page changed or Chrome refused. Read the page again.'), { ended: reply.error === 'closed' });
        return reply;
    });
    const timer = setTimeout(close, 5000);
    const hello = await ask({ session, origin }).catch(() => { throw missing(); }).finally(() => clearTimeout(timer));
    const driver = {
        account: 'chrome:' + hello.account,
        gesture: false, // Chrome takes no click of an extension for the user's own
        close,
        closed: () => closed,
        async open(url) {
            await ask({ action: 'open', url });
            opened = true;
        },
        async where() {
            if (!opened) return { href: 'about:blank', version, hidden: false, paused: false };
            const now = (await ask({ action: 'where' })).result;
            if (now.version !== version) driver.changed?.();
            version = now.version;
            return now;
        },
        show: () => ask({ action: 'show' }),
        call: async (name, args = []) => (await ask({ action: 'call', name, args })).result,
        async loaded() {
            for (let i = 0; i < 30; i++) {
                const { ok = -1 } = await driver.call('settled');
                if (ok !== -1) return;
                await pause(100);
            }
        },
        // Waits until the text stops growing. Behind another tab a page is not drawn, and a read says that more can be there.
        async draw() {
            for (let i = 0, before; i < 8; i++) {
                const { ok } = await driver.call('settled');
                if (i && ok === before) return;
                before = ok;
                await pause(wait.ms / 2);
            }
        },
    };
    return driver;
}

const missing = () => Error('Voxt is not connected to the user’s Chrome. Stop and tell the user to choose Connect in the Voxt extension there, or Voxt’s own browser in the settings for tasks. Do not use another browser instead.');
