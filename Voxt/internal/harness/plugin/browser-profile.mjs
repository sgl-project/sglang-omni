import childProcess from 'node:child_process';
import fs, { lstat, mkdir, mkdtemp, open, readdir, readFile, readlink, realpath, rename, rm } from 'node:fs/promises';
import { constants } from 'node:fs';
import { homedir } from 'node:os';
import { basename, join } from 'node:path';

const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const hostname = /^[a-z0-9-]+(?:\.[a-z0-9-]+)+$/;

// Chrome refuses a profile with a link in its path, so a folder must be its own real path.
async function privateDirectory(path, create = true) {
    let created;
    if (create) created = await mkdir(path, { mode: 0o700, recursive: true });
    const info = await lstat(path);
    if (!info.isDirectory() || info.uid !== process.getuid() || (info.mode & 0o077) || await realpath(path) !== path)
        throw Error('Unsafe Voxt browser directory. Stop here.');
    return !!created;
}

const taskBrowsers = async () => join(await realpath(homedir()), 'Library', 'Application Support', 'Voxt', 'TaskBrowser');

// The saved sign-in that a page belongs to: { name, id, hosts }. Voxt writes voxt-site.json once the user signed in and
// wanted it kept. A folder without that file is never used.
export async function savedSite(url) {
    if (url.protocol !== 'https:' || url.port) return;
    const root = await taskBrowsers();
    for (const name of await readdir(root).catch(() => [])) {
        if (!hostname.test(name) || name.endsWith('.lock')) continue;
        try {
            const site = await readSite(join(root, name));
            if (!site?.hosts.includes(url.hostname)) continue;
            await privateDirectory(join(root, name), false);
            return { name, ...site, saved: true };
        } catch {} // not in a way to trust
    }
}

async function readSite(dir) {
    try {
        const { id, hosts } = JSON.parse(await readFile(join(dir, 'voxt-site.json'), 'utf8'));
        if (/^[\w-]{8,64}$/.test(id) && Array.isArray(hosts)) return { id, hosts };
    } catch {} // not saved
}

// The kernel frees the lock with this process, however it ends. Voxt takes the same one before it forgets the site.
async function lockProfile(dir) {
    const busy = () => Object.assign(Error('Another task is using the saved sign-in for this site. Tell the user.'), { busy: true });
    let lock;
    try {
        const { O_RDWR, O_CREAT, O_NONBLOCK, O_NOFOLLOW } = constants;
        lock = await open(dir + '.lock', O_RDWR | O_CREAT | O_NONBLOCK | O_NOFOLLOW | 0x20, 0o600); // O_EXLOCK
    } catch (error) {
        throw error.code === 'EAGAIN' ? busy() : error;
    }
    // Chrome can outlive the task that started it. A second one would only pass its command on to the first.
    const pid = Number((await readlink(join(dir, 'SingletonLock')).catch(() => '')).split('-').at(-1));
    let alive = false;
    try {
        alive = pid > 0 && process.kill(pid, 0);
    } catch (error) {
        alive = error.code === 'EPERM';
    }
    if (!alive) return lock;
    await lock.close();
    throw busy();
}

// A site with a name has a profile of its own that is kept. Anything else starts fresh and leaves nothing.
// saved: the user allowed the sign-in that is there. It must still be that one, by its id.
export async function acquireProfile({ name, id, saved } = {}) {
    if (name !== undefined && !hostname.test(name)) throw Error('Expected an approved site.');
    const root = await taskBrowsers();
    await privateDirectory(root);
    if (!name) {
        const dir = await mkdtemp(join(root, 'temporary-'));
        return { dir, keep() {}, release: () => rm(dir, { recursive: true, force: true, maxRetries: 3 }) };
    }
    const dir = join(root, name);
    const lock = await lockProfile(dir);
    let created = false, old;
    // A sign-in that did not succeed leaves no folder behind.
    const release = async () => {
        if (created) for (const path of [dir, dir + '.lock']) await rm(path, { recursive: true, force: true, maxRetries: 3 });
        if (created && old) await rename(old, dir);
        await lock.close();
    };
    try {
        created = await privateDirectory(dir);
        const now = await readSite(dir);
        if (now ? now.id !== id : saved)
            throw Object.assign(Error('The saved sign-in for this site has changed. Open the page again.'), { busy: true });
        // One that no task may use stays as it is, in the settings too, under another name.
        if (!now && !created) {
            let aside = join(root, 'old.' + name);
            while (await lstat(aside).catch(() => {})) aside = join(root, 'old.' + basename(aside));
            await rename(dir, aside);
            old = aside;
            created = await privateDirectory(dir);
        }
        // Chrome drops the cookies of a session unless it restores that session, and restoring
        // also loads its old tabs with the account. Without the tabs only the cookies are left.
        for (const file of await readdir(join(dir, 'Default')).catch(() => [])) {
            if (file.startsWith('Sessions')) await rm(join(dir, 'Default', file), { recursive: true, force: true, maxRetries: 3 });
        }
        return { dir, name, keep() { created = false; }, release };
    } catch (error) {
        await release();
        throw error;
    }
}

export async function startChrome(visible, site) {
    await fs.access(chrome).catch(() => {
        throw Error('Google Chrome is not installed in Applications');
    });
    const profile = await acquireProfile(site);
    const { HOME, LANG, TMPDIR, PATH } = process.env;
    try {
        const child = childProcess.spawn(
            chrome,
            [
                '--user-data-dir=' + profile.dir,
                '--disk-cache-dir=' + join(profile.dir, 'cache'),
                '--remote-debugging-pipe',
                '--no-first-run',
                '--no-default-browser-check',
                '--disable-sync',
                '--disable-background-networking',
                '--disable-extensions',
                '--disable-component-update',
                ...(visible ? [] : ['--headless=new']),
                '--mute-audio',
                // A profile that is thrown away has nothing for the keychain.
                ...(profile.name ? ['--restore-last-session'] : ['--incognito', '--use-mock-keychain', '--password-store=basic']),
                '--window-size=820,640',
                'about:blank',
            ],
            { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'], env: { HOME, LANG, TMPDIR, PATH } },
        );
        return { child, profile };
    } catch (error) {
        await profile.release();
        throw error;
    }
}
