import childProcess from 'node:child_process';
import fs, { lstat, mkdir, mkdtemp, realpath, rm, rmdir } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const mailboxes = new Set(['mail.google.com', 'outlook.live.com', 'outlook.office.com', 'outlook.office365.com', 'outlook.cloud.microsoft']);

// Mail can be sent from here. These windows never get a choice for the whole site.
export function mailboxOrigin(url) {
    return url.protocol === 'https:' && !url.port && mailboxes.has(url.hostname);
}

async function privateDirectory(path) {
    await mkdir(path, { mode: 0o700, recursive: true });
    const info = await lstat(path);
    if (!info.isDirectory() || info.uid !== process.getuid() || (info.mode & 0o077) || await realpath(path) !== path)
        throw Error('Unsafe Voxt browser directory. Stop here.');
}

// Only an explicitly approved sign-in window can use a persistent profile.
// Ordinary browsing, including the initial redirect check, always starts fresh.
export async function acquireProfile(origin) {
    if (origin && !/^https:\/\/[a-z0-9-]+(?:\.[a-z0-9-]+)+$/.test(origin)) throw Error('Expected an approved site.');
    const home = await realpath(homedir());
    const root = join(home, 'Library', 'Application Support', 'Voxt', 'TaskBrowser');
    await privateDirectory(root);
    if (!origin) {
        const dir = await mkdtemp(join(root, 'temporary-'));
        return { dir, release: () => rm(dir, { recursive: true, force: true, maxRetries: 3 }) };
    }
    const dir = join(root, new URL(origin).hostname);
    await privateDirectory(dir);
    // Never let a second launch forward its command to the existing window.
    // A stale lease after a hard crash requires manual removal with Chrome closed.
    const lease = dir + '.in-use';
    try {
        await mkdir(lease, { mode: 0o700 });
    } catch (error) {
        if (error.code === 'EEXIST') throw Error('Voxt sign-in profile is busy. Stop and ask the user to close the other task.');
        throw error;
    }
    return { dir, origin, release: () => rmdir(lease) };
}

export async function startChrome(visible, origin) {
    await fs.access(chrome).catch(() => {
        throw Error('Google Chrome is not installed in Applications');
    });
    const profile = await acquireProfile(visible ? origin : undefined);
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
                ...(profile.origin ? [] : ['--incognito']),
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
