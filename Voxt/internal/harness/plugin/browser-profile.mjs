import childProcess from 'node:child_process';
import fs, { lstat, mkdir, mkdtemp, realpath, rm, rmdir } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { systemEnv } from './system-env.mjs';

const windows = process.platform === 'win32';

// Google Chrome where its installer puts it: for all users, or for this
// one on Windows.
async function findChrome() {
    const places = windows
        ? [process.env.ProgramFiles, process.env['ProgramFiles(x86)'], process.env.LOCALAPPDATA]
            .filter(Boolean).map((root) => join(root, 'Google', 'Chrome', 'Application', 'chrome.exe'))
        : ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'];
    for (const path of places) {
        if (await fs.access(path).then(() => true, () => false)) return path;
    }
    throw Error(windows ? 'Google Chrome is not installed' : 'Google Chrome is not installed in Applications');
}

// A Windows folder in the user's own AppData is theirs by its inherited
// security; its owner and mode bits say nothing there.
async function privateDirectory(path) {
    await mkdir(path, { mode: 0o700, recursive: true });
    const info = await lstat(path);
    const theirs = windows || (info.uid === process.getuid() && !(info.mode & 0o077));
    if (!info.isDirectory() || !theirs || await realpath(path) !== path)
        throw Error('Unsafe Voxt browser directory. Stop here.');
}

// Only an explicitly approved sign-in window can use a persistent profile.
// Ordinary browsing, including the initial redirect check, always starts fresh.
export async function acquireProfile(origin) {
    if (origin && !/^https:\/\/[a-z0-9-]+(?:\.[a-z0-9-]+)+$/.test(origin)) throw Error('Expected an approved site.');
    const home = await realpath(homedir());
    const root = windows ? join(home, 'AppData', 'Local', 'Voxt', 'TaskBrowser') : join(home, 'Library', 'Application Support', 'Voxt', 'TaskBrowser');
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
    const chrome = await findChrome();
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
                // A profile that is thrown away has nothing for the keychain.
                ...(profile.origin ? [] : ['--incognito', '--use-mock-keychain', '--password-store=basic']),
                '--window-size=820,640',
                'about:blank',
            ],
            { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'], windowsHide: true, env: { ...systemEnv(), HOME, LANG, TMPDIR, PATH } },
        );
        return { child, profile };
    } catch (error) {
        await profile.release();
        throw error;
    }
}
