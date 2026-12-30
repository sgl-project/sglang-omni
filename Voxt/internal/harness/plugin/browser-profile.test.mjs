import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { EventEmitter } from 'node:events';
import fs, { lstat, mkdtemp, realpath, rm, symlink, writeFile, readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, sep } from 'node:path';
import test from 'node:test';

import { acquireProfile } from './browser-profile.mjs';
import { launch } from './browser.mjs';

const gmail = 'https://mail.google.com';
const labels = { site: 'Site', active: 'Active', paused: 'Paused', outside: 'Outside' };
const windows = process.platform === 'win32';
const browserRoot = windows ? join('AppData', 'Local', 'Voxt', 'TaskBrowser') : join('Library', 'Application Support', 'Voxt', 'TaskBrowser');

async function tempHome(t) {
    const original = process.env.HOME, profile = process.env.USERPROFILE;
    const home = await realpath(await mkdtemp(join(tmpdir(), 'voxt-profile-test-')));
    process.env.HOME = home;
    process.env.USERPROFILE = home; // os.homedir on Windows
    t.after(async () => {
        if (original === undefined) delete process.env.HOME;
        else process.env.HOME = original;
        if (profile === undefined) delete process.env.USERPROFILE;
        else process.env.USERPROFILE = profile;
        await rm(home, { recursive: true, force: true, maxRetries: 3 });
    });
    return home;
}

test('mailbox profiles are private, exclusive, host-scoped and separate from disposable storage', async t => {
    const home = await tempHome(t);
    for (const origin of ['http://mail.google.com', 'https://..', 'https://[::1]', gmail + ':8443', gmail + '/path']) {
        await assert.rejects(acquireProfile(origin), /approved site/);
    }
    const profile = await acquireProfile(gmail);
    assert.equal(profile.dir, join(home, browserRoot, 'mail.google.com'));
    if (!windows) assert.equal((await lstat(profile.dir)).mode & 0o777, 0o700);
    await writeFile(join(profile.dir, 'test'), 'fixture');
    await assert.rejects(acquireProfile(gmail), /busy/);
    const other = await acquireProfile('https://outlook.live.com');
    assert.notEqual(other.dir, profile.dir);
    await other.release();
    const temporary = await acquireProfile();
    assert.notEqual(temporary.dir, profile.dir);
    await temporary.release();
    await assert.rejects(lstat(temporary.dir), { code: 'ENOENT' });
    await profile.release();
    const second = await acquireProfile(gmail);
    assert.equal(await readFile(join(second.dir, 'test'), 'utf8'), 'fixture');
    await second.release();
    await symlink(home, join(profile.dir, '..', 'outlook.office.com'), 'junction'); // a link Windows users can make
    await assert.rejects(acquireProfile('https://outlook.office.com'), /Unsafe/);
});

test('only an opted-in visible mailbox keeps its profile, and close waits for the process to exit', async t => {
    const home = await tempHome(t);
    t.mock.method(fs, 'access', async () => {});
    let args, child;
    t.mock.method(childProcess, 'spawn', (_, flags) => {
        args = flags;
        child = Object.assign(new EventEmitter(), { stdio: [], pid: 1, exitCode: null, signalCode: null });
        return child;
    });
    const enabled = { ...labels, rememberMail: 'true' };
    for (const [visible, config, origin, keep] of [
        [false, enabled, gmail, false], [true, labels, gmail, false],
        [true, enabled, undefined, false], [true, enabled, gmail, true], [true, enabled, gmail, true],
    ]) {
        const browser = await launch(visible, config, origin && { id: 'once:1', hosts: [new URL(origin).hostname] });
        const dir = args.find(arg => arg.startsWith('--user-data-dir=')).slice('--user-data-dir='.length);
        assert.ok(dir.startsWith(join(home, browserRoot) + sep));
        assert.ok(args.includes('--disk-cache-dir=' + join(dir, 'cache')));
        assert.equal(args.includes('--incognito'), !keep);
        assert.equal(args.includes('--headless=new'), !visible);
        assert.equal(args.includes('--use-mock-keychain'), !keep, 'only a kept profile has something for the keychain');
        const closing = browser.close();
        if (keep) await assert.rejects(acquireProfile(gmail), /busy/);
        child.exitCode = 0;
        child.emit('exit');
        await closing;
        if (keep) assert.ok((await lstat(dir)).isDirectory());
        else await assert.rejects(lstat(dir), { code: 'ENOENT' });
    }
    t.mock.method(childProcess, 'spawn', () => { throw Error('Failed to spawn'); });
    await assert.rejects(launch(true, enabled, { id: 'once:1', hosts: ['mail.google.com'] }), /Failed to spawn/);
    const retry = await acquireProfile(gmail);
    await retry.release();
});
