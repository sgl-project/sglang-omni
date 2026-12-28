import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { EventEmitter } from 'node:events';
import fs, { access, lstat, mkdir, mkdtemp, readFile, realpath, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import { acquireProfile, savedSite } from './browser-profile.mjs';
import { launch } from './browser.mjs';

const host = 'mail.google.com';
const id = 'some-long-id';
const labels = { site: 'Site', active: 'Active', paused: 'Paused', outside: 'Outside' };

async function tempHome(t) {
    const original = process.env.HOME;
    const home = await realpath(await mkdtemp(join(tmpdir(), 'voxt-profile-test-')));
    process.env.HOME = home;
    t.after(async () => {
        if (original === undefined) delete process.env.HOME;
        else process.env.HOME = original;
        await rm(home, { recursive: true, force: true, maxRetries: 3 });
    });
    return home;
}

const folder = home => join(home, 'Library/Application Support/Voxt/TaskBrowser');

test('profiles are private, exclusive, one for each site and separate from disposable storage', async t => {
    const home = await tempHome(t);
    for (const name of ['https://' + host, '..', '[::1]', host + ':8443', host + '/path', 'localhost']) {
        await assert.rejects(acquireProfile({ name }), /approved site/);
    }
    const profile = await acquireProfile({ name: host, id });
    assert.equal(profile.dir, join(folder(home), host));
    assert.equal((await lstat(profile.dir)).mode & 0o777, 0o700);
    await writeFile(join(profile.dir, 'test'), 'fixture');
    await assert.rejects(acquireProfile({ name: host, id }), { busy: true });
    const other = await acquireProfile({ name: 'outlook.live.com' });
    assert.notEqual(other.dir, profile.dir);
    await other.release();
    await assert.rejects(lstat(other.dir), { code: 'ENOENT' }, 'a sign-in that did not succeed leaves no folder');
    await assert.rejects(lstat(other.dir + '.lock'), { code: 'ENOENT' });
    const temporary = await acquireProfile();
    assert.notEqual(temporary.dir, profile.dir);
    await temporary.release();
    await assert.rejects(lstat(temporary.dir), { code: 'ENOENT' });
    profile.keep();
    await writeFile(join(profile.dir, 'voxt-site.json'), JSON.stringify({ id, hosts: [host] }));
    await mkdir(join(profile.dir, 'Default/Sessions_Encrypted'), { recursive: true });
    await writeFile(join(profile.dir, 'Default/Cookies'), 'fixture');
    await profile.release();
    const second = await acquireProfile({ name: host, id });
    assert.equal(await readFile(join(second.dir, 'test'), 'utf8'), 'fixture');
    await access(join(second.dir, 'Default/Cookies'));
    await assert.rejects(access(join(second.dir, 'Default/Sessions_Encrypted')), { code: 'ENOENT' }, 'old tabs do not load again');
    await second.release();
    await lstat(second.dir); // it was there before
    await symlink(home, join(folder(home), 'outlook.office.com'));
    await assert.rejects(acquireProfile({ name: 'outlook.office.com' }), /Unsafe/);
});

test('a killed task frees its profile, and one that lives or whose Chrome lives does not', async t => {
    const home = await tempHome(t);
    const hold = () => new Promise(resolve => {
        const child = childProcess.spawn(process.execPath, ['--input-type=module', '-e',
            `import { acquireProfile } from ${JSON.stringify(new URL('./browser-profile.mjs', import.meta.url).href)};
             (await acquireProfile({ name: '${host}' })).keep(); console.log('held'); setInterval(() => {}, 1000);`], { env: { HOME: home }, stdio: ['ignore', 'pipe', 'inherit'] });
        child.stdout.once('data', () => resolve(child));
    });
    const child = await hold();
    await assert.rejects(acquireProfile({ name: host, id }), { busy: true });
    child.kill('SIGKILL');
    await new Promise(resolve => child.once('exit', resolve));
    await (await acquireProfile({ name: host, id })).release();
    const link = join(folder(home), host, 'SingletonLock');
    await symlink('this-mac.local-' + process.pid, link);
    await assert.rejects(acquireProfile({ name: host, id }), { busy: true });
    await rm(link);
    await symlink('this-mac.local-' + child.pid, link);
    await (await acquireProfile({ name: host, id })).release();
});

test('only a folder that Voxt marked is a saved sign-in, by the exact host', async t => {
    const home = await tempHome(t);
    const save = async (name, text) => {
        await mkdir(join(folder(home), name), { recursive: true, mode: 0o700 });
        await writeFile(join(folder(home), name, 'voxt-site.json'), text);
    };
    const saved = url => savedSite(new URL(url));
    assert.equal(await saved('https://outlook.com/'), undefined, 'nothing is there yet');
    await save('outlook.com', '{"id":"first-id","hosts":["outlook.com","outlook.live.com"]}');
    await save('news.example', '{"id":"other-id","hosts":["news.example"]}');
    await save('broken.example', '{"id":"x","hosts":["broken.example"]}');
    await mkdir(join(folder(home), 'old.example'), { mode: 0o700 });
    for (const url of ['https://outlook.com/mail', 'https://outlook.live.com/']) assert.equal((await saved(url)).id, 'first-id', url);
    assert.equal((await saved('https://news.example/')).name, 'news.example');
    for (const url of ['https://login.live.com/', 'http://outlook.com/', 'https://outlook.com:8443/', 'https://broken.example/', 'https://old.example/', 'https://live.com/'])
        assert.equal(await saved(url), undefined, url);
});

test('a sign-in is used only while it is the one the user allowed', async t => {
    const home = await tempHome(t), dir = join(folder(home), host), url = new URL('https://' + host);
    const save = async id => {
        await mkdir(dir, { recursive: true, mode: 0o700 });
        await writeFile(join(dir, 'voxt-site.json'), JSON.stringify({ id, hosts: [host] }));
    };
    await save(id);
    const allowed = await savedSite(url);
    await (await acquireProfile(allowed)).release();
    // Forgotten while the question was open, and then another one was saved.
    await rm(dir, { recursive: true });
    await assert.rejects(acquireProfile(allowed), /has changed/);
    await assert.rejects(lstat(dir), { code: 'ENOENT' });
    await save('another-id');
    await assert.rejects(acquireProfile(allowed), /has changed/);
    await assert.rejects(acquireProfile({ name: host, id }), /has changed/, 'a new one never replaces one that was saved meanwhile');
    assert.equal((await savedSite(url)).id, 'another-id');
});

test('a profile of an earlier Voxt is not used for a new sign-in', async t => {
    const home = await tempHome(t), dir = join(folder(home), host), aside = join(folder(home), 'old.' + host);
    await mkdir(dir, { recursive: true, mode: 0o700 });
    await writeFile(join(dir, 'Cookies'), 'old');
    const failed = await acquireProfile({ name: host, id });
    await assert.rejects(access(join(dir, 'Cookies')), { code: 'ENOENT' });
    await failed.release();
    assert.equal(await readFile(join(dir, 'Cookies'), 'utf8'), 'old', 'back as it was');
    const kept = await acquireProfile({ name: host, id });
    kept.keep();
    await kept.release();
    assert.equal(await readFile(join(aside, 'Cookies'), 'utf8'), 'old');
    await assert.rejects(access(join(dir, 'Cookies')), { code: 'ENOENT' });
});

test('only a named site keeps its profile, and close waits for the process to exit', async t => {
    const home = await tempHome(t);
    t.mock.method(fs, 'access', async () => {});
    let args, child;
    t.mock.method(childProcess, 'spawn', (_, flags) => {
        args = flags;
        child = Object.assign(new EventEmitter(), { stdio: [], pid: 1, exitCode: null, signalCode: null });
        return child;
    });
    const site = { id, name: host, hosts: [host] };
    for (const [visible, wanted] of [[false], [true, { id: 'once:1', hosts: [host] }], [true, site], [false, site]]) {
        const keep = !!wanted?.name;
        const browser = await launch(visible, labels, wanted);
        browser.keep();
        const dir = args.find(arg => arg.startsWith('--user-data-dir=')).slice('--user-data-dir='.length);
        assert.ok(dir.startsWith(folder(home) + '/'));
        assert.ok(args.includes('--disk-cache-dir=' + join(dir, 'cache')));
        assert.equal(args.includes('--incognito'), !keep);
        assert.equal(args.includes('--headless=new'), !visible);
        assert.equal(args.includes('--use-mock-keychain'), !keep);
        assert.equal(args.includes('--restore-last-session'), keep);
        const closing = browser.close();
        if (keep) await assert.rejects(acquireProfile({ name: host, id }), { busy: true });
        child.exitCode = 0;
        child.emit('exit');
        await closing;
        if (keep) assert.ok((await lstat(dir)).isDirectory());
        else await assert.rejects(lstat(dir), { code: 'ENOENT' });
    }
    t.mock.method(childProcess, 'spawn', () => { throw Error('Failed to spawn'); });
    await assert.rejects(launch(true, labels, site), /Failed to spawn/);
    await (await acquireProfile({ name: host, id })).release();
});
