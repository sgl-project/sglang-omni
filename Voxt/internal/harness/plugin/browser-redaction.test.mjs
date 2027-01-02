import assert from 'node:assert/strict';
import test from 'node:test';
import { taskBrowser } from './browser.mjs';

const base = 'https://code.example';
const callback = base + '/callback?code=FAKE-CODE&state=fake';

function driver(link = callback, redirect = callback) {
    let href = base + '/';
    return {
        changed() {},
        async close() {},
        async open(url) { href = url.endsWith('/start') ? redirect : url; },
        async draw() {},
        async where() { return { href, version: 1, paused: false }; },
        async call(name) {
            assert.equal(name, 'read');
            return {
                ok: {
                    stamp: 'read-1',
                    page: {
                        href,
                        videos: [],
                        text: 'Fake page',
                        truncated: false,
                        longer: false,
                        controls: [{ id: '1', type: 'link', label: 'Ordinary page', href: link }],
                    },
                },
            };
        },
    };
}

for (const hosts of [undefined, ['code.example']]) {
    const browser = hosts ? 'a signed-in browser' : 'the isolated browser';
    test(`a sign-in code never reaches the model from a redirect in ${browser}`, async () => {
        const d = driver();
        const tool = taskBrowser(d, false, hosts);
        const said = await tool.run({ action: 'open', url: base + '/start' }, AbortSignal.timeout(5000));
        assert.doesNotMatch(said, /FAKE-CODE/);
        assert.match(said, /holds sign-in data/);
    });

    test(`a sign-in code never reaches the model from read links in ${browser}`, async () => {
        const d = driver();
        const tool = taskBrowser(d, false, hosts);
        await tool.run({ action: 'open', url: base + '/mail' }, AbortSignal.timeout(5000));
        const page = JSON.parse(await tool.run({ action: 'read', url: base + '/mail' }, AbortSignal.timeout(5000)));
        assert.doesNotMatch(JSON.stringify(page), /FAKE-CODE/);
        assert.deepEqual(page.links ?? [], []);
    });
}

test('an ordinary address and its links are still readable', async () => {
    const ordinary = base + '/mail/list?q=ordinary&page=2';
    const d = driver(ordinary);
    const tool = taskBrowser(d, false, undefined);
    const opened = await tool.run({ action: 'open', url: ordinary }, AbortSignal.timeout(5000));
    assert.equal(opened, 'Navigation started. Read the requested URL separately.');
    const page = JSON.parse(await tool.run({ action: 'read', url: ordinary }, AbortSignal.timeout(5000)));
    assert.equal(page.text, 'Fake page');
    assert.deepEqual(page.links, [['Ordinary page', '/mail/list?q=ordinary&page=2']]);
});

for (const path of [
    '/search?q=lamp&page_token=CAoQAA',
    '/videos?nextPageToken=EAAa',
    '/support?ticket=48213',
    '/promo?code=SPRING10',
    '/talks?session=42',
]) {
    test(`an isolated browser keeps the ordinary address ${path}`, async () => {
        const d = driver(base + path);
        const tool = taskBrowser(d, false, undefined);
        const opened = await tool.run({ action: 'open', url: base + path }, AbortSignal.timeout(5000));
        assert.equal(opened, 'Navigation started. Read the requested URL separately.');
        const page = JSON.parse(await tool.run({ action: 'read', url: base + path }, AbortSignal.timeout(5000)));
        assert.equal(page.text, 'Fake page');
        assert.deepEqual(page.links, [['Ordinary page', path]]);
    });
}

test('an ordinary redirect keeps its pagination and business query', async () => {
    const target = base + '/list?page=2&ticket=48213';
    const d = driver(callback, target);
    const tool = taskBrowser(d, false, undefined);
    const said = await tool.run({ action: 'open', url: base + '/start' }, AbortSignal.timeout(5000));
    assert.equal(said, 'Navigation started. The page is now at ' + target + ' . Use that exact URL to read it.');
});

test('a sign-in callback still redacts a business-looking ticket key', async () => {
    const d = driver(callback, base + '/callback?ticket=48213');
    const tool = taskBrowser(d, false, undefined);
    const said = await tool.run({ action: 'open', url: base + '/start' }, AbortSignal.timeout(5000));
    assert.doesNotMatch(said, /48213/);
    assert.match(said, /holds sign-in data/);
});

for (const path of ['/auth-callback?code=FAKE-CODE', '/?code=FAKE-CODE', '/#access_token=FAKE-TOKEN']) {
    test(`an isolated browser never returns sign-in data from ${path}`, async () => {
        const d = driver(callback, base + path);
        const tool = taskBrowser(d, false, undefined);
        const said = await tool.run({ action: 'open', url: base + '/start' }, AbortSignal.timeout(5000));
        assert.doesNotMatch(said, /FAKE-CODE|FAKE-TOKEN/);
        assert.match(said, /holds sign-in data/);
    });

    test(`an isolated browser filters the sign-in return link ${path}`, async () => {
        const d = driver(base + path);
        const tool = taskBrowser(d, false, undefined);
        await tool.run({ action: 'open', url: base + '/mail' }, AbortSignal.timeout(5000));
        const page = JSON.parse(await tool.run({ action: 'read', url: base + '/mail' }, AbortSignal.timeout(5000)));
        assert.deepEqual(page.links ?? [], []);
    });
}

test('a history return is redacted by the moved-address result', async () => {
    const d = driver(callback, base + '/?code=FAKE-CODE');
    const tool = taskBrowser(d, false, undefined);
    await tool.run({ action: 'open', url: base + '/start' }, AbortSignal.timeout(5000));
    const said = await tool.moved(new URL(base + '/start'), AbortSignal.timeout(5000));
    assert.doesNotMatch(said, /FAKE-CODE/);
    assert.match(said, /holds sign-in data/);
});

for (const path of [
    '/app#access_token=FAKE-TOKEN',
    '/dashboard#id_token=FAKE-TOKEN',
    '/signin-oidc?code=FAKE-CODE',
    '/redirect#refresh_token=FAKE-TOKEN',
]) {
    test(`an isolated browser never returns non-root sign-in data from ${path}`, async () => {
        const d = driver(callback, base + path);
        const tool = taskBrowser(d, false, undefined);
        const said = await tool.run({ action: 'open', url: base + '/start' }, AbortSignal.timeout(5000));
        assert.doesNotMatch(said, /FAKE-CODE|FAKE-TOKEN/);
        assert.match(said, /holds sign-in data/);
    });

    test(`an isolated browser filters the non-root sign-in return link ${path}`, async () => {
        const d = driver(base + path);
        const tool = taskBrowser(d, false, undefined);
        await tool.run({ action: 'open', url: base + '/mail' }, AbortSignal.timeout(5000));
        const page = JSON.parse(await tool.run({ action: 'read', url: base + '/mail' }, AbortSignal.timeout(5000)));
        assert.deepEqual(page.links ?? [], []);
    });
}

test('a non-root ordinary pagination address keeps its query and links', async () => {
    const path = '/dashboard?page_token=CAoQAA&page=2';
    const d = driver(base + path);
    const tool = taskBrowser(d, false, undefined);
    const opened = await tool.run({ action: 'open', url: base + path }, AbortSignal.timeout(5000));
    assert.equal(opened, 'Navigation started. Read the requested URL separately.');
    const page = JSON.parse(await tool.run({ action: 'read', url: base + path }, AbortSignal.timeout(5000)));
    assert.equal(page.text, 'Fake page');
    assert.deepEqual(page.links, [['Ordinary page', path]]);
});
