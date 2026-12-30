import assert from 'node:assert/strict';
import test from 'node:test';
import { taskBrowser } from './browser.mjs';

const base = 'https://code.example';
const callback = base + '/callback?code=FAKE-CODE&state=fake';

function driver(link = callback) {
    let href = base + '/';
    return {
        changed() {},
        async close() {},
        async open(url) { href = url.endsWith('/start') ? callback : url; },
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
