import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { createContext, runInContext } from 'node:vm';
import { launch } from './browser.mjs';

const source = readFileSync(new URL('./browser-world.js', import.meta.url), 'utf8');

// The names that code declares or imports at its top level.
const topNames = text => [...text.matchAll(/^(?:export )?(?:(?:async )?function|const|let|class) (\w+)/gm), ...text.matchAll(/^import \{?([^}'"]+)\}? from/gm)]
    .flatMap(([, names]) => names.split(',').map(name => name.trim().split(' as ').at(-1)));

// Names in the code that it takes from the modules around it: they are not there when it runs in a page.
function outside(text) {
    const names = new Set(['require', 'process', 'Buffer', 'chrome']);
    for (const file of readdirSync(import.meta.dirname)) {
        if (/^(?:browser|marker).*\.mjs$/.test(file) && !file.includes('test')) topNames(readFileSync(new URL(file, import.meta.url), 'utf8')).forEach(name => names.add(name));
    }
    const code = text.replace(/\/\/.*$/gm, '').replace(/'(?:[^'\\\n]|\\.)*'/g, "''");
    const own = new Set([...code.matchAll(/(?:const|let|function) (\w+)/g), ...code.matchAll(/(?:const|let) \{([^}]*)\}/g), ...code.matchAll(/\(\{([^}]*)\}\)/g)]
        .flatMap(([, list]) => list.split(',').map(name => name.trim())));
    return [...names].filter(name => !own.has(name) && new RegExp('(?<![.\\w])' + name + '(?!\\w|\\s*:)').test(code));
}

test('the page code uses nothing from outside its file', () => {
    assert.deepEqual(outside(source), []);
    assert.deepEqual(outside(source.replace('words, \'i\'', 'acts, \'i\'').replace('visible(node)', 'loginURL(node)')), ['acts', 'loginURL']);
    const world = createContext({});
    runInContext(source, world);
    assert.equal(world.voxtPage.version, 1);
    assert.deepEqual(Object.keys(world), ['voxtPage']);
    assert.match(world.voxtPage.read({ url: '' }).error, /not defined/, 'an error is told, not thrown');
});

test('a step touches only the read it belongs to', () => {
    const world = createContext({ location: { href: 'https://a.example/' } });
    runInContext(source, world);
    const url = world.location.href, step = { url, stamp: 'new', id: '1', action: 'click', name: 'Go' };
    for (const which of [{ stamp: 'old' }, { url: url + 'b' }]) {
        world.voxtControls = { href: url, stamp: 'new', nodes: [{ click() { assert.fail('another read'); } }] };
        assert.equal(world.voxtPage.act({ ...step, ...which }).error, 'Another page');
        assert.equal(world.voxtControls, undefined);
    }
});

test('shadow roots, frames, controls without a role and long lists are seen in a real page', { skip: process.env.VOXT_TEST_CHROME !== '1', timeout: 60000 }, async t => {
    const home = realpathSync(mkdtempSync(join(tmpdir(), 'voxt-world-test-'))), original = process.env.HOME;
    const userProfile = process.env.USERPROFILE;
    process.env.HOME = home;
    process.env.USERPROFILE = home; // os.homedir on Windows
    const server = createServer((req, res) => {
        res.setHeader('Content-Type', 'text/html; charset=utf-8');
        const frame = req.url.slice(1);
        if (frame === 'inner') return res.end('Frame text<button onclick="document.body.append(\'pressed\')">In a frame</button>');
        if (frame === 'secret') return res.end('<input type=password>');
        const { port } = server.address();
        if (frame === 'tab') return res.end('<form action=/inner target=_blank><button>Go on</button></form>');
        if (frame === 'other') return res.end('<base target=_blank><form action=/inner><button>Go on</button></form>');
        if (frame === 'button') return res.end('<form action=/inner><button formtarget=other>Go on</button></form>');
        res.end(`Page text
            <form method=post action=/post><input type=email hidden><x-part></x-part></form>
            <div style="cursor:pointer" onclick="this.textContent='opened'"><span>Only looks like one</span></div>
            <div style="cursor:pointer"><button>Real</button></div><label style="cursor:pointer">Words</label>
            <a href="http://[bad">Broken</a><button><img alt="Delete account"></button><button><svg><title>Buy now</title></svg></button>
            <iframe src="/${frame === 'login' ? 'secret' : 'inner'}"></iframe><iframe title=Map width=300 height=200 src="http://localhost:${port}/map"></iframe><iframe width=1 height=1 src="http://localhost:${port}/pixel"></iframe>
            ${frame === 'long' ? '<div role=grid aria-rowcount=40><div role=row>One</div></div>' : ''}
            <script>customElements.define('x-part', class extends HTMLElement { constructor() {
                super(); this.attachShadow({ mode: 'open' }).innerHTML = '<style>b{color:red}</style><b>Shadow text</b><button type=button>In a shadow</button>';
            } })</script>`);
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    const browser = await launch();
    t.after(async () => {
        await browser.close();
        server.closeAllConnections();
        server.close();
        process.env.HOME = original;
        if (userProfile === undefined) delete process.env.USERPROFILE;
        else process.env.USERPROFILE = userProfile;
        rmSync(home, { recursive: true, force: true, maxRetries: 3 });
    });
    const base = 'http://127.0.0.1:' + server.address().port + '/', signal = AbortSignal.timeout(50000);
    const run = (action, path, more) => browser.run({ action, url: base + path, ...more }, signal);
    const read = async path => { await run('open', path); return JSON.parse(await run('read', path)); };
    const page = await read('page');
    for (const text of ['Page text', 'Shadow text', 'Frame text']) assert.equal(page.text.split(text).length, 2, text);
    assert.doesNotMatch(page.text, /color:red/);
    assert.equal(page.incomplete, undefined);
    assert.deepEqual(page.controls.map(c => c[2]).sort(), ['Buy now', 'Delete account', 'In a frame', 'In a shadow', 'Only looks like one', 'Real']);
    assert.deepEqual(page.links, [['Map', base.replace('127.0.0.1', 'localhost') + 'map']]);
    const facts = async label => browser.control(new URL(base + 'page'), { action: 'click', url: base + 'page', changes: 'no', element: page.controls.find(c => c[2] === label)[0], label }, signal);
    assert.equal((await facts('In a shadow')).submits, true, 'the form is outside the shadow root');
    for (const label of ['Buy now', 'Delete account']) assert.equal((await facts(label)).acts, true, label);
    assert.equal((await facts('Only looks like one')).sure, false);
    for (const [label, says] of [['In a frame', /pressed/], ['Only looks like one', /opened/]]) {
        const element = JSON.parse(await run('read', 'page')).controls.find(c => c[2] === label)[0];
        assert.match(await run('click', 'page', { element, label }), /Clicked/);
        assert.match(JSON.parse(await run('read', 'page')).text, says);
    }
    // The task sees one tab, so nothing opens in another.
    for (const path of ['tab', 'other', 'button']) {
        const [element, , label] = (await read(path)).controls[0];
        assert.match(await run('click', path, { element, label }), /now at \S+\/inner/, path);
    }
    assert.equal((await read('long')).incomplete, true);
    assert.match((await read('login')).password, /use sign_in/);
});
