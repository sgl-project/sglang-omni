import assert from 'node:assert/strict';
import test from 'node:test';
import { windowsProgram } from './computer.mjs';

// A window as the Windows helper reads it (UI Automation).
const form = `Window 32575438
- [42/32575438] Window "Test form" patterns=["Transform", "Window"]
  - [42/528296] Edit focused valueWritable=true selectionWritable=true "Name" = "" automationId="Name" selection=[0,0] patterns=["Value", "Text"]
  - [42/9244596] Edit valueWritable=true "Password" = unavailable automationId="9244596" patterns=["Value"]
  - [42/1707966] Button "Send" automationId="1707966" patterns=["Invoke"]`;

const app = 'C:\\Tools\\form.exe';

async function run(code, window, apps = []) {
    const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
    let shown;
    const target = {
        getWindows: () => [{ windowId: '32575438', isOnScreen: true }],
        getWindow: (id) => {
            assert.equal(id, '32575438');
            return window;
        },
    };
    await new AsyncFunction('cua', 'inspect', code)({ getApp: () => target, findApps: () => apps }, (value) => { shown = value; });
    return shown;
}

test('apps are ids that find returned, or a program; never Voxt, Harness, settings or a browser', async () => {
    const found = await run(windowsProgram({ app: 'x', action: 'find', value: 'Note' }), {}, [{ id: 'Microsoft.WindowsNotepad_8wekyb3d8bbwe!App', displayName: 'Notepad', isRunning: false, identity: null }]);
    assert.deepEqual(found, [{ id: 'Microsoft.WindowsNotepad_8wekyb3d8bbwe!App', displayName: 'Notepad', isRunning: false }]);
    assert.throws(() => windowsProgram({ app: 'x', action: 'find', value: ' ' }), /name/);
    for (const ok of ['C:\\Users\\voxtfan\\Tools\\form.exe', 'Microsoft.WindowsNotepad_8wekyb3d8bbwe!App', 'C:\\Program Files\\Notepad++\\notepad++.exe', 'Microsoft.Office.OUTLOOK.EXE.15', '{6D809377-6AF0-444B-8957-A3773F02200E}\\Notepad++\\notepad++.exe'])
        assert.match(windowsProgram({ app: ok, action: 'read' }), /getAccessibilityTree/);
    for (const bad of ['', 'relative\\app.exe', 'two words', 'C:\\x.exe"); throw 1; //', 'a\nb'])
        assert.throws(() => windowsProgram({ app: bad, action: 'read' }), /app id/);
    for (const blocked of ['C:\\Users\\me\\voxt-build\\install\\Voxt.exe', 'C:\\Users\\me\\AppData\\Local\\Programs\\DeepSeek Harness\\DeepSeek Harness.exe', 'windows.immersivecontrolpanel_cw5n1h2txyewy!microsoft.windows.immersivecontrolpanel', 'C:\\Windows\\System32\\consent.exe', 'C:\\Users\\me\\voxt-build\\install\\voxt-helper.exe', 'Dev.VoxtNew_abc!App'])
        assert.throws(() => windowsProgram({ app: blocked, action: 'read' }), /Tasks cannot use/);
    for (const browser of ['C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', 'MSEdge', 'C:\\Program Files\\Mozilla Firefox\\firefox.exe', 'Chrome'])
        assert.throws(() => windowsProgram({ app: browser, action: 'read' }), /voxt_browser/);
    assert.throws(() => windowsProgram({ app, action: 'read' }, undefined, { stopped: true }), /new user request/);
});

test('a read names its window; actions need it', async () => {
    const shown = await run(windowsProgram({ app, action: 'read' }), { getAccessibilityTree: () => form.split('\n').slice(1).join('\n') });
    assert.equal(shown, form);
    const fill = { app, action: 'fill', element: '42/528296', value: 'Ada' };
    assert.throws(() => windowsProgram(fill), /Read this app/);
    assert.throws(() => windowsProgram(fill, { app: 'C:\\Other\\app.exe', tree: form }), /Read this app/);
    assert.throws(() => windowsProgram(fill, { app, tree: form.split('\n').slice(1).join('\n') }), /Read this app/);
});

test('fill writes one field, never a password, and checks it', async () => {
    let current = form;
    let writes = 0;
    const window = {
        getAccessibilityTree: () => current.split('\n').slice(1).join('\n'),
        setValue: (id, value) => {
            assert.equal(id, '42/528296');
            writes++;
            current = current.replace('"Name" = ""', '"Name" = ' + JSON.stringify(value));
        },
    };
    const value = '"); throw Error("unexpected"); //';
    assert.equal(await run(windowsProgram({ app, action: 'fill', element: '42/528296', value }, { app, tree: form }), window), 'Field value verified');
    assert.equal(writes, 1);
    current = form;
    await assert.rejects(run(windowsProgram({ app, action: 'fill', element: '42/9244596', value: 'secret' }, { app, tree: form }), window), /writable text field/);
    await assert.rejects(run(windowsProgram({ app, action: 'fill', element: '42/1707966', value: 'x' }, { app, tree: form }), window), /writable text field/);
    assert.equal(writes, 1);
    // A write the app ignored is reported.
    window.setValue = () => writes++;
    await assert.rejects(run(windowsProgram({ app, action: 'fill', element: '42/528296', value: 'Ada' }, { app, tree: form }), window), /Could not verify/);
});

test('invoke presses the control that was read', async () => {
    let presses = 0;
    const tree = form.split('\n').slice(1).join('\n');
    const press = (actual) => run(windowsProgram({ app, action: 'invoke', element: '42/1707966' }, { app, tree: form }), {
        getAccessibilityTree: () => actual,
        invoke: (id) => { assert.equal(id, '42/1707966'); presses++; return { dispatched: true }; },
    });
    for (const [from, to] of [['"Send"', '"Delete"'], ['Button "Send"', 'Hyperlink "Send"'], ['Test form', 'Other']])
        await assert.rejects(press(tree.replace(from, to)), /Read the app again/);
    assert.equal(presses, 0);
    // Focus and the caret move while the user approves.
    await press(tree.replace('Edit focused', 'Edit').replace('selection=[0,0]', 'selection=[3,0]'));
    assert.equal(presses, 1);
});
