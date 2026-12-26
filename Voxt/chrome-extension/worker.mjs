import { makeTasks } from './task.mjs';

const tasks = makeTasks(chrome);
let port, failed = false;

function connect() {
    if (port) return;
    failed = false;
    const current = chrome.runtime.connectNative('dev.voxt.chrome_bridge');
    port = current;
    current.onDisconnect.addListener(() => {
        const error = chrome.runtime.lastError;
        if (port !== current) return;
        port = undefined;
        failed = !!error;
        void tasks.disconnect();
    });
    current.onMessage.addListener(async message => {
        if (port !== current) return;
        const response = await tasks.request(message);
        if (port === current && response) current.postMessage(response);
    });
}

async function popup({ action, approval }) {
    if (action === 'connect') connect();
    if (action === 'disconnect') {
        const old = port;
        port = undefined;
        old?.disconnect();
        await tasks.disconnect();
    }
    if (approval) await tasks.control(action, approval);
    return { ...tasks.state(), connected: !!port, failed };
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
    if (sender.id !== chrome.runtime.id) return;
    if (sender.url === chrome.runtime.getURL('popup.html') && !sender.tab) {
        popup(message).then(reply, () => reply({ failed: true }));
        return true;
    }
    if (message.action === 'takeover') {
        Promise.resolve(tasks.takeover(sender)).then(() => reply({}), () => reply({}));
        return true;
    }
});
chrome.tabs.onActivated.addListener(({ tabId }) => tasks.activated(tabId));
chrome.tabs.onRemoved.addListener(id => tasks.removed(id));
chrome.tabs.onReplaced.addListener((_, removed) => tasks.removed(removed));
chrome.tabs.onUpdated.addListener((id, info) => tasks.changed(id, info));
chrome.permissions.onRemoved.addListener(({ origins }) => tasks.revoke(origins));
