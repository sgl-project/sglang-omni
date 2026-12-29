const byId = id => document.getElementById(id);
const message = key => chrome.i18n.getMessage(key);
for (const el of document.querySelectorAll('[data-i18n]')) el.textContent = message(el.dataset.i18n);
document.documentElement.lang = chrome.i18n.getUILanguage();
byId('extensionId').textContent = chrome.runtime.id;

const button = byId('connect');
let connected = false, latest = 0;

async function refresh(action = 'status') {
    const ticket = ++latest;
    const next = await chrome.runtime.sendMessage({ action });
    if (ticket !== latest) return;
    const { sites = [], paused, failed } = next;
    connected = !!next.connected;
    byId('setup').hidden = connected;
    button.textContent = message(connected ? 'disconnect' : 'connect');
    button.classList.toggle('primary', !connected);
    byId('status').textContent = message(failed ? 'failure' : !connected ? 'setup' : !sites.length ? 'idle' : paused ? 'pausedNote' : 'usingNote');
    byId('task').hidden = !sites.length;
    byId('sites').replaceChildren(...sites.map(site => {
        const row = document.createElement('div');
        row.className = 'site';
        row.textContent = site;
        return row;
    }));
    byId('error').hidden = true;
}

const act = action => refresh(action).catch(() => {
    byId('error').textContent = message('error');
    byId('error').hidden = false;
});
button.onclick = () => act(connected ? 'disconnect' : 'connect');
byId('stop').onclick = () => act('stop');
act();
setInterval(act, 750);
