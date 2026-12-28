// Runs in the isolated page world. Only preview a single identifiable
// composer. Never substitute the model's description for live field values.
export function compose(node) {
    const root = node.closest('[role=dialog]') || node.closest('form');
    if (
        !root ||
        root.querySelector(
            'input[type=password],input[type=file]:not([value=""])[value],[download],[data-attachment-id]',
        )
    )
        return;
    if ([...root.querySelectorAll('input[type=file]')].some((e) => e.files.length)) return;
    // A form can submit controls located outside its DOM subtree.
    if (node.form && [...node.form.elements].some((e) => !root.contains(e))) return;
    const draft = { from: '', to: '', cc: '', bcc: '', subject: '', body: '' };
    const seen = new Set();
    const fields = {
        from: 'from',
        sender: 'from',
        发件人: 'from',
        to: 'to',
        recipients: 'to',
        收件人: 'to',
        cc: 'cc',
        抄送: 'cc',
        bcc: 'bcc',
        密送: 'bcc',
        密件抄送: 'bcc',
        subject: 'subject',
        subjectbox: 'subject',
        主题: 'subject',
        body: 'body',
        正文: 'body',
        'message body': 'body',
        邮件正文: 'body',
    };
    for (const e of root.querySelectorAll('input,select,textarea,[contenteditable=true]')) {
        const keys = [e.name, e.getAttribute('aria-label'), e.labels?.[0]?.innerText, e.placeholder]
            .map((s) =>
                s
                    ?.trim()
                    .toLowerCase()
                    .replace(/[:：]$/, ''),
            )
            .filter((s) => Object.hasOwn(fields, s));
        const key = keys[0];
        if (keys.some((k) => fields[k] !== fields[key])) return;
        if (e.type === 'file') continue;
        if (e.type === 'password' || /(password|one-time-code|cc-)/i.test(e.autocomplete || '')) return;
        // A select's value contains only the first selected recipient.
        if (e.tagName === 'SELECT' && e.selectedOptions.length > 1) return;
        const value = e.isContentEditable ? e.innerText : e.value;
        if (!key) {
            if (value && (e.type === 'email' || e.type === 'hidden' || e.isContentEditable || e.type === 'textarea'))
                return;
            continue;
        }
        const field = fields[key];
        if (seen.has(field) || e.disabled || !e.getClientRects().length || e.type === 'hidden') return;
        if (field === 'from') {
            // Require one visible, unambiguous address in this composer. Do
            // not infer a sender from a login, page header or model argument.
            if (!globalThis.voxtControls.visible(e) || e.matches(':disabled') || e.multiple || e.form !== node.form) return;
            if (!e.checkVisibility({ opacityProperty: true, visibilityProperty: true })) return;
            if (e.tagName === 'SELECT' && e.selectedOptions[0]?.label.trim() !== value) return;
            if (e.tagName !== 'SELECT' && !['email', 'text'].includes(e.type)) return;
            const address = /^[a-zA-Z0-9_+%-]+(?:\.[a-zA-Z0-9_+%-]+)*@[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?)+$/;
            if (value.length > 254 || !address.test(value)) return;
        }
        seen.add(field);
        draft[field] = value;
    }
    // Recipient chips are not necessarily the contents of the address input.
    for (const chip of root.querySelectorAll('[data-hovercard-id],[email],[data-email],[data-recipient]')) {
        const address =
            chip.getAttribute('email') || chip.getAttribute('data-hovercard-id') || chip.getAttribute('data-email');
        const group = chip.closest(
            '[data-name=to],[data-name=cc],[data-name=bcc],[aria-label="To"],[aria-label="Cc"],[aria-label="Bcc"],[aria-label="收件人"],[aria-label="抄送"],[aria-label="密送"]',
        );
        const key = fields[(group?.getAttribute('data-name') || group?.getAttribute('aria-label') || '').toLowerCase()];
        if (!address || !['to', 'cc', 'bcc'].includes(key) || !/^[^\s@,<>]+@[^\s@,<>]+$/.test(address) || !chip.getClientRects().length) return;
        draft[key] = [draft[key], address].filter(Boolean).join(', ');
    }
    if (!draft.from || !draft.to.trim() || !draft.body.trim() || /[\r\n]/.test(draft.to + draft.cc + draft.bcc + draft.subject))
        return;
    return JSON.stringify(draft);
}

export function mailLogin(url, current, fresh) {
    if (url.protocol !== 'https:' || url.port) return;
    const host = new URL(current).origin;
    // A fresh incognito profile cannot inherit the user's existing mailbox.
    if (fresh && host === url.origin && /^\/(?:mail\/?)?$/.test(url.pathname) && !url.search && !url.hash) {
        if (url.hostname === 'mail.google.com') return url.origin + '/';
        if (['outlook.live.com', 'outlook.office.com', 'outlook.office365.com'].includes(url.hostname))
            return url.origin + '/mail/';
    }
    if (
        url.hostname === 'mail.google.com' &&
        ['https://accounts.google.com', 'https://www.google.com', 'https://workspace.google.com'].includes(host)
    )
        return 'https://mail.google.com/';
    if (
        ['outlook.live.com', 'outlook.office.com', 'outlook.office365.com'].includes(url.hostname) &&
        ['https://login.live.com', 'https://login.microsoftonline.com', 'https://www.microsoft.com'].includes(host)
    )
        return url.origin + '/mail/';
}

export function loginURL(url) {
    return /^(accounts|login|signin|auth)\./i.test(url.hostname) ||
        /(?:^|[/?#&=])(?:log[-_]?in|sign[-_]?in|oauth2?|auth|sso)(?:[/?#&=]|$)/i.test(url.href);
}

// Probe only browser state and the presence of login fields before approval.
// Never return document text or controls from this call.
export async function verifyRead(request, url) {
    const { frameTree: { frame } } = await request('Page.getFrameTree');
    if (new URL(frame.url).origin !== url.origin || mailLogin(url, frame.url, true) || loginURL(url)) return false;
    const { executionContextId } = await request('Page.createIsolatedWorld', {
        frameId: frame.id, worldName: 'voxt-task',
    });
    const result = await request('Runtime.callFunctionOn', {
        executionContextId, returnByValue: true,
        functionDeclaration: function (expected) {
            return location.href === expected && location.origin === self.origin &&
                document.readyState !== 'loading' &&
                !document.querySelector('input[type=password],input[autocomplete=one-time-code],input[autocomplete=username]');
        }.toString(),
        arguments: [{ value: url.href }],
    });
    return !result.exceptionDetails && result.result?.value === true;
}
