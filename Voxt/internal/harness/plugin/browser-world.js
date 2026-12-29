// The code that runs in a page, for each way to drive Chrome. One classic script: it uses nothing from outside this file.
// It runs in an isolated world, which shares only the document with the page. Each function returns { ok } or { error }.
// A read stays in globalThis.voxtControls, and later steps only touch that very read: its address and its stamp.
(() => {
    // The document, or one element, with the open shadow roots and the frames of the same site that show in it.
    // Nobody can look into other frames and into closed roots.
    function* roots(root = document) {
        yield root;
        for (const e of root.querySelectorAll('*')) {
            if (e.shadowRoot) yield* roots(e.shadowRoot);
            const inside = frameDocument(e);
            if (inside?.body && e.getClientRects().length) yield* roots(inside);
        }
    }
    const frameDocument = (e) => (e.tagName === 'IFRAME' || e.tagName === 'FRAME' ? e.contentDocument : null);
    const all = (selector, root) => [...roots(root)].flatMap((one) => [...one.querySelectorAll(selector)]);
    const has = (selector, root) => [...roots(root)].some((one) => one.querySelector(selector));
    // closest stops at the edge of a shadow root or a frame. This goes on outside it.
    function around(node, selector) {
        for (let e = node; e;) {
            const found = e.closest(selector);
            if (found) return found;
            const root = e.getRootNode?.();
            e = root?.host ?? root?.defaultView?.frameElement;
        }
        return null;
    }

    // Only preview a single identifiable composer. Never substitute the model's description for live field values.
    function compose(node) {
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
                if (!visible(e) || e.matches(':disabled') || e.multiple || e.form !== node.form) return;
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

    // States what is seen of a control, and never whether using
    // it is allowed: acts, submits and secret always ask, and so does whatever is
    // not seen to be harmless. The model has said that the step changes nothing if
    // harmless is true. Where the user is signed in that is not enough, as a mistake
    // changes their account: sure means that the control shows by its kind, or by all
    // that it says, that it only finds or shows something. This is against mistakes,
    // not against a hostile site, which needs no click to change what it holds itself.
    function controlFacts(node, { action, words, harmless, value = '', mine }) {
        const names = (e) => [e.name, e.id, e.title, e.placeholder, ...[...(e.labels ?? [])].map((l) => l.innerText), e.getAttribute('aria-label')].join('\n');
        const acting = (text) => new RegExp(words, 'i').test(text);
        // A choice can be saved at once, unless its form has a button for that and the markup runs nothing before.
        // A listener that a script added does not show here.
        const waits = () => {
            if (![...node.form?.elements ?? []].some((e) => ['submit', 'image'].includes(e.type))) return false;
            const up = [node.form];
            for (let e = node; e; e = e.parentElement) up.push(e);
            return !up.some((e) => ['onclick', 'onchange', 'oninput'].some((name) => e.getAttribute(name) !== null));
        };
        const plain = (texts, only) => {
            const said = texts.map((s) => s?.replace(/^[^\p{L}]+|[^\p{L}]+$/gu, '')).filter(Boolean);
            return said.length > 0 && said.every((s) => only.test(s));
        };
        const seen = { acts: false, submits: false, secret: false, harmless: false, sure: false };
        if (action === 'fill') {
            const list = node.tagName === 'SELECT', rich = node.isContentEditable;
            // Submitting it asks. A site could collect a number like these before that.
            seen.secret = /card.?(?:num|no\b)|\bcv[vc]\b|\biban\b|account.?num|routing|\bssn\b|social.?security|passport|passcode|\botp\b|one.?time|verification.?code|\b(?:pin|token|secret|api.?key)\b|卡号|账号|帳號|证件|身份证|护照|验证码|密码|密钥/i.test(names(node));
            // A list or a rich text can be saved at once, without a button.
            seen.acts = !!(list || rich) && (acting(names(node)) || (list && (acting(value) ||
                [...node.options].some((o) => o.text.replace(/\s+/g, ' ').trim().slice(0, 60) === value && acting(o.label + '\n' + o.value)))));
            seen.harmless = !(list || rich) || harmless || (rich && !!mine);
            // The whole label of a list, as "Who can view this" is a setting.
            seen.sure = !list || waits() || plain([...[...node.labels ?? []].map((l) => l.innerText), node.getAttribute('aria-label'), node.title],
                /^(?:(?:sort|filter|order)(?: by\b.*)?|sort order|show|view|(?:(?:items|results|rows) )?per page|排序(?:方式)?|筛选|显示|每页(?:显示|条数)?)$/i);
            return seen;
        }
        const says = [node.innerText, node.value, node.title, names(node), label(node)].join('\n');
        // A long text on a row, such as a message in a list, is what the row shows,
        // not what a click does. A short one can be a command.
        const role = node.getAttribute('role');
        // Some lists put what opens a row in a part of it that is a link by its role only.
        const row = node.matches('tr,[role=row],[role=option],[role=treeitem]') || (role === 'link' && !node.matches('a') && !!around(node, 'tr,[role=row]'));
        const command = row ? [node.innerText, node.value, node.title, ...names(node).split('\n'), label(node)].filter((s) => s && String(s).trim().length <= 80).join('\n') : says;
        // Every button without a type says that it submits, also one that is in no form.
        const submits = ['submit', 'image'].includes(node.type) && node.form !== null;
        seen.acts = acting(command);
        const shows = () => {
            // An entry of a list has more to say than a choice such as "Done".
            if (row) return role !== 'option' || (node.innerText || '').trim().length > 40;
            // Any other link is opened, not clicked. A bare "#" says nothing.
            if (node.matches('a[href]') && node.protocol !== 'javascript:' && /[^#!/]/.test(node.hash)) {
                let to;
                try {
                    to = decodeURIComponent(node.hash);
                } catch {
                    return false;
                }
                return !/cancel|destroy|log-?out|sign-?out/i.test(to) && !acting(to.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/[^\p{L}\d]+/gu, ' '));
            }
            if (role === 'tab' || node.matches('summary') || node.getAttribute('aria-expanded') !== null || ![null, 'false'].includes(node.getAttribute('aria-haspopup'))) return true;
            return plain([node.innerText, node.tagName === 'INPUT' ? node.value : '', node.getAttribute('aria-label'), node.title],
                /^(?:search|搜索|(?:next|previous|prev|older|newer)(?: (?:page|results|messages))?|(?:load|show|see|view|read) (?:more|less)(?: (?:results|messages))?|(?:expand|collapse)(?: all)?|(?:下|上)一?页|(?:加载|显示|查看)更多|展开(?:全部)?|收起)$/i);
        };
        // Ticking or picking something in a form does not send it.
        const ticks = ['checkbox', 'radio'].includes(node.type) || (!submits && ['checkbox', 'radio'].includes(role));
        const picks = ticks || (!submits && ['tab', 'option', 'treeitem'].includes(role));
        // If the form has a button for that, a tick needs no word of the model, as with a text.
        seen.harmless = role !== 'switch' && (harmless || (['checkbox', 'radio'].includes(node.type) && waits()));
        seen.sure = ticks ? waits() : !submits && shows();
        const form = node.form ?? around(node, '[role=dialog]') ?? around(node, 'form');
        if (!form || picks) return seen;
        // A button in a form sends it, unless the form is seen to be a search.
        const finds = /\bsearch|\bquery\b|\bq\b|\bfind\b|\bfilter|keyword|搜索|搜寻|查找|查询|筛选|关键[字词]/i;
        const texts = all('input:not([type]),input[type=text],input[type=search]', form);
        // A field named "action" hides the form's own.
        const search = form.method === 'get' && typeof form.action === 'string' && new URL(form.action, location.href).origin === location.origin &&
            !acting(form.action.replace(/[\W_]+/g, ' ')) && !/\bcancel/i.test(form.action) && !node.hasAttribute('formaction') && !node.hasAttribute('formmethod') &&
            !has('textarea,[contenteditable=true],input[type=email],input[type=tel],input[type=password],input[type=file]', form) &&
            (form.getAttribute('role') === 'search' || finds.test(says) || (texts.length === 1 && (texts[0].type === 'search' || finds.test(names(texts[0])))));
        seen.sure ||= search && submits; // any other button there runs a script of its own
        // A row does not send the form around it, as when a whole list of messages is in one.
        seen.submits = !search && (submits || (!row && (texts.length > 0 || has('textarea,[contenteditable=true],input[type=email],input[type=tel]', form))));
        return seen;
    }

    const loginFields = 'input[type=password],input[autocomplete=one-time-code]';
    const visible = (e) => e.getClientRects().length && getComputedStyle(e).visibility === 'visible' && !e.disabled;
    const line = (text, size) => (text || '').replace(/\s+/g, ' ').trim().slice(0, size);
    const select = (e) => e.tagName === 'SELECT';
    // The approval names a control by what the page shows. A name in
    // the source says nothing about what a click does.
    const label = (e) =>
        line(
            e.getAttribute('aria-label') ||
                e.labels?.[0]?.innerText ||
                (['button', 'submit'].includes(e.type) && e.tagName === 'INPUT' && e.value) ||
                (!select(e) && e.innerText) ||
                e.placeholder ||
                e.title ||
                e.querySelector?.('img[alt]')?.alt ||
                e.querySelector?.('svg title')?.textContent ||
                (embedded(e) && 'Embedded page') ||
                (!clickable(e) && e.name),
            120,
        );
    const options = (e) => [...e.options].filter((o) => !o.disabled);
    const option = (o) => line(o.text, 60);
    // A plain table row is only text. A row that opens something shows it.
    const row = (e) =>
        e.matches('tr,[role=row]') && (e.matches('[onclick],[tabindex]') || getComputedStyle(e).cursor === 'pointer');
    const buttons = 'button,summary,input[type=button],input[type=submit],input[type=checkbox],input[type=radio],a[href],' +
        '[role=button],[role=link],[role=tab],[role=menuitem],[role=menuitemcheckbox],[role=menuitemradio],' +
        '[role=checkbox],[role=radio],[role=switch],[role=option],[role=treeitem]';
    const fields = 'input,textarea,select,[contenteditable=true][role=textbox]';
    // Something that only looks like a button: it has a handler, or it is the outermost element with the hand of a link.
    const looks = (e) => {
        const hand = (one) => !!one && getComputedStyle(one).cursor === 'pointer';
        return (e.matches('[onclick]') || (hand(e) && !hand(e.parentElement))) && !e.matches('label,html,body,' + fields) &&
            !e.closest(buttons + ',label') && !e.querySelector?.(buttons + ',' + fields);
    };
    const clickable = (e) => row(e) || e.matches(buttons) || looks(e);
    // A frame of another site that is large enough to hold content. It is opened as a page of its own.
    const embedded = (e) => {
        if (e.tagName !== 'IFRAME' || frameDocument(e) || !/^https?:/.test(e.src)) return false;
        const { width, height } = e.getBoundingClientRect();
        return width >= 200 && height >= 100;
    };
    // A link within this page is clicked. Any other link is opened under its
    // own approval. Where the user is signed in no other site opens, and a letter
    // or a message there can hold a link that signs in: leave those out.
    const inPage = (e) =>
        e.protocol === 'javascript:' ||
        (e.getAttribute('href').includes('#') && String(e.href).split('#')[0] === (e.ownerDocument?.location ?? location).href.split('#')[0]);
    // The address that a link or an embedded page leads to.
    const leads = (e) => (e.matches('a[href]') && !inPage(e) ? e.href : embedded(e) ? e.src : '');
    const secret = (e) => ['password', 'file'].includes(e.type) || /(password|one-time-code|cc-)/i.test(e.autocomplete || '');

    // The control of the read with this stamp, or an error.
    const control = ({ url, stamp, id }) => {
        const read = globalThis.voxtControls;
        if (location.href !== url || read?.href !== url || read.stamp !== stamp) {
            globalThis.voxtControls = undefined;
            throw Error('Another page');
        }
        return read.nodes[Number(id) - 1];
    };

    // Whether a list says that it has more rows or items than are on the page. Long lists add them only as they are scrolled.
    const longer = () => {
        const says = (e, name) => Number(e.getAttribute(name)); // -1 if it does not know how many
        const sets = new Map();
        for (const e of all('[aria-setsize]')) {
            const list = e.parentElement?.closest('[role=listbox],[role=list],[role=tree],[role=feed],[role=menu],[role=tablist],[role=radiogroup],ul,ol') ?? document;
            if (!sets.has(list)) sets.set(list, new Map());
            const levels = sets.get(list), level = e.getAttribute('aria-level');
            const { total = 0, there = 0 } = levels.get(level) ?? {}, size = says(e, 'aria-setsize');
            levels.set(level, { total: size === -1 ? Infinity : Math.max(total, size), there: there + 1 });
        }
        return [...sets.values()].some((levels) => [...levels.values()].some(({ total, there }) => total > there)) ||
            all('[aria-rowcount]').some((e) => {
                const total = says(e, 'aria-rowcount');
                return total === -1 || (total > 0 && total > e.querySelectorAll('tr,[role=row]').length);
            });
    };

    // Whether the page asks to sign in. That takes a name, a password and few more fields: a longer form with a password
    // in it is for something else. The password itself is in no read, and no step can fill it.
    const asksSignIn = (plain) => {
        const name = plain ? ',input[autocomplete~=username]' : '';
        if (!has(loginFields + name)) return false;
        const others = (form) => [...form.elements].filter((e) => e.matches('input,select,textarea') && visible(e) && !secret(e) &&
            !['hidden', 'checkbox', 'radio', 'submit', 'button', 'image', 'reset'].includes(e.type));
        return has('input[autocomplete=one-time-code]' + name) || all('input[type=password]').some((e) => !e.form || others(e.form).length <= 2);
    };

    // A page can let Chrome skip what is not on the screen, and the text of that is empty. Behind another tab nothing is
    // on the screen, so all of it was missing, such as each row of a mailbox. What a page hides stays hidden.
    const drawAll = () => {
        for (const e of all('*'))
            if (getComputedStyle(e).contentVisibility === 'auto') e.style.setProperty('content-visibility', 'visible', 'important');
    };

    const functions = {
        // Whether the page is there, loaded, and asks for no sign-in. It returns nothing the page says.
        probe: (url) =>
            location.href === url && location.origin === self.origin && document.readyState !== 'loading' &&
            !asksSignIn(true),
        // The length of its text, -1 while it loads and -2 while it asks to sign in.
        settled() {
            if (has(loginFields + ',input[autocomplete~=username]')) return -2;
            if (document.readyState !== 'complete') return -1;
            drawAll();
            return document.body.innerText.trim().length;
        },
        // The user has the page: what was read no longer holds.
        forget() {
            globalThis.voxtPause?.();
            globalThis.voxtControls = undefined;
        },
        // plain: the page showed no sign-in when the read was approved. account: the user is signed in here.
        read({ url, account, plain }) {
            if (asksSignIn(plain)) return { login: true };
            if (location.href !== url || (plain && self.origin !== location.origin)) throw Error('Another page');
            drawAll();
            const opens = (raw) => {
                if (typeof raw !== 'string' || raw.length > 2048) return false;
                const to = URL.parse(raw); // a page can hold a link that is none
                return !!to && /^https?:$/.test(to.protocol) && (!account || to.origin === location.origin) && !to.username && !to.password;
            };
            const candidates = all('*').filter(
                (e) =>
                    (clickable(e) || e.matches(fields) || embedded(e)) &&
                    visible(e) &&
                    !['hidden', 'select-multiple'].includes(e.type) &&
                    !secret(e) &&
                    (!leads(e) || opens(leads(e))) &&
                    label(e),
            );
            const nodes = candidates.slice(0, 600);
            // The text of a page leaves out shadow roots and frames.
            const words = (root) =>
                root.body ? root.body.innerText : [...root.childNodes].map((n) => (n.nodeType === 3 ? n.data : n.matches?.('style,script,template') || !n.checkVisibility?.() ? '' : n.innerText)).join('\n');
            const body = [...roots()].map(words).filter((text) => text.trim()).join('\n');
            const text = body.slice(0, 100000);
            const stamp = Math.random().toString(36).slice(2);
            globalThis.voxtControls = { nodes, href: url, stamp };
            return {
                stamp,
                page: {
                    href: url,
                    videos: all('video')
                        .filter(visible)
                        .slice(0, 5)
                        .map((v) => ({ paused: v.paused, seconds: v.currentTime, duration: v.duration, ended: v.ended })),
                    text,
                    truncated: text.length < body.length || candidates.length > nodes.length,
                    longer: longer(),
                    controls: nodes.map((e, i) => ({
                        id: String(i + 1),
                        label: label(e),
                        type: e.type || e.getAttribute('role') || e.tagName,
                        ...(leads(e) ? { href: leads(e), shown: line(e.innerText, 240), title: line(e.title, 240) } : {}),
                        ...(select(e)
                            ? {
                                value: e.selectedOptions[0] ? option(e.selectedOptions[0]) : '',
                                options: options(e).slice(0, 20).map(option),
                                ...(options(e).length > 20 ? { optionCount: options(e).length } : {}),
                            }
                            : {}),
                    })),
                },
            };
        },
        // What this very control is, without using it.
        facts: (step) => controlFacts(control(step), step),
        // The message that a click on it would send, nothing if it is none, false if it cannot be told.
        preview(which) {
            const node = control(which);
            const draft = compose(node);
            if (draft?.length > 64000) return false; // no card shows that much
            // A localized or incomplete composer may not expose all the fields.
            const form = around(node, '[role=dialog],form');
            if (!draft && form && has('textarea,[contenteditable=true],input[type=email]', form)) return false;
            return draft;
        },
        // approved and review are what the user allowed: the facts of the control and the message.
        act({ action, words, harmless, value, mine, name, review = null, approved, ...which }) { // an extension gets no null
            const node = control(which);
            if (!node?.isConnected || node.ownerDocument?.defaultView === null || !visible(node) || label(node) !== name || secret(node)) throw Error('Another control');
            const seen = approved && JSON.parse(approved); // an extension gets its fields in another order
            if (seen && Object.entries(controlFacts(node, { action, words, harmless, value: value ?? '', mine })).some(([name, now]) => seen[name] !== now)) throw Error('Another effect');
            if (action === 'fill' && select(node)) {
                const picked = options(node).filter((o) => option(o) === value);
                if (picked.length !== 1) throw Error('No such option');
                node.selectedIndex = picked[0].index;
                node.dispatchEvent(new Event('input', { bubbles: true }));
                node.dispatchEvent(new Event('change', { bubbles: true }));
                return 'Selected. Read the page again before submitting.';
            }
            const rich = node.isContentEditable && node.getAttribute('role') === 'textbox';
            if (action === 'fill' && typeof value === 'string' && (rich || ['text', 'email', 'search', 'textarea', 'url', 'tel', 'number', 'date', 'time', 'month', 'week', 'datetime-local'].includes(node.type))) {
                if (node.isContentEditable) node.innerText = value;
                else node.value = value;
                node.dispatchEvent(new Event('input', { bubbles: true }));
                node.dispatchEvent(new Event('change', { bubbles: true }));
                if (!node.isConnected || (node.isContentEditable ? node.innerText : node.value) !== value || location.href !== which.url)
                    throw Error('Field changed');
                return 'Filled. Read the page again before submitting.';
            }
            if (action !== 'click' || !clickable(node)) throw Error('Another control');
            if (review !== false && (compose(node) ?? null) !== review) return false;
            // The task sees only this tab, and a new one would come to the front.
            for (const [e, name] of [[node.closest?.('a[href]'), 'target'], [node.form, 'target'], [node.form && node, 'formtarget']]) {
                const to = e && (e.getAttribute?.(name) ?? (name === 'target' && e.ownerDocument?.querySelector('base[target]')?.getAttribute('target')));
                if (to && !/^_(?:self|parent|top)$/i.test(to) && !all('iframe,frame').some((frame) => frame.name === to)) e.setAttribute(name, '_self');
            }
            node.click();
            return 'Clicked. Verify the result before reporting success.';
        },
    };
    globalThis.voxtPage = { version: 1 };
    for (const [name, run] of Object.entries(functions))
        globalThis.voxtPage[name] = (...args) => {
            try {
                return { ok: run(...args) };
            } catch (error) {
                return { error: String(error?.message) };
            }
        };
})();
