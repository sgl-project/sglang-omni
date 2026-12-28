# Voxt for Chrome

This unpacked Manifest V3 extension reads a single approved page in the connected Chrome profile. It does not offer click, fill, send, cookie access or arbitrary script execution. Installation and native messaging require desktop Chrome 106 or later and the separate Voxt host.

1. Load this directory from Chrome's extension manager, copy the extension ID and pin Voxt.
2. Register the native host for that exact ID. Open the extension popup and choose **Connect**. A disconnect clears the task. Reconnect from the popup after restarting Chrome.
3. When the badge shows **?**, check the address in the popup. Choose **Allow this task** within 45 seconds, and approve Chrome's site permission if needed. Optional site permission stays in Chrome until revoked. Each new tab requires a new task approval.
4. A yellow Voxt group marks the new background tab. Selecting or interacting with it pauses reads. Use the popup to pause, resume, stop or revoke a site. A stopped or paused tab stays with you. A task can close its own unchanged tab when finished.

Only allow sites you trust. Opening a URL can cause changes. The task model may receive up to 4,096 characters of page text, including personal information. The reader skips form elements and rejects common login and secret indicators. These checks cannot recognize all sensitive text. Treat returned content as untrusted data. The extension refuses query strings, non-default ports, non-HTTPS links, most fragments, and redirects except narrow same-origin mailbox routes. Sign in separately in Chrome before starting the task.

Run `node --test extension.test.mjs` in this directory for offline coverage. To check a release interactively, use a disposable Chrome profile with a test site, verify the group and the address, pause during a read, revoke the grant, and check that an existing tab is unchanged. Use no real account or mailbox for this check.
