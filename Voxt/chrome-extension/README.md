# Voxt for Chrome

This unpacked Manifest V3 extension lets Voxt tasks use the sites you allow in Voxt, in background tabs of this Chrome. It is for developers. [How to install it, what it does and its limits](../docs/chrome-extension.md).

`browser-world.js` is a link to the page code of Voxt's task browser, so both browsers run the same code. No code comes from Voxt or the model: they only name a function of that file.

`node --test extension.test.mjs` runs it with a made-up Chrome. `VOXT_TEST_CHROME=1 node --test ../internal/harness/plugin/chrome-extension.test.mjs` runs it with its native host in a real one, without a window and with a temporary profile.
