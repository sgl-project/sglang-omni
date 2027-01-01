# Use your own Chrome in tasks on macOS

With the optional Voxt extension, a task can use sites in the Chrome where you are signed in already. It is for developers: you install the extension and its native host by hand. The setting is off by default, and Voxt's own browser does not need any of this.

## What it does

- Except for a site that you name (see the next point), Voxt asks, on its own card, before a task uses a site in your Chrome. The card says that it is your own Chrome. The extension asks nothing more.
- A site whose HTTPS address is in your request opens and reads without that question, unless the address contains “?” or looks like it does something, such as `/unsubscribe`. So do links on its pages and searches on a page that the task read. The first click or text there asks.
- A task opens its sites in background tabs of the Chrome window you used last, one for each site. It never switches you to them: a page comes to the front only when you choose **Sign in** on a card. When the task ends, its tabs close, except one you have open in front of you. Voxt never moves, changes or closes a tab that it did not open. Only if Chrome has no window open does Voxt open one.
- Chrome does not draw a page in a background tab, so a page that loads more as you scroll can show less there. The task is told so and gives no exact count of what it reads. Bring the tab to the front to let it see all.
- The same rules hold as in the task browser: sending, submitting, buying, deleting and signing in ask each time. If you allow a site for the task, follow-ups to that task do not ask for it again. A new task does.
- A frame and a line of text on the page say that Voxt is using it. You can watch and scroll while the task works.
- **Take over**: click or type in the page. The text on the page says that you have control, and the task waits. Choose **Continue** on the page or go to another tab or window, and the task reads the page again and goes on. The address bar is not part of the page: click in the page first. If the site sends you to another one, such as a sign-in page, the task cannot use that page and no frame shows there.
- **Stop**: close one of the task's tabs, or choose **Stop** on the page, in the extension's popup or in Voxt. It holds for the rest of the turn.
- If a site asks to sign in, Voxt shows a card. Choose **Sign in** and the page comes to the front. Sign in there yourself, then choose **I’ve signed in** on the card.

## What it does not protect against

- A task acts as whoever is signed in there. Voxt cannot tell which account that is.
- Voxt cannot tell an address that you typed from one in a text that you pasted into the request. Either opens with your sign-ins. The task can then only read there until you allow more.
- Allowing a site covers what the task opens, reads and presses there. It does not cover requests or redirects that the page makes itself. A redirect to another site is not read, but it happens.
- The extension has access to all HTTPS sites. The host and the extension hold it to what you allowed, not Chrome. You can limit it further in Chrome under **Manage extensions → Voxt → Site access**.
- The host takes grants only from a program that can read its control file. Tasks cannot. Another program that runs as you could, once you have chosen Connect.

## Install

You need macOS, Google Chrome 126 or later, Python 3 and the project's Go toolchain. Use a trusted checkout. Run the commands from the Voxt folder without elevated privileges.

1. In Chrome, open `chrome://extensions`, turn on developer mode, choose **Load unpacked** and select the `chrome-extension` folder. Copy the extension ID from its popup. Keep the folder in place, because the ID depends on its path.
2. Inspect [the installer](../cmd/voxt-chrome-host/install.sh) and [the host manifest](../cmd/voxt-chrome-host/manifest.json.in). The first command only checks a temporary build. The second one installs the native host for your account.

   ```sh
   ./cmd/voxt-chrome-host/install.sh --check EXTENSION_ID
   ./cmd/voxt-chrome-host/install.sh EXTENSION_ID
   ```

3. Choose **Connect** in the extension's popup. Do this again after each start of Chrome. Only one Chrome profile can be connected at a time.
4. In Voxt, choose **Settings → Tasks → When a site needs my account → Use my Chrome**, or say “my Chrome” in a request.

After an update of Voxt, reload the extension and install the host again: disconnect, move the two files under [Uninstall](#uninstall) to the Trash and repeat steps 2 and 3. The extension ID stays the same if the folder does. If the versions differ, the popup says to check them.

### From version 0.1, which only read pages

- The extension and the host of 0.1 do not work with this version. Update both, as above. You need Chrome 126 instead of 106.
- 0.1 read one page for a task and asked in its popup. Now Voxt asks on its own card, and a task can also type and click, on several sites.
- 0.1 asked Chrome for access to each site. The new version has access to all HTTPS sites from the start, as said above.
- If the switch **Read pages in my Chrome (extension)** was on, **Use my Chrome** is chosen. All other pages now open in Voxt's isolated browser, also those that you link to in a request. Say “my Chrome” to open them in yours.

## Uninstall

Turn off the setting, choose **Disconnect** and remove the extension in Chrome. Then move these two files to the Trash.

- `~/Library/Application Support/Google/Chrome/NativeMessagingHosts/dev.voxt.chrome_bridge.json`
- `~/Library/Application Support/Voxt/ChromeBridge/voxt-chrome-host`

## Protocol

Chrome starts the host through [Native Messaging](https://developer.chrome.com/docs/extensions/develop/concepts/native-messaging) when you choose Connect. The host listens on `~/Library/Application Support/Voxt/ChromeBridge/bridge.sock` (mode 0600 in a private folder). There is no TCP listener. Messages are lines of JSON. The first line says what a connection is for:

- **Control**, from the Voxt app. It starts with the content of `ChromeBridge/control`, a random word that the host writes at each start. It can `grant` one site to one session for a minute at most, `end` the grants when the step is over, `revoke` a session with all that it runs, and ask the `status`.
- **Work**, from the task. It names a session and one origin. To open, read, click and fill it needs a grant that has not ended. In between it can only ask where its page is and what a control is, for the next card. Its end closes the page.

```sh
go test ./internal/chromebridge
node --test chrome-extension/extension.test.mjs internal/harness/plugin/browser-extension.test.mjs
VOXT_TEST_CHROME=1 node --test internal/harness/plugin/chrome-extension.test.mjs
```
