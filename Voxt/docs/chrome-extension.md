# Read pages in your Chrome profile on macOS

Voxt can use an optional Chrome extension for read-only HTTPS tasks. Chrome uses
the signed-in profile in which you connect. The extension opens a dedicated tab
for one task and asks for approval in its popup. Check both the requested site
and the task source before approving. Page text may go to the task model.
Keep the isolated browser selected if you do not want a task in your profile.

## Development installation

Use a trusted checkout and a test Chrome profile first. This is a manual
developer install for Google Chrome, macOS, Python 3 and the project's Go
toolchain. Installing the host changes Chrome's configuration for the current
Mac user. Run the following from the Voxt folder without elevated privileges.

1. In Chrome, open `chrome://extensions`, enable developer mode, choose **Load
   unpacked**, and select the `chrome-extension` folder. Pin Voxt and copy the extension ID
   from its popup while disconnected. Keep the folder in place because its path affects the ID.
2. Inspect [the installer](../cmd/voxt-chrome-host/install.sh) and
   [host manifest template](../cmd/voxt-chrome-host/manifest.json.in). Replace
   EXTENSION_ID below with that exact ID. The first command checks a temporary
   build. The second installs the native host and its manifest for your account.

   ```sh
   ./cmd/voxt-chrome-host/install.sh --check EXTENSION_ID
   ./cmd/voxt-chrome-host/install.sh EXTENSION_ID
   ```

3. In the Voxt extension popup choose **Connect**. Connect only one profile at
   a time. In Voxt, enable **Settings → Tasks → Control Mac apps and browsers →
   Read pages in my Chrome (extension)**.
4. Ask Voxt to open and summarize `https://example.org/`. Check the extension
   badge and the requested hostname. Choose **Allow this task** in the popup
   and grant the Chrome site permission if you agree. Confirm that only a new
   background tab is used. Your selected tab should stay in front. Selecting
   the task tab pauses reads. Try **Stop**, then **Disconnect**. Check that later reads
   stop and existing tabs remain intact. A missing bridge must not silently
   switch to the isolated browser.

## Sign in and verify access

1. Sign in yourself in an ordinary tab in the connected profile. Keep passwords
   and verification codes out of the task. A task that reaches a sign-in page
   stops. Start a fresh task after signing in.
2. Check the full URL in the popup. For a new site, Chrome also asks for
   website access. If the popup closes, reopen Voxt and check the pending
   request. Choose **Stop** for any unexpected request.
3. Start a second task for the same URL. While the site session is valid,
   Chrome supplies its existing sign-in. The second task still needs your
   approval. One approval covers opening and reading that document for that
   task. The extension cannot type or send email.
4. Choose **Revoke** beside the site in the popup. Check that active reads
   stop and the next task requests site access again. Disconnecting the
   extension leaves website sign-ins alone. To sign out, use the website.

## Disconnect or uninstall

Turn off the Voxt setting, choose **Disconnect** in the extension, and remove
the extension in Chrome. In Finder use **Go → Go to Folder** and remove only
these two installer outputs to uninstall the host or before updating it.

- `~/Library/Application Support/Google/Chrome/NativeMessagingHosts/dev.voxt.chrome_bridge.json`
- `~/Library/Application Support/Voxt/ChromeBridge/voxt-chrome-host`

If connection fails, check that the extension ID, the host manifest and the
compiled host match. Disconnect other Chrome profiles before retrying. No
Chrome restart, remote debugging, Keychain reset or profile copy is needed.

## Protocol and limits

Chrome starts the helper with [Native Messaging](https://developer.chrome.com/docs/extensions/develop/concepts/native-messaging).
The installer pins the exact extension origin in the host binary and manifest.
Chrome uses length-prefixed UTF-8 JSON over standard input and output.
The helper listens on `~/Library/Application Support/Voxt/ChromeBridge/bridge.sock`
(mode 0600 in a private 0700 directory). This prevents access by other local
accounts. Other processes running as the same user may request a task, so
review the popup before granting access. There is no TCP listener.

One local connection carries one session of newline-delimited JSON requests,
one at a time. The session and request IDs are lowercase random UUIDs. Only
`open`, `read` and `close` are accepted. The host caps requests at 16 KiB and
replies at 64 KiB. A disconnect requests closure of that session. The host
allows five minutes between operations and 75 seconds for a reply.

Run the transport checks without opening Chrome.

```sh
go test -race ./internal/chromebridge
go vet ./cmd/voxt-chrome-host ./internal/chromebridge
```
