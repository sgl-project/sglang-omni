const { app, BrowserWindow } = require("electron");

app.setPath("userData", process.argv[2]);
let window;
app.whenReady().then(async () => {
  app.setAccessibilitySupportEnabled(true);
  window = new BrowserWindow({ show: false, width: 800, height: 500 });
  const html = `
    <title>SGLive channel</title>
    <style>
      body { margin: 80px; font: 22px sans-serif }
      [role=treeitem] { width: 400px; line-height: 54px; background: #ddd }
    </style>
    <div role="tree">
      <div role="treeitem" aria-label="general" tabindex="0" onclick="document.title += ' / row'">
        <div onclick="document.title += ' / general opened'"><span>general</span></div>
      </div>
    </div>`;
  await window.loadURL("data:text/html;charset=utf-8," + encodeURIComponent(html));
  app.focus({ steal: true });
  window.show();
});
