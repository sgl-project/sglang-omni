// Keeps the files of the task folder as they were at the start of a turn. The model cannot be relied on for this: in
// tests it changed files with a shell command and skipped the copy it was told to make. A changed or deleted file gets
// its original in .trash. This process is outside the sandbox, so it never follows a link.
import { constants, copyFileSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, relative, resolve } from 'node:path';

const skipped = new Set(['.trash', '.git', 'node_modules']);
const { COPYFILE_EXCL, COPYFILE_FICLONE } = constants;
const same = (a, b) => a && b && a.ino === b.ino && a.size === b.size && a.mtimeMs === b.mtimeMs;
const stat = path => {
  const info = lstatSync(path, { throwIfNoEntry: false });
  return info?.isFile() ? info : undefined;
};

export function originals(cwd, { entries = 5000, bytes = 256 * 1024 * 1024 } = {}) {
  const root = realpathSync(cwd);
  const kept = new Map();
  let store, stamp, complete = false;

  function* walk(dir = '', all = false) {
    for (const entry of readdirSync(join(root, dir), { withFileTypes: true })) {
      const name = join(dir, entry.name);
      if (entry.isDirectory() && (all || !skipped.has(entry.name))) yield* walk(name, all);
      else if (entry.isFile()) yield name;
    }
  }
  function direct(path) {
    if (realpathSync(dirname(path)) !== dirname(path)) throw Error('Original could not be saved: a folder is a link.');
  }
  function keep(name) {
    if (kept.has(name)) return;
    const path = join(root, name), before = stat(path);
    if (!before) return;
    direct(path);
    store ??= mkdtempSync(join(tmpdir(), 'voxt-originals-'));
    const copy = join(store, String(kept.size));
    copyFileSync(path, copy, COPYFILE_EXCL | COPYFILE_FICLONE);
    const after = stat(path);
    if (!same(before, after) || before.ctimeMs !== after.ctimeMs) {
      rmSync(copy);
      throw Error('Original could not be saved: the file changed meanwhile. Try again.');
    }
    kept.set(name, { copy, info: before });
  }

  return {
    // Before a tool changes this one file.
    file(path) {
      if (!complete) keep(relative(cwd, path));
    },
    // Before a command, which can change any file. False if the folder is too large to keep.
    folder() {
      if (complete) return true;
      const names = [];
      let size = 0;
      for (const name of walk()) {
        size += stat(join(root, name))?.size ?? 0;
        if (names.push(name) > entries || size > bytes) return false;
      }
      names.forEach(keep);
      return complete = true;
    },
    // Put the original of each file that changed in .trash.
    save() {
      let places;
      for (const [name, one] of kept) {
        const now = stat(join(root, name));
        if (same(now, one.info) || one.saved && same(stat(one.saved.path), one.saved.info)) continue;
        if (now?.size === one.info.size && readFileSync(join(root, name)).equals(readFileSync(one.copy))) continue;
        if (!now) {
          // Moved or renamed, also to .trash: nothing is lost.
          places ??= new Map([...walk('', true)].map(other => stat(join(root, other))).filter(Boolean).map(info => [info.ino, info]));
          if (same(places.get(one.info.ino), one.info)) continue;
        }
        stamp ??= new Date().toISOString().slice(0, 19).replace('T', ' ').replaceAll(':', '-') + ' ' + store.slice(-6);
        const path = resolve(root, '.trash', stamp, name);
        mkdirSync(join(root, '.trash'), { recursive: true });
        direct(join(root, '.trash', stamp));
        mkdirSync(dirname(path), { recursive: true });
        direct(path);
        rmSync(path, { force: true });
        copyFileSync(one.copy, path, COPYFILE_EXCL | COPYFILE_FICLONE);
        one.saved = { path, info: stat(path) };
      }
    },
    // The user's next request: what is there now is the original.
    turn() {
      this.save();
      if (store) rmSync(store, { recursive: true, force: true });
      kept.clear();
      store = stamp = undefined;
      complete = false;
    },
  };
}
