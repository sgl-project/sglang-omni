// Keeps the files of the task folder as they were before a tool changes them. The model cannot be relied on for this:
// in tests it changed files with a shell command and skipped the copy it was told to make. A changed or deleted file
// gets its original in .trash. Until then the originals are in `home`, where the next start finds them if this process
// is killed. This process is outside the sandbox, so it never follows a link.
import { constants, copyFileSync, existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { rm } from 'node:fs/promises';
import { basename, dirname, join, relative, sep } from 'node:path';

// Programs make these again. The rules tell the model that they are not kept.
const skipped = new Set(['.trash', '.git', 'node_modules', '.venv', 'venv', '__pycache__']);
const { COPYFILE_EXCL, COPYFILE_FICLONE, COPYFILE_FICLONE_FORCE } = constants;
const stat = path => {
  const info = lstatSync(path, { throwIfNoEntry: false });
  return info?.isFile() ? info : undefined;
};
const moved = (a, b) => a && b && a.ino === b.ino && a.size === b.size && a.mtimeMs === b.mtimeMs;
const same = (a, b) => moved(a, b) && a.ctimeMs === b.ctimeMs;
const unreadable = error => ['EACCES', 'EPERM', 'ENOENT', 'ENOTDIR'].includes(error.code);

// Create the folders of a path in root one by one, none of them through a link.
function folders(root, path) {
  let at = root;
  for (const part of relative(root, path).split(sep)) {
    at = join(at, part);
    if (!existsSync(at)) mkdirSync(at);
    if (!lstatSync(at).isDirectory()) throw Error(at + ' is not a folder');
  }
}

// Files near the top come first, in case there are too many.
function* walk(root, { trash = false } = {}) {
  const queue = trash ? ['.trash', ''] : [''];
  for (const dir of queue) {
    let list;
    try {
      list = readdirSync(join(root, dir), { withFileTypes: true });
    } catch (error) {
      if (unreadable(error)) continue;
      throw error;
    }
    for (const entry of list) {
      const name = join(dir, entry.name);
      if (entry.isFile()) yield name;
      else if (entry.isDirectory() && !skipped.has(entry.name)) queue.push(name);
    }
  }
}

function place(root, copy, stamp, name) {
  const path = join(root, '.trash', stamp, name);
  folders(root, dirname(path));
  rmSync(path, { force: true });
  copyFileSync(copy, path, COPYFILE_EXCL | COPYFILE_FICLONE);
  return { path, info: stat(path) };
}

// A large file with a new date counts as changed: another copy costs less than reading it.
const equal = (path, info, copy) => info?.size === stat(copy)?.size && info.size < 64 * 1024 * 1024 && readFileSync(path).equals(readFileSync(copy));

// The user looks for the folder by the time on their clock.
function local(date) {
  const two = number => String(number).padStart(2, '0');
  return [date.getFullYear(), two(date.getMonth() + 1), two(date.getDate())].join('-') + ' ' +
    [date.getHours(), date.getMinutes(), date.getSeconds()].map(two).join('-');
}

export function originals(cwd, home, { entries = 5000, bytes = 256 * 1024 * 1024 } = {}) {
  const root = realpathSync(cwd);
  let kept, seen, store, stamp, round, scanned, copied, failed;
  function reset() {
    kept = [];
    seen = new Map(); // each file as the last tool left it
    store = stamp = failed = undefined;
    round = 1;
    copied = 0;
    scanned = false;
  }
  reset();

  function keep(name, info, checked) {
    const path = join(root, name);
    // The walk of a whole folder checks each folder in it only once.
    if (!checked?.has(dirname(path)) && realpathSync(dirname(path)) !== dirname(path)) throw Error('a folder is a link');
    checked?.add(dirname(path));
    if (!store) {
      mkdirSync(home, { recursive: true, mode: 0o700 });
      store = mkdtempSync(join(home, 'task-'));
      stamp = local(new Date()) + ' ' + store.slice(-6);
      writeFileSync(join(store, 'task.json'), JSON.stringify({ root, pid: process.pid, stamp }));
    }
    // A file can have several originals, when the user saves it between tools.
    if (existsSync(join(store, String(round), name))) round++;
    const at = String(round);
    const copy = join(store, at, name);
    mkdirSync(dirname(copy), { recursive: true });
    try {
      copyFileSync(path, copy, COPYFILE_EXCL | COPYFILE_FICLONE_FORCE);
    } catch (error) {
      // Another volume cannot share the file's blocks.
      if (unreadable(error) || copied + info.size > bytes) throw error;
      copyFileSync(path, copy, COPYFILE_EXCL);
      copied += info.size;
    }
    const after = stat(path);
    if (after?.ino !== info.ino) {
      rmSync(copy);
      throw Error('the file was replaced meanwhile');
    }
    kept.push({ name, copy, at, info });
    seen.set(name, info);
  }

  const it = {
    // What could not be put in .trash.
    get failed() { return failed; },
    // Before a tool changes this one file.
    file(path) {
      const name = relative(cwd, path), info = stat(path);
      if (!info || same(info, seen.get(name))) return;
      keep(name, info);
    },
    // Before a command, which can change any file. Returns a file that could not be kept.
    folder() {
      const checked = new Set();
      let count = 0, missing;
      for (const name of walk(root)) {
        if (++count > entries) return missing ?? name;
        try {
          const info = stat(join(root, name));
          // The user can have saved it since the last tool.
          if (info && !same(info, seen.get(name))) keep(name, info, checked);
        } catch (error) {
          if (!unreadable(error)) missing ??= name;
        }
      }
      scanned = true;
      return missing;
    },
    // Put the original of each file that changed in .trash.
    save() {
      let places;
      failed = undefined;
      for (const one of kept) {
        try {
          const path = join(root, one.name), now = stat(path);
          if (same(now, one.info) || one.saved && same(stat(one.saved.path), one.saved.info)) continue;
          if (now && equal(path, now, one.copy)) {
            one.info = now;
            continue;
          }
          if (!now) {
            // Moved or renamed, also to .trash: nothing is lost.
            if (one.moved && moved(stat(one.moved), one.info)) continue;
            places ??= new Map([...walk(root, { trash: true })].map(name => join(root, name)).map(other => [stat(other)?.ino, other]));
            one.moved = places.get(one.info.ino);
            if (one.moved && moved(stat(one.moved), one.info)) continue;
          }
          one.saved = place(root, one.copy, stamp + (one.at === '1' ? '' : ' ' + one.at), one.name);
        } catch (error) {
          failed ??= one.name;
          console.error('Original not saved: ' + error.message);
        }
      }
    },
    // After a tool. What it made or changed is no original.
    after() {
      it.save();
      const names = scanned ? walk(root) : new Set(kept.map(one => one.name));
      let count = 0;
      for (const name of names) {
        if (++count > entries) break;
        try { seen.set(name, stat(join(root, name))); } catch { /* it is kept again */ }
      }
    },
    // The work is done. What is there now is the user's.
    end() {
      it.save();
      const done = store;
      if (done && !failed) discard(done);
      reset();
    },
  };
  return it;
}

function discard(store) {
  const old = join(dirname(store), 'old-' + basename(store));
  renameSync(store, old);
  rm(old, { recursive: true, force: true }).catch(() => {});
}

// Finish for processes that were killed during their work.
export function recover(home) {
  if (!existsSync(home)) return;
  for (const name of readdirSync(home)) {
    const store = join(home, name);
    try {
      if (name.startsWith('old-')) {
        rmSync(store, { recursive: true, force: true });
        continue;
      }
      const { root, pid, stamp } = JSON.parse(readFileSync(join(store, 'task.json'), 'utf8'));
      try {
        process.kill(pid, 0);
        continue; // still at work
      } catch (error) {
        if (error.code !== 'ESRCH') continue;
      }
      if (realpathSync(root) !== root) continue;
      for (const at of readdirSync(store)) {
        if (at === 'task.json') continue;
        for (const file of all(join(store, at))) {
          const copy = join(store, at, file), path = join(root, file);
          const to = stamp + (at === '1' ? '' : ' ' + at);
          if (!equal(path, stat(path), copy) && !existsSync(join(root, '.trash', to, file))) place(root, copy, to, file);
        }
      }
      discard(store);
    } catch (error) {
      console.error('Originals not recovered: ' + error.message);
    }
  }
}

const all = dir => readdirSync(dir, { recursive: true, withFileTypes: true })
  .filter(one => one.isFile()).map(one => relative(dir, join(one.parentPath, one.name)));
