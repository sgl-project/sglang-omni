import assert from 'node:assert/strict';
import test from 'node:test';
import { workspacePolicy, windowsTools } from './windows.mjs';

const cwd = 'D:\\任务\\演示';
const roots = ['C:\\Users\\sample\\.ssh', 'D:\\private', 'C:\\Users\\sample\\AppData\\Roaming\\VoxtPreview'];
const identity = p => p;
const info = (hard = false, link = false) => ({ isSymbolicLink: () => link, isFile: () => true, isDirectory: () => false, nlink: hard ? 2 : 1 });

test('document paths on a second volume with Unicode names', () => {
  const check = workspacePolicy(cwd, roots, identity, () => info());
  for (const file of ['notes.txt', '子文件夹\\演示.md', 'D:/任务/演示/1.csv', '.\\hello.txt', 'd:\\任务\\演示\\帮助.md']) check(file, true);
  assert.deepEqual(windowsTools, ['read', 'write', 'edit', 'ask_user_question']);
});

test('drive, private, executable, device, stream, traversal and startup names', () => {
  const check = workspacePolicy(cwd, roots, identity, () => {});
  for (const file of ['.env', '.ssh/secret', '.git/config', 'C:\\other\\a', '..\\x', 'd:foo', '\\\\server\\share\\x', '\\\\?\\d:\\x',
    '..\\演示-more\\x', 'd:\\PRIVATE\\a', 'NUL.txt', 'aux', 'a:b', 'file.txt:stream', 'x .\\me.txt', 'test.txt.', 'desktop.ini', 'task.lnk', 'x.PS1', 'cmd.exe']) {
    assert.throws(() => check(file, true), undefined, file);
  }
  for (const dir of ['C:\\Users\\sample', 'C:\\Users\\sample\\.SSH', 'D:\\PRIVATE\\sub', 'D:\\']) {
    assert.throws(() => workspacePolicy(dir, roots, identity, () => {}));
  }
});

test('reject aliases and multiply linked files on every dispatch', () => {
  for (const stat of [() => info(true), () => info(false, true)]) {
    assert.throws(() => workspacePolicy(cwd, roots, identity, stat)('sub\\file'));
  }
  assert.throws(() => workspacePolicy(cwd, roots, p => p === cwd ? p : 'D:\\private\\note.txt', () => info())('note.txt'));
});
