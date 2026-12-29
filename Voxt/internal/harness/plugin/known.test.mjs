import assert from 'node:assert/strict';
import test from 'node:test';
import { createKnown } from './known.mjs';

test('text goes to another place only in the user’s own words once the task read something private', () => {
    const k = createKnown(), mail = 'https://mail.example 1';
    k.more({ words: 'write 再看 there', selection: '' });
    assert.ok(k.text('a guess', mail));
    k.saw(mail);
    assert.ok(k.text('a guess', mail), 'it stays where it came from');
    assert.ok(!k.text('a guess', 'https://mail.example '), 'the same site signed out is another place');
    assert.ok(k.text(' 再看 ', 'https://a.example '));
    assert.ok(!k.text(' ', 'https://a.example '));
    k.saw('com.apple.mail');
    assert.ok(!k.only(mail) && !k.text('a guess', mail));
    const other = createKnown();
    other.more({ words: '', selection: 'a selected text' });
    assert.ok(!other.text('a selected text', mail));
});

test('only the user’s own words make an address known', () => {
    const k = createKnown();
    k.more({ words: '看 https://a.example/x?q=1。再看 https://b.example', selection: 'https://c.example/x' });
    k.more({ words: 'and https://d.example/y.', selection: '' });
    for (const [url, known] of [
        ['https://a.example/x?q=1', true], ['https://a.example/x?q=2', false], ['https://b.example/', true],
        ['https://c.example/x', false], ['https://c.example/', true], ['https://c.example/?q=1', false], ['https://c.example/#x', false], ['https://d.example/y', true], ['not an address', false],
    ]) assert.equal(k.address(url), known, url);
    k.add('https://c.example/x');
    assert.ok(k.address('https://c.example/x'));
});
