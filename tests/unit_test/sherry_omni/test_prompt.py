# SPDX-License-Identifier: Apache-2.0
"""Verify audio identity and chunked prompt expansion."""

import unittest

import torch

from sglang_omni.models.sherry_omni.prompt import inject_audio, prepare_prompt


class PromptTest(unittest.TestCase):
    def test_equal_duration_and_history(self):
        a = torch.ones(3, 4)
        b = -a
        prompt = [7, 248076, 8]
        first = prepare_prompt(prompt, [a], 128)
        repeat = prepare_prompt(prompt + [9], [a.clone()], 128)
        other = prepare_prompt(prompt, [b], 128)
        self.assertEqual(first.input_ids, [7, 248076, 248076, 248076, 8])
        self.assertEqual(first.input_ids, other.input_ids)
        self.assertEqual(first.cache_key, repeat.cache_key)
        self.assertNotEqual(first.cache_key, other.cache_key)

    def test_chunk_starts_and_ends_inside_different_clips(self):
        a = torch.arange(12.0).view(3, 4)
        b = -a
        prompt = prepare_prompt([7, 248076, 8, 248076], [a, b], 2)
        chunk = torch.zeros(5, 4, dtype=torch.bfloat16)
        for offset, clip in prompt.spans:
            inject_audio(chunk, 2, offset, clip)
        torch.testing.assert_close(chunk[:2].float(), a[1:])
        torch.testing.assert_close(chunk[2], torch.zeros_like(chunk[2]))
        torch.testing.assert_close(chunk[3:].float(), b[:2])

    def test_reject_invalid_spans(self):
        for clips in ([], [torch.empty(0, 4)], [torch.ones(2, 4)] * 2):
            with self.assertRaises(ValueError):
                prepare_prompt([248076], clips, 1)
        with self.assertRaises(ValueError):
            prepare_prompt([248076], [torch.ones(3, 4)], 32766)

    def test_text_only(self):
        self.assertIsNone(prepare_prompt([1, 2], [], 1).cache_key)
