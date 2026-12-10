# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Tests for perf_data_collection/perf_utils.py — shared pure helpers."""

import hashlib
import unittest

from tools.perf_data_collection.perf_utils import (
    VERSION_DIR_CAPTURE_PATTERN,
    VERSION_DIR_PATTERN,
    render_progress,
    sha256_file,
    split_slots,
)


class TestRenderProgress(unittest.TestCase):
    def test_total_non_positive_renders_all_dashes(self):
        self.assertEqual(render_progress(0, 0), "[" + "-" * 30 + "]")
        self.assertEqual(render_progress(5, -1), "[" + "-" * 30 + "]")

    def test_zero_progress_is_empty_bar(self):
        self.assertEqual(render_progress(0, 8), "[" + "-" * 30 + "]")

    def test_partial_progress_fills_by_ratio(self):
        self.assertEqual(render_progress(1, 4, width=10), "[##--------]")

    def test_progress_clamped_to_full_bar(self):
        self.assertEqual(render_progress(5, 5, width=10), "[##########]")
        self.assertEqual(render_progress(10, 5, width=10), "[##########]")

    def test_custom_width(self):
        bar = render_progress(50, 100, width=40)
        self.assertEqual(len(bar), 42)


class TestSplitSlots(unittest.TestCase):
    def test_none_returns_empty_list(self):
        self.assertEqual(split_slots(None), [])

    def test_blank_string_returns_empty_list(self):
        self.assertEqual(split_slots(""), [])
        self.assertEqual(split_slots("   "), [])

    def test_plain_semicolon_field(self):
        self.assertEqual(split_slots("a;b;c"), ["a", "b", "c"])

    def test_quoted_field_is_unquoted(self):
        self.assertEqual(split_slots('"1,2;3,4"'), ["1,2", "3,4"])
        self.assertEqual(split_slots('"1,2"'), ["1,2"])

    def test_empty_slots_are_preserved(self):
        self.assertEqual(split_slots("a;;b"), ["a", "", "b"])
        self.assertEqual(split_slots('"144,6144;144,1;"'), ["144,6144", "144,1", ""])

    def test_slots_are_stripped_and_unquoted(self):
        self.assertEqual(split_slots(' a ; "b" '), ["a", "b"])


class TestVersionDirPatterns(unittest.TestCase):
    def test_patterns_accept_canonical_version_dir(self):
        name = "vllm0.18.0_torch2.9.0_cann8.5"
        self.assertIsNotNone(VERSION_DIR_PATTERN.fullmatch(name))
        self.assertIsNotNone(VERSION_DIR_CAPTURE_PATTERN.fullmatch(name))

    def test_loose_pattern_ignores_non_version_dirs(self):
        for name in (
            "",
            "vllm0.18.0",
            "not_a_version",
            " vllm0.18.0_torch2.9.0_cann8.5",
        ):
            self.assertIsNone(VERSION_DIR_PATTERN.fullmatch(name))

    def test_loose_pattern_allows_extra_suffix(self):
        self.assertIsNotNone(VERSION_DIR_PATTERN.fullmatch("vllm0.18.0_torch2.9.0_cann8.5.RC1"))

    def test_capture_pattern_extracts_versions(self):
        match = VERSION_DIR_CAPTURE_PATTERN.fullmatch("vllm0.18.0_torch2.9.0_cann8.5")
        self.assertEqual(match.group("vllm"), "0.18.0")
        self.assertEqual(match.group("torch"), "2.9.0")
        self.assertEqual(match.group("cann"), "8.5")

    def test_capture_pattern_keeps_build_tag_in_cann(self):
        match = VERSION_DIR_CAPTURE_PATTERN.fullmatch("vllm0.13.0_torch2.9.0+cpu_cann8.5.RC1")
        self.assertEqual(match.group("vllm"), "0.13.0")
        self.assertEqual(match.group("torch"), "2.9.0+cpu")
        self.assertEqual(match.group("cann"), "8.5.RC1")

    def test_capture_pattern_rejects_non_version_dirs(self):
        self.assertIsNone(VERSION_DIR_CAPTURE_PATTERN.fullmatch("not_a_version"))


def test_sha256_file_matches_stdlib_digest(tmp_path):
    target = tmp_path / "sample.csv"
    payload = b"shapes,duration\n1,2,0.5\n"
    target.write_bytes(payload)
    assert sha256_file(target) == hashlib.sha256(payload).hexdigest()


def test_sha256_file_reads_in_chunks(tmp_path):
    # Payload larger than the 1 MiB read chunk exercises the chunk loop.
    target = tmp_path / "large.csv"
    payload = b"x" * (1024 * 1024 + 457)
    target.write_bytes(payload)
    assert sha256_file(target) == hashlib.sha256(payload).hexdigest()


def test_sha256_file_handles_empty_file(tmp_path):
    target = tmp_path / "empty.csv"
    target.write_bytes(b"")
    assert sha256_file(target) == hashlib.sha256(b"").hexdigest()


if __name__ == "__main__":
    unittest.main()
