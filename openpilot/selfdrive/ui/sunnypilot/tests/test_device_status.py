"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import json
import os
import tempfile

from openpilot.common.test import OpenpilotTestCase
from openpilot.system.loggerd.xattr_cache import _setxattr
from openpilot.selfdrive.ui.sunnypilot.widgets.device_status import (
  BAD, GOOD, NONE, WARN, UPLOAD_ATTR_NAME, UPLOAD_ATTR_VALUE, ago, battery_row, maps_row, nas_row, read_nas_stamp,
  scan_uploads, storage_row, uploads_row,
)

GB = 1_000_000_000
NOW = 1_796_000_000.0
DAY = 86400


class TestDeviceStatusRows(OpenpilotTestCase):
  def test_battery(self):
    self.assertEqual(battery_row(None).level, NONE)
    self.assertEqual(battery_row(14200).sub, "charging")
    row = battery_row(12089)
    self.assertEqual((row.value, row.sub, row.level), ("12.1 V", "good", GOOD))
    self.assertEqual(battery_row(11900).level, WARN)
    self.assertEqual(battery_row(11700).level, BAD)

  def test_battery_word_matches_the_number_shown(self):
    row = battery_row(11960)  # shows 12.0 V: must not say "low"
    self.assertEqual((row.value, row.sub, row.level), ("12.0 V", "good", GOOD))
    self.assertEqual(battery_row(11940).value, "11.9 V")
    self.assertEqual(battery_row(11940).level, WARN)

  def test_storage_follows_the_deleter(self):
    self.assertEqual(storage_row(40 * GB, 45.).level, GOOD)
    row = storage_row(int(8.9 * GB), 10.1)  # the device today: just above the 10% line
    self.assertEqual((row.value, row.level), ("8.9 GB free", WARN))
    self.assertEqual(storage_row(8 * GB, 9.5).level, BAD)  # below 10%: the deleter is removing drives
    self.assertEqual(storage_row(4 * GB, 50.).level, BAD)  # below 5 GB

  def test_maps(self):
    row = maps_row(True, "Canada", "All", NOW - 3 * DAY, None, NOW)
    self.assertEqual((row.value, row.level), ("Canada", GOOD))
    self.assertTrue(row.sub.startswith("downloaded "))
    self.assertEqual(maps_row(True, "Canada", "Ontario", NOW - 3 * DAY, None, NOW).value, "Ontario, Canada")
    self.assertEqual(maps_row(True, "Canada", "All", NOW - 90 * DAY, None, NOW).level, WARN)
    self.assertEqual(maps_row(False, "", "", None, None, NOW).level, NONE)
    self.assertEqual(maps_row(True, "Canada", "All", NOW, {"total_files": 10}, NOW).sub, "downloading")

  def test_uploads(self):
    self.assertEqual(uploads_row(None).level, NONE)
    row = uploads_row((336, 0))
    self.assertEqual((row.value, row.level), ("up to date", GOOD))
    self.assertEqual(uploads_row((336, 4)).value, "4 waiting")

  def test_nas(self):
    self.assertEqual(nas_row(None, NOW).value, "never")
    row = nas_row({"time": NOW - 14 * 60, "copied": 2}, NOW)
    self.assertEqual((row.value, row.sub, row.level), ("14 min ago", "2 new segments copied", GOOD))
    self.assertEqual(nas_row({"time": NOW - 60, "copied": 0}, NOW).sub, "all drives copied")
    self.assertEqual(nas_row({"time": NOW - 60, "failed": "x--1"}, NOW).level, BAD)
    self.assertEqual(nas_row({"time": NOW - 3 * DAY, "copied": 0}, NOW).level, NONE)  # car parked a while: not a fault

  def test_ago(self):
    self.assertEqual(ago(30), "just now")
    self.assertEqual(ago(14 * 60), "14 min ago")
    self.assertEqual(ago(5 * 3600), "5 h ago")
    self.assertEqual(ago(3 * DAY), "3 days ago")


class TestDeviceStatusFiles(OpenpilotTestCase):
  def test_scan_uploads_reads_the_uploader_mark(self):
    with tempfile.TemporaryDirectory() as root:
      for seg, uploaded in (("a--0", True), ("a--1", False), ("a--2", True)):
        os.makedirs(os.path.join(root, seg))
        qlog = os.path.join(root, seg, "qlog.zst")
        open(qlog, "w").close()
        if uploaded:
          _setxattr(qlog, UPLOAD_ATTR_NAME, UPLOAD_ATTR_VALUE)
      os.makedirs(os.path.join(root, "boot"))  # not a segment
      self.assertEqual(scan_uploads(root), (3, 1))

  def test_read_nas_stamp(self):
    with tempfile.TemporaryDirectory() as d:
      path = os.path.join(d, "nas_sync.json")
      self.assertIsNone(read_nas_stamp(path))
      with open(path, "w") as f:
        f.write("{bad json")
      self.assertIsNone(read_nas_stamp(path))
      with open(path, "w") as f:
        json.dump({"time": NOW, "copied": 2}, f)
      self.assertEqual(read_nas_stamp(path), {"time": NOW, "copied": 2})
