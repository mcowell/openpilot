"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import os
import tempfile
from datetime import UTC, datetime

import requests

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.sunnypilot.widgets.cat_of_the_day import CAT_API, cat_day, fetch_cat, png_size, read_meta


def png(w: int, h: int, extra: int = 0) -> bytes:
  return b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + w.to_bytes(4, "big") + h.to_bytes(4, "big") + b"\x00" * (5 + extra)


class FakeResponse:
  def __init__(self, json_data=None, content=b""):
    self._json, self.content = json_data, content

  def json(self):
    if self._json is None:
      raise ValueError("not json")
    return self._json


def fake_get(pictures: list[tuple[str, bytes]]):
  """API answers in order, each image URL serves its bytes"""
  queue = list(pictures)
  served = dict(pictures)

  def get(url, timeout=None):
    if url == CAT_API:
      return FakeResponse([{"url": queue.pop(0)[0]}])
    return FakeResponse(content=served[url])
  return get


def utc(*args) -> float:
  return datetime(*args, tzinfo=UTC).timestamp()


class TestCatOfTheDay(OpenpilotTestCase):
  def test_day_starts_at_4am_ottawa(self):
    self.assertEqual(cat_day(utc(2026, 12, 5, 8, 59)), "2026-12-04")  # 3:59 am EST
    self.assertEqual(cat_day(utc(2026, 12, 5, 9, 0)), "2026-12-05")  # 4:00 am EST
    self.assertEqual(cat_day(utc(2026, 12, 6, 1, 0)), "2026-12-05")  # 8 pm EST: same cat all evening

  def test_png_size(self):
    self.assertEqual(png_size(png(640, 480)), (640, 480))
    self.assertIsNone(png_size(b"\xff\xd8\xff\xe0 jpeg"))
    self.assertIsNone(png_size(b""))

  def test_fetch_saves_picture_and_day(self):
    with tempfile.TemporaryDirectory() as d:
      data = png(500, 400)
      self.assertTrue(fetch_cat("2026-12-05", d, get=fake_get([("https://x/a.png", data)])))
      with open(os.path.join(d, "cat.png"), "rb") as f:
        self.assertEqual(f.read(), data)
      self.assertEqual(read_meta(d), {"day": "2026-12-05", "url": "https://x/a.png"})
      self.assertFalse(os.path.exists(os.path.join(d, "cat.png.tmp")))

  def test_fetch_skips_jpeg_and_huge_pictures(self):
    with tempfile.TemporaryDirectory() as d:
      get = fake_get([("https://x/a.jpg", b"jpeg"), ("https://x/b.png", png(4000, 3000)), ("https://x/c.png", png(800, 600))])
      self.assertTrue(fetch_cat("2026-12-05", d, get=get))
      self.assertEqual(read_meta(d)["url"], "https://x/c.png")

  def test_fetch_offline_keeps_the_old_cat(self):
    with tempfile.TemporaryDirectory() as d:
      self.assertTrue(fetch_cat("2026-12-04", d, get=fake_get([("https://x/a.png", png(500, 400))])))

      def offline(url, timeout=None):
        raise requests.ConnectionError("no network")
      self.assertFalse(fetch_cat("2026-12-05", d, get=offline))
      self.assertEqual(read_meta(d)["day"], "2026-12-04")
      self.assertTrue(os.path.exists(os.path.join(d, "cat.png")))

  def test_fetch_gives_up_after_bad_answers(self):
    with tempfile.TemporaryDirectory() as d:
      get = fake_get([(f"https://x/{i}.jpg", b"") for i in range(10)])
      self.assertFalse(fetch_cat("2026-12-05", d, get=get))
      self.assertIsNone(read_meta(d))

  def test_fetch_write_failure_is_a_failed_fetch(self):
    with tempfile.TemporaryDirectory() as d:
      blocker = os.path.join(d, "file")
      open(blocker, "w").close()  # cat_dir under a file: makedirs fails
      self.assertFalse(fetch_cat("2026-12-05", os.path.join(blocker, "cats"), get=fake_get([("https://x/a.png", png(500, 400))])))
