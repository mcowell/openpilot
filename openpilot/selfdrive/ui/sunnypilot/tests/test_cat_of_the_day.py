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
from openpilot.selfdrive.ui.sunnypilot.widgets.cat_of_the_day import (
  CAT_API, POOL_SIZE, REFRESH_DAYS, CatPool, day_number, download_cat, png_size,
)

DAY = day_number(datetime(2026, 12, 6, 12, tzinfo=UTC).timestamp())


def png(w: int, h: int) -> bytes:
  return b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + w.to_bytes(4, "big") + h.to_bytes(4, "big") + b"\x00" * 5


class FakeResponse:
  def __init__(self, json_data=None, content=b""):
    self._json, self.content = json_data, content

  def json(self):
    if self._json is None:
      raise ValueError("not json")
    return self._json


class FakeCatApi:
  """The API hands out https://x/<n>.png in order (or the URLs given), each serving a small PNG"""
  def __init__(self, urls: list[str] | None = None):
    self.urls = list(urls) if urls is not None else None
    self.n = 0
    self.online = True

  def __call__(self, url, timeout=None):
    if not self.online:
      raise requests.ConnectionError("no network")
    if url == CAT_API:
      if self.urls is not None:
        return FakeResponse([{"url": self.urls.pop(0)}])
      self.n += 1
      return FakeResponse([{"url": f"https://x/{self.n}.png"}])
    if url.endswith(".jpg"):
      return FakeResponse(content=b"\xff\xd8 jpeg")
    if "huge" in url:
      return FakeResponse(content=png(4000, 3000))
    return FakeResponse(content=png(500, 400))


def fill(pool: CatPool, today: int) -> None:
  while pool.needs_cats(today):
    assert pool.add_one(today)


class TestCatOfTheDay(OpenpilotTestCase):
  def test_day_starts_at_4am_ottawa(self):
    def utc(*a):
      return datetime(*a, tzinfo=UTC).timestamp()
    self.assertEqual(day_number(utc(2026, 12, 5, 9, 0)) - day_number(utc(2026, 12, 5, 8, 59)), 1)  # 4:00 am EST
    self.assertEqual(day_number(utc(2026, 12, 6, 1, 0)), day_number(utc(2026, 12, 5, 9, 0)))  # 8 pm: same day

  def test_png_size(self):
    self.assertEqual(png_size(png(640, 480)), (640, 480))
    self.assertIsNone(png_size(b"\xff\xd8\xff\xe0 jpeg"))
    self.assertIsNone(png_size(b""))

  def test_download_skips_jpeg_huge_and_known(self):
    api = FakeCatApi(["https://x/a.jpg", "https://x/huge.png", "https://x/known.png", "https://x/ok.png"])
    self.assertEqual(download_cat({"https://x/known.png"}, api)[0], "https://x/ok.png")
    self.assertIsNone(download_cat(set(), FakeCatApi([f"https://x/{i}.jpg" for i in range(10)])))

  def test_pool_fills_and_shows_a_different_cat_each_day(self):
    with tempfile.TemporaryDirectory() as d:
      pool = CatPool(d, FakeCatApi())
      self.assertIsNone(pool.pick(DAY))
      fill(pool, DAY)
      week = [pool.pick(DAY + i) for i in range(POOL_SIZE)]
      self.assertEqual(len(set(week)), POOL_SIZE)
      self.assertTrue(all(os.path.isfile(p) for p in week))

  def test_same_cat_all_day(self):
    with tempfile.TemporaryDirectory() as d:
      pool = CatPool(d, FakeCatApi())
      self.assertTrue(pool.add_one(DAY))
      first = pool.pick(DAY)
      fill(pool, DAY)  # new cats arriving later that day don't replace the one already shown
      self.assertEqual(pool.pick(DAY), first)
      self.assertNotEqual(pool.pick(DAY + 1), first)

  def test_offline_keeps_rotating_the_old_cats(self):
    with tempfile.TemporaryDirectory() as d:
      api = FakeCatApi()
      pool = CatPool(d, api)
      fill(pool, DAY)
      api.online = False
      later = DAY + REFRESH_DAYS + 3
      self.assertTrue(pool.needs_cats(later))
      self.assertFalse(pool.add_one(later))
      shown = [pool.pick(later + i) for i in range(POOL_SIZE)]
      self.assertEqual(len(set(shown)), POOL_SIZE)  # still a different one each day
      self.assertEqual(len([f for f in os.listdir(d) if f.endswith(".png")]), POOL_SIZE)

  def test_weekly_refresh_replaces_old_cats_once_new_ones_are_in(self):
    with tempfile.TemporaryDirectory() as d:
      pool = CatPool(d, FakeCatApi())
      fill(pool, DAY)
      old = {pool.pick(DAY + i) for i in range(POOL_SIZE)}
      week2 = DAY + REFRESH_DAYS
      self.assertTrue(pool.add_one(week2))  # partial refresh: old cats stay, the new one is shown first
      new_first = pool.pick(week2)
      self.assertNotIn(new_first, old)
      self.assertEqual(len([f for f in os.listdir(d) if f.endswith(".png")]), POOL_SIZE + 1)
      fill(pool, week2)
      files = {os.path.join(d, f) for f in os.listdir(d) if f.endswith(".png")}
      self.assertEqual(len(files), POOL_SIZE)
      self.assertFalse(files & old)

  def test_todays_cat_survives_the_refresh(self):
    with tempfile.TemporaryDirectory() as d:
      pool = CatPool(d, FakeCatApi())
      fill(pool, DAY)
      week2 = DAY + REFRESH_DAYS
      today = pool.pick(week2)  # an old cat (the pool has no new ones yet) is today's
      fill(pool, week2)
      self.assertTrue(os.path.isfile(today))
      self.assertEqual(pool.pick(week2), today)

  def test_write_failure_is_a_failed_download(self):
    with tempfile.TemporaryDirectory() as d:
      blocker = os.path.join(d, "file")
      open(blocker, "w").close()  # cat dir under a file: makedirs fails
      pool = CatPool(os.path.join(blocker, "cats"), FakeCatApi())
      self.assertFalse(pool.add_one(DAY))
      self.assertIsNone(pool.pick(DAY))

  def test_not_on_wifi_without_device_state(self):
    from openpilot.selfdrive.ui.sunnypilot.widgets.cat_of_the_day import on_wifi
    self.assertFalse(on_wifi())  # no deviceState received: no downloads
