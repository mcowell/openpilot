"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Cat of the day for the offroad home screen's left column (in place of upstream's comma prime ad): a random cat picture
from thecatapi.com, fetched once a day and kept on the device, so the last one still shows offline. The only requests
are a GET to the cat API and one to its image host; nothing about the device or the car is sent.
"""
import json
import os
import threading
import time
from datetime import UTC, datetime

import raylib_nb as rl
import requests

from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths
from openpilot.common.realtime import drop_realtime
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

# PNG only: this raylib build can't decode JPEG
CAT_API = "https://api.thecatapi.com/v1/images/search?mime_types=png&size=med"
CAT_DIR = os.path.join(Paths.comma_home(), "cat_of_the_day") if PC else "/data/media/0/cat_of_the_day"
# the device clock is UTC: a new day starts at 09:00 UTC = 4 am in Ottawa (5 am in summer), so the cat doesn't change
# in the evening
DAY_START_UTC_H = 9
# after a failed fetch (offline, API down, or Wi-Fi not up yet at boot): 30 s, doubling up to 10 min
RETRY_FIRST_S = 30.
RETRY_MAX_S = 600.
CHECK_S = 5.0  # how often the picture file is checked for a new cat
TRIES = 5  # pictures asked for per fetch, skipping ones that are too big or not PNG
MAX_BYTES = 8_000_000
MAX_PIXELS = 4_000_000
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

BOX = rl.Color(51, 51, 51, 255)
LABEL = rl.Color(170, 170, 170, 255)
PAD = 20


def cat_day(unix_time: float) -> str:
  return datetime.fromtimestamp(unix_time - DAY_START_UTC_H * 3600, tz=UTC).strftime("%Y-%m-%d")


def png_size(data: bytes) -> tuple[int, int] | None:
  """(width, height) from the PNG header, None if it isn't a PNG"""
  if len(data) < 24 or not data.startswith(PNG_SIGNATURE) or data[12:16] != b"IHDR":
    return None
  return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def read_meta(cat_dir: str = CAT_DIR) -> dict | None:
  try:
    with open(os.path.join(cat_dir, "cat.json")) as f:
      return json.load(f)
  except (OSError, ValueError):
    return None


def fetch_cat(day: str, cat_dir: str = CAT_DIR, get=requests.get) -> bool:
  """Download a random cat picture to cat_dir/cat.png (+ cat.json with its day and URL). True on success."""
  for _ in range(TRIES):
    try:
      url = get(CAT_API, timeout=10).json()[0]["url"]
      if not url.lower().endswith(".png"):
        continue
      data = get(url, timeout=20).content
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
      return False
    size = png_size(data)
    if size is None or size[0] * size[1] > MAX_PIXELS or len(data) > MAX_BYTES:
      continue
    try:
      os.makedirs(cat_dir, exist_ok=True)
      tmp = os.path.join(cat_dir, "cat.png.tmp")
      with open(tmp, "wb") as f:
        f.write(data)
      os.replace(tmp, os.path.join(cat_dir, "cat.png"))
      with open(tmp, "w") as f:
        json.dump({"day": day, "url": url}, f)
      os.replace(tmp, os.path.join(cat_dir, "cat.json"))
    except OSError:  # e.g. storage full: retried later like a network failure
      return False
    return True
  return False


def fit(src_w: float, src_h: float, rect: rl.Rectangle) -> rl.Rectangle:
  """The largest rectangle of the picture's shape centred in rect (the whole cat, never cropped)"""
  scale = min(rect.width / src_w, rect.height / src_h)
  w, h = src_w * scale, src_h * scale
  return rl.Rectangle(rect.x + (rect.width - w) / 2, rect.y + (rect.height - h) / 2, w, h)


class CatOfTheDayWidget(Widget):
  def __init__(self, cat_dir: str = CAT_DIR):
    super().__init__()
    self._dir = cat_dir
    self._texture: rl.Texture | None = None
    self._loaded_mtime: float | None = None
    self._last_check = -CHECK_S
    self._next_try = 0.
    self._retry_s = RETRY_FIRST_S
    self._thread: threading.Thread | None = None
    self._font = gui_app.font(FontWeight.MEDIUM)

  def _fetch_worker(self, day: str):
    drop_realtime()
    if fetch_cat(day, self._dir):
      self._retry_s = RETRY_FIRST_S
    else:
      self._next_try = time.monotonic() + self._retry_s
      self._retry_s = min(self._retry_s * 2, RETRY_MAX_S)

  def _update_state(self):
    now = time.monotonic()
    if now - self._last_check < CHECK_S:
      return
    self._last_check = now

    day = cat_day(time.time())  # noqa: TID251 - the cat changes with the calendar day
    meta = read_meta(self._dir)
    fetching = self._thread is not None and self._thread.is_alive()
    if (meta or {}).get("day") != day and not fetching and now >= self._next_try:
      self._thread = threading.Thread(target=self._fetch_worker, args=(day,), daemon=True)
      self._thread.start()

    path = os.path.join(self._dir, "cat.png")
    try:
      mtime = os.path.getmtime(path)
    except OSError:
      return
    if mtime != self._loaded_mtime:
      self._loaded_mtime = mtime
      self._load(path)

  def _load(self, path: str):
    image = rl.load_image(path)
    if image.width <= 0 or image.height <= 0:
      return  # unreadable: keep the previous cat
    rect = self._rect
    if rect.width > 0 and rect.height > 0:
      target = fit(image.width, image.height, rl.Rectangle(0, 0, rect.width - 2 * PAD, rect.height - 2 * PAD))
      if target.width < image.width:  # only ever scaled down, to keep the texture small
        rl.image_resize(image, max(1, int(target.width)), max(1, int(target.height)))
    texture = rl.load_texture_from_image(image)
    rl.unload_image(image)
    rl.set_texture_filter(texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
    if self._texture is not None:
      rl.unload_texture(self._texture)
    self._texture = texture

  def _render(self, rect: rl.Rectangle):
    rl.draw_rectangle_rounded(rect, 0.04, 20, BOX)
    inner = rl.Rectangle(rect.x + PAD, rect.y + PAD, rect.width - 2 * PAD, rect.height - 2 * PAD)
    if self._texture is None:
      for text, size, color, dy in (("Cat of the day", 64, rl.WHITE, -50), ("arrives once the device is online", 40, LABEL, 40)):
        w = measure_text_cached(self._font, text, size).x
        rl.draw_text_ex(self._font, text, rl.Vector2(rect.x + (rect.width - w) / 2, rect.y + rect.height / 2 + dy - size / 2),
                        size, 0, color)
      return
    tex = self._texture
    rl.draw_texture_pro(tex, rl.Rectangle(0, 0, tex.width, tex.height), fit(tex.width, tex.height, inner), rl.Vector2(0, 0), 0,
                        rl.WHITE)
