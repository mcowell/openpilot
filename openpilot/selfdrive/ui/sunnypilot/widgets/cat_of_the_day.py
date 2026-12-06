"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Cat of the day for the offroad home screen's left column (in place of upstream's comma prime ad).

The device keeps a pool of POOL_SIZE random cat pictures from thecatapi.com. Each day it shows the one shown least
recently, so the daily change needs no network (the device is usually off when parked and boots straight into a
drive). Cats older than REFRESH_DAYS are replaced in the background whenever the device is on, parked and on Wi-Fi
(not over cellular: parked away from home it just keeps what it has); the old ones are only deleted once enough new
ones arrived, so offline it keeps rotating the old set. The only requests are a GET to
the cat API and one to its image host; nothing about the device or the car is sent.
"""
import hashlib
import json
import os
import threading
import time

import raylib_nb as rl
import requests

from openpilot.cereal import log
from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths
from openpilot.common.realtime import drop_realtime
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

# PNG only: this raylib build can't decode JPEG
CAT_API = "https://api.thecatapi.com/v1/images/search?mime_types=png&size=med"
CAT_DIR = os.path.join(Paths.comma_home(), "cat_of_the_day") if PC else "/data/media/0/cat_of_the_day"
STATE_FILE = "cats.json"
POOL_SIZE = 7  # cats kept: a different one each day of the week
REFRESH_DAYS = 7  # a cat this many days old is replaced
# the device clock is UTC: a new day starts at 09:00 UTC = 4 am in Ottawa (5 am in summer)
DAY_START_UTC_H = 9
# background downloads: a check every IDLE_S; after a failure (offline, API down, Wi-Fi not up yet at boot) the next
# try is RETRY_FIRST_S later, doubling up to RETRY_MAX_S
IDLE_S = 60.
RETRY_FIRST_S = 30.
RETRY_MAX_S = 600.
CHECK_S = 5.0  # how often the widget checks which cat to show
TRIES = 5  # pictures asked for per download, skipping ones that are too big, not PNG, or already in the pool
MAX_BYTES = 8_000_000
MAX_PIXELS = 4_000_000
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

BOX = rl.Color(51, 51, 51, 255)
LABEL = rl.Color(170, 170, 170, 255)
PAD = 20


def day_number(unix_time: float) -> int:
  """Days since 1970, each starting at DAY_START_UTC_H"""
  return int((unix_time - DAY_START_UTC_H * 3600) // 86400)


def on_wifi() -> bool:
  try:
    return ui_state.sm["deviceState"].networkType == log.DeviceState.NetworkType.wifi
  except Exception:  # no deviceState yet
    return False


def png_size(data: bytes) -> tuple[int, int] | None:
  """(width, height) from the PNG header, None if it isn't a PNG"""
  if len(data) < 24 or not data.startswith(PNG_SIGNATURE) or data[12:16] != b"IHDR":
    return None
  return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def download_cat(skip_urls: set[str], get=requests.get) -> tuple[str, bytes] | None:
  """(url, PNG bytes) of a random cat not in skip_urls, None if offline or nothing usable came back"""
  for _ in range(TRIES):
    try:
      url = get(CAT_API, timeout=10).json()[0]["url"]
      if not url.lower().endswith(".png") or url in skip_urls:
        continue
      data = get(url, timeout=20).content
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
      return None
    size = png_size(data)
    if size is not None and size[0] * size[1] <= MAX_PIXELS and len(data) <= MAX_BYTES:
      return url, data
  return None


class CatPool:
  """The cats on disk and which one is today's. cats.json:
  {"cats": [{"file", "url", "added": day}], "shown": {file: last day shown}, "today": {"day", "file"}}"""

  def __init__(self, cat_dir: str = CAT_DIR, get=requests.get):
    self.dir = cat_dir
    self._get = get
    self._lock = threading.Lock()  # the UI thread picks, the download thread adds

  def _load(self) -> dict:
    try:
      with open(os.path.join(self.dir, STATE_FILE)) as f:
        state = json.load(f)
    except (OSError, ValueError):
      state = {}
    state.setdefault("cats", [])
    state.setdefault("shown", {})
    state.setdefault("today", None)
    return state

  def _save(self, state: dict) -> None:
    tmp = os.path.join(self.dir, STATE_FILE + ".tmp")
    with open(tmp, "w") as f:
      json.dump(state, f)
    os.replace(tmp, os.path.join(self.dir, STATE_FILE))

  @staticmethod
  def _fresh(state: dict, today: int) -> list[dict]:
    return [c for c in state["cats"] if today - c["added"] < REFRESH_DAYS]

  def needs_cats(self, today: int) -> bool:
    with self._lock:
      return len(self._fresh(self._load(), today)) < POOL_SIZE

  def add_one(self, today: int) -> bool:
    """Download one new cat into the pool; once the pool is full of fresh cats, the stale ones go. False on failure."""
    with self._lock:
      known = {c["url"] for c in self._load()["cats"]}
    got = download_cat(known, self._get)  # no lock held while downloading
    if got is None:
      return False
    url, data = got
    name = f"cat_{hashlib.sha1(url.encode()).hexdigest()[:12]}.png"
    try:
      os.makedirs(self.dir, exist_ok=True)
      tmp = os.path.join(self.dir, name + ".tmp")
      with open(tmp, "wb") as f:
        f.write(data)
      os.replace(tmp, os.path.join(self.dir, name))
      with self._lock:
        state = self._load()
        state["cats"].append({"file": name, "url": url, "added": today})
        if len(self._fresh(state, today)) >= POOL_SIZE:
          pinned = (state["today"] or {}).get("file")
          for c in [c for c in state["cats"] if today - c["added"] >= REFRESH_DAYS and c["file"] != pinned]:
            state["cats"].remove(c)
            state["shown"].pop(c["file"], None)
            try:
              os.remove(os.path.join(self.dir, c["file"]))
            except OSError:
              pass
        self._save(state)
    except OSError:  # e.g. storage full: retried later like a network failure
      return False
    return True

  def pick(self, today: int) -> str | None:
    """Path of today's cat: chosen at the first look each day (never shown first, else shown least recently), then kept
    all day. None while the pool is empty."""
    with self._lock:
      state = self._load()
      cats = [c for c in state["cats"] if os.path.isfile(os.path.join(self.dir, c["file"]))]
      if not cats:
        return None
      pin = state["today"]
      if pin and pin["day"] == today and any(c["file"] == pin["file"] for c in cats):
        return os.path.join(self.dir, pin["file"])
      cat = min(cats, key=lambda c: (state["shown"].get(c["file"], -1), -c["added"]))
      state["shown"][cat["file"]] = today
      state["today"] = {"day": today, "file": cat["file"]}
      try:
        self._save(state)
      except OSError:
        pass  # shown anyway; the choice is made again on the next check
      return os.path.join(self.dir, cat["file"])


def fit(src_w: float, src_h: float, rect: rl.Rectangle) -> rl.Rectangle:
  """The largest rectangle of the picture's shape centred in rect (the whole cat, never cropped)"""
  scale = min(rect.width / src_w, rect.height / src_h)
  w, h = src_w * scale, src_h * scale
  return rl.Rectangle(rect.x + (rect.width - w) / 2, rect.y + (rect.height - h) / 2, w, h)


class CatOfTheDayWidget(Widget):
  def __init__(self, cat_dir: str = CAT_DIR):
    super().__init__()
    self._pool = CatPool(cat_dir)
    self._texture: rl.Texture | None = None
    self._loaded: tuple[str, float] | None = None  # (path, mtime) of the texture
    self._last_check = -CHECK_S
    self._font = gui_app.font(FontWeight.MEDIUM)
    # downloads run whatever the screen shows (screensaver, settings), only while parked on Wi-Fi
    threading.Thread(target=self._download_worker, daemon=True).start()

  def _download_worker(self):
    drop_realtime()
    retry = RETRY_FIRST_S
    while True:
      today = day_number(time.time())  # noqa: TID251 - the pool ages by calendar day
      if ui_state.started or not on_wifi() or not self._pool.needs_cats(today):
        time.sleep(IDLE_S)
      elif self._pool.add_one(today):
        retry = RETRY_FIRST_S
        time.sleep(1.)
      else:
        time.sleep(retry)
        retry = min(retry * 2, RETRY_MAX_S)

  def _update_state(self):
    now = time.monotonic()
    if now - self._last_check < CHECK_S:
      return
    self._last_check = now

    path = self._pool.pick(day_number(time.time()))  # noqa: TID251 - the cat changes with the calendar day
    if path is None:
      return
    try:
      key = (path, os.path.getmtime(path))
    except OSError:
      return
    if key != self._loaded:
      self._loaded = key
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
