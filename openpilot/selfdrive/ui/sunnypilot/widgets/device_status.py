"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Car & Device status panel for the offroad home screen's right column (in place of upstream's Firehose prompt):
car battery, storage, offline maps, uploads and the last NAS sync. Everything is read on the device; no network.
"""
import json
from collections import deque
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime

import raylib_nb as rl

from openpilot.common.params import Params
from openpilot.common.realtime import drop_realtime
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.loggerd.config import get_available_bytes, get_available_percent
from openpilot.system.loggerd.deleter import MIN_BYTES, MIN_PERCENT
from openpilot.system.loggerd.xattr_cache import _getxattr
from openpilot.common.hardware.hw import Paths
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

# written by the NAS after each sync run (tools/nas/comma_sync.sh): {"time": unix s, "copied": n} or {"time": .., "failed": seg}
NAS_SYNC_FILE = "/data/media/0/nas_sync.json"

# the uploader's "uploaded" mark on each file (system/loggerd/uploader.py). Read uncached (xattr_cache.getxattr caches,
# and here the uploader process sets it, so a cached value would never change)
UPLOAD_ATTR_NAME, UPLOAD_ATTR_VALUE = 'user.upload', b'1'

GOOD, WARN, BAD, NONE = "good", "warn", "bad", "none"
COLORS = {GOOD: rl.Color(51, 171, 76, 255), WARN: rl.Color(218, 161, 28, 255), BAD: rl.Color(201, 34, 49, 255),
          NONE: rl.Color(110, 110, 110, 255)}
BOX = rl.Color(51, 51, 51, 255)
LABEL = rl.Color(170, 170, 170, 255)
LINE = rl.Color(70, 70, 70, 255)

REFRESH_S = 1.0  # params, voltage, storage
UPLOAD_SCAN_S = 60.0  # xattr scan of every log file
MAPS_OLD_DAYS = 60
BATTERY_AVG_S = 10  # the panda's reading moves +-40 mV second to second


@dataclass
class Row:
  label: str
  value: str
  sub: str
  level: str  # GOOD / WARN / BAD / NONE


def ago(seconds: float) -> str:
  if seconds < 90:
    return "just now"
  if seconds < 90 * 60:
    return f"{round(seconds / 60)} min ago"
  if seconds < 36 * 3600:
    return f"{round(seconds / 3600)} h ago"
  return f"{round(seconds / 86400)} days ago"


def battery_row(voltage_mv: float | None) -> Row:
  """Car battery as the panda measures it. 11.8 V is where the device stops drawing from the car."""
  if not voltage_mv:
    return Row("Car battery", "--", "no panda data", NONE)
  v = round(voltage_mv / 1000, 1)  # judged on the number shown, so "12.0 V" never reads "low"
  if v >= 13.0:
    return Row("Car battery", f"{v:.1f} V", "charging", GOOD)
  if v >= 12.0:
    return Row("Car battery", f"{v:.1f} V", "good", GOOD)
  if v >= 11.8:
    return Row("Car battery", f"{v:.1f} V", "low", WARN)
  return Row("Car battery", f"{v:.1f} V", "very low", BAD)


def storage_row(free_bytes: int, free_percent: float) -> Row:
  """The deleter removes the oldest drives below MIN_PERCENT free or MIN_BYTES."""
  value = f"{free_bytes / 1e9:.1f} GB free"
  if free_percent < MIN_PERCENT or free_bytes < MIN_BYTES:
    return Row("Storage", value, "deleting oldest drives", BAD)
  if free_percent < MIN_PERCENT + 5 or free_bytes < 1.5 * MIN_BYTES:
    return Row("Storage", value, f"oldest drives deleted below {MIN_PERCENT}%", WARN)
  return Row("Storage", value, f"{free_percent:.0f}% free", GOOD)


def maps_row(local: bool, location: str, state: str, downloaded: float | None, progress, now: float) -> Row:
  if progress:
    return Row("Maps", location or "--", "downloading", WARN)
  if not local or not downloaded:
    return Row("Maps", "none", "download in Settings > OSM", NONE)
  name = f"{state}, {location}" if state and state != "All" else location
  date = datetime.fromtimestamp(downloaded).strftime("%b %-d")
  if now - downloaded > MAPS_OLD_DAYS * 86400:
    return Row("Maps", name, f"downloaded {date}, update in Settings > OSM", WARN)
  return Row("Maps", name, f"downloaded {date}", GOOD)


def uploads_row(scan: tuple[int, int] | None) -> Row:
  """scan: (segments, segments whose qlog isn't uploaded yet). Full logs and video only upload on request."""
  if scan is None:
    return Row("Uploads", "--", "checking", NONE)
  segments, waiting = scan
  if waiting == 0:
    return Row("Uploads", "up to date", f"qlogs of all {segments} segments", GOOD)
  return Row("Uploads", f"{waiting} waiting", f"qlogs of {segments - waiting} of {segments} segments", WARN)


def nas_row(stamp: dict | None, now: float) -> Row:
  if not stamp or "time" not in stamp:
    return Row("NAS sync", "never", "no sync recorded", NONE)
  when = ago(now - stamp["time"])
  if stamp.get("failed"):
    return Row("NAS sync", when, "last copy failed", BAD)
  copied = stamp.get("copied", 0)
  sub = f"{copied} new segment{'s' if copied != 1 else ''} copied" if copied else "all drives copied"
  return Row("NAS sync", when, sub, GOOD if now - stamp["time"] < 36 * 3600 else NONE)


def scan_uploads(root: str) -> tuple[int, int]:
  segments = waiting = 0
  for seg in os.listdir(root):
    qlog = os.path.join(root, seg, "qlog.zst")
    if not os.path.isfile(qlog):
      continue
    segments += 1
    try:
      done = _getxattr(qlog, UPLOAD_ATTR_NAME) == UPLOAD_ATTR_VALUE
    except OSError:
      done = False
    waiting += not done
  return segments, waiting


def to_float(v) -> float | None:
  try:
    return float(v)
  except (TypeError, ValueError):
    return None


def read_nas_stamp(path: str = NAS_SYNC_FILE) -> dict | None:
  try:
    with open(path) as f:
      return json.load(f)
  except (OSError, ValueError):
    return None


class DeviceStatusWidget(Widget):
  def __init__(self):
    super().__init__()
    self._params = Params()
    self._rows: list[Row] = []
    self._last_refresh = 0.0
    self._upload_scan: tuple[int, int] | None = None
    self._voltages: deque[int] = deque(maxlen=int(BATTERY_AVG_S / REFRESH_S))
    self._last_upload_scan = -UPLOAD_SCAN_S
    self._scan_thread: threading.Thread | None = None
    self._title_font = gui_app.font(FontWeight.MEDIUM)
    self._label_font = gui_app.font(FontWeight.NORMAL)
    self._value_font = gui_app.font(FontWeight.SEMI_BOLD)

  def _scan_worker(self):
    drop_realtime()
    try:
      self._upload_scan = scan_uploads(Paths.log_root())
    except OSError:
      self._upload_scan = None

  def _update_state(self):
    now = time.monotonic()
    if now - self._last_upload_scan > UPLOAD_SCAN_S and not (self._scan_thread and self._scan_thread.is_alive()):
      self._last_upload_scan = now
      self._scan_thread = threading.Thread(target=self._scan_worker, daemon=True)
      self._scan_thread.start()
    if now - self._last_refresh < REFRESH_S:
      return
    self._last_refresh = now

    wall = time.time()  # noqa: TID251 - the map date and NAS stamp are Unix timestamps
    sm = ui_state.sm
    if sm.valid["pandaStates"] and len(sm["pandaStates"]) and sm["pandaStates"][0].voltage:
      self._voltages.append(sm["pandaStates"][0].voltage)
    else:
      self._voltages.clear()
    voltage = sum(self._voltages) / len(self._voltages) if self._voltages else None
    p = self._params
    self._rows = [
      battery_row(voltage),
      storage_row(get_available_bytes(default=0), get_available_percent(default=0)),
      maps_row(p.get_bool("OsmLocal"), p.get("OsmLocationTitle") or "", p.get("OsmStateTitle") or "", to_float(p.get("OsmDownloadedDate")),
               p.get("OSMDownloadProgress"), wall),
      uploads_row(self._upload_scan),
      nas_row(read_nas_stamp(), wall),
    ]

  def _render(self, rect: rl.Rectangle):
    rl.draw_rectangle_rounded(rect, 0.04, 20, BOX)
    pad = 56
    x0, x1 = rect.x + pad, rect.x + rect.width - pad
    rl.draw_text_ex(self._title_font, "Car & Device", rl.Vector2(x0, rect.y + 40), 64, 0, rl.WHITE)

    y = rect.y + 150
    row_h = (rect.y + rect.height - 40 - y) / max(len(self._rows), 1)
    for i, row in enumerate(self._rows):
      rl.draw_circle(int(x0 + 13), int(y + 26), 13, COLORS[row.level])
      rl.draw_text_ex(self._label_font, row.label, rl.Vector2(x0 + 46, y), 40, 0, LABEL)
      w = measure_text_cached(self._value_font, row.value, 44).x
      rl.draw_text_ex(self._value_font, row.value, rl.Vector2(x1 - w, y - 2), 44, 0, rl.WHITE)
      sw = measure_text_cached(self._label_font, row.sub, 30).x
      rl.draw_text_ex(self._label_font, row.sub, rl.Vector2(x1 - sw, y + 56), 30, 0,
                     COLORS[row.level] if row.level in (WARN, BAD) else LABEL)
      if i < len(self._rows) - 1:
        rl.draw_line_ex(rl.Vector2(x0, y + row_h - 22), rl.Vector2(x1, y + row_h - 22), 2, LINE)
      y += row_h
