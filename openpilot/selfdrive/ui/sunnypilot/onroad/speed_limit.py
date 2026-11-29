"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import time
from dataclasses import dataclass
from enum import StrEnum
import pyray as rl

from openpilot.cereal import custom
from openpilot.common.constants import CV
from openpilot.selfdrive.ui.onroad.hud_renderer import UI_CONFIG
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.common import Mode as SpeedLimitMode
from openpilot.common.hardware import HARDWARE
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.sunnypilot.lib.utils import AlertFadeAnimator
from openpilot.system.ui.widgets import Widget

METER_TO_FOOT = 3.28084
METER_TO_MILE = 0.000621371
AHEAD_THRESHOLD = 5
SET_SPEED_NA = 255
KM_TO_MILE = 0.621371
VISION_STALE_TIME = 2.  # s without a signd message before its icon goes grey
VISION_READ_SHOW_TIME = 3.  # s a raw sign reading stays beside the icon
CAMERA_HALO_NEW_TIME = 3.  # s the camera halo stays thick after the camera changes the shown limit

AssistState = custom.LongitudinalPlanSP.SpeedLimit.AssistState
SpeedLimitSource = custom.LongitudinalPlanSP.SpeedLimit.Source


@dataclass(frozen=True)
class Colors:
  WHITE = rl.WHITE
  BLACK = rl.BLACK
  RED = rl.Color(235, 32, 32, 255)
  OVERSPEED = rl.Color(176, 48, 48, 255)  # over-speed number: a softer, darker red than the sign's ring
  GREY = rl.Color(145, 155, 149, 255)
  DARK_GREY = rl.Color(77, 77, 77, 255)
  SUB_BG = rl.Color(0, 0, 0, 180)
  MUTCD_LINES = rl.Color(255, 255, 255, 100)
  # camera sign reader (signd) status icon
  CAM_SCANNING = rl.Color(23, 179, 99, 255)
  CAM_TRACKING = rl.Color(40, 170, 255, 255)
  CAM_BACKED_OFF = rl.Color(255, 165, 0, 255)
  SCHOOL = rl.Color(198, 230, 0, 255)  # fluorescent yellow-green, as school zone signs
  WORK_ZONE = rl.Color(255, 122, 0, 255)  # construction orange, as Ontario temporary condition (TC) signs


SIGN_STYLE_CANADA = 1  # SpeedLimitSignStyle param: 0 auto, 1 Canadian sign for km/h


class SignShape(StrEnum):
  vienna = 'vienna'  # round EU sign (km/h, auto)
  canada = 'canada'  # Canadian MAXIMUM sign (km/h)
  mutcd = 'mutcd'  # US SPEED LIMIT sign (mph)


class IconSide(StrEnum):
  left = 'left'
  right = 'right'


class SpeedLimitAlertRenderer:
  ARROW_SIZE = 90 if HARDWARE.get_device_type() == 'mici' else 200

  def __init__(self):
    self.arrow_up = gui_app.texture("../../sunnypilot/selfdrive/assets/img_plus_arrow_up.png", self.ARROW_SIZE, self.ARROW_SIZE)
    self.arrow_down = gui_app.texture("../../sunnypilot/selfdrive/assets/img_minus_arrow_down.png", self.ARROW_SIZE, self.ARROW_SIZE)

    blank_image = rl.gen_image_color(self.ARROW_SIZE, self.ARROW_SIZE, rl.Color(0, 0, 0, 0))
    self.arrow_blank = rl.load_texture_from_image(blank_image)
    rl.unload_image(blank_image)

    self._pre_active_fade = AlertFadeAnimator(gui_app.target_fps, duration_on=0.75, rc=0.05)

  def update(self):
    assist_state = ui_state.sm['longitudinalPlanSP'].speedLimit.assist.state
    self._pre_active_fade.update(assist_state == AssistState.preActive)

  def speed_limit_pre_active_icon_helper(self):
    icon_alpha = max(0.0, min(self._pre_active_fade.alpha * 255.0, 255.0))
    txt_icon = self.arrow_blank
    icon_margin_x = 10
    icon_margin_y = 18

    if icon_alpha > 0:
      speed_conv = CV.MS_TO_KPH if ui_state.is_metric else CV.MS_TO_MPH
      speed_limit_final_last = ui_state.sm['longitudinalPlanSP'].speedLimit.resolver.speedLimitFinalLast

      v_cruise_cluster = ui_state.sm['carState'].vCruiseCluster
      set_speed = ui_state.sm['controlsState'].deprecated.vCruise if v_cruise_cluster == 0.0 else v_cruise_cluster
      if not ui_state.is_metric:
        set_speed *= KM_TO_MILE

      set_speed_round = round(set_speed)
      speed_limit_round = round(speed_limit_final_last * speed_conv)

      if set_speed_round < speed_limit_round:
        txt_icon = self.arrow_up
      elif set_speed_round > speed_limit_round:
        txt_icon = self.arrow_down

    return IconSide.right, txt_icon, icon_alpha, icon_margin_x, icon_margin_y


class SpeedLimitRenderer(Widget, SpeedLimitAlertRenderer):
  def __init__(self):
    Widget.__init__(self)
    SpeedLimitAlertRenderer.__init__(self)

    self.speed_limit = 0.0
    self.speed_limit_last = 0.0
    self.speed_limit_offset = 0.0
    self.speed_limit_valid = False
    self.speed_limit_last_valid = False
    self.speed_limit_final_last = 0.0
    self.speed_limit_source = SpeedLimitSource.none
    self.speed_limit_assist_state = AssistState.disabled
    self._camera_limit_shown: tuple[float, float] | None = None  # (limit, time) the camera's number went on the sign
    self.school_zone = False  # the shown limit is the camera's and it read a school zone pentagon on that sign
    self.work_zone = False  # the camera saw a road work sign within the last ~500 m

    self.speed_limit_ahead = 0.0
    self.speed_limit_ahead_dist = 0.0
    self.speed_limit_ahead_dist_prev = 0.0
    self.speed_limit_ahead_valid = False
    self.speed_limit_ahead_frame = 0

    self.is_cruise_set: bool = False
    self.is_cruise_available: bool = True
    self.set_speed: float = SET_SPEED_NA
    self.speed: float = 0.0
    self.v_ego_cluster_seen: bool = False

    self.font_bold = gui_app.font(FontWeight.BOLD)
    self.font_demi = gui_app.font(FontWeight.SEMI_BOLD)
    self.font_norm = gui_app.font(FontWeight.NORMAL)

  @property
  def speed_conv(self):
    return CV.MS_TO_KPH if ui_state.is_metric else CV.MS_TO_MPH

  def update(self):
    SpeedLimitAlertRenderer.update(self)
    sm = ui_state.sm
    if sm.recv_frame["carState"] < ui_state.started_frame:
      self.set_speed = SET_SPEED_NA
      self.speed = 0.0
      return

    if sm.updated["longitudinalPlanSP"]:
      lp_sp = sm["longitudinalPlanSP"]
      resolver = lp_sp.speedLimit.resolver
      assist = lp_sp.speedLimit.assist

      self.speed_limit = resolver.speedLimit * self.speed_conv
      self.speed_limit_last = resolver.speedLimitLast * self.speed_conv
      self.speed_limit_offset = resolver.speedLimitOffset * self.speed_conv
      self.speed_limit_valid = resolver.speedLimitValid
      self.speed_limit_last_valid = resolver.speedLimitLastValid
      self.speed_limit_final_last = resolver.speedLimitFinalLast * self.speed_conv
      self.speed_limit_source = resolver.source
      camera = self.speed_limit_source == SpeedLimitSource.vision and self.speed_limit_valid
      if not camera:
        self._camera_limit_shown = None
      elif self._camera_limit_shown is None or self._camera_limit_shown[0] != self.speed_limit:
        self._camera_limit_shown = (self.speed_limit, time.monotonic())
      self.speed_limit_assist_state = assist.state
      self.school_zone = camera and resolver.schoolZone
      self.work_zone = resolver.workZone

    if sm.updated["liveMapDataSP"]:
      lmd = sm["liveMapDataSP"]
      self.speed_limit_ahead_valid = lmd.speedLimitAheadValid
      self.speed_limit_ahead = lmd.speedLimitAhead * self.speed_conv
      self.speed_limit_ahead_dist = lmd.speedLimitAheadDistance

      if self.speed_limit_ahead_dist < self.speed_limit_ahead_dist_prev and self.speed_limit_ahead_frame < AHEAD_THRESHOLD:
        self.speed_limit_ahead_frame += 1
      elif self.speed_limit_ahead_dist > self.speed_limit_ahead_dist_prev and self.speed_limit_ahead_frame > 0:
        self.speed_limit_ahead_frame -= 1

      self.speed_limit_ahead_dist_prev = self.speed_limit_ahead_dist

    controls_state = sm['controlsState']
    car_state = sm["carState"]

    v_cruise_cluster = car_state.vCruiseCluster
    self.set_speed = (
      controls_state.deprecated.vCruise if v_cruise_cluster == 0.0 else v_cruise_cluster
    )
    self.is_cruise_set = 0 < self.set_speed < SET_SPEED_NA
    self.is_cruise_available = self.set_speed != -1

    if self.is_cruise_set and not ui_state.is_metric:
      self.set_speed *= KM_TO_MILE

    self.v_ego_cluster_seen = self.v_ego_cluster_seen or car_state.vEgoCluster != 0.0
    v_ego = car_state.vEgoCluster if self.v_ego_cluster_seen else car_state.vEgo
    self.speed = max(0.0, v_ego * self.speed_conv)

  @staticmethod
  def _draw_text_centered(font, text, size, pos_center, color):
    sz = measure_text_cached(font, text, size)
    rl.draw_text_ex(font, text, rl.Vector2(pos_center.x - sz.x / 2, pos_center.y - sz.y / 2), size, 0, color)

  def _render(self, rect: rl.Rectangle):
    width = UI_CONFIG.set_speed_width_metric if ui_state.is_metric else UI_CONFIG.set_speed_width_imperial
    x = rect.x + 60 + width + 30 - 6
    y = rect.y + 45 - 6

    sign_rect = rl.Rectangle(x, y, width, UI_CONFIG.set_speed_height + 6 * 2)

    alpha = self._pre_active_fade.alpha

    if ui_state.speed_limit_mode != SpeedLimitMode.off:
      if self._camera_limit_shown is not None:
        self._draw_camera_halo(sign_rect, time.monotonic() - self._camera_limit_shown[1], alpha)
      self._draw_sign_main(sign_rect, alpha)
      if self.speed_limit_assist_state == AssistState.preActive:
        self._draw_pre_active_arrow(sign_rect)
      else:
        self._draw_ahead_info(sign_rect)
      if self.school_zone and ui_state.speed_limit_show_school_zone:
        self._draw_school_plate(sign_rect, alpha)
      if self.work_zone and ui_state.speed_limit_show_work_zone:
        self._draw_work_zone(sign_rect, alpha)
      if ui_state.speed_limit_vision:
        self._draw_vision_status(sign_rect)

  def _draw_sign_main(self, rect, alpha=1.0):
    speed_limit_warning_enabled = ui_state.speed_limit_mode is not None and ui_state.speed_limit_mode >= SpeedLimitMode.warning
    has_limit = self.speed_limit_valid or self.speed_limit_last_valid
    is_overspeed = has_limit and round(self.speed_limit_final_last) < round(self.speed)

    limit_str = str(round(self.speed_limit_last)) if has_limit else "---"
    sub_text = ""
    if self.speed_limit_offset != 0:
      sign = "" if self.speed_limit_offset > 0 else "-"
      sub_text = f"{sign}{round(abs(self.speed_limit_offset))}"

    txt_color = Colors.BLACK
    if speed_limit_warning_enabled and is_overspeed:
      txt_color = Colors.OVERSPEED
    elif not self.speed_limit_valid:
      txt_color = Colors.GREY

    shape = self._sign_shape()
    if shape == SignShape.vienna:
      self._render_vienna(rect, limit_str, sub_text, txt_color, has_limit, alpha)
    elif shape == SignShape.canada:
      self._render_canada(rect, limit_str, sub_text, txt_color, has_limit, alpha)
    else:
      self._render_mutcd(rect, limit_str, sub_text, txt_color, has_limit, alpha)

  @staticmethod
  def _sign_shape() -> 'SignShape':
    if not ui_state.is_metric:
      return SignShape.mutcd
    return SignShape.canada if ui_state.speed_limit_sign_style == SIGN_STYLE_CANADA else SignShape.vienna

  def _draw_pre_active_arrow(self, sign_rect):
    _, txt_icon, icon_alpha, _, _ = SpeedLimitAlertRenderer.speed_limit_pre_active_icon_helper(self)
    if icon_alpha > 0 and txt_icon != self.arrow_blank:
      sign_margin = 12
      arrow_spacing = int(sign_margin * 1.4)
      arrow_x = sign_rect.x + sign_rect.width + arrow_spacing
      arrow_y = sign_rect.y + (sign_rect.height - txt_icon.height) / 2
      color = rl.Color(255, 255, 255, int(icon_alpha))
      rl.draw_texture_ex(txt_icon, rl.Vector2(arrow_x, arrow_y), 0.0, 1.0, color)

  def _render_vienna(self, rect, val, sub, color, has_limit, alpha=1.0):
    center = rl.Vector2(rect.x + rect.width / 2, rect.y + rect.height / 2)
    radius = (rect.width + 18) / 2

    white = rl.color_alpha(Colors.WHITE, alpha)
    red = rl.color_alpha(Colors.RED, alpha)
    black = rl.color_alpha(Colors.BLACK, alpha)
    dark_grey = rl.color_alpha(Colors.DARK_GREY, alpha)
    text_color = rl.color_alpha(color, alpha)

    rl.draw_circle_v(center, radius, white)
    rl.draw_ring(center, radius * 0.75, radius, 0, 360, 36, red)

    font_size = 70 if len(val) >= 3 else 85
    self._draw_text_centered(self.font_bold, val, font_size, center, text_color)

    if sub and has_limit:
      s_radius = radius * 0.4
      s_center = rl.Vector2(rect.x + rect.width - s_radius / 2, rect.y + s_radius / 2)

      rl.draw_circle_v(s_center, s_radius, black)
      rl.draw_ring(s_center, s_radius - 3, s_radius, 0, 360, 36, dark_grey)

      font_scale = 0.5 if len(sub) < 3 else 0.45
      self._draw_text_centered(self.font_bold, sub, int(s_radius * 2 * font_scale), s_center, white)

  def _render_mutcd(self, rect, val, sub, color, has_limit, alpha=1.0):
    white = rl.color_alpha(Colors.WHITE, alpha)
    black = rl.color_alpha(Colors.BLACK, alpha)
    dark_grey = rl.color_alpha(Colors.DARK_GREY, alpha)
    text_color = rl.color_alpha(color, alpha)

    rl.draw_rectangle_rounded(rect, 0.35, 10, white)

    inner = rl.Rectangle(rect.x + 10, rect.y + 10, rect.width - 20, rect.height - 20)
    outer_radius = 0.35 * rect.width / 2.0
    inner_radius = outer_radius - 10.0
    inner_roundness = inner_radius / (inner.width / 2.0)

    rl.draw_rectangle_rounded_lines_ex(inner, inner_roundness, 10, 4, black)

    self._draw_text_centered(self.font_demi, "SPEED", 40, rl.Vector2(rect.x + rect.width / 2, rect.y + 40), black)
    self._draw_text_centered(self.font_demi, "LIMIT", 40, rl.Vector2(rect.x + rect.width / 2, rect.y + 80), black)
    self._draw_text_centered(self.font_bold, val, 90, rl.Vector2(rect.x + rect.width / 2, rect.y + 150), text_color)

    if sub and has_limit:
      box_sz = rect.width * 0.3
      overlap = box_sz * 0.2
      s_rect = rl.Rectangle(rect.x + rect.width - box_sz / 1.5 + overlap, rect.y - box_sz / 1.25 + overlap, box_sz, box_sz)

      rl.draw_rectangle_rounded(s_rect, 0.35, 10, black)
      rl.draw_rectangle_rounded_lines_ex(s_rect, 0.35, 10, 6, dark_grey)

      f_scale = 0.6 if len(sub) < 3 else 0.475
      self._draw_text_centered(self.font_bold, sub, int(box_sz * f_scale), rl.Vector2(s_rect.x + box_sz / 2, s_rect.y + box_sz / 2), white)

  def _render_canada(self, rect, val, sub, color, has_limit, alpha=1.0):
    """Canadian (Ontario) regulatory sign: MAXIMUM / number / km/h on a black band"""
    white = rl.color_alpha(Colors.WHITE, alpha)
    black = rl.color_alpha(Colors.BLACK, alpha)
    dark_grey = rl.color_alpha(Colors.DARK_GREY, alpha)
    text_color = rl.color_alpha(color, alpha)
    mid_x = rect.x + rect.width / 2

    rl.draw_rectangle_rounded(rect, 0.2, 10, white)
    inner = rl.Rectangle(rect.x + 9, rect.y + 9, rect.width - 18, rect.height - 18)
    rl.draw_rectangle_rounded_lines_ex(inner, 0.16, 10, 4, black)

    self._draw_text_centered(self.font_demi, "MAXIMUM", 29, rl.Vector2(mid_x, rect.y + 40), black)
    font_size = 76 if len(val) >= 3 else 96
    self._draw_text_centered(self.font_bold, val, font_size, rl.Vector2(mid_x, rect.y + 110), text_color)

    band = rl.Rectangle(inner.x + 10, inner.y + inner.height - 54, inner.width - 20, 42)
    rl.draw_rectangle_rounded(band, 0.25, 8, black)
    self._draw_text_centered(self.font_demi, "km/h", 34, rl.Vector2(mid_x, band.y + band.height / 2), white)

    if sub and has_limit:
      box_sz = rect.width * 0.3
      overlap = box_sz * 0.2
      s_rect = rl.Rectangle(rect.x + rect.width - box_sz / 1.5 + overlap, rect.y - box_sz / 1.25 + overlap, box_sz, box_sz)
      rl.draw_rectangle_rounded(s_rect, 0.35, 10, black)
      rl.draw_rectangle_rounded_lines_ex(s_rect, 0.35, 10, 6, dark_grey)
      f_scale = 0.6 if len(sub) < 3 else 0.475
      self._draw_text_centered(self.font_bold, sub, int(box_sz * f_scale), rl.Vector2(s_rect.x + box_sz / 2, s_rect.y + box_sz / 2), white)

  def _draw_camera_halo(self, sign_rect, age: float, alpha: float = 1.0):
    """Ring around the sign while its number came from the camera (speed limit signs) rather than the map or car:
    thick for CAMERA_HALO_NEW_TIME after the camera changes it, then thinner for as long as it's the camera's.
    Fades with the sign (alpha) while Speed Limit Assist pulses it, or the halo would flash on its own."""
    width = 22 if age < CAMERA_HALO_NEW_TIME else 12
    color = rl.color_alpha(Colors.CAM_TRACKING, alpha)
    if self._sign_shape() == SignShape.vienna:
      center = rl.Vector2(sign_rect.x + sign_rect.width / 2, sign_rect.y + sign_rect.height / 2)
      radius = (sign_rect.width + 18) / 2
      rl.draw_ring(center, radius, radius + width, 0, 360, 48, color)
    else:
      halo = rl.Rectangle(sign_rect.x - width, sign_rect.y - width, sign_rect.width + 2 * width, sign_rect.height + 2 * width)
      rl.draw_rectangle_rounded(halo, 0.35, 10, color)

  def _draw_school_plate(self, sign_rect, alpha: float = 1.0):
    """School zone plate under the sign while the camera's limit is a school zone limit: the fluorescent yellow-green
    pentagon that is mounted above the speed limit sign (on screen the sign is at the top, so the plate goes below).
    Below the vision status badge; the map's AHEAD box, which also goes here, is never shown with a camera limit."""
    fill = rl.color_alpha(Colors.SCHOOL, alpha)
    black = rl.color_alpha(Colors.BLACK, alpha)
    w, h = sign_rect.width * 0.86, 104
    x0, y0 = sign_rect.x + (sign_rect.width - w) / 2, sign_rect.y + sign_rect.height + 30
    shoulder = y0 + h * 0.36
    def pentagon(inset):
      top = rl.Vector2(x0 + w / 2, y0 + inset * 1.4)
      left, right = rl.Vector2(x0 + inset, shoulder + inset * 0.4), rl.Vector2(x0 + w - inset, shoulder + inset * 0.4)
      bl, br = rl.Vector2(x0 + inset, y0 + h - inset), rl.Vector2(x0 + w - inset, y0 + h - inset)
      return top, left, right, bl, br
    for inset, color in ((0, black), (5, fill)):
      top, left, right, bl, br = pentagon(inset)
      rl.draw_triangle(top, left, right, color)  # counter-clockwise for raylib
      rl.draw_triangle(left, bl, br, color)
      rl.draw_triangle(left, br, right, color)
    self._draw_text_centered(self.font_bold, "SCHOOL", 34, rl.Vector2(x0 + w / 2, y0 + h * 0.68), black)

  def _ahead_shown(self) -> bool:
    return (self.speed_limit_source == SpeedLimitSource.map and self.speed_limit_ahead_valid and self.speed_limit_ahead > 0
            and self.speed_limit_ahead != self.speed_limit)

  def _draw_work_zone(self, sign_rect, alpha: float = 1.0):
    """Work zone diamond ("WORK") under the sign (below the school plate or the map's AHEAD box when shown) while the camera has
    seen a road work sign recently: an orange temporary condition diamond, as the signs that started it"""
    fill = rl.color_alpha(Colors.WORK_ZONE, alpha)
    black = rl.color_alpha(Colors.BLACK, alpha)
    side = 160  # corner to corner
    y0 = sign_rect.y + sign_rect.height + 30
    if self.school_zone:
      y0 += 104 + 16
    elif self._ahead_shown():
      y0 = sign_rect.y + sign_rect.height + 10 + 160 + 16
    cx, cy = sign_rect.x + sign_rect.width / 2, y0 + side / 2
    for half, color in ((side / 2, black), (side / 2 - 6, fill)):
      top, bottom = rl.Vector2(cx, cy - half), rl.Vector2(cx, cy + half)
      left, right = rl.Vector2(cx - half, cy), rl.Vector2(cx + half, cy)
      rl.draw_triangle(top, left, right, color)  # counter-clockwise for raylib
      rl.draw_triangle(left, bottom, right, color)
    self._draw_text_centered(self.font_bold, "WORK", 34, rl.Vector2(cx, cy), black)  # as the cluster's WORK plate

  def _draw_vision_status(self, sign_rect):
    """Debug badge on the sign's bottom-left corner: is signd running, and what is it doing.
    grey: no messages (starting or not running), green: scanning, blue: following a sign, orange: backed off because
    the driving model dropped frames. The latest raw reading is shown to its right for a few seconds.
    Whether the number on the sign is the camera's is shown by _draw_camera_halo."""
    sm = ui_state.sm
    alive = sm.recv_frame["liveVisionSpeedLimitSP"] >= ui_state.started_frame and \
      time.monotonic() - sm.recv_time["liveVisionSpeedLimitSP"] < VISION_STALE_TIME
    vsl = sm["liveVisionSpeedLimitSP"]
    if not alive:
      color = Colors.GREY
    elif vsl.guardLevel > 0:
      color = Colors.CAM_BACKED_OFF
    elif vsl.tracking:
      color = Colors.CAM_TRACKING
    else:
      color = Colors.CAM_SCANNING

    bg, fg = Colors.SUB_BG, color

    r = 30
    c = rl.Vector2(sign_rect.x + r / 2, sign_rect.y + sign_rect.height - r / 2)
    rl.draw_circle_v(c, r, bg)
    rl.draw_ring(c, r - 4, r, 0, 360, 36, color)
    # camera glyph: body, viewfinder bump, lens
    body = rl.Rectangle(c.x - 15, c.y - 8, 30, 20)
    rl.draw_rectangle_rec(rl.Rectangle(c.x - 6, c.y - 13, 12, 6), fg)
    rl.draw_rectangle_rounded(body, 0.3, 6, fg)
    rl.draw_circle_v(rl.Vector2(c.x, c.y + 2), 6, bg)
    if alive and vsl.guardLevel == 2:  # paused: strike through
      rl.draw_line_ex(rl.Vector2(c.x - 18, c.y + 18), rl.Vector2(c.x + 18, c.y - 18), 5, fg)

    if alive and 0 <= vsl.timeSinceRead < VISION_READ_SHOW_TIME:
      txt = "END" if vsl.lastReadSign == 0 else str(vsl.lastReadSign)
      sz = measure_text_cached(self.font_bold, txt, 36)
      pos = rl.Vector2(c.x + r + 14, c.y - sz.y / 2)  # right of the icon: the set speed box is on the left
      rl.draw_rectangle_rounded(rl.Rectangle(pos.x - 8, pos.y - 2, sz.x + 16, sz.y + 4), 0.4, 6, Colors.SUB_BG)
      rl.draw_text_ex(self.font_bold, txt, pos, 36, 0, color)

  def _draw_ahead_info(self, sign_rect):
    if not self._ahead_shown():
      return

    rect = rl.Rectangle(sign_rect.x + (sign_rect.width - 170) / 2, sign_rect.y + sign_rect.height + 10, 170, 160)
    rl.draw_rectangle_rounded(rect, 0.35, 10, Colors.SUB_BG)
    rl.draw_rectangle_rounded_lines_ex(rect, 0.35, 10, 3, Colors.MUTCD_LINES)

    mid_x = rect.x + rect.width / 2
    self._draw_text_centered(self.font_demi, "AHEAD", 40, rl.Vector2(mid_x, rect.y + 28), Colors.GREY)
    self._draw_text_centered(self.font_bold, str(round(self.speed_limit_ahead)), 70, rl.Vector2(mid_x, rect.y + 82), Colors.WHITE)
    self._draw_text_centered(self.font_norm, self._format_dist(self.speed_limit_ahead_dist), 36, rl.Vector2(mid_x, rect.y + 134), Colors.GREY)

  @staticmethod
  def _format_dist(d):
    # metric
    if ui_state.is_metric:
      if d < 50:
        return tr("Near")

      if d >= 1000:
        return f"{d / 1000:.1f} km"

      d_rounded = round(d, -1) if d < 200 else round(d, -2)
      return f"{int(d_rounded)} m"

    # imperial
    d_ft = d * METER_TO_FOOT
    if d_ft < 100:
      return tr("Near")

    if d_ft >= 900:
      return f"{d * METER_TO_MILE:.1f} mi"

    if d_ft < 500:
      return f"{int(round(d_ft / 50) * 50)} ft"

    return f"{int(round(d_ft / 100) * 100)} ft"
