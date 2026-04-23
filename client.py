"""Frontend client for the RPS rhythm game."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pygame
import requests
import websockets


WINDOW_W, WINDOW_H = 1280, 720
CAMERA_W, CAMERA_H = 640, 480
FPS = 60
SERVER_REQUEST_INTERVAL_SEC = 0.2
UPLOAD_MAX_WIDTH = 160
UPLOAD_JPEG_QUALITY = 45
BANDWIDTH_WINDOW_SEC = 1.0
LATENCY_WINDOW_SEC = 3.0
CAMERA_ZONE_W = WINDOW_W // 2
GAMEPLAY_ZONE_X = WINDOW_W // 2
GAMEPLAY_ZONE_W = WINDOW_W // 2
HIT_ZONE_Y = int(WINDOW_H * 0.8)
COLUMNS = ["rock", "paper", "scissors"]
NOTE_SPEED = 300
SPAWN_TOP_Y = -50
SPAWN_LEAD_MS = int(((HIT_ZONE_Y - SPAWN_TOP_Y) / NOTE_SPEED) * 1000)
COL_X = [int(GAMEPLAY_ZONE_X + GAMEPLAY_ZONE_W * (0.2 + 0.3 * i)) for i in range(len(COLUMNS))]
FRAME_PREVIEW_W = 180
FRAME_PREVIEW_H = 135

BASE_DIR = Path(__file__).resolve().parent
RES_DIR = BASE_DIR / "res"
DEFAULT_BACKEND = "http://34.217.97.152:8000"
DEFAULT_WS_BACKEND = "http://34.217.97.152:7000"
MENU_BG_MUSIC = RES_DIR / "background.mp3"
SETTINGS_FILE = BASE_DIR / "settings.json"
RESOLUTION_OPTIONS = ["1280x720", "1366x768", "1600x900"]
WINDOW_MODE_OPTIONS = ["windowed", "fullscreen"]

DEFAULT_SETTINGS = {
    "volume": 0.5,
    "window_mode": "windowed",
    "resolution": "1280x720",
    "delay_ms": 0,
    "camera_index": 0,
}


# DEBUG SERVER RESPONSE LOGS START
# Remove or comment out this block and the draw call in `run_game()` to disable debugging.
SERVER_RESPONSE_LOGS: list[str] = []
SERVER_RESPONSE_LOG_LIMIT = 6
# DEBUG SERVER RESPONSE LOGS END


# DEBUG BANDWIDTH TRACKER START
# Comment out this block and the draw call in `run_game()` to disable bandwidth debugging.
UPLOAD_EVENTS: list[tuple[float, int]] = []
DOWNLOAD_EVENTS: list[tuple[float, int]] = []
LATENCY_EVENTS: list[tuple[float, float]] = []
GAME_LATENCY_SAMPLES: list[float] = []
# DEBUG BANDWIDTH TRACKER END


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def parse_resolution(resolution_text: str) -> tuple[int, int]:
    try:
        width_s, height_s = resolution_text.lower().split("x", 1)
        return int(width_s), int(height_s)
    except Exception:
        return WINDOW_W, WINDOW_H


def load_settings() -> dict:
    settings = DEFAULT_SETTINGS.copy()
    if SETTINGS_FILE.exists():
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                settings.update(data)
        except Exception:
            pass

    settings["volume"] = float(clamp(float(settings.get("volume", 0.5)), 0.0, 1.0))
    settings["delay_ms"] = int(clamp(int(settings.get("delay_ms", 0)), -300, 300))
    settings["window_mode"] = settings.get("window_mode", "windowed") if settings.get("window_mode", "windowed") in WINDOW_MODE_OPTIONS else "windowed"
    settings["resolution"] = settings.get("resolution", "1280x720") if settings.get("resolution", "1280x720") in RESOLUTION_OPTIONS else "1280x720"
    settings["camera_index"] = int(max(0, settings.get("camera_index", 0)))
    return settings


def save_settings(settings: dict) -> None:
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def detect_cameras(max_index: int = 5) -> list[int]:
    detected: list[int] = []
    for camera_index in range(max_index + 1):
        cap = cv2.VideoCapture(camera_index)
        try:
            if cap is not None and cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    detected.append(camera_index)
        finally:
            if cap is not None:
                cap.release()
    return detected or [0]


def apply_display_settings(settings: dict):
    width, height = parse_resolution(settings.get("resolution", "1280x720"))
    flags = pygame.FULLSCREEN if settings.get("window_mode", "windowed") == "fullscreen" else 0
    return pygame.display.set_mode((width, height), flags)


def add_server_response_log(message: str) -> None:
    # DEBUG SERVER RESPONSE LOGS START
    SERVER_RESPONSE_LOGS.append(message)
    del SERVER_RESPONSE_LOGS[:-SERVER_RESPONSE_LOG_LIMIT]
    # DEBUG SERVER RESPONSE LOGS END


def _summarize_response_text(text: str, limit: int = 80) -> str:
    cleaned = " ".join(text.split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


def log_server_response(label: str, response) -> None:
    # DEBUG SERVER RESPONSE LOGS START
    content_type = response.headers.get("content-type", "")
    preview = ""
    if "application/json" in content_type:
        try:
            payload = response.json()
            # Keep logs compact when debug frame payload exists.
            if isinstance(payload, dict) and "debug_received_frame_jpeg_b64" in payload:
                payload = payload.copy()
                payload["debug_received_frame_jpeg_b64"] = f"<b64:{len(payload['debug_received_frame_jpeg_b64'])} chars>"
            preview = _summarize_response_text(str(payload))
        except Exception:
            preview = _summarize_response_text(response.text)
    elif response.content:
        preview = f"{len(response.content)} bytes"
    else:
        preview = _summarize_response_text(response.text)

    add_server_response_log(f"{label} -> {response.status_code} {preview}".strip())
    # DEBUG SERVER RESPONSE LOGS END


def draw_server_response_logs(screen) -> None:
    # DEBUG SERVER RESPONSE LOGS START
    if not SERVER_RESPONSE_LOGS:
        return

    panel_h = 120
    panel_y = WINDOW_H - panel_h
    panel = pygame.Surface((WINDOW_W, panel_h), flags=pygame.SRCALPHA)
    panel.fill((0, 0, 0, 180))
    screen.blit(panel, (0, panel_y))

    font = pygame.font.SysFont(None, 20)
    title = font.render("Server debug log", True, (255, 255, 255))
    screen.blit(title, (10, panel_y + 6))

    max_lines = 4
    start_y = panel_y + 28
    for index, line in enumerate(SERVER_RESPONSE_LOGS[-max_lines:]):
        text = font.render(line, True, (235, 235, 235))
        screen.blit(text, (10, start_y + index * 20))
    # DEBUG SERVER RESPONSE LOGS END


def _prune_bandwidth_events(now: float) -> None:
    # DEBUG BANDWIDTH TRACKER START
    cutoff_bandwidth = now - BANDWIDTH_WINDOW_SEC
    cutoff_latency = now - LATENCY_WINDOW_SEC
    while UPLOAD_EVENTS and UPLOAD_EVENTS[0][0] < cutoff_bandwidth:
        UPLOAD_EVENTS.pop(0)
    while DOWNLOAD_EVENTS and DOWNLOAD_EVENTS[0][0] < cutoff_bandwidth:
        DOWNLOAD_EVENTS.pop(0)
    while LATENCY_EVENTS and LATENCY_EVENTS[0][0] < cutoff_latency:
        LATENCY_EVENTS.pop(0)
    # DEBUG BANDWIDTH TRACKER END


def record_bandwidth(upload_bytes: int, download_bytes: int) -> None:
    # DEBUG BANDWIDTH TRACKER START
    now = time.monotonic()
    UPLOAD_EVENTS.append((now, upload_bytes))
    DOWNLOAD_EVENTS.append((now, download_bytes))
    _prune_bandwidth_events(now)
    # DEBUG BANDWIDTH TRACKER END


def record_latency(latency_ms: float) -> None:
    # DEBUG BANDWIDTH TRACKER START
    now = time.monotonic()
    LATENCY_EVENTS.append((now, latency_ms))
    GAME_LATENCY_SAMPLES.append(latency_ms)
    _prune_bandwidth_events(now)
    # DEBUG BANDWIDTH TRACKER END


def reset_latency_samples() -> None:
    # DEBUG BANDWIDTH TRACKER START
    LATENCY_EVENTS.clear()
    GAME_LATENCY_SAMPLES.clear()
    # DEBUG BANDWIDTH TRACKER END


def get_bandwidth_kbs() -> tuple[float, float]:
    # DEBUG BANDWIDTH TRACKER START
    now = time.monotonic()
    _prune_bandwidth_events(now)
    upload_bps = sum(size for _, size in UPLOAD_EVENTS) / BANDWIDTH_WINDOW_SEC
    download_bps = sum(size for _, size in DOWNLOAD_EVENTS) / BANDWIDTH_WINDOW_SEC
    return upload_bps / 1024.0, download_bps / 1024.0
    # DEBUG BANDWIDTH TRACKER END


def get_latency_ms() -> float:
    # DEBUG BANDWIDTH TRACKER START
    now = time.monotonic()
    _prune_bandwidth_events(now)
    if not LATENCY_EVENTS:
        return 0.0
    return LATENCY_EVENTS[-1][1]
    # DEBUG BANDWIDTH TRACKER END


def get_average_game_latency_ms() -> float:
    # DEBUG BANDWIDTH TRACKER START
    if not GAME_LATENCY_SAMPLES:
        return 0.0
    return sum(GAME_LATENCY_SAMPLES) / len(GAME_LATENCY_SAMPLES)
    # DEBUG BANDWIDTH TRACKER END


def draw_bandwidth_stats(screen) -> None:
    # DEBUG BANDWIDTH TRACKER START
    upload_kbs, download_kbs = get_bandwidth_kbs()
    latency_ms = get_latency_ms()

    box_x = 10
    box_y = 65
    box_w = 320
    box_h = 76
    pygame.draw.rect(screen, (255, 255, 255), (box_x, box_y, box_w, box_h), border_radius=8)

    font = pygame.font.SysFont(None, 24)
    line1 = font.render(f"Upload: {upload_kbs:6.1f} kB/s", True, (0, 0, 0))
    line2 = font.render(f"Download: {download_kbs:6.1f} kB/s", True, (0, 0, 0))
    line3 = font.render(f"Latency: {latency_ms:6.1f} ms", True, (0, 0, 0))
    screen.blit(line1, (box_x + 10, box_y + 4))
    screen.blit(line2, (box_x + 10, box_y + 28))
    screen.blit(line3, (box_x + 10, box_y + 52))
    # DEBUG BANDWIDTH TRACKER END


def draw_frame_preview(screen, frame_rgb) -> None:
    # DEBUG SENT FRAME PREVIEW START
    if frame_rgb is None:
        return

    preview = cv2.resize(frame_rgb, (FRAME_PREVIEW_W, FRAME_PREVIEW_H))
    preview_surface = pygame.image.frombuffer(preview.tobytes(), (FRAME_PREVIEW_W, FRAME_PREVIEW_H), "RGB")

    box_x = GAMEPLAY_ZONE_X + GAMEPLAY_ZONE_W - FRAME_PREVIEW_W - 12
    box_y = WINDOW_H - FRAME_PREVIEW_H - 42
    pygame.draw.rect(screen, (255, 255, 255), (box_x - 2, box_y - 22, FRAME_PREVIEW_W + 4, FRAME_PREVIEW_H + 24), border_radius=8)
    screen.blit(preview_surface, (box_x, box_y))

    font = pygame.font.SysFont(None, 18)
    label = font.render("Sent frame preview", True, (0, 0, 0))
    screen.blit(label, (box_x, box_y - 18))
    # DEBUG SENT FRAME PREVIEW END


def decode_server_received_frame(state: dict):
    # DEBUG RECEIVED FRAME PREVIEW START
    frame_b64 = state.get("debug_received_frame_jpeg_b64")
    if not frame_b64:
        return None
    try:
        raw = base64.b64decode(frame_b64)
        buffer = np.frombuffer(raw, dtype=np.uint8)
        frame_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return None
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        return None
    # DEBUG RECEIVED FRAME PREVIEW END


def draw_received_frame_preview(screen, frame_rgb) -> None:
    # DEBUG RECEIVED FRAME PREVIEW START
    if frame_rgb is None:
        return

    preview = cv2.resize(frame_rgb, (FRAME_PREVIEW_W, FRAME_PREVIEW_H))
    preview_surface = pygame.image.frombuffer(preview.tobytes(), (FRAME_PREVIEW_W, FRAME_PREVIEW_H), "RGB")

    box_x = GAMEPLAY_ZONE_X + GAMEPLAY_ZONE_W - (FRAME_PREVIEW_W * 2) - 28
    box_y = WINDOW_H - FRAME_PREVIEW_H - 42
    pygame.draw.rect(screen, (255, 255, 255), (box_x - 2, box_y - 22, FRAME_PREVIEW_W + 4, FRAME_PREVIEW_H + 24), border_radius=8)
    screen.blit(preview_surface, (box_x, box_y))

    font = pygame.font.SysFont(None, 18)
    label = font.render("Server received preview", True, (0, 0, 0))
    screen.blit(label, (box_x, box_y - 18))
    # DEBUG RECEIVED FRAME PREVIEW END


def request_json(url: str, method: str = "get", **kwargs):
    response = getattr(requests, method)(url, timeout=10, **kwargs)
    log_server_response(f"{method.upper()} {url}", response)
    response.raise_for_status()
    return response.json()


def load_note_images(image_size=(60, 60)):
    images = {}
    for kind in COLUMNS:
        img_path = RES_DIR / f"{kind}.png"
        try:
            img = pygame.image.load(str(img_path))
            img = pygame.transform.scale(img, image_size)
            images[kind] = img
        except Exception:
            images[kind] = None
    return images


def draw_notes(screen, notes, note_images):
    for note in notes:
        base_color = (0, 200, 0) if note.get("hit") else (50, 50, 200) if note["kind"] == "rock" else (200, 50, 50) if note["kind"] == "paper" else (200, 200, 50)
        if note["mode"] == 2:
            length_px = 300 * (note["duration_ms"] / 1000.0)
            rect_w = 40
            rect_x = int(note["x"] - rect_w // 2)
            rect_y = int(note["y"] - length_px)
            rect = pygame.Rect(rect_x, rect_y, rect_w, length_px)
            pygame.draw.rect(screen, base_color, rect)
            pygame.draw.circle(screen, base_color, (int(note["x"]), rect_y), rect_w // 2)
            pygame.draw.circle(screen, base_color, (int(note["x"]), int(note["y"])), rect_w // 2)
            pygame.draw.circle(screen, (0, 0, 0), (int(note["x"]), int(note["y"])), 8)
            img = note_images.get(note["kind"])
            if img:
                img_rect = img.get_rect(center=(int(note["x"]), int(note["y"])))
                screen.blit(img, img_rect)
            else:
                font = pygame.font.SysFont(None, 20)
                txt = font.render(note["kind"][0].upper(), True, (0, 0, 0))
                screen.blit(txt, (note["x"] - txt.get_width() // 2, note["y"] - txt.get_height() // 2))
        else:
            pygame.draw.circle(screen, base_color, (int(note["x"]), int(note["y"])), 30)
            img = note_images.get(note["kind"])
            if img:
                img_rect = img.get_rect(center=(int(note["x"]), int(note["y"])))
                screen.blit(img, img_rect)
            else:
                font = pygame.font.SysFont(None, 24)
                txt = font.render(note["kind"][0].upper(), True, (0, 0, 0))
                screen.blit(txt, (note["x"] - txt.get_width() // 2, note["y"] - txt.get_height() // 2))


def build_multiplayer_note_schedule(map_notes: list[dict]) -> list[dict]:
    scheduled_notes: list[dict] = []
    for template in map_notes or []:
        try:
            note_id = int(template.get("id", 0))
            timestamp_ms = int(template.get("timestamp_ms", 0))
            mode = int(template.get("mode", 1))
            duration_ms = int(template.get("duration_ms", 0)) if mode == 2 else 0
        except Exception:
            continue

        kind = "rock" if note_id == 1 else "paper" if note_id == 2 else "scissors"
        column_index = COLUMNS.index(kind)
        scheduled_notes.append(
            {
                "id": note_id,
                "kind": kind,
                "x": COL_X[column_index],
                "y": SPAWN_TOP_Y,
                "timestamp_ms": timestamp_ms,
                "mode": mode,
                "duration_ms": duration_ms,
                "hit": False,
            }
        )

    scheduled_notes.sort(key=lambda item: item["timestamp_ms"])
    return scheduled_notes


def advance_multiplayer_notes(note_state: dict, elapsed_ms: int) -> None:
    if note_state is None:
        return

    scheduled_notes = note_state["scheduled_notes"]
    active_notes = note_state["active_notes"]
    previous_elapsed_ms = note_state["last_elapsed_ms"]
    dt_seconds = max(0, elapsed_ms - previous_elapsed_ms) / 1000.0

    for note in active_notes:
        note["y"] += NOTE_SPEED * dt_seconds

    while note_state["next_note_index"] < len(scheduled_notes):
        template = scheduled_notes[note_state["next_note_index"]]
        if elapsed_ms < template["timestamp_ms"] - SPAWN_LEAD_MS:
            break

        note = template.copy()
        note["y"] = SPAWN_TOP_Y
        if elapsed_ms > 0:
            late_ms = max(0, elapsed_ms - (template["timestamp_ms"] - SPAWN_LEAD_MS))
            note["y"] += NOTE_SPEED * (late_ms / 1000.0)
        active_notes.append(note)
        note_state["next_note_index"] += 1

    note_state["active_notes"] = [note for note in active_notes if note["y"] <= WINDOW_H + 200]
    note_state["last_elapsed_ms"] = elapsed_ms


def draw_prompts(screen, countdown_started, countdown_start_time, game_started):
    if countdown_started and not game_started:
        countdown_elapsed = time.time() - countdown_start_time
        countdown_num = 3 - int(countdown_elapsed)
        if countdown_num > 0:
            prompt = str(countdown_num)
            font = pygame.font.SysFont(None, 120)
            txt = font.render(prompt, True, (0, 0, 0))
            padding = 30
            rect_w = txt.get_width() + padding * 2
            rect_h = txt.get_height() + padding * 2
            rect_x = GAMEPLAY_ZONE_X + (GAMEPLAY_ZONE_W - rect_w) // 2
            rect_y = (WINDOW_H - rect_h) // 2
            prompt_rect = pygame.Rect(rect_x, rect_y, rect_w, rect_h)
            pygame.draw.rect(screen, (255, 255, 255), prompt_rect, border_radius=12)
            screen.blit(txt, (rect_x + padding, rect_y + padding))
    elif not game_started:
        prompt = "Press space bar to start"
        font = pygame.font.SysFont(None, 48)
        txt = font.render(prompt, True, (0, 0, 0))
        padding = 20
        rect_w = txt.get_width() + padding * 2
        rect_h = txt.get_height() + padding * 2
        rect_x = GAMEPLAY_ZONE_X + (GAMEPLAY_ZONE_W - rect_w) // 2
        rect_y = HIT_ZONE_Y - rect_h - 40
        prompt_rect = pygame.Rect(rect_x, rect_y, rect_w, rect_h)
        pygame.draw.rect(screen, (255, 255, 255), prompt_rect, border_radius=12)
        screen.blit(txt, (rect_x + padding, rect_y + padding))


def draw_volume(screen, volume_rect, volume):
    pygame.draw.rect(screen, (80, 80, 80), volume_rect)
    fill_w = int(volume_rect.width * volume)
    if fill_w > 0:
        pygame.draw.rect(screen, (100, 200, 100), (volume_rect.x, volume_rect.y, fill_w, volume_rect.height))
    pygame.draw.rect(screen, (255, 255, 255), volume_rect, 2)
    vol_font = pygame.font.SysFont(None, 24)
    vol_txt = vol_font.render(f"Volume: {int(volume * 100)}%", True, (0, 0, 0))
    vol_bg_w = vol_txt.get_width() + 10
    vol_bg_h = vol_txt.get_height() + 6
    vol_bg_x = volume_rect.x + volume_rect.width + 5
    vol_bg_y = volume_rect.y - 4
    pygame.draw.rect(screen, (255, 255, 255), (vol_bg_x, vol_bg_y, vol_bg_w, vol_bg_h))
    screen.blit(vol_txt, (vol_bg_x + 5, vol_bg_y + 3))


def draw_scoreboard(screen, score, highest_combo, restart_btn_rect, exit_btn_rect, avg_latency_ms: float = 0.0):
    overlay = pygame.Surface((GAMEPLAY_ZONE_W, WINDOW_H), flags=pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 128))
    screen.blit(overlay, (GAMEPLAY_ZONE_X, 0))

    board_w = 400
    board_h = 300
    board_x = GAMEPLAY_ZONE_X + (GAMEPLAY_ZONE_W - board_w) // 2
    board_y = (WINDOW_H - board_h) // 2
    board_rect = pygame.Rect(board_x, board_y, board_w, board_h)
    pygame.draw.rect(screen, (255, 255, 255), board_rect, border_radius=15)

    title_font = pygame.font.SysFont(None, 56)
    title_txt = title_font.render("Game Over", True, (0, 0, 0))
    screen.blit(title_txt, (board_x + (board_w - title_txt.get_width()) // 2, board_y + 20))

    score_font = pygame.font.SysFont(None, 44)
    score_txt = score_font.render(f"Score: {score}", True, (0, 0, 0))
    screen.blit(score_txt, (board_x + (board_w - score_txt.get_width()) // 2, board_y + 90))

    combo_txt = score_font.render(f"Highest Combo: {highest_combo}", True, (0, 0, 0))
    screen.blit(combo_txt, (board_x + (board_w - combo_txt.get_width()) // 2, board_y + 150))

    latency_font = pygame.font.SysFont(None, 30)
    latency_txt = latency_font.render(f"Avg Latency: {avg_latency_ms:.1f} ms", True, (0, 0, 0))
    screen.blit(latency_txt, (board_x + (board_w - latency_txt.get_width()) // 2, board_y + 195))

    pygame.draw.rect(screen, (100, 200, 100), restart_btn_rect, border_radius=8)
    pygame.draw.rect(screen, (0, 0, 0), restart_btn_rect, 2, border_radius=8)
    restart_txt = pygame.font.SysFont(None, 28).render("Restart", True, (0, 0, 0))
    screen.blit(restart_txt, (restart_btn_rect.x + (restart_btn_rect.width - restart_txt.get_width()) // 2, restart_btn_rect.y + (restart_btn_rect.height - restart_txt.get_height()) // 2))

    pygame.draw.rect(screen, (200, 100, 100), exit_btn_rect, border_radius=8)
    pygame.draw.rect(screen, (0, 0, 0), exit_btn_rect, 2, border_radius=8)
    exit_txt = pygame.font.SysFont(None, 28).render("Exit", True, (0, 0, 0))
    screen.blit(exit_txt, (exit_btn_rect.x + (exit_btn_rect.width - exit_txt.get_width()) // 2, exit_btn_rect.y + (exit_btn_rect.height - exit_txt.get_height()) // 2))


def format_duration_ms(duration_ms: int) -> str:
    seconds = max(0, int(round(duration_ms / 1000.0)))
    minutes = seconds // 60
    seconds %= 60
    return f"{minutes}:{seconds:02d}"


def draw_button(screen, rect: pygame.Rect, text: str, fill_color, text_color=(0, 0, 0), border_color=(0, 0, 0)):
    pygame.draw.rect(screen, fill_color, rect, border_radius=12)
    pygame.draw.rect(screen, border_color, rect, 2, border_radius=12)
    font = pygame.font.SysFont(None, 34)
    txt = font.render(text, True, text_color)
    screen.blit(txt, (rect.x + (rect.width - txt.get_width()) // 2, rect.y + (rect.height - txt.get_height()) // 2))


def draw_page_background(screen, title: str, subtitle: str | None = None):
    screen_w, screen_h = screen.get_size()
    screen.fill((18, 18, 24))
    header = pygame.Rect(40, 30, screen_w - 80, 110)
    pygame.draw.rect(screen, (32, 32, 42), header, border_radius=18)
    pygame.draw.rect(screen, (80, 80, 110), header, 2, border_radius=18)
    title_font = pygame.font.SysFont(None, 72)
    title_txt = title_font.render(title, True, (255, 255, 255))
    screen.blit(title_txt, (60, 50))
    if subtitle:
        sub_font = pygame.font.SysFont(None, 28)
        sub_txt = sub_font.render(subtitle, True, (210, 210, 210))
        screen.blit(sub_txt, (60, 96))


def draw_main_menu(screen):
    draw_page_background(screen, "RPS Rhythm Game", "Choose a mode to continue")
    button_w = 300
    button_h = 64
    spacing = 22
    total_h = button_h * 4 + spacing * 3
    start_y = (screen.get_height() - total_h) // 2 + 20
    center_x = (screen.get_width() - button_w) // 2
    buttons = {
        "single": pygame.Rect(center_x, start_y, button_w, button_h),
        "multi": pygame.Rect(center_x, start_y + (button_h + spacing), button_w, button_h),
        "settings": pygame.Rect(center_x, start_y + (button_h + spacing) * 2, button_w, button_h),
        "quit": pygame.Rect(center_x, start_y + (button_h + spacing) * 3, button_w, button_h),
    }
    draw_button(screen, buttons["single"], "SinglePlayer", (120, 210, 140))
    draw_button(screen, buttons["multi"], "Multiplayer", (120, 160, 220))
    draw_button(screen, buttons["settings"], "Settings", (220, 180, 120))
    draw_button(screen, buttons["quit"], "Quit", (220, 120, 120))
    return buttons


def draw_song_select(screen, songs: list[dict]):
    draw_page_background(screen, "Choose Music", "Select a song to start single player")
    back_rect = pygame.Rect(120, 520, 180, 56)
    draw_button(screen, back_rect, "Back", (160, 160, 160))

    song_buttons: list[tuple[dict, pygame.Rect]] = []
    start_y = 180
    row_h = 72
    for index, song in enumerate(songs):
        rect = pygame.Rect(120, start_y + index * (row_h + 12), 860, row_h)
        song_buttons.append((song, rect))
        pygame.draw.rect(screen, (40, 40, 54), rect, border_radius=12)
        pygame.draw.rect(screen, (90, 90, 120), rect, 2, border_radius=12)
        font = pygame.font.SysFont(None, 34)
        title = font.render(song.get("title", "Unknown"), True, (255, 255, 255))
        length = font.render(format_duration_ms(int(song.get("length_ms", 0))), True, (210, 210, 210))
        screen.blit(title, (rect.x + 20, rect.y + 18))
        screen.blit(length, (rect.right - length.get_width() - 20, rect.y + 18))
    return back_rect, song_buttons


def draw_placeholder_page(screen, title: str, subtitle: str):
    draw_page_background(screen, title, subtitle)
    back_rect = pygame.Rect(120, 500, 180, 56)
    draw_button(screen, back_rect, "Back", (160, 160, 160))
    return back_rect


def draw_multiplayer_menu(screen):
    draw_page_background(screen, "Multiplayer", "Choose an option")
    button_w = 300
    button_h = 64
    spacing = 22
    total_h = button_h * 2 + spacing
    start_y = (screen.get_height() - total_h) // 2 + 20
    center_x = (screen.get_width() - button_w) // 2
    buttons = {
        "create": pygame.Rect(center_x, start_y, button_w, button_h),
        "join": pygame.Rect(center_x, start_y + (button_h + spacing), button_w, button_h),
    }
    draw_button(screen, buttons["create"], "Create Room", (120, 210, 140))
    draw_button(screen, buttons["join"], "Join Room", (120, 160, 220))
    back_rect = pygame.Rect(120, screen.get_height() - 90, 180, 56)
    draw_button(screen, back_rect, "Back", (160, 160, 160))
    buttons["back"] = back_rect
    return buttons


def draw_join_room_page(screen, room_id_text: str):
    draw_page_background(screen, "Join Room", "Enter the 4-digit room ID")
    input_rect = pygame.Rect(320, 200, 400, 50)
    
    # Color the input box based on whether it has a valid 4-digit input
    is_valid = len(room_id_text) == 4 and room_id_text.isdigit()
    box_color = (100, 200, 100) if is_valid else (255, 255, 255)
    border_color = (0, 200, 0) if is_valid else (0, 0, 0)
    
    pygame.draw.rect(screen, box_color, input_rect, border_radius=8)
    pygame.draw.rect(screen, border_color, input_rect, 3, border_radius=8)
    
    font = pygame.font.SysFont(None, 36)
    txt = font.render(room_id_text, True, (0, 0, 0))
    screen.blit(txt, (input_rect.x + 10, input_rect.y + 10))
    
    # Show placeholder if empty
    if not room_id_text:
        placeholder = font.render("0000", True, (150, 150, 150))
        screen.blit(placeholder, (input_rect.x + 10, input_rect.y + 10))
    
    # Show progress indicator
    progress_font = pygame.font.SysFont(None, 28)
    progress_txt = progress_font.render(f"{len(room_id_text)}/4", True, (200, 200, 200))
    screen.blit(progress_txt, (input_rect.x + input_rect.width + 20, input_rect.y + 15))
    
    join_rect = pygame.Rect(400, 300, 200, 56)
    draw_button(screen, join_rect, "Join", (120, 210, 140))
    back_rect = pygame.Rect(120, 500, 180, 56)
    draw_button(screen, back_rect, "Back", (160, 160, 160))
    return input_rect, join_rect, back_rect


def draw_waiting_page(screen, message: str, room_id: str = None):
    """Draw waiting page with optional room ID display"""
    draw_page_background(screen, "Waiting", message)
    
    # Display room ID if provided
    if room_id:
        room_id_label_font = pygame.font.SysFont(None, 32)
        room_id_value_font = pygame.font.SysFont(None, 48)
        
        label_txt = room_id_label_font.render("Room ID:", True, (255, 255, 255))
        value_txt = room_id_value_font.render(room_id, True, (100, 200, 100))
        
        screen_w = screen.get_width()
        label_x = (screen_w - label_txt.get_width()) // 2
        value_x = (screen_w - value_txt.get_width()) // 2
        
        screen.blit(label_txt, (label_x, 200))
        screen.blit(value_txt, (value_x, 250))
        
        # Draw a box around the room ID
        box_rect = pygame.Rect(value_x - 15, 245, value_txt.get_width() + 30, 70)
        pygame.draw.rect(screen, (100, 200, 100), box_rect, 3, border_radius=8)
        
        hint_font = pygame.font.SysFont(None, 24)
        hint_txt = hint_font.render("Share this ID with Player 2 to join the room", True, (200, 200, 200))
        hint_x = (screen_w - hint_txt.get_width()) // 2
        screen.blit(hint_txt, (hint_x, 330))
    
    back_rect = pygame.Rect(120, 500, 180, 56)
    draw_button(screen, back_rect, "Back", (160, 160, 160))
    return back_rect


def draw_multiplayer_results(screen, results: list[dict]):
    """Draw the final results screen for multiplayer mode with rankings"""
    overlay = pygame.Surface((screen.get_width(), screen.get_height()), flags=pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 128))
    screen.blit(overlay, (0, 0))

    board_w = 500
    board_h = 400
    board_x = (screen.get_width() - board_w) // 2
    board_y = (screen.get_height() - board_h) // 2
    board_rect = pygame.Rect(board_x, board_y, board_w, board_h)
    pygame.draw.rect(screen, (255, 255, 255), board_rect, border_radius=15)

    title_font = pygame.font.SysFont(None, 56)
    title_txt = title_font.render("Game Over", True, (0, 0, 0))
    screen.blit(title_txt, (board_x + (board_w - title_txt.get_width()) // 2, board_y + 20))

    # Draw rankings
    rank_font = pygame.font.SysFont(None, 40)
    score_font = pygame.font.SysFont(None, 32)
    
    for idx, result in enumerate(results):
        y_pos = board_y + 100 + idx * 70
        
        # Determine rank display
        if idx == 0:
            rank_text = "🏆 1st Place"
            rank_color = (255, 215, 0)  # Gold
        elif idx == 1:
            rank_text = "🥈 2nd Place"
            rank_color = (192, 192, 192)  # Silver
        else:
            rank_text = f"#{idx + 1}"
            rank_color = (205, 127, 50)  # Bronze
        
        rank_txt = rank_font.render(rank_text, True, rank_color)
        score_txt = score_font.render(f"Player {result['user_id']}: {result['score']}", True, (0, 0, 0))
        
        screen.blit(rank_txt, (board_x + 30, y_pos))
        screen.blit(score_txt, (board_x + 200, y_pos + 5))
    
    exit_rect = pygame.Rect(board_x + (board_w - 200) // 2, board_y + board_h - 60, 200, 50)
    draw_button(screen, exit_rect, "Exit", (200, 100, 100))
    return exit_rect


def draw_multiplayer_waiting_finish(screen):
    """Draw waiting screen while other players finish"""
    draw_page_background(screen, "Waiting", "Waiting for all players to finish...")
    return pygame.Rect(0, 0, 0, 0)  # No clickable area


def start_websocket(ws_backend_url, room_id, user_id, messages_list, send_queue):
    """Start websocket connection handler with message queue support"""
    pending_latency_probe_sent_at: dict[str, float] = {}
    sampled_latency_slots: set[int] = set()
    next_client_message_id = 0

    async def ws_handler():
        uri = f"ws://{ws_backend_url.replace('http://', '').replace('https://', '')}/ws/multiplayer/{room_id}/{user_id}/"
        websocket = None
        try:
            async with websockets.connect(uri) as websocket:
                messages_list.append({"type": "connected"})
                
                async def receiver():
                    async for message in websocket:
                        try:
                            record_bandwidth(0, len(message.encode("utf-8")))
                            data = json.loads(message)
                            messages_list.append(data)
                            if data["type"] == "ping":
                                pong_payload = json.dumps({"type": "pong"})
                                await websocket.send(pong_payload)
                                record_bandwidth(len(pong_payload.encode("utf-8")), 0)
                            elif data["type"] == "gesture_update" and str(data.get("user_id", "")) == str(user_id):
                                client_message_id = str(data.get("client_message_id", ""))
                                sent_at = pending_latency_probe_sent_at.pop(client_message_id, None)
                                if client_message_id and sent_at is not None:
                                    current_time = time.monotonic()            
                                    record_latency((current_time - sent_at) *1000.0)
                        except Exception as e:
                            print(f"Error receiving message: {e}")
                
                async def sender():
                    nonlocal next_client_message_id
                    while True:
                        now = time.monotonic()
                        stale_ids = [cid for cid, sent_at in pending_latency_probe_sent_at.items() if now - sent_at > 30.0]
                        for cid in stale_ids:
                            pending_latency_probe_sent_at.pop(cid, None)

                        if send_queue:
                            msg = send_queue.pop(0)
                            try:
                                if msg.get("type") == "gesture_image":
                                    elapsed_ms = int(msg.get("elapsed_ms", -1) or -1)
                                    slot_second = elapsed_ms // 1000
                                    # Measure at most once per whole-second slot (1s, 2s, 3s, ...).
                                    if elapsed_ms >= 1000 and slot_second not in sampled_latency_slots:
                                        client_message_id = str(next_client_message_id)
                                        next_client_message_id += 1
                                        msg = msg.copy()
                                        msg["client_message_id"] = client_message_id
                                        pending_latency_probe_sent_at[client_message_id] = time.monotonic()
                                        sampled_latency_slots.add(slot_second)
                                payload = json.dumps(msg)
                                await websocket.send(payload)
                                record_bandwidth(len(payload.encode("utf-8")), 0)
                            except Exception as e:
                                print(f"Error sending message: {e}")
                        await asyncio.sleep(0.01)
                
                # Run both receiver and sender concurrently
                await asyncio.gather(receiver(), sender())
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"[WebSocket] Error: {e}")
            messages_list.append({"type": "error", "message": str(e)})
        finally:
            if websocket:
                try:
                    await websocket.close()
                except:
                    pass
    
    asyncio.run(ws_handler())


def start_multiplayer_game(backend_url: str, settings_saved: dict, multiplayer_state: dict) -> None:
    room_data = multiplayer_state.get("room_data") or {}
    music_data = multiplayer_state.get("music_data") or room_data.get("music_data")
    if not music_data:
        raise RuntimeError("Missing multiplayer music data for room start")

    map_notes = music_data.get("map_notes") or []

    multiplayer_state["music_data"] = music_data

    if not multiplayer_state.get("music_path"):
        music_path = download_music(music_data["music_url"], music_data["song_id"])
        multiplayer_state["music_path"] = music_path
    else:
        music_path = multiplayer_state["music_path"]

    startup_data = {
        "manifest": music_data,
        "session_payload": {},
        "music_path": music_path,
    }

    multiplayer_state["player_scores"] = {"1": 0, "2": 0}
    multiplayer_state["game_finished"] = False
    # Keep the existing queue object so the websocket sender thread keeps receiving messages.
    multiplayer_state["send_queue"].clear()
    reset_latency_samples()

    run_game(backend_url, music_data["song_id"], startup_data=startup_data, settings=settings_saved, multiplayer_state=multiplayer_state)

    multiplayer_state["page"] = "menu"
    multiplayer_state["room_data"] = None
    multiplayer_state["music_data"] = None
    multiplayer_state["music_path"] = None


def draw_loading_page(screen, progress: float, message: str = "Now loading"):
    screen_w, screen_h = screen.get_size()
    screen.fill((10, 10, 12))
    font = pygame.font.SysFont(None, 58)
    txt = font.render(message, True, (255, 255, 255))
    screen.blit(txt, ((screen_w - txt.get_width()) // 2, screen_h // 2 - 90))

    bar_w = 560
    bar_h = 28
    bar_x = (screen_w - bar_w) // 2
    bar_y = screen_h // 2 - 20
    pygame.draw.rect(screen, (255, 255, 255), (bar_x, bar_y, bar_w, bar_h), 2, border_radius=10)
    fill_w = max(0, min(bar_w - 4, int((bar_w - 4) * max(0.0, min(1.0, progress)))))
    if fill_w > 0:
        pygame.draw.rect(screen, (120, 210, 140), (bar_x + 2, bar_y + 2, fill_w, bar_h - 4), border_radius=8)
    sub_font = pygame.font.SysFont(None, 28)
    sub = sub_font.render("Loading map and music from the server...", True, (210, 210, 210))
    screen.blit(sub, ((screen_w - sub.get_width()) // 2, screen_h // 2 + 24))


def draw_slider(screen, rect: pygame.Rect, ratio: float) -> None:
    pygame.draw.rect(screen, (110, 110, 130), rect, border_radius=8)
    fill_w = int((rect.width - 4) * clamp(ratio, 0.0, 1.0))
    if fill_w > 0:
        pygame.draw.rect(screen, (120, 210, 140), (rect.x + 2, rect.y + 2, fill_w, rect.height - 4), border_radius=6)
    pygame.draw.rect(screen, (255, 255, 255), rect, 2, border_radius=8)


def draw_settings_page(screen, settings: dict, available_cameras: list[int], preview_frame_rgb):
    draw_page_background(screen, "Settings", "Configure preferences for your local game")
    base_x = 90
    base_y = 170
    line_h = 64
    label_font = pygame.font.SysFont(None, 30)
    value_font = pygame.font.SysFont(None, 28)

    controls: dict[str, pygame.Rect] = {}

    labels = ["Sound Volume", "Window Mode", "Resolution", "Delay", "Camera"]
    for i, label in enumerate(labels):
        txt = label_font.render(label, True, (240, 240, 240))
        screen.blit(txt, (base_x, base_y + i * line_h + 10))

    vol_slider = pygame.Rect(base_x + 220, base_y + 8, 290, 28)
    draw_slider(screen, vol_slider, float(settings["volume"]))
    vol_txt = value_font.render(f"{int(settings['volume'] * 100)}%", True, (220, 220, 220))
    screen.blit(vol_txt, (vol_slider.right + 14, vol_slider.y + 2))
    controls["volume_slider"] = vol_slider

    mode_rect = pygame.Rect(base_x + 220, base_y + line_h + 4, 220, 36)
    draw_button(screen, mode_rect, settings["window_mode"].title(), (140, 170, 220))
    controls["window_mode"] = mode_rect

    res_rect = pygame.Rect(base_x + 220, base_y + line_h * 2 + 4, 220, 36)
    draw_button(screen, res_rect, settings["resolution"], (140, 170, 220))
    controls["resolution"] = res_rect

    delay_slider = pygame.Rect(base_x + 220, base_y + line_h * 3 + 8, 290, 28)
    delay_ratio = (int(settings["delay_ms"]) + 300) / 600.0
    draw_slider(screen, delay_slider, delay_ratio)
    delay_txt = value_font.render(f"{int(settings['delay_ms'])} ms", True, (220, 220, 220))
    screen.blit(delay_txt, (delay_slider.right + 14, delay_slider.y + 2))
    controls["delay_slider"] = delay_slider

    cam_left = pygame.Rect(base_x + 220, base_y + line_h * 4 + 6, 34, 34)
    cam_right = pygame.Rect(base_x + 396, base_y + line_h * 4 + 6, 34, 34)
    cam_label_rect = pygame.Rect(base_x + 260, base_y + line_h * 4 + 6, 130, 34)
    draw_button(screen, cam_left, "<", (160, 160, 160))
    draw_button(screen, cam_right, ">", (160, 160, 160))
    pygame.draw.rect(screen, (40, 40, 54), cam_label_rect, border_radius=8)
    pygame.draw.rect(screen, (120, 120, 140), cam_label_rect, 2, border_radius=8)
    cam_txt = value_font.render(f"Camera {settings['camera_index']}", True, (230, 230, 230))
    screen.blit(cam_txt, (cam_label_rect.x + (cam_label_rect.width - cam_txt.get_width()) // 2, cam_label_rect.y + 6))
    controls["camera_left"] = cam_left
    controls["camera_right"] = cam_right

    preview_rect = pygame.Rect(base_x + 560, base_y + 10, 300, 220)
    pygame.draw.rect(screen, (255, 255, 255), preview_rect, 2, border_radius=10)
    preview_title = value_font.render("Camera Preview", True, (240, 240, 240))
    screen.blit(preview_title, (preview_rect.x + 8, preview_rect.y - 28))
    if preview_frame_rgb is not None:
        preview = cv2.resize(preview_frame_rgb, (preview_rect.width - 4, preview_rect.height - 4))
        preview_surface = pygame.image.frombuffer(preview.tobytes(), (preview_rect.width - 4, preview_rect.height - 4), "RGB")
        screen.blit(preview_surface, (preview_rect.x + 2, preview_rect.y + 2))
    else:
        no_cam = value_font.render("No camera feed", True, (210, 210, 210))
        screen.blit(no_cam, (preview_rect.x + (preview_rect.width - no_cam.get_width()) // 2, preview_rect.y + (preview_rect.height - no_cam.get_height()) // 2))

    back_rect = pygame.Rect(base_x, screen.get_height() - 90, 220, 56)
    save_rect = pygame.Rect(base_x + 250, screen.get_height() - 90, 260, 56)
    draw_button(screen, back_rect, "Back", (180, 180, 180))
    draw_button(screen, save_rect, "Save & Leave", (120, 210, 140))
    controls["back"] = back_rect
    controls["save"] = save_rect

    cam_hint = value_font.render(f"Detected cameras: {', '.join(str(idx) for idx in available_cameras)}", True, (180, 180, 200))
    screen.blit(cam_hint, (base_x, screen.get_height() - 120))
    return controls


def draw_unsaved_confirm_dialog(screen):
    overlay = pygame.Surface((screen.get_width(), screen.get_height()), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 160))
    screen.blit(overlay, (0, 0))

    box = pygame.Rect((screen.get_width() - 620) // 2, (screen.get_height() - 220) // 2, 620, 220)
    pygame.draw.rect(screen, (240, 240, 245), box, border_radius=16)
    pygame.draw.rect(screen, (80, 80, 100), box, 2, border_radius=16)

    title_font = pygame.font.SysFont(None, 42)
    text_font = pygame.font.SysFont(None, 28)
    title = title_font.render("Unsaved Changes", True, (20, 20, 30))
    msg = text_font.render("Leaving now will not save your settings. Continue?", True, (40, 40, 50))
    screen.blit(title, (box.x + 24, box.y + 24))
    screen.blit(msg, (box.x + 24, box.y + 84))

    leave_rect = pygame.Rect(box.x + 40, box.bottom - 72, 200, 44)
    cancel_rect = pygame.Rect(box.right - 240, box.bottom - 72, 200, 44)
    draw_button(screen, leave_rect, "Leave", (220, 140, 140))
    draw_button(screen, cancel_rect, "Cancel", (140, 180, 220))
    return leave_rect, cancel_rect


def load_song_startup_data(backend_url: str, song_id: str, progress_state: dict | None = None) -> dict:
    if progress_state is not None:
        progress_state["progress"] = 0.15
        progress_state["message"] = "Fetching song map"
    manifest = request_json(f"{backend_url}/api/songs/{song_id}/manifest")

    if progress_state is not None:
        progress_state["progress"] = 0.45
        progress_state["message"] = "Starting session"
    session_payload = request_json(
        f"{backend_url}/api/sessions/start",
        method="post",
        json={"song_id": song_id},
    )

    if progress_state is not None:
        progress_state["progress"] = 0.75
        progress_state["message"] = "Downloading music"
    music_path = download_music(manifest["music_url"], song_id)

    if progress_state is not None:
        progress_state["progress"] = 1.0
        progress_state["message"] = "Ready"

    return {"manifest": manifest, "session_payload": session_payload, "music_path": music_path}


def start_song_loader(backend_url: str, song_id: str) -> dict:
    job = {"progress": 0.0, "message": "Preparing", "done": False, "error": None, "result": None}

    def worker():
        try:
            job["result"] = load_song_startup_data(backend_url, song_id, job)
        except Exception as exc:
            job["error"] = str(exc)
        finally:
            job["done"] = True

    threading.Thread(target=worker, daemon=True).start()
    return job


def game_init(settings: dict | None = None):
    pygame.init()
    pygame.mixer.init()
    if settings is None:
        settings = load_settings()
    screen = apply_display_settings(settings)
    pygame.display.set_caption("RPS Rhythm Game (press ESC to quit)")
    return screen


def download_music(music_url: str, song_id: str) -> Path:
    response = requests.get(music_url, timeout=30)
    log_server_response(f"GET {music_url}", response)
    response.raise_for_status()
    temp_dir = Path(tempfile.gettempdir())
    output_path = temp_dir / f"rps_{song_id}_{Path(music_url).name}"
    output_path.write_bytes(response.content)
    return output_path


def encode_frame(frame):
    # `frame` is RGB for rendering; OpenCV JPEG encoding expects BGR.
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Downscale upload resolution to reduce network payload while preserving aspect ratio.
    height, width = frame_bgr.shape[:2]
    if width > UPLOAD_MAX_WIDTH:
        upload_h = int(height * (UPLOAD_MAX_WIDTH / width))
        frame_bgr = cv2.resize(frame_bgr, (UPLOAD_MAX_WIDTH, upload_h), interpolation=cv2.INTER_AREA)

    success, buffer = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), UPLOAD_JPEG_QUALITY])
    if not success:
        return None
    return buffer.tobytes()


def post_frame(backend_url: str, session_id: str, frame_bytes: bytes, elapsed_ms: int, music_finished: bool):
    files = {"frame": ("frame.jpg", frame_bytes, "image/jpeg")}
    data = {"elapsed_ms": str(elapsed_ms), "music_finished": "1" if music_finished else "0"}
    request_start = time.monotonic()
    response = requests.post(f"{backend_url}/api/sessions/{session_id}/frame", files=files, data=data, timeout=10)
    # DEBUG BANDWIDTH TRACKER START
    record_bandwidth(len(frame_bytes), len(response.content))
    record_latency((time.monotonic() - request_start) * 1000.0)
    # DEBUG BANDWIDTH TRACKER END
    log_server_response(f"POST {backend_url}/api/sessions/{session_id}/frame", response)
    response.raise_for_status()
    return response.json()


def run_game(backend_url: str, song_id: str, startup_data: dict | None = None, settings: dict | None = None, multiplayer_state: dict | None = None):
    screen = game_init()
    clock = pygame.time.Clock()

    if settings is None:
        settings = load_settings()

    if startup_data is None:
        startup_data = load_song_startup_data(backend_url, song_id)

    manifest = startup_data["manifest"]
    session_payload = startup_data["session_payload"]
    session_id = session_payload.get("session_id", None) if session_payload else None
    music_path = startup_data["music_path"]
    local_user_id = None
    multiplayer_note_state = None
    if multiplayer_state is not None:
        room_data = multiplayer_state.get("room_data") or {}
        local_user_id = str(room_data.get("user_id", ""))
        multiplayer_state.setdefault("player_scores", {"1": 0, "2": 0})
        map_notes = manifest.get("map_notes") or []
        multiplayer_note_state = {
            "scheduled_notes": build_multiplayer_note_schedule(map_notes),
            "active_notes": [],
            "next_note_index": 0,
            "last_elapsed_ms": 0,
        }

    try:
        pygame.mixer.music.stop()
    except Exception:
        pass

    cap = cv2.VideoCapture(int(settings.get("camera_index", 0)))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)

    note_images = load_note_images()

    volume = float(settings.get("volume", 0.5))
    dragging_volume = False
    volume_rect = pygame.Rect(10, WINDOW_H - 50, 220, 20)
    try:
        pygame.mixer.music.set_volume(volume)
    except Exception:
        pass

    running = True
    game_started = False
    game_over = False
    leave_room_requested = False
    waiting_for_restart = False
    countdown_started = False
    countdown_start_time = None
    music_start_time = None
    current_state = {"score": 0, "combo": 0, "highest_combo": 0, "gesture": None, "notes": [], "game_over": False}
    reset_latency_samples()
    # DEBUG RECEIVED FRAME PREVIEW START
    last_server_received_frame = None
    # DEBUG RECEIVED FRAME PREVIEW END
    next_server_request_at = 0.0

    restart_btn_rect = pygame.Rect(GAMEPLAY_ZONE_X + 50, WINDOW_H - 100, 150, 50)
    exit_btn_rect = pygame.Rect(GAMEPLAY_ZONE_X + GAMEPLAY_ZONE_W - 200, WINDOW_H - 100, 150, 50)

    while running:
        dt = clock.tick(FPS) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                if multiplayer_state is not None:
                    leave_room_requested = True
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                if multiplayer_state is not None:
                    leave_room_requested = True
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and game_over:
                if restart_btn_rect.collidepoint(event.pos):
                    if multiplayer_state is not None:
                        if not waiting_for_restart:
                            multiplayer_state["send_queue"].append({"type": "restart_request"})
                            waiting_for_restart = True
                    else:
                        session_payload = request_json(
                            f"{backend_url}/api/sessions/start",
                            method="post",
                            json={"song_id": song_id},
                        )
                        session_id = session_payload["session_id"]
                        game_started = False
                        game_over = False
                        countdown_started = False
                        countdown_start_time = None
                        music_start_time = None
                        current_state = {"score": 0, "combo": 0, "highest_combo": 0, "gesture": None, "notes": [], "game_over": False}
                        next_server_request_at = 0.0
                        reset_latency_samples()
                        try:
                            pygame.mixer.music.stop()
                        except Exception:
                            pass
                elif exit_btn_rect.collidepoint(event.pos):
                    if multiplayer_state is not None:
                        leave_room_requested = True
                    running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and not game_over:
                if volume_rect.collidepoint(event.pos):
                    dragging_volume = True
                    rel_x = max(0, min(volume_rect.width, event.pos[0] - volume_rect.x))
                    volume = rel_x / volume_rect.width
                    try:
                        pygame.mixer.music.set_volume(volume)
                    except Exception:
                        pass
            elif event.type == pygame.MOUSEBUTTONUP:
                dragging_volume = False
            elif event.type == pygame.MOUSEMOTION and dragging_volume:
                rel_x = max(0, min(volume_rect.width, event.pos[0] - volume_rect.x))
                volume = rel_x / volume_rect.width
                try:
                    pygame.mixer.music.set_volume(volume)
                except Exception:
                    pass
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_UP:
                    volume = min(1.0, volume + 0.05)
                    try:
                        pygame.mixer.music.set_volume(volume)
                    except Exception:
                        pass
                elif event.key == pygame.K_DOWN:
                    volume = max(0.0, volume - 0.05)
                    try:
                        pygame.mixer.music.set_volume(volume)
                    except Exception:
                        pass
                elif event.key == pygame.K_SPACE and not game_started and not countdown_started:
                    countdown_started = True
                    countdown_start_time = time.time()
                    try:
                        pygame.mixer.music.stop()
                    except Exception:
                        pass

        # Process WebSocket messages for multiplayer
        if multiplayer_state is not None:
            while multiplayer_state["ws_messages"]:
                msg = multiplayer_state["ws_messages"].pop(0)
                if msg["type"] == "gesture_update":
                    sender_user_id = str(msg.get("user_id", ""))
                    sender_score = int(msg.get("score", 0))
                    score_delta = int(msg.get("score_delta", 0))
                    hit = bool(msg.get("hit", False))
                    multiplayer_state["player_scores"][sender_user_id] = sender_score
                    if sender_user_id == local_user_id:
                        current_state["score"] = sender_score
                        current_state["gesture"] = msg.get("gesture")
                elif msg["type"] == "player_disconnected":
                    # Other player disconnected - exit game
                    running = False
                    break
                elif msg["type"] == "game_finished":
                    # Other player finished - we can continue until our music ends
                    pass
                elif msg["type"] == "game_over":
                    multiplayer_state["results"] = msg.get("results", [])
                    multiplayer_state["send_queue"].append({"type": "result_ack"})
                    game_over = True
                    waiting_for_restart = False
                elif msg["type"] == "restart_waiting":
                    waiting_for_restart = True
                elif msg["type"] == "restart_game":
                    game_started = False
                    game_over = False
                    waiting_for_restart = False
                    countdown_started = True
                    countdown_start_time = time.time()
                    music_start_time = None
                    current_state = {"score": 0, "combo": 0, "highest_combo": 0, "gesture": None, "notes": [], "game_over": False}
                    next_server_request_at = 0.0
                    multiplayer_state["player_scores"] = {"1": 0, "2": 0}
                    reset_latency_samples()
                    if multiplayer_note_state is not None:
                        multiplayer_note_state["active_notes"].clear()
                        multiplayer_note_state["next_note_index"] = 0
                        multiplayer_note_state["last_elapsed_ms"] = 0
                    try:
                        pygame.mixer.music.stop()
                    except Exception:
                        pass

        ret, frame = cap.read()
        if not ret:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.flip(frame_rgb, 1)

        if countdown_started and not game_started:
            countdown_elapsed = time.time() - countdown_start_time
            if countdown_elapsed >= 3.0:
                game_started = True
                music_start_time = time.time()
                try:
                    pygame.mixer.music.stop()
                    pygame.mixer.music.load(str(music_path))
                    pygame.mixer.music.set_volume(volume)
                    pygame.mixer.music.play()
                except Exception:
                    pass

        delay_ms = int(settings.get("delay_ms", 0))
        elapsed_ms = int((time.time() - music_start_time) * 1000) + delay_ms if game_started and music_start_time is not None else 0
        elapsed_ms = max(0, elapsed_ms)
        music_finished = bool(game_started and music_start_time is not None and not pygame.mixer.music.get_busy())

        if multiplayer_note_state is not None and game_started and music_start_time is not None:
            advance_multiplayer_notes(multiplayer_note_state, elapsed_ms)
            current_state["notes"] = multiplayer_note_state["active_notes"]

        # In multiplayer mode, end game when music finishes
        if multiplayer_state is not None and music_finished and game_started and not game_over:
            # Send game_finished message
            multiplayer_state["send_queue"].append({"type": "game_finished"})
            game_over = True

        if game_started and music_start_time is not None and not game_over:
            try:
                now = time.monotonic()
                should_send = now >= next_server_request_at or music_finished
                if should_send:
                    frame_bytes = encode_frame(frame_rgb)
                    if frame_bytes is not None:
                        if multiplayer_state is not None:
                            # Send through WebSocket for multiplayer
                            multiplayer_state["send_queue"].append({
                                "type": "gesture_image",
                                "gesture_image": base64.b64encode(frame_bytes).decode("utf-8"),
                                "elapsed_ms": elapsed_ms,
                                "music_finished": music_finished,
                            })
                        else:
                            # Post through HTTP for singleplayer
                            current_state = post_frame(backend_url, session_id, frame_bytes, elapsed_ms, music_finished)
                            # DEBUG RECEIVED FRAME PREVIEW START
                            last_server_received_frame = decode_server_received_frame(current_state)
                            # DEBUG RECEIVED FRAME PREVIEW END
                            game_over = bool(current_state.get("game_over"))
                        next_server_request_at = now + SERVER_REQUEST_INTERVAL_SEC
            except Exception:
                pass

        screen.fill((0, 0, 0))

        cam_frame = cv2.resize(frame_rgb, (CAMERA_ZONE_W, WINDOW_H))
        cam_surface = pygame.image.frombuffer(cam_frame.tobytes(), (CAMERA_ZONE_W, WINDOW_H), "RGB")
        screen.blit(cam_surface, (0, 0))

        gameplay_bg = pygame.Surface((GAMEPLAY_ZONE_W, WINDOW_H))
        gameplay_bg.fill((20, 20, 20))
        screen.blit(gameplay_bg, (GAMEPLAY_ZONE_X, 0))

        for i, x in enumerate([int(GAMEPLAY_ZONE_X + GAMEPLAY_ZONE_W * (0.2 + 0.3 * i)) for i in range(len(COLUMNS))]):
            pygame.draw.rect(screen, (50, 50, 50), (x - 80, 0, 160, WINDOW_H), border_radius=8)
            label = COLUMNS[i]
            font = pygame.font.SysFont(None, 36)
            txt = font.render(label.upper(), True, (255, 255, 255))
            screen.blit(txt, (x - txt.get_width() // 2, HIT_ZONE_Y + 10))

        pygame.draw.line(screen, (255, 255, 255), (GAMEPLAY_ZONE_X, HIT_ZONE_Y), (WINDOW_W, HIT_ZONE_Y), 3)

        draw_notes(screen, current_state.get("notes", []), note_images)
        draw_prompts(screen, countdown_started, countdown_start_time, game_started)

        hud_font = pygame.font.SysFont(None, 40)
        if multiplayer_state is not None:
            player_scores = multiplayer_state.get("player_scores", {})
            own_score = int(player_scores.get(local_user_id, current_state.get("score", 0)))
            opponent_score = 0
            for uid, score in player_scores.items():
                if str(uid) != str(local_user_id):
                    opponent_score = int(score)
                    break
            hud_text = f"You: {own_score}  Opponent: {opponent_score}  Gesture: {current_state.get('gesture') or '-'}"
        else:
            hud_text = f"Score: {current_state.get('score', 0)}  Combo: {current_state.get('combo', 0)}  Gesture: {current_state.get('gesture') or '-'}"
        hud = hud_font.render(hud_text, True, (0, 0, 0))
        hud_bg_w = hud.get_width() + 20
        hud_bg_h = hud.get_height() + 10
        pygame.draw.rect(screen, (255, 255, 255), (5, 5, hud_bg_w, hud_bg_h))
        screen.blit(hud, (15, 10))

        draw_volume(screen, volume_rect, volume)

        # DEBUG BANDWIDTH TRACKER START
        draw_bandwidth_stats(screen)
        # DEBUG BANDWIDTH TRACKER END

        # DEBUG SENT FRAME PREVIEW START
        # draw_frame_preview(screen, frame_rgb)
        # DEBUG SENT FRAME PREVIEW END

        # DEBUG RECEIVED FRAME PREVIEW START
        # draw_received_frame_preview(screen, last_server_received_frame)
        # DEBUG RECEIVED FRAME PREVIEW END

        # DEBUG SERVER RESPONSE LOGS START
        # draw_server_response_logs(screen)
        # DEBUG SERVER RESPONSE LOGS END

        if game_over:
            draw_scoreboard(screen, current_state.get("score", 0), current_state.get("highest_combo", 0), restart_btn_rect, exit_btn_rect, get_average_game_latency_ms())
            if multiplayer_state is not None and waiting_for_restart:
                wait_font = pygame.font.SysFont(None, 30)
                wait_txt = wait_font.render("Waiting for other player to restart...", True, (255, 255, 255))
                screen.blit(wait_txt, (GAMEPLAY_ZONE_X + 30, WINDOW_H - 155))

        pygame.display.flip()

    if multiplayer_state is not None and leave_room_requested:
        multiplayer_state["send_queue"].append({"type": "leave_room"})

    cap.release()
    try:
        pygame.mixer.music.stop()
    except Exception:
        pass

def run_app(backend_url: str, ws_backend_url: str | None = None) -> None:
    ws_backend_url = ws_backend_url or backend_url
    settings_saved = load_settings()
    available_cameras = detect_cameras()
    if settings_saved["camera_index"] not in available_cameras:
        settings_saved["camera_index"] = available_cameras[0]

    settings_draft = settings_saved.copy()
    screen = game_init(settings_saved)
    clock = pygame.time.Clock()

    songs_payload = request_json(f"{backend_url}/api/songs")
    songs = songs_payload.get("songs", [])
    if not songs:
        raise RuntimeError("No songs are available from the backend.")

    multiplayer_state = {"page": "menu", "room_data": None, "ws_thread": None, "ws_messages": [], "send_queue": [], "room_id_input": ""}

    page = "main"
    running = True
    menu_music_started = False
    loading_job: dict | None = None
    loading_song: dict | None = None
    settings_confirm_leave = False
    settings_controls: dict[str, pygame.Rect] = {}
    settings_preview_cap = None
    settings_preview_frame = None
    dragging_volume_slider = False
    dragging_delay_slider = False

    def open_settings_camera(camera_index: int) -> None:
        nonlocal settings_preview_cap
        if settings_preview_cap is not None:
            settings_preview_cap.release()
        settings_preview_cap = cv2.VideoCapture(camera_index)
        if settings_preview_cap is not None:
            settings_preview_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            settings_preview_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def close_settings_camera() -> None:
        nonlocal settings_preview_cap
        if settings_preview_cap is not None:
            settings_preview_cap.release()
            settings_preview_cap = None

    def update_volume_from_pointer(mouse_x: int) -> None:
        slider = settings_controls.get("volume_slider")
        if slider is None:
            return
        ratio = clamp((mouse_x - slider.x) / max(1, slider.width), 0.0, 1.0)
        settings_draft["volume"] = float(ratio)

    def update_delay_from_pointer(mouse_x: int) -> None:
        slider = settings_controls.get("delay_slider")
        if slider is None:
            return
        ratio = clamp((mouse_x - slider.x) / max(1, slider.width), 0.0, 1.0)
        settings_draft["delay_ms"] = int(round(ratio * 600 - 300))

    def start_menu_music() -> None:
        nonlocal menu_music_started
        if menu_music_started:
            return
        try:
            pygame.mixer.music.load(str(MENU_BG_MUSIC))
            pygame.mixer.music.play(-1)
            menu_music_started = True
        except Exception:
            menu_music_started = False

    def stop_menu_music() -> None:
        nonlocal menu_music_started
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass
        menu_music_started = False

    while running:
        clock.tick(FPS)
        events = pygame.event.get()

        if page == "main":
            start_menu_music()
            buttons = draw_main_menu(screen)
            for event in events:
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if buttons["single"].collidepoint(event.pos):
                        page = "single"
                    elif buttons["multi"].collidepoint(event.pos):
                        page = "multiplayer"
                    elif buttons["settings"].collidepoint(event.pos):
                        page = "settings"
                    elif buttons["quit"].collidepoint(event.pos):
                        running = False

        elif page == "single":
            stop_menu_music()
            back_rect, song_buttons = draw_song_select(screen, songs)
            for event in events:
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    page = "main"
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if back_rect.collidepoint(event.pos):
                        page = "main"
                    else:
                        for song, rect in song_buttons:
                            if rect.collidepoint(event.pos):
                                loading_song = song
                                loading_job = start_song_loader(backend_url, song["song_id"])
                                page = "loading"
                                break

        elif page == "multiplayer":
            stop_menu_music()
            # Process websocket messages - DO NOT REASSIGN THE LIST!
            # Instead, process in-place to preserve the list reference
            messages_to_remove = []
            for i, msg in enumerate(multiplayer_state["ws_messages"]):
                if msg["type"] == "waiting":
                    multiplayer_state["page"] = "waiting"
                    messages_to_remove.append(i)
                elif msg["type"] == "game_start":
                    multiplayer_state["page"] = "game"
                    messages_to_remove.append(i)
            
            # Remove processed messages in reverse order to avoid index issues
            for i in reversed(messages_to_remove):
                multiplayer_state["ws_messages"].pop(i)

            if multiplayer_state["page"] == "menu":


                buttons = draw_multiplayer_menu(screen)
                for event in events:
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        page = "main"
                    elif event.type == pygame.MOUSEBUTTONDOWN:
                        if buttons["create"].collidepoint(event.pos):
                            multiplayer_state["page"] = "create_select"
                        elif buttons["join"].collidepoint(event.pos):
                            multiplayer_state["page"] = "join_enter"
                        elif buttons["back"].collidepoint(event.pos):
                            page = "main"
            elif multiplayer_state["page"] == "create_select":
                back_rect, song_buttons = draw_song_select(screen, songs)
                for event in events:
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        multiplayer_state["page"] = "menu"
                    elif event.type == pygame.MOUSEBUTTONDOWN:
                        if back_rect.collidepoint(event.pos):
                            multiplayer_state["page"] = "menu"
                        else:
                            for song, rect in song_buttons:
                                if rect.collidepoint(event.pos):
                                    # Create room
                                    try:
                                        response = request_json(f"{backend_url}/api/rooms/create", method="post", json={"music_name": song["song_id"]})
                                        multiplayer_state["room_data"] = response
                                        multiplayer_state["music_data"] = response.get("music_data")
                                        multiplayer_state["send_queue"] = []
                                        # Start websocket
                                        multiplayer_state["ws_thread"] = threading.Thread(target=start_websocket, args=(ws_backend_url, response["room_id"], response["user_id"], multiplayer_state["ws_messages"], multiplayer_state["send_queue"]), daemon=True)
                                        multiplayer_state["ws_thread"].start()
                                        multiplayer_state["page"] = "waiting"

                                    except Exception as e:
                                        print(f"Error creating room: {e}")
                                    break
            elif multiplayer_state["page"] == "join_enter":
                input_rect, join_rect, back_rect = draw_join_room_page(screen, multiplayer_state["room_id_input"])
                for event in events:
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        multiplayer_state["page"] = "menu"
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_BACKSPACE:
                            multiplayer_state["room_id_input"] = multiplayer_state["room_id_input"][:-1]
                        elif event.key == pygame.K_RETURN:
                            # Join room
                            if len(multiplayer_state["room_id_input"]) == 4:
                                try:
                                    response = request_json(f"{backend_url}/api/rooms/join", method="post", json={"room_id": multiplayer_state["room_id_input"]})
                                    multiplayer_state["room_data"] = response
                                    multiplayer_state["music_data"] = response.get("music_data")
                                    multiplayer_state["send_queue"] = []
                                    # Start websocket
                                    multiplayer_state["ws_thread"] = threading.Thread(target=start_websocket, args=(ws_backend_url, response["room_id"], response["user_id"], multiplayer_state["ws_messages"], multiplayer_state["send_queue"]), daemon=True)
                                    multiplayer_state["ws_thread"].start()
                                    multiplayer_state["page"] = "waiting"
                                except Exception as e:
                                    print(f"Error joining room: {e}")
                        elif event.unicode.isdigit() and len(multiplayer_state["room_id_input"]) < 4:
                            # Only accept digits and limit to 4 characters
                            multiplayer_state["room_id_input"] += event.unicode
                    elif event.type == pygame.MOUSEBUTTONDOWN:
                        if back_rect.collidepoint(event.pos):
                            multiplayer_state["page"] = "menu"
                        elif join_rect.collidepoint(event.pos):
                            # Join room - validate 4-digit format
                            if len(multiplayer_state["room_id_input"]) == 4 and multiplayer_state["room_id_input"].isdigit():
                                try:
                                    response = request_json(f"{backend_url}/api/rooms/join", method="post", json={"room_id": multiplayer_state["room_id_input"]})
                                    multiplayer_state["room_data"] = response
                                    multiplayer_state["music_data"] = response.get("music_data")
                                    multiplayer_state["send_queue"] = []
                                    # Start websocket
                                    multiplayer_state["ws_thread"] = threading.Thread(target=start_websocket, args=(ws_backend_url, response["room_id"], response["user_id"], multiplayer_state["ws_messages"], multiplayer_state["send_queue"]), daemon=True)
                                    multiplayer_state["ws_thread"].start()
                                    multiplayer_state["page"] = "waiting"
                                except Exception as e:
                                    print(f"Error joining room: {e}")
            elif multiplayer_state["page"] == "waiting":
                # Process websocket messages to check for game start
                game_started_multiplayer = False
                while multiplayer_state["ws_messages"]:
                    msg = multiplayer_state["ws_messages"].pop(0)
                    if msg["type"] == "game_start":
                        # Start the game with run_game()
                        game_started_multiplayer = True
                        break
                    elif msg["type"] == "player_disconnected":
                        # Other player disconnected
                        page = "main"
                        multiplayer_state["page"] = "menu"
                        break
                
                if game_started_multiplayer:
                    # Prepare startup data for multiplayer game
                    try:
                        start_multiplayer_game(backend_url, settings_saved, multiplayer_state)
                        page = "main"
                    except Exception as e:
                        print(f"Error starting multiplayer game: {e}")
                        page = "main"
                        multiplayer_state["page"] = "menu"
                else:
                    message = multiplayer_state["room_data"].get("message", "Waiting...")
                    room_id = multiplayer_state["room_data"].get("room_id", "")
                    back_rect = draw_waiting_page(screen, message, room_id)
                    for event in events:
                        if event.type == pygame.QUIT:
                            running = False
                        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                            # Send disconnect message through websocket
                            multiplayer_state["send_queue"].append({"type": "leave_room"})
                            multiplayer_state["ws_messages"].clear()
                            page = "main"
                            multiplayer_state["page"] = "menu"
                        elif event.type == pygame.MOUSEBUTTONDOWN and back_rect.collidepoint(event.pos):
                            # Send disconnect message through websocket
                            multiplayer_state["send_queue"].append({"type": "leave_room"})
                            multiplayer_state["ws_messages"].clear()
                            page = "main"
                            multiplayer_state["page"] = "menu"
            elif multiplayer_state["page"] == "game":
                try:
                    start_multiplayer_game(backend_url, settings_saved, multiplayer_state)
                    page = "main"
                except Exception as e:
                    print(f"Error starting multiplayer game: {e}")
                    page = "main"
                    multiplayer_state["page"] = "menu"
            elif multiplayer_state["page"] == "results":

                results = multiplayer_state.get("results", [])
                exit_rect = draw_multiplayer_results(screen, results)
                for event in events:
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        multiplayer_state["send_queue"].append({"type": "leave_room"})
                        page = "main"
                        multiplayer_state["page"] = "menu"
                    elif event.type == pygame.MOUSEBUTTONDOWN and exit_rect.collidepoint(event.pos):
                        multiplayer_state["send_queue"].append({"type": "leave_room"})
                        page = "main"
                        multiplayer_state["page"] = "menu"

        elif page == "settings":
            stop_menu_music()
            if settings_preview_cap is None:
                open_settings_camera(int(settings_draft["camera_index"]))

            if settings_preview_cap is not None:
                ok, frame = settings_preview_cap.read()
                if ok:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    settings_preview_frame = cv2.flip(frame_rgb, 1)

            settings_controls = draw_settings_page(screen, settings_draft, available_cameras, settings_preview_frame)
            leave_rect = None
            cancel_rect = None
            if settings_confirm_leave:
                leave_rect, cancel_rect = draw_unsaved_confirm_dialog(screen)

            for event in events:
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    if settings_draft != settings_saved:
                        settings_confirm_leave = True
                    else:
                        page = "main"
                        close_settings_camera()
                elif settings_confirm_leave and event.type == pygame.MOUSEBUTTONDOWN:
                    if leave_rect is not None and leave_rect.collidepoint(event.pos):
                        settings_draft = settings_saved.copy()
                        settings_confirm_leave = False
                        page = "main"
                        close_settings_camera()
                    elif cancel_rect is not None and cancel_rect.collidepoint(event.pos):
                        settings_confirm_leave = False
                elif not settings_confirm_leave:
                    if event.type == pygame.MOUSEBUTTONDOWN:
                        if settings_controls["back"].collidepoint(event.pos):
                            if settings_draft != settings_saved:
                                settings_confirm_leave = True
                            else:
                                page = "main"
                                close_settings_camera()
                        elif settings_controls["save"].collidepoint(event.pos):
                            settings_saved = settings_draft.copy()
                            save_settings(settings_saved)
                            screen = apply_display_settings(settings_saved)
                            page = "main"
                            close_settings_camera()
                        elif settings_controls["window_mode"].collidepoint(event.pos):
                            curr_index = WINDOW_MODE_OPTIONS.index(settings_draft["window_mode"])
                            settings_draft["window_mode"] = WINDOW_MODE_OPTIONS[(curr_index + 1) % len(WINDOW_MODE_OPTIONS)]
                        elif settings_controls["resolution"].collidepoint(event.pos):
                            curr_index = RESOLUTION_OPTIONS.index(settings_draft["resolution"])
                            settings_draft["resolution"] = RESOLUTION_OPTIONS[(curr_index + 1) % len(RESOLUTION_OPTIONS)]
                        elif settings_controls["camera_left"].collidepoint(event.pos):
                            curr = available_cameras.index(int(settings_draft["camera_index"]))
                            settings_draft["camera_index"] = available_cameras[(curr - 1) % len(available_cameras)]
                            open_settings_camera(int(settings_draft["camera_index"]))
                        elif settings_controls["camera_right"].collidepoint(event.pos):
                            curr = available_cameras.index(int(settings_draft["camera_index"]))
                            settings_draft["camera_index"] = available_cameras[(curr + 1) % len(available_cameras)]
                            open_settings_camera(int(settings_draft["camera_index"]))
                        elif settings_controls["volume_slider"].collidepoint(event.pos):
                            dragging_volume_slider = True
                            update_volume_from_pointer(event.pos[0])
                        elif settings_controls["delay_slider"].collidepoint(event.pos):
                            dragging_delay_slider = True
                            update_delay_from_pointer(event.pos[0])
                    elif event.type == pygame.MOUSEBUTTONUP:
                        dragging_volume_slider = False
                        dragging_delay_slider = False
                    elif event.type == pygame.MOUSEMOTION:
                        if dragging_volume_slider:
                            update_volume_from_pointer(event.pos[0])
                        if dragging_delay_slider:
                            update_delay_from_pointer(event.pos[0])

        elif page == "loading":
            stop_menu_music()
            progress = float(loading_job.get("progress", 0.0)) if loading_job else 0.0
            message = str(loading_job.get("message", "Now loading")) if loading_job else "Now loading"
            draw_loading_page(screen, progress, message)
            for event in events:
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False

            if loading_job and loading_job.get("done"):
                if loading_job.get("error"):
                    page = "single"
                    loading_job = None
                    loading_song = None
                else:
                    startup_data = loading_job.get("result")
                    loading_job = None
                    if loading_song is not None and startup_data is not None:
                        run_game(backend_url, loading_song["song_id"], startup_data=startup_data, settings=settings_saved)
                        screen = pygame.display.get_surface() or apply_display_settings(settings_saved)
                    loading_song = None
                    page = "main"

        pygame.display.flip()

    stop_menu_music()
    close_settings_camera()

def main() -> None:
    parser = argparse.ArgumentParser(description="Frontend client for the RPS rhythm game")
    parser.add_argument("--backend-url", default=DEFAULT_BACKEND)
    parser.add_argument("--ws-backend-url", default=DEFAULT_WS_BACKEND)
    args = parser.parse_args()
    run_app(args.backend_url, args.ws_backend_url)


if __name__ == "__main__":
    main()
