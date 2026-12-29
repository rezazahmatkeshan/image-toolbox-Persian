"""Independent B/G/R channel adjustment."""
from __future__ import annotations

import numpy as np

CHANNEL_INDEX = {"B": 0, "G": 1, "R": 2}


def adjust_channel_add(img: np.ndarray, channel: str, delta: float) -> np.ndarray:
    """Add delta to one channel (clipped to [0,255])."""
    if channel not in CHANNEL_INDEX:
        raise ValueError(f"Unknown channel: {channel}. Use B, G, or R.")
    idx = CHANNEL_INDEX[channel]
    out = img.copy()
    out[..., idx] = np.clip(
        img[..., idx].astype(np.int32) + int(round(delta)), 0, 255
    ).astype(img.dtype)
    return out


def adjust_channel_scale(img: np.ndarray, channel: str, factor: float) -> np.ndarray:
    """Multiply one channel by factor (clipped to [0,255])."""
    if channel not in CHANNEL_INDEX:
        raise ValueError(f"Unknown channel: {channel}. Use B, G, or R.")
    idx = CHANNEL_INDEX[channel]
    out = img.copy()
    out[..., idx] = np.clip(
        np.round(img[..., idx].astype(np.float64) * factor), 0, 255
    ).astype(img.dtype)
    return out


def adjust_all_add(img: np.ndarray,
                   b_delta: float = 0, g_delta: float = 0, r_delta: float = 0) -> np.ndarray:
    """Add deltas to B, G, R independently."""
    out = adjust_channel_add(img, "B", b_delta)
    out = adjust_channel_add(out, "G", g_delta)
    out = adjust_channel_add(out, "R", r_delta)
    return out


def adjust_all_scale(img: np.ndarray,
                     b_factor: float = 1.0,
                     g_factor: float = 1.0,
                     r_factor: float = 1.0) -> np.ndarray:
    """Scale B, G, R independently (1.0 = no change)."""
    out = adjust_channel_scale(img, "B", b_factor)
    out = adjust_channel_scale(out, "G", g_factor)
    out = adjust_channel_scale(out, "R", r_factor)
    return out


# Preset effects (additive deltas, in BGR order)
COLOR_EFFECTS = {
    "warm":       {"b": -20, "g":   0, "r":  30},
    "cool":       {"b":  30, "g":   0, "r": -20},
    "red_tint":   {"b": -30, "g": -30, "r":  50},
    "green_tint": {"b": -30, "g":  50, "r": -30},
    "blue_tint":  {"b":  50, "g": -30, "r": -30},
    "sepia":      {"b": -20, "g":  10, "r":  40},
}


def apply_color_effect(img: np.ndarray, effect: str) -> np.ndarray:
    """Apply a preset color effect by name."""
    if effect not in COLOR_EFFECTS:
        raise ValueError(
            f"Unknown effect: {effect}. Available: {sorted(COLOR_EFFECTS)}"
        )
    p = COLOR_EFFECTS[effect]
    return adjust_all_add(img, p["b"], p["g"], p["r"])