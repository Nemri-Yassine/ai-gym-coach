"""Coach decision policy: risk > form cue > occasional good-rep."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from awc.config import models_dir


CUES = {
    2: "Push your knees out.",
    3: "Go lower.",
    4: "Keep your chest up.",
    5: "Keep your knee behind your toes.",
    6: "Keep your knee behind your toes.",
    7: "Flatten your lower back.",
    8: "Open your chest.",
}


@dataclass
class Decision:
    type: str  # stop|slow|form|good|none
    message: str
    priority: int


class PolicyV1:
    """Original fixed-threshold policy (kept for comparison)."""

    def __init__(self, good_every=3, stop_thresh=0.7, slow_thresh=0.4):
        self.good_every = good_every
        self.stop_thresh = float(stop_thresh)
        self.slow_thresh = float(slow_thresh)
        self._rep_count = 0
        self._last_message = None

    def decide(self, risk=0.0, form_mistake=None, form_prob=0.0):
        self._rep_count += 1
        if risk >= self.stop_thresh:
            d = Decision("stop", "Stop the set.", 3)
        elif risk >= self.slow_thresh:
            d = Decision("slow", "Slow down, control the movement.", 2)
        elif form_mistake is not None and form_prob >= 0.6:
            d = Decision("form", CUES.get(int(form_mistake), "Check your form."), 1)
        elif self._rep_count % self.good_every == 0:
            d = Decision("good", "Good rep.", 0)
        else:
            d = Decision("none", "", -1)
        if d.type != "none" and d.message == self._last_message:
            d = Decision("none", "", -1)
        if d.type != "none":
            self._last_message = d.message
        return d


# Back-compat alias used by older coach code.
Policy = PolicyV1


def load_m3v2_selected(path=None):
    path = Path(path) if path else models_dir() / "m3v2_selected.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


class PolicyV2:
    """Gated, hysteresis coach using thresholds from ``m3v2_selected.json``.

    - No fatigue cue before rep 3 (warm-up).
    - Stop only if risk ≥ stop for **2 reps in a row**.
    - Slow if risk ≥ slow (single rep OK).
    - Form cue only if confidence ≥ 0.6 and same verdict on 2 consecutive reps.
    - At most one message per rep; 2-rep cooldown after any message (Stop is never held back by it).
    """

    def __init__(self, selected=None, selected_path=None, good_every=3):
        cfg = selected if selected is not None else load_m3v2_selected(selected_path)
        if cfg is None:
            raise FileNotFoundError(
                "models/m3v2_selected.json missing — run calibrate_m3_v2 first"
            )
        thr = cfg.get("thresholds") or {}
        self.stop_thresh = float(thr["stop"])
        self.slow_thresh = float(thr["slow"])
        self.cfg = cfg
        self.good_every = good_every
        self._rep_in_set = -1
        self._stop_streak = 0
        self._form_streak = 0
        self._last_form = None
        self._cooldown = 0
        self._last_message = None
        self._good_count = 0

    def reset_set(self):
        self._rep_in_set = -1
        self._stop_streak = 0
        self._form_streak = 0
        self._last_form = None
        self._cooldown = 0
        self._good_count = 0  # per set: otherwise the timing of "Good rep" depends on earlier sets

    def decide(self, risk=0.0, form_mistake=None, form_prob=0.0, rep_idx=None):
        if rep_idx is None:
            self._rep_in_set += 1
            rep_idx = self._rep_in_set
        else:
            self._rep_in_set = int(rep_idx)

        if self._cooldown > 0:
            self._cooldown -= 1

        # warm-up: no fatigue cues before rep 3
        fatigue_allowed = rep_idx >= 3
        d = Decision("none", "", -1)

        if fatigue_allowed and risk >= self.stop_thresh:
            self._stop_streak += 1
        else:
            self._stop_streak = 0

        # Stop is a safety cue: it is never held back by the cooldown of an earlier message
        # (otherwise "Slow down" on rep k silences a deserved Stop on rep k+1).
        if fatigue_allowed and self._stop_streak >= 2:
            d = Decision("stop", "Stop the set.", 3)
        elif fatigue_allowed and risk >= self.slow_thresh and self._cooldown == 0:
            d = Decision("slow", "Slow down, control the movement.", 2)
        else:
            # form hysteresis
            if form_mistake is not None and form_prob >= 0.6:
                if form_mistake == self._last_form:
                    self._form_streak += 1
                else:
                    self._form_streak = 1
                    self._last_form = form_mistake
            else:
                self._form_streak = 0
                self._last_form = None
            if self._form_streak >= 2 and self._cooldown == 0:
                d = Decision("form", CUES.get(int(form_mistake), "Check your form."), 1)
            else:
                self._good_count += 1
                if self._good_count % self.good_every == 0 and self._cooldown == 0:
                    d = Decision("good", "Good rep.", 0)

        if d.type != "none":
            self._last_message = d.message
            # Only cues start the cooldown: an encouraging "Good rep" must never mute a fatigue cue.
            if d.type != "good":
                self._cooldown = 2
            if d.type == "stop":
                self._stop_streak = 0
        return d
