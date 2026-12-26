"""Performance modes: how much of the Mac the model may use.

  max         everything (the model server runs at normal priority, back to back)
  balanced    the model is paused part of every second while it answers (balanced_duty_pct, default 70% running),
              one request at a time with a 2 s gap. Measured about 58% of max speed (M5 Pro, Qwen4-35B-A3B: 29 vs
              51 tok/s), with room left for your own work.
  power_save  the model runs at macOS background priority: your own apps (calls, editors) always go first.
              Measured about 40% of max speed (20 tok/s); power_save_duty_pct lowers it further.
  auto        max while you are away from the Mac (no keyboard/mouse for auto_idle_seconds), balanced while you use it.

"Give me my Mac back for N minutes" (throttle) holds new requests until the throttle ends, at most
throttle_hold_seconds (default 5 minutes, so clients don't time out), then answers them at throttle_duty_pct with
background priority, and returns to the chosen mode by itself. Requests are never refused because of a mode: they
wait in line instead of getting a "busy" error.

How the pause works: the model server's process is stopped and continued (SIGSTOP / SIGCONT) in short slices while a
request is being answered. That really lowers GPU and CPU load (heat, fans, battery), and replies come out slower in
the same proportion. Nothing is paused while the server is idle (there is nothing to slow down then).
"""

import json
import os
import re
import signal
import subprocess
import threading
import time

MODES = ("max", "balanced", "power_save", "auto")
LABELS = {"max": "Max performance", "balanced": "Balanced", "power_save": "Power save", "auto": "Auto",
          "throttle": "Throttled"}
SLICE = 0.5  # seconds per run/pause cycle


def user_idle_seconds():
    """Seconds since the last keyboard/mouse input on this Mac (None if unknown)."""
    try:
        out = subprocess.run(["ioreg", "-c", "IOHIDSystem", "-d", "4"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', out)
        return int(m.group(1)) / 1e9 if m else None
    except (OSError, subprocess.SubprocessError):
        return None


class Performance:
    """hooks: child_pid() -> pid of the model server (or None), busy() -> a request is being answered,
    event(text) -> dashboard event."""

    def __init__(self, state_path, default_mode, power_save_duty_pct, throttle_duty_pct, auto_idle_seconds, hooks,
                 throttle_hold_seconds=300, balanced_duty_pct=70):
        self.balanced_duty = max(0.1, min(1.0, balanced_duty_pct / 100.0))
        self.hold = max(0, throttle_hold_seconds)
        self.state_path = state_path
        self.h = hooks
        self.power_save_duty = max(0.1, min(1.0, power_save_duty_pct / 100.0))
        self.throttle_duty = max(0.1, min(1.0, throttle_duty_pct / 100.0))
        self.auto_idle = auto_idle_seconds
        self.lock = threading.Lock()
        self.serial = threading.Semaphore(1)
        self.last_done = 0.0
        self.stopped_pid = None
        self.bg_pid = None             # pid we last set background priority on (and whether it is on)
        self.bg_on = None
        self.user_idle = None
        self.state = {"mode": default_mode if default_mode in MODES else "max", "throttle_until": None}
        try:
            with open(state_path) as f:
                saved = json.load(f)
            if saved.get("mode") in MODES:
                self.state["mode"] = saved["mode"]
            if (saved.get("throttle_until") or 0) > time.time():
                self.state["throttle_until"] = saved["throttle_until"]
        except (OSError, ValueError, AttributeError):
            pass
        self._stop = False
        threading.Thread(target=self._pacer, daemon=True, name="performance-pacer").start()

    # ------------------------------------------------------------------ settings
    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
            tmp = self.state_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.state, f)
            os.replace(tmp, self.state_path)
        except OSError:
            pass

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        with self.lock:
            self.state["mode"] = mode
            self._save()
        self.h["event"](f"performance mode: {LABELS[mode]}")
        self.apply_priority()

    def throttle(self, minutes):
        """minutes > 0: throttle until then (from now); 0: stop throttling."""
        with self.lock:
            self.state["throttle_until"] = time.time() + minutes * 60 if minutes > 0 else None
            self._save()
        self.h["event"](f"throttled for {minutes:g} min, then back to {LABELS[self.state['mode']]}" if minutes > 0
                        else f"throttle ended: back to {LABELS[self.state['mode']]}")
        self.apply_priority()

    # ------------------------------------------------------------------ what applies now
    def effective(self):
        """{"name", "duty", "background", "gap", "serial"} for this moment."""
        with self.lock:
            until = self.state.get("throttle_until")
            mode = self.state["mode"]
        if until and until > time.time():
            return {"name": "throttle", "duty": self.throttle_duty, "background": True, "gap": 10.0, "serial": True}
        if until:
            with self.lock:
                self.state["throttle_until"] = None
                self._save()
            self.h["event"](f"throttle time is over: back to {LABELS[mode]}")
        if mode == "auto":
            idle = self.user_idle
            mode = "max" if idle is not None and idle >= self.auto_idle else "balanced"
        if mode == "balanced":
            return {"name": "balanced", "duty": self.balanced_duty, "background": False, "gap": 2.0, "serial": True}
        if mode == "power_save":
            return {"name": "power_save", "duty": self.power_save_duty, "background": True, "gap": 5.0, "serial": True}
        return {"name": "max", "duty": 1.0, "background": False, "gap": 0.0, "serial": False}

    def status(self):
        eff = self.effective()
        with self.lock:
            until = self.state.get("throttle_until")
            mode = self.state["mode"]
        return {"mode": mode, "modes": [{"id": m, "label": LABELS[m]} for m in MODES], "effective": eff["name"],
                "effective_label": LABELS[eff["name"]] + (" (you are using the Mac)" if mode == "auto" and eff["name"] == "balanced"
                                                          else " (you are away)" if mode == "auto" and eff["name"] == "max" else ""),
                "duty_pct": int(eff["duty"] * 100), "hold_seconds": self.hold if eff["name"] == "throttle" else 0, "background": eff["background"], "gap_seconds": eff["gap"],
                "throttle_until": until, "throttle_left_seconds": max(0, int(until - time.time())) if until else 0,
                "user_idle_seconds": None if self.user_idle is None else int(self.user_idle),
                "auto_idle_seconds": self.auto_idle}

    # ------------------------------------------------------------------ request path
    def before_request(self, abort=None):
        """Wait for our turn (one at a time in the gentler modes) and for the gap after the last request.
        Returns a token for after_request."""
        eff = self.effective()
        if not eff["serial"]:
            return None
        if eff["name"] == "throttle" and self.hold:
            # hold it while the Mac is given back, but not so long that the client gives up
            t0 = time.time()
            while self.effective()["name"] == "throttle" and time.time() - t0 < self.hold:
                if abort and abort():
                    raise TimeoutError("client left while waiting")
                time.sleep(1)
        while not self.serial.acquire(timeout=1):
            if abort and abort():
                raise TimeoutError("client left while waiting")
        wait = self.last_done + self.effective()["gap"] - time.time()
        if wait > 0:
            time.sleep(min(wait, 30))
        return True

    def after_request(self, token):
        self.last_done = time.time()
        if token:
            self.serial.release()

    # ------------------------------------------------------------------ the model process
    def _set_background(self, pid, on):
        try:
            subprocess.run(["taskpolicy", "-b" if on else "-B", "-p", str(pid)], capture_output=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            pass

    def apply_priority(self):
        pid = self.h["child_pid"]()
        if not pid:
            return
        on = self.effective()["background"]
        if pid != self.bg_pid or on != self.bg_on:
            self._set_background(pid, on)
            self.bg_pid, self.bg_on = pid, on

    def resume(self):
        """Make sure the model process is running (call before stopping or killing it)."""
        with self.lock:
            pid, self.stopped_pid = self.stopped_pid, None
        if pid:
            try:
                os.killpg(pid, signal.SIGCONT)
            except OSError:
                pass

    def _pause(self, pid):
        try:
            os.killpg(pid, signal.SIGSTOP)
            with self.lock:
                self.stopped_pid = pid
            return True
        except OSError:
            return False

    def _pacer(self):
        last_idle_check = 0
        while not self._stop:
            now = time.time()
            if now - last_idle_check > 10:
                last_idle_check = now
                self.user_idle = user_idle_seconds()
                try:
                    self.apply_priority()
                except Exception:  # noqa: BLE001
                    pass
            eff = self.effective()
            pid = self.h["child_pid"]()
            if eff["duty"] >= 1.0 or not pid or not self.h["busy"]():
                time.sleep(SLICE)
                continue
            run = SLICE * eff["duty"]
            time.sleep(run)
            if self._pause(pid):
                try:
                    time.sleep(SLICE - run)
                finally:
                    self.resume()

    def shutdown(self):
        self._stop = True
        self.resume()
