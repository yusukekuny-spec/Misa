#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Misa - a portable, self-adjusting local AI for making 3D game assets (based on Aria 1.1.0).

Runs ComfyUI (https://github.com/Comfy-Org/ComfyUI) behind one numbered menu.

* Everything lives next to this file, so the whole folder can sit on an
  external drive and move between PCs.
* On every start Misa reads the hardware it is running on (CPU, RAM, GPU/VRAM)
  and the model's own file header, and plans how ComfyUI should run: launch
  options, weight precision, resolution, steps, tiled decoding.
* It installs and updates ComfyUI and PyTorch, checks every update with a real
  test, rolls back when the test fails, and keeps its own earlier versions.
* Pure Python 3.8+ standard library for Misa itself (ComfyUI gets its own
  Python environment inside the folder).

Usage:  python misa.py              -> interactive menu
        python misa.py 1            -> jump straight to menu option 1
        python misa.py --generate "a red fox in snow"
        python misa.py --scan       -> print hardware + plan and exit
"""

import array
import atexit
import contextlib
import errno
import filecmp
import glob
import hashlib
import http.client
import json
import math
import os
import platform
import random
import re
import shlex
import shutil
import struct
import subprocess
import signal
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
import zipfile
import zlib

MISA_VERSION = "0.2.0-alpha.13"
MAX_DOWNLOAD = 4 * 2**30          # largest program download (portable Python is ~60 MB, ComfyUI tarballs ~30 MB)
MAX_MODEL_DOWNLOAD = 40 * 2**30   # largest model file Misa will fetch (a Flux checkpoint is ~23 GB)
NET_ERRORS = (OSError, ValueError, KeyError, IndexError, http.client.HTTPException)
COMFY_REPO = "Comfy-Org/ComfyUI"
COMFY_GIT = "https://github.com/Comfy-Org/ComfyUI.git"
PY_STANDALONE_REPO = "astral-sh/python-build-standalone"
ENGINE_PY = "3.12"                # Python series Misa installs for ComfyUI when it brings its own (ComfyUI: 3.12-3.14 recommended)
MIN_ENGINE_PY = (3, 10)           # oldest Python ComfyUI still runs on
TUNE_STEPS = 6                    # sampling steps per Tune measurement (short, but long enough to be steady)
TUNE_TIE = 1.05                   # layouts within 5% of the fastest are a tie (run-to-run noise); the simpler one wins
TUNE_MIN_PSNR = 26.0              # a faster layout must stay this close (dB) to the full-precision image to count
BUILD_CHECK_MIN_RATIO = 0.85      # an engine update that is more than 15% slower than Tune measured is reported
UPDATE_CHECK_EVERY_S = 20 * 3600  # automatic update checks: at most about once a day
MIN_COMFY_BIREFNET = "0.48.0"     # first ComfyUI with native background removal (LoadBackgroundRemovalModel, BiRefNet)

# --------------------------------------------------------------------------
# Paths (all relative to this file -> portable)
# --------------------------------------------------------------------------
class Paths:
    """Every folder and file Misa uses, derived from one root. Nothing else in the program builds a path from
    __file__, so a test (or a second install) only has to call `reset(other_root)`."""

    _DERIVED = {
        "bin": lambda p: os.path.join(p.root, "bin"),
        "comfy": lambda p: os.path.join(p.bin, "ComfyUI"),            # the engine (a git checkout of a release tag)
        "venv": lambda p: os.path.join(p.bin, "venv"),               # engine Python environment (system Python case)
        "pip_cache": lambda p: os.path.join(p.bin, "pip-cache"),     # wheels kept so a rebuild works mostly offline
        "install_mark": lambda p: os.path.join(p.bin, ".install-incomplete"),  # a first install that did not finish
        "runtime": lambda p: os.path.join(p.root, "runtime"),
        "py_portable": lambda p: os.path.join(p.runtime, "python"),  # Misa's own portable Python (optional)
        "models": lambda p: os.path.join(p.root, "models"),          # ComfyUI layout: checkpoints/, loras/, vae/ ...
        "outputs": lambda p: os.path.join(p.root, "outputs"),
        "inputs": lambda p: os.path.join(p.root, "inputs"),
        "downloads": lambda p: os.path.join(p.root, "downloads"),    # files the owner fetched by hand for setup
        "workflows": lambda p: os.path.join(p.root, "workflows"),    # your own API-format workflows
        "conf": lambda p: os.path.join(p.root, "config"),
        "data": lambda p: os.path.join(p.root, "data"),
        "user_dir": lambda p: os.path.join(p.data, "comfy-user"),    # ComfyUI's user folder (GUI settings, saved workflows)
        "temp_dir": lambda p: os.path.join(p.data, "comfy-temp"),
        "custom_nodes": lambda p: os.path.join(p.comfy, "custom_nodes"),
        "nodes_off": lambda p: os.path.join(p.data, "custom_nodes.disabled"),
        "logs": lambda p: os.path.join(p.root, "logs"),
        "settings_f": lambda p: os.path.join(p.conf, "settings.json"),
        "profiles_f": lambda p: os.path.join(p.conf, "profiles.json"),
        "hw_f": lambda p: os.path.join(p.conf, "hardware.json"),
        "state_f": lambda p: os.path.join(p.conf, "state.json"),
        "server_log": lambda p: os.path.join(p.logs, "comfyui.log"),
        "install_log": lambda p: os.path.join(p.logs, "install.log"),
        "versions": lambda p: os.path.join(p.root, "versions"),      # snapshots of misa.py for rollback
        "perf_f": lambda p: os.path.join(p.data, "perf.json"),
        "history_f": lambda p: os.path.join(p.data, "history.jsonl"),
        "assets": lambda p: os.path.join(p.root, "assets"),          # one folder per 3D asset (yours: never deleted)
        "tool_home": lambda p: os.path.join(p.data, "tool-home"),    # Blender/Godot settings and caches
        "godot_check": lambda p: os.path.join(p.data, "godot-check"),  # scratch project for the import check
    }

    def __init__(self, root):
        self.reset(root)

    def reset(self, root):
        self.__dict__.clear()
        self.root = os.path.abspath(root)

    def __getattr__(self, name):
        try:
            return Paths._DERIVED[name](self)
        except KeyError:
            raise AttributeError(name) from None


PATHS = Paths(os.path.dirname(os.path.abspath(__file__)))
KEEP_VERSIONS = 2

MODEL_DIRS = ("checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "vae", "loras", "upscale_models",
              "embeddings", "controlnet", "clip_vision", "background_removal", "geometry_estimation")


class Runtime:
    """Everything that changes while Misa runs, in one place (instead of module globals)."""
    def __init__(self):
        self.server_proc = None      # Popen of the ComfyUI server Misa started in this process
        self.model_cache = {}        # model path -> parsed header facts
        self.sandbox = {}            # which OS sandbox works on this machine
        self.lock = None             # open handle that holds the single-instance lock
        self.noninteractive = False  # --yes: answer every question with its default
        self.keep_server_on_exit = False
        self.read_only = False       # --status / --report / --scan: look, do not write
        self.json_out = None
        self.engine_help = None      # text of `main.py --help` (which options this ComfyUI understands)
        self.update_note = ""        # set by the automatic update check, shown in the header
        self.overrides = {}          # this run only (command-line --steps / --size): never saved
        self.exit_code = 0           # a direct command (./misa.sh --yes 7) that failed ends with 1
        self.events = None           # Events when another program runs Misa (--jsonl)
        self.job = {}                # what config/misa.lock says about this process (read by --cancel)
        self.asset = None            # the asset this run works on, and where its game file was sent
        self.sent = None


RT = Runtime()

EVENTS_API = 1            # goes up only when a change would break a program that reads the events (docs/ADDON.md)
EVENT_EVERY_S = 5         # a running job says so at least this often


class Events:
    """--jsonl: Misa for another program. Standard output carries one JSON object per line and nothing else: start,
    progress (at least every EVENT_EVERY_S seconds), message, and one result as the last line. The text for people goes
    to standard error. When nobody reads the events any more (the other program is gone), the job is cancelled."""
    def __init__(self, fd, log):
        self.fd = fd
        self.out, self.log = LogText(log, self), LogText(log)
        self.t0, self.seq, self.now, self.since = time.time(), 0, None, None
        self.errors, self.open = [], False       # [{"code", "message", "help"}]; open = the last one still gets help lines
        self.closed = False
        self._lock = threading.RLock()
        self._stop = threading.Event()
        threading.Thread(target=self._beat, daemon=True).start()

    def emit(self, event, **data):
        with self._lock:
            if self.closed:
                return
            self.seq += 1
            line = json.dumps({"event": event, "seq": self.seq, "elapsed_s": round(time.time() - self.t0, 1), **data})
            self._write(line.encode("ascii") + b"\n")

    def _write(self, data):
        while data:
            try:
                data = data[os.write(self.fd, data):]
            except BlockingIOError:
                time.sleep(0.05)
            except OSError:                      # nobody reads any more
                self.closed = True
                if not self._stop.is_set():
                    os.kill(os.getpid(), signal.SIGTERM)
                return

    def stage(self, name, message, since=None):
        """since = size of the ComfyUI log when a job was queued: its step counter is reported too."""
        with self._lock:
            self.now, self.since = {"stage": name, "message": message}, since
            self._progress()

    def _progress(self):
        steps = progress_from_log(self.since) if self.since is not None else None
        self.emit("progress", **self.now, **({"step": steps[0], "steps": steps[1]} if steps else {}))

    def _beat(self):
        while not self._stop.wait(EVENT_EVERY_S):
            with self._lock:
                if self.now:
                    self._progress()

    def say(self, level, text, code=None):
        self.open = level == "error"
        if self.open:
            self.errors.append({"code": code or "failed", "message": text, "help": ""})
        self.emit("message", level=level, text=text)

    def finish(self, **result):
        self._stop.set()
        self.emit("result", **result)
        self.closed = True


class LogText:
    """Standard output/error while --jsonl is on: text for people. Lines printed after an error are its help text.
    A reader that went away is not an error here (Events notices it)."""
    def __init__(self, stream, events=None):
        self.stream, self.events = stream, events

    def write(self, text):
        if self.events and self.events.open:
            self.events.errors[-1]["help"] += text
        with contextlib.suppress(OSError, ValueError):
            self.stream.write(text)
        return len(text)

    def flush(self):
        with contextlib.suppress(OSError, ValueError):
            self.stream.flush()

    def isatty(self):
        return False


def stage(name, message, since=None):
    """What a job does now, for the program that runs Misa (--jsonl); nothing otherwise."""
    if RT.events:
        RT.events.stage(name, message, since)

IS_WIN = os.name == "nt"
IS_MAC = sys.platform == "darwin"
EXE = ".exe" if IS_WIN else ""
SERVER_MARK = "--misa-owned"   # not a ComfyUI option: Misa passes it through MISA_OWNER env instead (see build_server_cmd)

DEFAULT_SETTINGS = {
    "backend": "auto",            # auto | cuda | rocm | xpu | mps | cpu   (which PyTorch build ComfyUI runs on)
    "model": "",                  # path under models/ (checkpoint or diffusion model)
    "host": "127.0.0.1",
    "port": 8188,
    "vram_mode": "auto",          # auto | normal | high | low | no | gpu_only | cpu
    "weights": "auto",            # auto | default | fp8_e4m3fn | fp8_e4m3fn_fast | fp8_e5m2  (diffusion-model precision)
    "attention": "auto",          # auto | pytorch | split | quad | sage | flash
    "vae_precision": "auto",      # auto | fp16 | bf16 | fp32
    "vae_tiled": "auto",          # auto | on | off
    "reserve_vram_gb": "auto",    # auto | number
    "width": "auto",              # auto | number
    "height": "auto",
    "steps": "auto",
    "cfg": "auto",
    "sampler": "auto",            # auto | any ComfyUI sampler name
    "scheduler": "auto",
    "batch": 1,
    "negative": "",               # default negative prompt (models that use one)
    "lora": "",                   # optional LoRA file under models/loras
    "lora_strength": "1.0",
    "text_encoders": "",          # comma-separated override for diffusion-only models (blank = Misa finds them)
    "vae_file": "",               # override VAE (blank = the checkpoint's own, or found by Misa)
    "extra_comfy_args": "",
    "preview": "auto",            # auto | none | latent2rgb | taesd
    "offline": True,              # ComfyUI --offline + no Hugging Face/telemetry calls
    "manager": False,             # ComfyUI-Manager (--enable-manager), needs network to be useful
    "custom_nodes": True,         # load custom_nodes/ (off = --disable-all-custom-nodes)
    "open_images": True,          # open a finished image in the system viewer (terminal generate)
    "auto_update": "notify",      # off | notify | apply   (ComfyUI updates; apply = install + test + roll back on failure)
    "misa_update": "notify",      # off | notify          (Misa's own updates, from its git origin)
    "misa_origin": "https://github.com/yusukekuny-spec/Misa.git",  # where Misa updates itself from (a ZIP copy too)
    "python": "auto",             # auto | portable | system: which Python runs ComfyUI
    "torch_channel": "stable",    # stable | nightly
    "show_advanced": False,
    "wizard_fp": "",
    "keep_server": "auto",        # auto | keep | stop: what happens to ComfyUI when the GUI (menu 2) closes
    "date_folders": True,         # pictures go into outputs/<yyyy-mm-dd>/ (off = straight into outputs/)
    # --- 3D (picture -> TRELLIS.2 -> Blender -> GLB for Godot)
    "model_3d": "",               # TRELLIS.2 diffusion model under models/ (blank = the INT8 file, else any)
    "engine_3d": "auto",          # auto | pixal3d | trellis2   (auto = Pixal3D when its files are there)
    "rig_3d": "auto",             # auto | off   (auto = give characters a skeleton, skin and idle/walk/run clips)
    "kind_3d": "auto",            # auto | character | object   (character = more triangles, size by height, gentle clean-up)
    "res3d": "auto",              # auto | 512 | 1024 | 1536 | 2048   (TRELLIS.2 voxel resolution: detail vs memory)
    "faces_3d": 20000,            # triangle budget of the game model (ComfyUI decimates to it; Blender checks it)
    "texture_3d": True,           # PBR textures (off = shape only, much faster)
    "texture_size_3d": "auto",    # auto | 512 | 1024 | 2048 | 4096
    "bake_3d": True,              # also bake normal + ambient-occlusion maps from the dense mesh
    "match_picture_3d": True,     # give the texture the picture's colours (and its detail where the shape lines up)
    "remove_bg_3d": True,         # cut the object out of its background (BiRefNet); off = use the picture's transparency
    "size_m": "1.0",              # size of the game model in metres (its longest side, or its height)
    "size_axis_3d": "longest",    # longest | height
    "previews_3d": True,          # render preview pictures in Blender
    "blender": "auto",            # auto = Misa's own portable Blender in bin/blender, or the path of a Blender program
    "godot": "auto",              # auto = Misa's own portable Godot in bin/godot, or the path of a Godot program
    "godot_project": "",          # your Godot project folder (the one with project.godot)
    "godot_folder": "assets/misa",  # where assets go inside the project
    "hipblaslt": "auto",          # auto | off   (off = TORCH_BLAS_PREFER_HIPBLASLT=0, a fix for some RDNA3 errors)
}

SETTING_CHOICES = {
    "backend": ("auto", "cuda", "rocm", "xpu", "mps", "cpu"),
    "vram_mode": ("auto", "normal", "high", "low", "no", "gpu_only", "cpu"),
    "weights": ("auto", "default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"),
    "attention": ("auto", "pytorch", "split", "quad", "sage", "flash"),
    "vae_precision": ("auto", "fp16", "bf16", "fp32"),
    "vae_tiled": ("auto", "on", "off"),
    "preview": ("auto", "none", "latent2rgb", "taesd"),
    "auto_update": ("off", "notify", "apply"),
    "misa_update": ("off", "notify"),
    "python": ("auto", "portable", "system"),
    "torch_channel": ("stable", "nightly"),
    "keep_server": ("auto", "keep", "stop"),
    "res3d": ("auto", "512", "1024", "1536", "2048"),
    "engine_3d": ("auto", "pixal3d", "trellis2"),
    "kind_3d": ("auto", "character", "object"),
    "rig_3d": ("auto", "off"),
    "texture_size_3d": ("auto", "512", "1024", "2048", "4096"),
    "size_axis_3d": ("longest", "height"),
    "hipblaslt": ("auto", "off"),
}
SETTING_AUTO_OR_NUMBER = frozenset({"reserve_vram_gb", "width", "height", "steps", "cfg"})
SETTING_PORTS = frozenset({"port"})


def setting_problem(key, value):
    """None if `value` is acceptable for the setting, else a short reason (a hand-edit falls back to the default)."""
    default = DEFAULT_SETTINGS[key]
    if isinstance(default, bool):
        return None if isinstance(value, bool) else "must be true or false"
    if key in SETTING_PORTS:
        ok_ = isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 65535
        return None if ok_ else "must be a port number 1-65535"
    if key == "batch":
        ok_ = isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 16
        return None if ok_ else "must be a whole number 1-16"
    if key == "faces_3d":
        ok_ = isinstance(value, int) and not isinstance(value, bool) and 500 <= value <= 2_000_000
        return None if ok_ else "must be a whole number 500-2000000"
    if key == "size_m":
        ok_ = isinstance(value, str) and re.fullmatch(r"[0-9]+(\.[0-9]+)?", value.strip()) and 0.01 <= float(value) <= 1000
        return None if ok_ else "must be a size in metres, 0.01-1000"
    if key == "godot_folder":
        ok_ = isinstance(value, str) and value.strip() and ".." not in value.replace("\\", "/").split("/") and not os.path.isabs(value)
        return None if ok_ else "must be a folder inside the project, such as assets/misa"
    if isinstance(default, int):
        return None if isinstance(value, int) and not isinstance(value, bool) else "must be a whole number"
    if key in SETTING_CHOICES:
        return None if value in SETTING_CHOICES[key] else "must be one of " + ", ".join(SETTING_CHOICES[key])
    if key in SETTING_AUTO_OR_NUMBER:
        if value == "auto":
            return None
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < 100000:
            return None
        return None if isinstance(value, str) and re.fullmatch(r"[0-9]+(\.[0-9]+)?", value.strip()) else \
            "must be 'auto' or a number"
    if key == "lora_strength":
        return None if isinstance(value, str) and re.fullmatch(r"-?[0-9]+(\.[0-9]+)?", value.strip()) else "must be a number"
    if key in ("sampler", "scheduler"):
        return None if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_]+", value) else "must be a name"
    if key == "host":
        ok_ = isinstance(value, str) and (re.fullmatch(r"[A-Za-z0-9.-]{1,253}", value) or re.fullmatch(r"[0-9A-Fa-f:]{2,39}", value))
        return None if ok_ else "must be an address such as 127.0.0.1, 0.0.0.0 or localhost"
    return None if isinstance(value, str) else "must be text"


class Settings(dict):
    """The user's settings. A dict, but strict about its keys: a name that is not in DEFAULT_SETTINGS raises
    KeyError at once, so a typo cannot silently turn into None/auto."""

    def __init__(self, data=None):
        super().__init__(DEFAULT_SETTINGS)
        self.problems = []
        for k, v in (data or {}).items():
            if k not in DEFAULT_SETTINGS:
                self.problems.append(f"{k}: unknown setting, ignored")
                continue
            why = setting_problem(k, v)
            if why:
                self.problems.append(f"{k}={v!r}: {why}; using the default")
            else:
                dict.__setitem__(self, k, v)

    def __setitem__(self, key, value):
        if key not in DEFAULT_SETTINGS:
            raise KeyError(f"unknown setting {key!r}")
        super().__setitem__(key, value)

    def get(self, key, default=None):
        if key not in DEFAULT_SETTINGS:
            raise KeyError(f"unknown setting {key!r}")
        return super().get(key, default)

    def update(self, *a, **k):
        for key, value in dict(*a, **k).items():
            self[key] = value


# --------------------------------------------------------------------------
# Small UI helpers
# --------------------------------------------------------------------------
C = {"r": "\033[0m", "b": "\033[1m", "dim": "\033[2m", "red": "\033[31m",
     "grn": "\033[32m", "yel": "\033[33m", "cyn": "\033[36m", "mag": "\033[35m"}


def _color_on():
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"


_ANSI_COLOUR = re.compile(r"\x1b\[[0-9;]*m")
_SGR_ONLY = re.compile(r"\x1b\[[0-9;]*m|[\x00-\x08\x0b-\x1f\x7f-\x9f]|\x1b")


def clean_text(text):
    """Remove terminal control sequences from text that came from outside (file names, logs, release notes).
    Colour codes are kept; cursor moves, screen clears, window titles and the like are dropped."""
    text = str(text)
    if "\x1b" not in text and not any(ord(ch) < 32 and ch not in "\n\t" or 0x7f <= ord(ch) <= 0x9f for ch in text):
        return text
    text = re.sub(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?", "", text)
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-ln-z@`]", "", text)                 # cursor moves, clears (not colours)
    return _SGR_ONLY.sub(lambda m: m.group(0) if m.group(0).startswith("\x1b[") else "", text)


def c(text, *styles):
    plain = clean_text(text)
    if not _color_on():
        return _ANSI_COLOUR.sub("", plain)
    return "".join(C[s] for s in styles) + plain + C["r"]


def is_uint(text):
    """True for plain ASCII digits only ('²' passes str.isdigit() but crashes int())."""
    return isinstance(text, str) and text.isascii() and text.isdigit() and len(text) <= 15


def _say(sym, col, level):
    def say(msg, code=None):
        """code: a short fixed name of an error, for the program that runs Misa (--jsonl)."""
        if RT.events:
            RT.events.say(level, clean_text(msg), code)
        print(c(f"  {sym} ", col) + clean_text(msg), file=RT.events.log if RT.events else None)
    return say


info, ok, warn, err = (_say("»", "cyn", "info"), _say("✔", "grn", "info"), _say("!", "yel", "warning"),
                       _say("✘", "red", "error"))


def dbg(what, exc=None):
    """Record an error that Misa decided to ignore (logs/misa-debug.log, capped at 200 KB)."""
    if os.environ.get("MISA_NO_DEBUG_LOG"):
        return
    try:
        import traceback
        p = os.path.join(PATHS.logs, "misa-debug.log")
        os.makedirs(PATHS.logs, exist_ok=True)
        if os.path.exists(p) and os.path.getsize(p) > 200_000:
            os.replace(p, p + ".1")
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {what}\n")
            if exc is not None:
                f.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-3:]))
    except Exception:       # the logger itself must never be the thing that fails
        pass


def ask(prompt, default=None):
    if RT.noninteractive:
        return "" if default is None else str(default)
    suffix = f" [{default}]" if default not in (None, "") else ""
    try:
        val = input(c("  ? ", "mag") + prompt + suffix + ": ").replace("\x00", "").strip()
    except EOFError:
        print()
        raise SystemExit(0) from None
    return val if val else ("" if default is None else str(default))


def yes(prompt, default=True):
    if getattr(RT,"setup_running",False):
        return False
    v = ask(f"{prompt} ({'Y/n' if default else 'y/N'})").lower()
    return default if not v else v.startswith("y")


def pause():
    if RT.noninteractive:
        return
    with contextlib.suppress(EOFError):
        input(c("\n  Press Enter to return to the menu...", "dim"))


def clear():
    if sys.stdout.isatty() and not RT.noninteractive:
        sys.stdout.write("\033[2J\033[3J\033[H")
        sys.stdout.flush()


def human_mb(mb):
    if mb is None:
        return "?"
    return f"{mb / 1024:.1f} GiB" if mb >= 1024 else f"{int(mb)} MiB"


def run_quiet(cmd, timeout=20, env=None, cwd=None):
    """Run a command, return combined stdout+stderr ('' on any failure)."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd, errors="replace")
        return (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def read_small(path, default=""):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return default


def rel_to_root(path):
    """Store paths relative to Misa's folder when possible (drive letters and mount points change)."""
    ap = os.path.abspath(path)
    try:
        if os.path.commonpath([ap, PATHS.root]) == PATHS.root:
            return os.path.relpath(ap, PATHS.root)
    except ValueError:
        pass
    return ap


def abs_from_root(path):
    return path if os.path.isabs(path) else os.path.join(PATHS.root, path)


def to_num(value, default, kind=float):
    """'auto'/bad text -> default; numbers and numeric strings -> kind(value)."""
    try:
        if value in (None, "", "auto"):
            return default
        return kind(float(value))
    except (TypeError, ValueError):
        return default


def load_json(path, default):
    """Read a JSON file; a missing file gives the default, a damaged one is kept aside (*.corrupt-<time>)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(default, (dict, list)) and not isinstance(data, type(default)):
            raise ValueError("wrong kind of JSON: expected " + type(default).__name__)
        return data
    except FileNotFoundError:
        return default
    except ValueError:
        if RT.read_only:
            return default
        try:
            bad = f"{path}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}"
            os.replace(path, bad)
            warn(f"{os.path.basename(path)} was damaged. A copy was kept as {os.path.basename(bad)}; using defaults.")
        except OSError:
            pass
        return default
    except OSError:
        return default


def save_json(path, data):
    """Write atomically (temp file, fsync, rename). A full or read-only disk is reported in plain words. True = saved."""
    if RT.read_only:
        return False
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            with contextlib.suppress(OSError):
                os.fsync(f.fileno())
        os.replace(tmp, path)
        return True
    except OSError as e:
        err(f"Could not save {os.path.basename(path)}: {e.strerror or e}. Is the disk full or read-only?")
        dbg("save_json " + path, e)
        with contextlib.suppress(OSError):
            os.remove(tmp)
        return False


def ensure_dirs():
    for d in (PATHS.bin, PATHS.models, PATHS.outputs, PATHS.inputs, PATHS.workflows, PATHS.conf, PATHS.data,
              PATHS.logs, PATHS.assets):
        os.makedirs(d, exist_ok=True)
    for sub in MODEL_DIRS:
        os.makedirs(os.path.join(PATHS.models, sub), exist_ok=True)


def load_settings():
    raw = load_json(PATHS.settings_f, {})
    s = Settings(raw if isinstance(raw, dict) else {})
    for p in s.problems:
        dbg("settings.json: " + p)
    folder = str(s.get("model") or "").replace("\\", "/").split("/")
    if len(folder) > 2 and folder[0] == "models" and folder[1] in ("vae", "text_encoders", "clip"):
        s["model"] = owner_of_part(folder[-1])      # setup before alpha.13 saved the last file of a set, not its model
    return s


def owner_of_part(name):
    """The picture model on disk whose download set contains this VAE or text encoder, as a path under Misa, or ""."""
    for item in STARTER:
        if item["id"] not in STARTER_NOT_A_MODEL and any(os.path.basename(path) == name for _, path, _ in item["files"]):
            main = os.path.join(PATHS.models, item["files"][0][2], os.path.basename(item["files"][0][1]))
            if os.path.isfile(main):
                return rel_to_root(main)
    return ""


def save_settings(s):
    save_json(PATHS.settings_f, s)


def load_state():
    st = load_json(PATHS.state_f, {})
    for k in ("server", "engine", "torch", "updates"):
        if k in st and not isinstance(st[k], dict):
            st.pop(k)
    return st


def save_state(st):
    save_json(PATHS.state_f, st)


# Settings that belong to ONE model on ONE machine (what Tune measures). They are kept per model in
# config/profiles.json and swapped when the model changes, so a layout tuned for one model never leaks to another.
PROFILE_KEYS = ("vram_mode", "weights", "attention", "vae_precision", "vae_tiled", "width", "height", "steps", "cfg",
                "sampler", "scheduler", "text_encoders", "vae_file", "extra_comfy_args")


def model_key(model):
    return os.path.basename(str(model or "").replace("\\", "/"))


def load_profiles():
    raw = load_json(PATHS.profiles_f, {})
    return {k: v for k, v in raw.items() if isinstance(v, dict)} if isinstance(raw, dict) else {}


def remember_profile(settings, tuned=None, meta=None, fix=None):
    key = model_key(settings.get("model"))
    if not key:
        return
    profiles = load_profiles()
    p = profiles.get(key, {})
    p["settings"] = {k: settings.get(k) for k in PROFILE_KEYS}
    if tuned is not None:
        p["tuned_values"] = {k: v for k, v in tuned.items() if k in PROFILE_KEYS}
        p["tuned_meta"] = dict(meta or {})
        p.pop("auto_fixes", None)                # Tune measured this card for real: older guesses are settled
    if fix:
        k, v, why = fix
        p.setdefault("auto_fixes", {})[k] = {"value": v, "why": why, "time": time.strftime("%Y-%m-%d %H:%M")}
    profiles[key] = p
    save_json(PATHS.profiles_f, profiles)


def switch_model(settings, new_model):
    """Change the model and swap the model-bound settings. Returns the names of the settings that changed."""
    old = settings.get("model", "")
    if model_key(old) == model_key(new_model):
        settings["model"] = new_model
        return []
    if old:
        remember_profile(settings)
    before = {k: settings.get(k) for k in PROFILE_KEYS}
    settings["model"] = new_model
    saved = (load_profiles().get(model_key(new_model)) or {}).get("settings") or {}
    for k in PROFILE_KEYS:
        v = saved.get(k, DEFAULT_SETTINGS[k])
        settings[k] = DEFAULT_SETTINGS[k] if setting_problem(k, v) else v
    return [k for k in PROFILE_KEYS if str(before[k]) != str(settings.get(k))]


def tune_status(settings, gpu):
    """For the header: None, 'untuned', or 'other-gpu:<name>' for the current model."""
    p = load_profiles().get(model_key(settings.get("model")))
    tv = (p or {}).get("tuned_values")
    if not tv:
        return None if (p or {}).get("declined") else "untuned"
    if any(str(settings.get(k)) != str(v) for k, v in tv.items()):
        return None
    was = ((p or {}).get("tuned_meta") or {}).get("gpu")
    now = (gpu or {}).get("name")
    return "other-gpu:" + str(was) if was and now and was != now else None


def mark_tune_declined(settings, gpu):
    key = model_key(settings.get("model"))
    if key:
        profiles = load_profiles()
        profiles.setdefault(key, {})["declined"] = (gpu or {}).get("name") or "?"
        save_json(PATHS.profiles_f, profiles)


# --------------------------------------------------------------------------
# Hardware detection
# --------------------------------------------------------------------------
KNOWN_VRAM_MB = {
    "7900 XTX": 24576, "7900 XT": 20480, "7900 GRE": 16384, "7800 XT": 16384, "7700 XT": 12288, "7600 XT": 16384,
    "7600": 8192, "9070 XT": 16384, "9070": 16384, "9060 XT": 16384, "6950 XT": 16384, "6900 XT": 16384,
    "6800 XT": 16384, "6800": 16384, "6700 XT": 12288, "6600 XT": 8192, "6600": 8192,
    "RTX 5090": 32768, "RTX 5080": 16384, "RTX 5070 Ti": 16384, "RTX 5070": 12288, "RTX 5060 Ti": 16384,
    "RTX 4090": 24576, "RTX 4080": 16384, "RTX 4070 Ti": 12288, "RTX 4070": 12288, "RTX 4060 Ti": 8192,
    "RTX 4060": 8192, "RTX 3090": 24576, "RTX 3080": 10240, "RTX 3070": 8192, "RTX 3060": 12288,
    "Arc A770": 16384, "Arc A750": 8192, "Arc B580": 12288,
}

# AMD cards that ROCm PyTorch does not list officially but that run with the next supported target
# (HSA_OVERRIDE_GFX_VERSION). Only applied when the owner has not set it already.
# cards on which ComfyUI enables PyTorch attention by itself (comfy/model_management.py, ROCm builds)
AMD_AUTO_PYTORCH_ATTENTION = {"gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1101", "gfx1150", "gfx1151", "gfx1170",
                              "gfx1171", "gfx1200", "gfx1201"}
HSA_OVERRIDES = {"gfx1031": "10.3.0", "gfx1032": "10.3.0", "gfx1034": "10.3.0", "gfx1035": "10.3.0",
                 "gfx1036": "10.3.0", "gfx1101": "11.0.0", "gfx1102": "11.0.0", "gfx1103": "11.0.0"}


def hsa_override(g, arch_list=None):
    """HSA_OVERRIDE_GFX_VERSION for this AMD card, or None. When the installed ROCm PyTorch's own target list is known
    (recorded by the probe) the override is used only for a card that list lacks: newer builds (ROCm 7.14 / 10, TheRock)
    have code for gfx1101-1103 themselves, and forcing gfx1100 code on them would be needless."""
    if not g or g.get("vendor") != "amd" or g.get("gfx") not in HSA_OVERRIDES:
        return None
    archs = arch_list if arch_list is not None else (load_state().get("torch") or {}).get("arch_list")
    if archs and any(a.split(":")[0] == g["gfx"] for a in archs):
        return None
    return HSA_OVERRIDES[g["gfx"]]


def detect_cpu():
    name, phys, logical = platform.processor() or "Unknown CPU", None, os.cpu_count() or 1
    try:
        if sys.platform.startswith("linux"):
            cores = set()
            pid = None
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("model name"):
                        name = line.split(":", 1)[1].strip()
                    elif line.startswith("physical id"):
                        pid = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        cores.add((pid, line.split(":", 1)[1].strip()))
            phys = len(cores) or None
        elif IS_MAC:
            name = run_quiet(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or name
            m = re.search(r"\d+", run_quiet(["sysctl", "-n", "hw.physicalcpu"]))
            phys = int(m.group()) if m else None
    except (OSError, ValueError) as e:
        dbg("detect_cpu", e)
    return {"name": name, "physical_cores": phys or max(1, logical // 2), "logical_cores": logical}


def detect_ram():
    total = avail = None
    try:
        if sys.platform.startswith("linux"):
            mi = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    mi[k] = int(v.strip().split()[0]) // 1024
            total, avail = mi.get("MemTotal"), mi.get("MemAvailable")
        elif IS_MAC:
            m = re.search(r"\d+", run_quiet(["sysctl", "-n", "hw.memsize"]))
            if m:
                total = int(m.group()) // 2**20
                avail = int(total * 0.6)
    except (OSError, ValueError, IndexError) as e:
        dbg("detect_ram", e)
    return {"total_mb": total, "available_mb": avail}


def _vendor_of(name):
    n = name.lower()
    if any(x in n for x in ("amd", "radeon", "ati ")):
        return "amd"
    if any(x in n for x in ("nvidia", "geforce", "rtx", "quadro", "tesla")):
        return "nvidia"
    if "intel" in n or re.search(r"\barc\b", n):
        return "intel"
    if "apple" in n:
        return "apple"
    return "unknown"


def _known_vram(name):
    for key in sorted(KNOWN_VRAM_MB, key=len, reverse=True):
        if key.lower() in name.lower():
            return KNOWN_VRAM_MB[key]
    return None


# AMD APUs (Ryzen graphics): the GPU shares system RAM. sysfs VRAM is only the BIOS carve-out; the kernel also lets the
# GPU use GTT (system RAM), which ROCm uses too. Strix Halo (gfx1151) can have a very large carve-out.
AMD_APU_GFX = {"gfx902", "gfx909", "gfx90c", "gfx1033", "gfx1035", "gfx1036", "gfx1037", "gfx1103", "gfx1150",
               "gfx1151", "gfx1152", "gfx1153"}


def amd_gfx_targets(root="/sys/class/kfd/kfd/topology/nodes"):
    """[(pci_slot, gfx)] of the AMD GPUs the kernel driver knows (e.g. [('0000:03:00.0', 'gfx1100')]), from the KFD
    topology. The PCI slot ties each gfx name to the right card when there are several (an iGPU next to a Radeon)."""
    out = []
    nodes = glob.glob(os.path.join(root, "*", "properties"))
    for props in sorted(nodes, key=lambda p: int(re.sub(r"\D", "", os.path.basename(os.path.dirname(p))) or 0)):
        txt = read_small(props)
        m = re.search(r"gfx_target_version\s+(\d+)", txt)
        if m and int(m.group(1)):
            v = int(m.group(1))
            loc = re.search(r"location_id\s+(\d+)", txt)
            dom = re.search(r"domain\s+(\d+)", txt)
            slot = None
            if loc:
                lid = int(loc.group(1))
                slot = "%04x:%02x:%02x.%x" % (int(dom.group(1)) if dom else 0, lid >> 8, (lid >> 3) & 0x1f, lid & 7)
            out.append((slot, "gfx%d%x%x" % (v // 10000, (v // 100) % 100, v % 100)))
    return out


def detect_gpus_os():
    """GPU list from the operating system (works before ComfyUI or PyTorch is installed)."""
    gpus = []
    try:
        if sys.platform.startswith("linux"):
            vend = {"0x1002": "amd", "0x10de": "nvidia", "0x8086": "intel"}
            lspci = run_quiet(["lspci"])
            for card in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
                if re.search(r"card\d+-", card):
                    continue
                v = read_small(os.path.join(card, "vendor"), "?").strip()
                cls = read_small(os.path.join(card, "class"), "").strip()
                if cls and not cls.startswith("0x03"):
                    continue
                slot = os.path.basename(os.path.realpath(card))
                short = slot.split(":", 1)[-1] if slot.count(":") == 2 else slot
                name = next((ln.split(": ", 1)[-1] for ln in lspci.splitlines() if ln.startswith(short)),
                            f"{vend.get(v, 'unknown')} GPU")
                vram = used = None
                total_txt = read_small(os.path.join(card, "mem_info_vram_total"), "").strip()
                used_txt = read_small(os.path.join(card, "mem_info_vram_used"), "").strip()
                if is_uint(total_txt):
                    vram = int(total_txt) // 2**20
                if is_uint(used_txt):
                    used = int(used_txt) // 2**20
                g = {"name": name, "vendor": vend.get(v, _vendor_of(name)), "vram_mb": vram}
                gtt_txt = read_small(os.path.join(card, "mem_info_gtt_total"), "").strip()
                if is_uint(gtt_txt):
                    g["gtt_mb"] = int(gtt_txt) // 2**20
                if vram and used is not None:
                    g["free_mb"] = max(0, vram - used)
                boot = read_small(os.path.join(card, "boot_vga"), "").strip()
                g["display"] = boot == "1"
                g["slot"] = slot
                gpus.append(g)
            nsmi = run_quiet(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_cap",
                              "--format=csv,noheader,nounits"])
            nv = [ln.split(",") for ln in nsmi.splitlines() if ln.count(",") == 3]
            for g in gpus:
                if g["vendor"] == "nvidia" and nv:
                    nm, mem, free, cc = nv.pop(0)
                    with contextlib.suppress(ValueError):
                        g["name"], g["vram_mb"], g["free_mb"] = nm.strip(), int(float(mem)), int(float(free))
                        g["compute_cap"] = cc.strip()
            gfx = amd_gfx_targets()
            by_slot = {sl: gx for sl, gx in gfx if sl}
            rest = [gx for sl, gx in gfx if not sl or sl not in {g.get("slot") for g in gpus}]
            for g in (g for g in gpus if g["vendor"] == "amd"):
                if g.get("slot") in by_slot:
                    g["gfx"] = by_slot[g["slot"]]
                elif rest:
                    g["gfx"] = rest.pop(0)
        elif IS_MAC:
            out = run_quiet(["system_profiler", "SPDisplaysDataType"])
            m = re.search(r"Chipset Model:\s*(.+)", out)
            ram = detect_ram()["total_mb"] or 0
            gpus.append({"name": m.group(1).strip() if m else "Apple GPU", "vendor": "apple",
                         "vram_mb": int(ram * 0.70), "unified": True})
    except (OSError, ValueError) as e:
        dbg("detect_gpus_os", e)
    return finish_gpu_list(gpus)


def finish_gpu_list(gpus):
    """Fill in memory sizes and drop integrated GPUs when a separate card is there. Pure: unit-tested."""
    for g in gpus:
        if g.get("vendor") == "amd" and g.get("gfx") in AMD_APU_GFX:
            # shared memory: carve-out + GTT is what the GPU can use; planned like other unified memory
            g["apu"] = g["unified"] = True
            g["vram_carveout_mb"] = g.get("vram_mb")
            g["vram_mb"] = ((g.get("vram_mb") or 0) + (g.get("gtt_mb") or 0)) or g.get("vram_mb")
        if not g.get("vram_mb"):
            g["vram_mb"] = _known_vram(g["name"])
    # an integrated GPU next to a real card is not where images should be made (an APU's shared memory can look
    # bigger than the real card's, so APUs never count as "real" when a separate card is there)
    real = [g for g in gpus if (g.get("vram_mb") or 0) >= 2048 and not g.get("apu")]
    return real or gpus


def hw_fingerprint(cpu, ram, gpus):
    key = f"{cpu['name']}|{round((ram['total_mb'] or 0) / 1024)}|" + "|".join(sorted(g["name"] for g in gpus))
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def load_hw_cache():
    raw = load_json(PATHS.hw_f, {})
    out = {}
    for k, v in raw.items():
        if k in ("cpu", "ram", "engine_devices") and isinstance(v, dict):
            out[k] = v
        elif k == "gpus" and isinstance(v, list) and all(isinstance(g, dict) for g in v):
            out[k] = v
        elif k in ("fingerprint", "scanned", "os", "arch") and isinstance(v, str):
            out[k] = v
    return out


def scan_hardware(quiet=False):
    """Read the machine. Warns once when the folder was carried to a different PC."""
    cached = load_hw_cache()
    cpu, ram, gpus = detect_cpu(), detect_ram(), detect_gpus_os()
    fp = hw_fingerprint(cpu, ram, gpus)
    if cached and cached.get("fingerprint") != fp and not quiet:
        warn("Different hardware detected since last run - Misa re-plans for this machine.")
    hw = {"fingerprint": fp, "scanned": time.strftime("%Y-%m-%d %H:%M:%S"),
          "os": f"{platform.system()} {platform.release()}", "arch": platform.machine(),
          "cpu": cpu, "ram": ram, "gpus": gpus}
    if cached.get("fingerprint") == fp and cached.get("engine_devices"):
        hw["engine_devices"] = cached["engine_devices"]       # what PyTorch saw last time on this same PC
    save_json(PATHS.hw_f, hw)
    return hw


def best_torch_device(hw):
    """(index, count) of the preferred PyTorch device; (0, 0) when PyTorch's view is not known yet."""
    dev = [d for d in (hw.get("engine_devices") or {}).get("devices") or []
           if isinstance(d, dict) and d.get("type") not in (None, "cpu")]
    if not dev or any(d.get("type") != "cuda" for d in dev):
        return 0, 0                 # --cuda-device (CUDA/HIP_VISIBLE_DEVICES) only steers CUDA and ROCm devices
    # ROCm exposes both integrated and discrete GPUs as cuda. Shared RAM can exceed dedicated VRAM.
    archs = [(d.get("arch") or "").split(":")[0] for d in dev]
    discrete = [i for i, arch in enumerate(archs) if arch.startswith("gfx") and arch not in AMD_APU_GFX]
    candidates = discrete if discrete and all(archs) else range(len(dev))
    best = max(candidates, key=lambda i: (dev[i].get("vram_total") or 0, -i))
    return best, len(dev)


def pick_gpu(hw):
    """The card ComfyUI will use: PyTorch device when known, else the largest OS card."""
    dev = (hw.get("engine_devices") or {}).get("devices") or []
    gpus = hw.get("gpus") or []
    best = max(gpus, key=lambda g: g.get("vram_mb") or 0) if gpus else None
    if dev and isinstance(dev[0], dict) and dev[0].get("type") not in (None, "cpu"):
        d = dev[best_torch_device(hw)[0]]
        arch = (d.get("arch") or "").split(":")[0]
        if arch.startswith("gfx"):
            matches = [card for card in gpus if card.get("gfx") == arch]
            if len(matches) == 1:
                best = matches[0]
        g = dict(best or {})
        g.update({"name": d.get("name") or g.get("name", "GPU"),
                  "vram_mb": int((d.get("vram_total") or 0) / 2**20) or g.get("vram_mb"),
                  "torch": d.get("type")})
        if not g.get("vendor") or g["vendor"] == "unknown":
            g["vendor"] = _vendor_of(g["name"])
        return g
    return best


def auto_backend(hw):
    """Which PyTorch build fits this PC."""
    if IS_MAC:
        return "mps"
    vendors = {g.get("vendor") for g in hw.get("gpus") or []}
    if "nvidia" in vendors:
        return "cuda"
    if "amd" in vendors and not IS_WIN:
        return "rocm"
    if "intel" in vendors:
        return "xpu"
    return "cpu"


def effective_backend(settings, hw):
    b = settings.get("backend")
    return auto_backend(hw) if b == "auto" else b


# --------------------------------------------------------------------------
# Model files: safetensors header reader, family detection, companion files
# --------------------------------------------------------------------------
ST_DTYPE_BYTES = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
                  "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "BOOL": 1, "F4": 1, "F6_E2M3": 1,
                  "F6_E3M2": 1}
MODEL_EXTS = (".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".bin", ".gguf")
MAX_HEADER = 200 * 2**20


def read_safetensors_header(path):
    """The JSON header of a .safetensors file: {tensor name: {dtype, shape, data_offsets}, '__metadata__': {...}}.
    Reads only the first bytes, never the weights. Raises ValueError for a damaged or non-safetensors file."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError("file too short to be a safetensors model")
        n = struct.unpack("<Q", head)[0]
        if n < 2 or n > MAX_HEADER:
            raise ValueError("not a safetensors file (header size %d)" % n)
        raw = f.read(n)
    if len(raw) != n:
        raise ValueError("file is cut short (header incomplete): the download or copy did not finish")
    try:
        hdr = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ValueError("damaged safetensors header") from None
    if not isinstance(hdr, dict):
        raise ValueError("damaged safetensors header")
    size = os.path.getsize(path)
    end = max((v.get("data_offsets", [0, 0])[1] for k, v in hdr.items()
               if k != "__metadata__" and isinstance(v, dict) and isinstance(v.get("data_offsets"), list)
               and len(v["data_offsets"]) == 2 and isinstance(v["data_offsets"][1], int)), default=0)
    if 8 + n + end > size:
        raise ValueError("file is cut short (%s of %s): the download or copy did not finish"
                         % (human_mb(size / 2**20), human_mb((8 + n + end) / 2**20)))
    return hdr


def _tensors(hdr):
    return {k: v for k, v in hdr.items() if k != "__metadata__" and isinstance(v, dict)}


def _shape(t, k):
    s = (t.get(k) or {}).get("shape")
    return s if isinstance(s, list) and all(isinstance(x, int) for x in s) else None


def _prefix_of(keys):
    for p in ("model.diffusion_model.", "diffusion_model.", "model."):
        if any(k.startswith(p + "input_blocks.") or k.startswith(p + "double_blocks.") or k.startswith(p + "joint_blocks.")
               or k.startswith(p + "transformer_blocks.") or k.startswith(p + "layers.") or k.startswith(p + "blocks.")
               or k.startswith(p + "cap_embedder.") or k.startswith(p + "single_blocks.") for k in keys):
            return p
    return ""


def _weights_dtype(t, prefix):
    """The most common dtype of the big weight tensors of the diffusion part (by bytes)."""
    by = {}
    for k, v in t.items():
        if prefix and not k.startswith(prefix):
            continue
        s, d = v.get("shape") or [], v.get("dtype", "?")
        n = 1
        for x in s if isinstance(s, list) else []:
            n *= x if isinstance(x, int) else 1
        if n >= 4096:
            by[d] = by.get(d, 0) + n
    return max(by, key=by.get) if by else "?"


def _bytes_of(t, prefix=None, exclude=()):
    total = 0
    for k, v in t.items():
        if prefix is not None and not k.startswith(prefix):
            continue
        if any(k.startswith(e) for e in exclude):
            continue
        off = v.get("data_offsets")
        if isinstance(off, list) and len(off) == 2 and all(isinstance(x, int) for x in off):
            total += max(0, off[1] - off[0])
    return total


# What Misa knows about each family: native size, default sampling, what a diffusion-only file needs.
# needs: text encoder roles (see classify_component) and the VAE kind; loader: CLIP loader node + type.
FAMILIES = {
    "sd15": {"label": "Stable Diffusion 1.x", "res": 512, "steps": 25, "cfg": 7.0, "sampler": "dpmpp_2m",
             "scheduler": "karras", "latent": "sd", "neg": True, "act_gb_mp": 1.6},
    "sd2": {"label": "Stable Diffusion 2.x", "res": 768, "steps": 25, "cfg": 7.0, "sampler": "dpmpp_2m",
            "scheduler": "karras", "latent": "sd", "neg": True, "act_gb_mp": 1.6},
    "sdxl": {"label": "Stable Diffusion XL", "res": 1024, "steps": 30, "cfg": 6.0, "sampler": "dpmpp_2m",
             "scheduler": "karras", "latent": "sd", "neg": True, "act_gb_mp": 1.4},
    "sdxl_refiner": {"label": "SDXL Refiner", "res": 1024, "steps": 25, "cfg": 6.0, "sampler": "dpmpp_2m",
                     "scheduler": "karras", "latent": "sd", "neg": True, "act_gb_mp": 1.4, "gui_only": "a refiner only polishes another model's image"},
    "sd3": {"label": "Stable Diffusion 3.x", "res": 1024, "steps": 28, "cfg": 4.0, "sampler": "euler",
            "scheduler": "sgm_uniform", "latent": "sd3", "neg": True, "act_gb_mp": 2.0,
            "needs": ["clip_l", "clip_g", "t5xxl"], "vae": "vae16", "loader": ("TripleCLIPLoader", None)},
    "flux_dev": {"label": "FLUX.1 [dev]", "res": 1024, "steps": 20, "cfg": 1.0, "guidance": 3.5, "sampler": "euler",
                 "scheduler": "simple", "latent": "sd3", "neg": False, "act_gb_mp": 2.4,
                 "needs": ["clip_l", "t5xxl"], "vae": "vae16", "loader": ("DualCLIPLoader", "flux")},
    "flux_schnell": {"label": "FLUX.1 [schnell]", "res": 1024, "steps": 4, "cfg": 1.0, "sampler": "euler",
                     "scheduler": "simple", "latent": "sd3", "neg": False, "act_gb_mp": 2.4,
                     "needs": ["clip_l", "t5xxl"], "vae": "vae16", "loader": ("DualCLIPLoader", "flux")},
    "chroma": {"label": "Chroma", "res": 1024, "steps": 26, "cfg": 3.5, "sampler": "euler", "scheduler": "beta",
               "latent": "sd3", "neg": True, "act_gb_mp": 2.4, "needs": ["t5xxl"], "vae": "vae16",
               "loader": ("CLIPLoader", "chroma")},
    "flux2": {"label": "FLUX.2", "res": 1024, "steps": 20, "cfg": 1.0, "guidance": 4.0, "sampler": "euler",
              "scheduler": "simple", "latent": "flux2", "neg": False, "act_gb_mp": 3.0,
              "needs": ["llm_flux2"], "vae": "vae32", "loader": ("CLIPLoader", "flux2")},
    "zimage": {"label": "Z-Image", "res": 1024, "steps": 8, "cfg": 1.0, "sampler": "res_multistep",
               "scheduler": "simple", "latent": "sd3", "neg": False, "act_gb_mp": 2.2, "shift": 3.0,
               "needs": ["qwen3_4b"], "vae": "vae16", "loader": ("CLIPLoader", "lumina2")},
    "lumina2": {"label": "Lumina Image 2.0", "res": 1024, "steps": 25, "cfg": 4.0, "sampler": "res_multistep",
                "scheduler": "simple", "latent": "sd3", "neg": True, "act_gb_mp": 2.2,
                "needs": ["gemma2_2b"], "vae": "vae16", "loader": ("CLIPLoader", "lumina2")},
    "qwen_image": {"label": "Qwen-Image", "res": 1328, "steps": 20, "cfg": 2.5, "sampler": "euler",
                   "scheduler": "simple", "latent": "sd3", "neg": True, "act_gb_mp": 3.0, "shift": 3.1,
                   "needs": ["qwen25vl_7b"], "vae": "vae_qwen", "loader": ("CLIPLoader", "qwen_image")},
}
FAMILY_GUI_ONLY = {   # recognised, but Misa's quick generate has no recipe for them: use the ComfyUI GUI (menu 2)
    "flux3": "FLUX.3", "hidream": "HiDream", "wan": "Wan (video)", "hunyuan_video": "HunyuanVideo (video)",
    "ltxv": "LTX-Video (video)", "cosmos": "Cosmos", "pixart": "PixArt", "auraflow": "AuraFlow",
    "stable_cascade": "Stable Cascade", "hunyuan_dit": "Hunyuan-DiT", "kandinsky": "Kandinsky",
    "sd15_inpaint": "SD 1.x inpainting", "sdxl_inpaint": "SDXL inpainting", "mochi": "Mochi (video)",
}
FAST_NAME = re.compile(r"(turbo|lightning|hyper|lcm|schnell|distill|[-_ ]dmd|4step|8step|4-step|8-step)", re.I)
EDIT_NAME = re.compile(r"edit", re.I)
EDIT_FAMILIES = ("qwen_image",)    # families whose edit models share the text-to-image header (told apart by name)
REF_FAMILIES = ("qwen_image", "flux2")   # families build_graph can give reference pictures (refs=...)


def detect_family(t):
    """(family, prefix) from tensor names and shapes; family None when unknown."""
    keys = list(t)
    p = _prefix_of(keys)
    has = lambda k: (p + k) in t                                           # noqa: E731
    anyk = lambda frag: any(k.startswith(p + frag) for k in keys)          # noqa: E731
    if has("input_blocks.0.0.weight"):
        cin = (_shape(t, p + "input_blocks.0.0.weight") or [0, 4])[1]
        adm = _shape(t, p + "label_emb.0.0.weight")
        if adm:
            fam = "sdxl_refiner" if adm[1] == 2560 else "sdxl"
            return ("sdxl_inpaint" if cin == 9 else fam), p
        ctx = _shape(t, p + "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight")
        if cin == 9:
            return "sd15_inpaint", p
        if ctx and ctx[1] == 1024:
            return "sd2", p
        return "sd15", p
    if anyk("joint_blocks.0.context_block"):
        return "sd3", p
    if anyk("content_mode_blocks.image.0"):
        return "flux3", p
    if anyk("double_blocks.0.img_attn.norm.key_norm"):
        if has("double_stream_modulation_img.lin.weight"):
            return "flux2", p
        if anyk("distilled_guidance_layer"):
            return "chroma", p
        return ("flux_dev" if anyk("guidance_in.") else "flux_schnell"), p
    if has("cap_embedder.1.weight") and anyk("noise_refiner.0.attention"):
        dim = (_shape(t, p + "cap_embedder.1.weight") or [0])[0]
        return ("zimage" if dim == 3840 else "lumina2"), p
    if has("txt_norm.weight") and has("img_in.weight"):
        return "qwen_image", p
    if anyk("double_stream_blocks.0"):
        return "hidream", p
    if anyk("blocks.0.self_attn") and anyk("head.modulation"):
        return "wan", p
    if anyk("pos_embed_input") or anyk("mlpX"):
        return "auraflow", p
    if anyk("transformer_blocks.0.scale_shift_table") or has("t_block.1.weight"):
        return "pixart", p
    return None, p


def classify_component(t):
    """What a text-encoder or VAE file is, from its tensor shapes. Returns a role name or None."""
    def emb(k):
        s = _shape(t, k)
        return s[1] if s and len(s) == 2 else None
    for pre in ("", "text_model.", "model.", "transformer.", "text_encoders.qwen3_4b.transformer."):
        h = emb(pre + "text_model.embeddings.token_embedding.weight") or emb(pre + "embeddings.token_embedding.weight")
        if h == 768:
            return "clip_l"
        if h == 1280:
            return "clip_g"
    if "encoder.block.0.layer.0.SelfAttention.q.weight" in t or "shared.weight" in t and any(k.startswith("encoder.block.") for k in t):
        return "t5xxl"
    h = emb("model.embed_tokens.weight") or emb("model.language_model.embed_tokens.weight") or \
        emb("embed_tokens.weight") or emb("language_model.model.embed_tokens.weight")
    if h:
        vocab = (_shape(t, "model.embed_tokens.weight") or _shape(t, "model.language_model.embed_tokens.weight")
                 or _shape(t, "embed_tokens.weight") or _shape(t, "language_model.model.embed_tokens.weight") or [0])[0]
        if h == 3584:
            return "qwen25vl_7b"
        if h == 2560 and vocab > 150000:
            return "qwen3_4b"
        if h == 4096 and vocab > 150000:
            return "qwen3_8b"
        if h == 5120 and vocab >= 131072:
            return "llm_flux2"
        if h == 2304:
            return "gemma2_2b"
        return "llm_%d" % h
    dec = _shape(t, "decoder.conv_in.weight") or _shape(t, "first_stage_model.decoder.conv_in.weight")
    if dec and len(dec) >= 2:
        return {4: "vae4", 16: "vae16", 32: "vae32"}.get(dec[1], "vae%d" % dec[1])
    if "decoder.conv1.weight" in t or "decoder.head.2.weight" in t:
        return "vae_qwen"
    return None


def family_spec(mi):
    """The FAMILIES entry for a model, with what this particular file changes (FLUX.2 dev vs klein, Qwen edit)."""
    spec = dict(FAMILIES[mi["family"]], **(mi.get("spec") or {}))
    if mi.get("edit") and mi["family"] == "qwen_image":
        # Qwen-Image-Edit (2509/2511): ComfyUI's template samples 40 steps at CFG 3 (4 steps, CFG 1 with Lightning)
        spec.update({"label": "Qwen-Image-Edit", "steps": 40, "cfg": 3.0})
    return spec


def is_edit_model(mi, override=None):
    """True when a model file is an image-EDIT model. Qwen-Image-Edit has the same header as Qwen-Image, so the file
    name decides ('edit' in it), unless the model's entry in config/profiles.json says otherwise ("edit": true/false)
    or the caller passes `override` (a companion program's own per-model setting). Never raises."""
    if override is not None:
        return bool(override)
    if not mi or mi.get("family") not in EDIT_FAMILIES:
        return False
    p = load_profiles().get(model_key(mi.get("name") or mi.get("path"))) or {}
    if isinstance(p.get("edit"), bool):
        return p["edit"]
    return bool(EDIT_NAME.search(mi.get("name") or ""))


def set_edit_flag(model, value):
    """Say by hand whether a model is an edit model (None = decide by its name again). Saved per model."""
    key = model_key(model)
    if not key:
        return
    profiles = load_profiles()
    p = profiles.get(key, {})
    if value is None:
        p.pop("edit", None)
    else:
        p["edit"] = bool(value)
    profiles[key] = p
    save_json(PATHS.profiles_f, profiles)


def _flux2_spec(mi):
    """FLUX.2 dev (32B, Mistral 3 encoder, guidance 4, 20 steps) vs klein 4B/9B (Qwen3 4B/8B encoder; the distilled
    ones use 4 steps without guidance, the 'base' ones 20 steps with CFG 5), as in ComfyUI's official templates."""
    params = mi.get("params") or 0
    if params > 15e9:
        return {"label": "FLUX.2 [dev]", "needs": ["llm_flux2"]}
    enc = "qwen3_4b" if params < 6e9 else "qwen3_8b"
    size = "4B" if enc == "qwen3_4b" else "9B"
    if "base" in mi["name"].lower():
        return {"label": f"FLUX.2 [klein] {size} base", "needs": [enc], "steps": 20, "cfg": 5.0, "guidance": None, "neg": True}
    return {"label": f"FLUX.2 [klein] {size}", "needs": [enc], "steps": 4, "cfg": 1.0, "guidance": None}


def _params(t, prefix):
    n = 0
    for k, v in t.items():
        if prefix and not k.startswith(prefix):
            continue
        c_ = 1
        for x in v.get("shape") or []:
            c_ *= x if isinstance(x, int) else 1
        n += c_
    return n


def model_info(path):
    """Facts about a model file, cached by path+size+mtime. Never loads weights."""
    try:
        st = os.stat(path)
    except OSError as e:
        return {"path": path, "error": f"cannot read the file: {e.strerror or e}"}
    ck = (path, st.st_size, int(st.st_mtime))
    if ck in RT.model_cache:
        mi = RT.model_cache[ck]
        if mi.get("family") in EDIT_FAMILIES:
            mi["edit"] = is_edit_model(mi)
        return mi
    name = os.path.basename(path)
    mi = {"path": path, "name": name, "size_mb": st.st_size / 2**20, "format": os.path.splitext(name)[1].lower()}
    if mi["format"] in (".safetensors", ".sft"):
        try:
            hdr = read_safetensors_header(path)
        except (OSError, ValueError) as e:
            mi["error"] = str(e)
            RT.model_cache[ck] = mi
            return mi
        t = _tensors(hdr)
        meta = hdr.get("__metadata__") if isinstance(hdr.get("__metadata__"), dict) else {}
        fam, prefix = detect_family(t)
        mi.update({"family": fam, "prefix": prefix, "tensors": len(t)})
        if fam:
            mi["all_in_one"] = prefix.startswith("model.diffusion_model") and (
                any(k.startswith(("cond_stage_model.", "conditioner.", "text_encoders.")) for k in t))
            mi["has_vae"] = any(k.startswith(("first_stage_model.", "vae.")) for k in t)
            mi["dtype"] = _weights_dtype(t, prefix)
            mi["weights_mb"] = _bytes_of(t, prefix if prefix else None) / 2**20
            mi["te_mb"] = _bytes_of(t, None, ()) / 2**20 - mi["weights_mb"] if mi["all_in_one"] else 0
            mi["params"] = _params(t, prefix)
            if fam == "flux2":
                mi["spec"] = _flux2_spec(mi)
            if fam in EDIT_FAMILIES:
                mi["edit"] = is_edit_model(mi)
        else:
            mi["role"] = classify_component(t)
        title = " ".join(str(meta.get(k, "")) for k in ("modelspec.title", "modelspec.architecture", "ss_sd_model_name"))
        mi["fast"] = bool(FAST_NAME.search(name) or FAST_NAME.search(title))
        if any(k.startswith(("lora_unet_", "lora_te", "diffusion_model.")) and (".lora_" in k or "lora_down" in k or "lora_A" in k)
               for k in list(t)[:400]):
            mi["role"], mi["family"] = "lora", None
    elif mi["format"] == ".gguf":
        mi["error"] = ("GGUF diffusion models need a custom node; ComfyUI recommends its native formats instead "
                       "(.safetensors, fp8 or int8)")
    else:
        mi["legacy"] = True       # .ckpt/.pt: a pickle; Misa cannot look inside without PyTorch
        mi["family"] = "sd15" if st.st_size < 5.5 * 2**30 else "sdxl"
        mi["guessed"] = True
        mi["all_in_one"] = mi["has_vae"] = True
        mi["weights_mb"] = mi["size_mb"] * 0.8
        mi["te_mb"] = mi["size_mb"] * 0.2
        mi["dtype"] = "?"
        mi["fast"] = bool(FAST_NAME.search(name))
    RT.model_cache[ck] = mi
    return mi


def _walk_models(sub):
    base = os.path.join(PATHS.models, sub)
    out = []
    for root, dirs, files in os.walk(base, followlinks=True):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in files:
            if f.lower().endswith(MODEL_EXTS) and not f.startswith("."):
                out.append(os.path.join(root, f))
    return sorted(out)


def comfy_name(path):
    """The name ComfyUI uses for a model file: its path below the models/<folder>/ it lives in, with '/'."""
    rel = os.path.relpath(path, PATHS.models).replace("\\", "/")
    return rel.split("/", 1)[1] if "/" in rel else rel


def comfy_folder(path):
    return os.path.relpath(path, PATHS.models).replace("\\", "/").split("/", 1)[0]


def list_models():
    """Image models the owner can pick: checkpoints and diffusion models (not text encoders, VAEs or LoRAs)."""
    out = []
    for sub in ("checkpoints", "diffusion_models", "unet"):
        for p in _walk_models(sub):
            mi = model_info(p)
            if mi.get("role") in ("lora",) or (mi.get("role") and not mi.get("family")):
                continue
            if not mi.get("family") and p.lower().endswith(".safetensors") and info_3d(p).get("role"):
                continue                       # a 3D model (TRELLIS.2), not a picture model
            out.append(p)
    return out


def list_components():
    """{role: [paths]} for text encoders and VAEs found under models/."""
    roles = {}
    for sub in ("text_encoders", "clip", "vae", "checkpoints"):
        for p in _walk_models(sub):
            mi = model_info(p)
            r = mi.get("role")
            if r and r != "lora":
                roles.setdefault(r, []).append(p)
    return roles


def _prefer(paths, ram_tight):
    """Pick one file for a role: fp8/smaller when memory is tight, else the most precise."""
    def key(p):
        n = os.path.basename(p).lower()
        small = any(x in n for x in ("fp8", "e4m3", "scaled", "q8", "int8", "fp4", "nvfp4"))
        size = os.path.getsize(p) if os.path.exists(p) else 0
        return (0 if small else 1, size) if ram_tight else (1 if small else 0, -size)
    return sorted(paths, key=key)[0]


def companions(mi, settings, hw=None):
    """For a diffusion-only model: the text encoders and VAE it needs, found by what the files ARE (their header),
    not their names. Returns (found {role: path, 'vae': path}, missing [role...])."""
    fam = family_spec(mi) if mi.get("family") in FAMILIES else {}
    if mi.get("all_in_one") or not fam.get("needs"):
        return {}, []
    found, missing = {}, []
    over = [x.strip() for x in str(settings.get("text_encoders") or "").split(",") if x.strip()]
    roles = list_components()
    ram = ((hw or {}).get("ram") or {}).get("total_mb") or 32768
    gpu = pick_gpu(hw or {}) or {}
    tight = ram < 32768 or (gpu.get("vram_mb") or 0) < 16384
    for i, role in enumerate(fam["needs"]):
        if i < len(over):
            p = abs_from_root(over[i]) if os.path.isabs(over[i]) or os.sep in over[i] else \
                os.path.join(PATHS.models, "text_encoders", over[i])
            if os.path.isfile(p):
                found[role] = p
                continue
        cands = list(roles.get(role, []))
        if cands:
            found[role] = _prefer(cands, tight)
        else:
            missing.append(role)
    vf = str(settings.get("vae_file") or "").strip()
    if vf:
        p = vf if os.path.isabs(vf) else os.path.join(PATHS.models, "vae", vf)
        if os.path.isfile(p):
            found["vae"] = p
    if "vae" not in found:
        vs = roles.get(fam["vae"], [])
        vs = [v for v in vs if comfy_folder(v) == "vae"]
        if vs:
            found["vae"] = _prefer(vs, False)
        else:
            missing.append(fam["vae"])
    return found, missing


ROLE_HELP = {
    "clip_l": "CLIP-L text encoder (clip_l.safetensors)",
    "clip_g": "CLIP-G text encoder (clip_g.safetensors)",
    "t5xxl": "T5-XXL text encoder (t5xxl_fp16.safetensors or t5xxl_fp8_e4m3fn.safetensors)",
    "qwen3_4b": "Qwen3-4B text encoder (qwen_3_4b.safetensors)",
    "qwen25vl_7b": "Qwen2.5-VL-7B text encoder (qwen_2.5_vl_7b_fp8_scaled.safetensors)",
    "llm_flux2": "FLUX.2 dev text encoder (mistral_3_small_flux2_fp8.safetensors)",
    "qwen3_8b": "Qwen3-8B text encoder (qwen_3_8b_fp8mixed.safetensors)",
    "gemma2_2b": "Gemma-2-2B text encoder (gemma_2_2b_fp16.safetensors)",
    "vae16": "16-channel VAE (ae.safetensors from FLUX.1)",
    "vae32": "FLUX.2 VAE (flux2-vae.safetensors)",
    "vae_qwen": "Qwen-Image VAE (qwen_image_vae.safetensors)",
    "vae4": "SD VAE",
}


def role_help(role):
    folder = "vae" if role.startswith("vae") else "text_encoders"
    return f"{ROLE_HELP.get(role, role)} in models/{folder}/"


def model_problem(mi):
    """A plain sentence when the model cannot be used for quick generation, else None."""
    if mi.get("error"):
        return mi["error"]
    fam = mi.get("family")
    if mi.get("role") == "lora":
        return "this is a LoRA, not a model: put it in models/loras/ and choose it under Manual Settings"
    if not fam:
        if mi.get("role"):
            return f"this is a {mi['role']} component, not an image model"
        return "Misa does not recognise this model type; open it in the ComfyUI GUI (menu 2)"
    if fam in FAMILY_GUI_ONLY:
        return f"{FAMILY_GUI_ONLY[fam]} models work in the ComfyUI GUI (menu 2); Misa's quick generate has no recipe for them"
    if FAMILIES[fam].get("gui_only"):
        return FAMILIES[fam]["gui_only"] + "; use the ComfyUI GUI (menu 2)"
    if not mi.get("all_in_one") and not FAMILIES[fam].get("needs"):
        return "this file has only the diffusion part and no text encoder; use an all-in-one checkpoint or the GUI"
    return None


def model_display(settings):
    m = settings.get("model")
    if not m:
        return "(none)"
    p = abs_from_root(m)
    return os.path.basename(p) + ("" if os.path.isfile(p) else "  (missing!)")


# --------------------------------------------------------------------------
# Auto-tune (planner): how ComfyUI should run this model on this PC
# --------------------------------------------------------------------------
def fp8_compute(gpu):
    """True for cards that compute in fp8 natively (NVIDIA Ada/Blackwell, compute capability 8.9+; AMD as ComfyUI's
    SUPPORT_FP8_OPS list: RDNA4 gfx1200/1201, gfx950, gfx1170/1171)."""
    if not gpu:
        return False
    cc = str(gpu.get("compute_cap") or "")
    if gpu.get("vendor") == "nvidia" and re.fullmatch(r"\d+\.\d+", cc):
        major, minor = (int(x) for x in cc.split("."))
        return (major, minor) >= (8, 9)
    if gpu.get("vendor") == "nvidia":
        return bool(re.search(r"RTX\s*(40|50)\d\d", gpu.get("name", "")))
    return gpu.get("vendor") == "amd" and gpu.get("gfx") in ("gfx1200", "gfx1201", "gfx950", "gfx1170", "gfx1171")


def _round8(v):
    return max(64, int(v) // 64 * 64)


def compute_plan(settings, hw, mi):
    """Pure function of settings + hardware + model facts -> plan dict:
    launch (ComfyUI options), gen (workflow values), notes (why), need/free (memory estimate, MiB).
    Hand-set values (anything not 'auto') always win; RT.overrides (command-line --steps/--size) win over both."""
    if RT.overrides:
        settings = dict(settings, **RT.overrides)
    gpu = pick_gpu(hw)
    backend = effective_backend(settings, hw)
    fam_name = (mi or {}).get("family") or "sd15"
    fam = family_spec(mi) if (mi or {}).get("family") in FAMILIES else FAMILIES.get(fam_name, FAMILIES["sd15"])
    notes, launch = [], []
    cpu_only = backend == "cpu" or not gpu
    dev_i, n_dev = best_torch_device(hw)
    if n_dev > 1 and not cpu_only:
        # several cards (e.g. a Ryzen iGPU next to a Radeon): ComfyUI would take device 0, which may be the small one
        launch += ["--cuda-device", str(dev_i)]
        notes.append(f"{n_dev} graphics devices: ComfyUI uses device {dev_i} ({(gpu or {}).get('name')}), selected by "
                     "device type and memory")
    vram = (gpu or {}).get("vram_mb") or 0
    if gpu and not vram and not cpu_only:
        # unknown size: a real NVIDIA/AMD card is usually 8 GB+, anything else is most likely integrated/shared
        vram = 8192 if gpu.get("vendor") == "nvidia" or (gpu.get("vendor") == "amd" and gpu.get("gfx")) else 4096
        notes.append(f"the graphics memory size is unknown here; Misa assumes {vram // 1024} GB (Tune measures the real limits)")
    unified = bool((gpu or {}).get("unified"))
    ram_total = ((hw.get("ram") or {}).get("total_mb")) or 16384
    display = bool((gpu or {}).get("display"))

    # memory the desktop keeps: ComfyUI reserves a little by itself; a card that also drives the screen gets more
    reserve_gb = to_num(settings.get("reserve_vram_gb"), None)
    if reserve_gb is None and display and not cpu_only and not unified:
        reserve_gb = 0.8 if vram <= 12288 else 1.2
        notes.append(f"this card also drives the screen: {reserve_gb:g} GB of graphics memory is left for the desktop")
    free = max(0, vram - int((reserve_gb or 0.4) * 1024)) if not cpu_only else 0
    if unified:
        free = int(ram_total * 0.65)
        if (gpu or {}).get("apu") and vram:
            free = min(free, int(vram * 0.9))   # an APU may use its carve-out + GTT, not all of the RAM

    w_mb = (mi or {}).get("weights_mb") or 2000
    te_mb = (mi or {}).get("te_mb") or 0
    dtype = (mi or {}).get("dtype") or "?"

    # --- weight precision (diffusion-only models are loaded by UNETLoader, which can store weights in fp8)
    weights = settings.get("weights")
    dit = fam_name in ("flux_dev", "flux_schnell", "chroma", "flux2", "zimage", "lumina2", "qwen_image", "sd3")
    if weights == "auto":
        weights = "default"
        if dit and not (mi or {}).get("all_in_one") and not cpu_only and dtype in ("BF16", "F16", "F32"):
            if w_mb * 1.15 > free:
                weights = "fp8_e4m3fn_fast" if fp8_compute(gpu) else "fp8_e4m3fn"
                notes.append(f"the model ({human_mb(w_mb)}, {dtype}) is larger than the free graphics memory "
                             f"({human_mb(free)}): its weights are stored in fp8 (half the size)")
    eff_w = w_mb / 2 if weights.startswith("fp8") and dtype in ("BF16", "F16") else w_mb

    # --- ComfyUI memory mode
    vm = settings.get("vram_mode")
    if vm == "auto":
        if cpu_only:
            vm = "cpu"
            notes.append("no usable graphics card: everything runs on the CPU (slow; small sizes are chosen)"
                         if backend == "cpu" else
                         f"no graphics card found although ComfyUI's PyTorch is the {backend} build: everything runs "
                         "on the CPU (slow). ./misa.sh --gpu-check shows why")
        elif unified:
            vm = "normal"
        elif vram and vram < 3500:
            vm = "no"
            notes.append(f"very little graphics memory ({human_mb(vram)}): ComfyUI keeps the weights in RAM")
        elif vram and vram < 6000 and eff_w > free * 0.8:
            vm = "low"
            notes.append("small graphics card: ComfyUI streams the model in parts (lowvram)")
        else:
            vm = "normal"
    flag = {"high": "--highvram", "low": "--lowvram", "no": "--novram", "gpu_only": "--gpu-only", "cpu": "--cpu"}.get(vm)
    if flag:
        launch.append(flag)
    if reserve_gb and not cpu_only:
        launch += ["--reserve-vram", f"{reserve_gb:g}"]

    att = settings.get("attention")
    if att != "auto":
        launch.append({"pytorch": "--use-pytorch-cross-attention", "split": "--use-split-cross-attention",
                       "quad": "--use-quad-cross-attention", "sage": "--use-sage-attention",
                       "flash": "--use-flash-attention"}[att])
    vp = settings.get("vae_precision")
    if vp != "auto":
        launch.append({"fp16": "--fp16-vae", "bf16": "--bf16-vae", "fp32": "--fp32-vae"}[vp])
    prev = settings.get("preview")
    if prev == "auto":
        prev = "none" if cpu_only else "latent2rgb"
    launch += ["--preview-method", "none" if prev == "none" else prev]

    # --- picture size: the family's native size, smaller when memory says so
    cap = fam["res"]
    act_mb_per_mp = fam["act_gb_mp"] * 1024
    if cpu_only:
        cap = min(cap, 512 if fam_name in ("sd15", "sd2") else 768)
    elif not unified:
        # weights that do not fit are streamed by ComfyUI, so at least 40% of the card stays for the picture itself
        left = free - min(eff_w, free * 0.6) if vm in ("normal", "high", "gpu_only") else free * 0.6
        while cap > 512 and (cap * cap / 1e6) * act_mb_per_mp > max(left, 0) + 64:
            cap -= 128
        if cap < fam["res"]:
            notes.append(f"picture size {cap}x{cap} instead of {fam['res']}x{fam['res']}: more would not fit "
                         f"next to the model in graphics memory")
    width = to_num(settings.get("width"), cap, int)
    height = to_num(settings.get("height"), cap, int)
    width, height = _round8(width), _round8(height)
    mp = width * height / 1e6

    # --- tiled VAE decoding: big pictures or a tight card
    vt = settings.get("vae_tiled")
    if vt == "auto":
        decode_mb = mp * (2600 if fam["latent"] == "sd" else 3400)
        tight = not cpu_only and not unified and decode_mb > max(free - eff_w * 0.3, 0)
        vt = "on" if (mp > 2.2 or tight) else "off"
        if vt == "on":
            notes.append("the picture is decoded in tiles (saves graphics memory at the very end)")

    fast = bool((mi or {}).get("fast"))
    steps = to_num(settings.get("steps"), fam["steps"] if not fast or fam_name == "flux_schnell" else
                   (8 if fam_name in ("sdxl", "sd15", "sd2") else min(fam["steps"], 8)), int)
    cfg = to_num(settings.get("cfg"), fam["cfg"] if not fast else (1.5 if fam["neg"] and fam_name in ("sdxl", "sd15", "sd2") else fam["cfg"]))
    sampler = settings.get("sampler") if settings.get("sampler") != "auto" else \
        ("euler_ancestral" if fast and fam_name in ("sdxl", "sd15", "sd2") else fam["sampler"])
    scheduler = settings.get("scheduler") if settings.get("scheduler") != "auto" else \
        ("sgm_uniform" if fast and fam_name in ("sdxl", "sd15", "sd2") else fam["scheduler"])
    if fast and fam_name in ("sdxl", "sd15", "sd2"):
        notes.append("a fast (turbo/lightning/LCM-style) model: few steps and low guidance")

    extra = shlex.split(settings.get("extra_comfy_args") or "") if settings.get("extra_comfy_args") else []
    need = eff_w + (te_mb if vm == "gpu_only" else 0) + mp * act_mb_per_mp
    return {
        "family": fam_name, "backend": backend, "launch": launch + extra, "notes": notes,
        "gen": {"width": width, "height": height, "steps": max(1, steps), "cfg": cfg, "sampler": sampler,
                "scheduler": scheduler, "weights": weights, "vae_tiled": vt == "on", "batch": settings.get("batch"),
                "guidance": fam.get("guidance"), "shift": fam.get("shift")},
        "vram_mode": vm, "need_mb": int(need), "free_mb": int(free), "gpu": (gpu or {}).get("name"),
    }


def plan_summary(plan, mi=None):
    g = plan["gen"]
    fam = FAMILIES.get(plan["family"], {}).get("label", plan["family"])
    lines = [f"Model type:    {fam}" + (f"  ({mi.get('dtype')}, {human_mb(mi.get('weights_mb'))})" if mi and mi.get("weights_mb") else ""),
             f"Engine:        PyTorch {plan['backend']}, memory mode {plan['vram_mode']}"
             + (f", weights {g['weights']}" if g["weights"] != "default" else ""),
             f"Picture:       {g['width']}x{g['height']}, {g['steps']} steps, cfg {g['cfg']:g}"
             + (f", guidance {g['guidance']:g}" if g.get("guidance") else "")
             + f", {g['sampler']}/{g['scheduler']}" + (", tiled decode" if g["vae_tiled"] else ""),
             f"Memory:        about {human_mb(plan['need_mb'])} needed, {human_mb(plan['free_mb'])} free on the card"
             if plan["free_mb"] else "Memory:        CPU / shared memory"]
    if plan["launch"]:
        lines.append("ComfyUI flags: " + " ".join(plan["launch"]))
    return lines


# --------------------------------------------------------------------------
# Network (the ONLY place Misa opens a URL)
# --------------------------------------------------------------------------
def _https(url):
    if urllib.parse.urlparse(url).scheme != "https":
        raise RuntimeError(f"refusing non-https URL: {url[:80]}")
    return url


def http_open(target, timeout, local=False, headers=None):
    """Remote addresses must be https; local=True is for Misa's own ComfyUI on this PC (plain http expected).
    Anything else (file:, ftp:, ...) is refused. Use as a context manager, like urlopen."""
    req = target if isinstance(target, urllib.request.Request) else urllib.request.Request(
        target, headers=dict({"User-Agent": f"Misa/{MISA_VERSION}"}, **(headers or {})))
    url = req.full_url
    if local:
        if urllib.parse.urlparse(url).scheme not in ("http", "https"):
            raise RuntimeError(f"refusing URL: {url[:80]}")
        # never send requests for our own server through a proxy
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)
    _https(url)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and urllib.parse.urlparse(url).hostname == "huggingface.co":
        # gated models (FLUX.1 dev, SD3...) need the token; "unredirected" so it is never sent on to the file CDN
        req.add_unredirected_header("Authorization", "Bearer " + token.strip())
    return urllib.request.urlopen(req, timeout=timeout)  # nosec B310 - scheme checked just above


def fetch_text(url, limit=4_000_000):
    with http_open(url, 30) as r:
        return r.read(limit).decode("utf-8", errors="replace")


class DownloadCut(RuntimeError):
    """The connection broke; the .part file is kept and the next try continues from where it stopped."""


class DownloadBar:
    """Progress of one download: a line that is rewritten in a terminal; in a log, a line at every tenth part."""
    def __init__(self, have, total):
        self.have, self.total, self.start, self.last, self.tenth = have, total, time.monotonic(), 0.0, have * 10 // total if total else 0
        self.tty = sys.stdout.isatty()

    def text(self, done):
        secs = time.monotonic() - self.start
        speed = (done - self.have) / secs if secs > 1 else 0
        out = human_mb(done / 2**20) + (f" of {human_mb(self.total / 2**20)}" if self.total else "")
        if speed:
            out += f", {speed / 2**20:.1f} MiB/s"
            if self.total and done < self.total:
                left = (self.total - done) / speed
                out += f", about {int(left // 60) + 1} min left" if left < 5400 else f", about {left / 3600:.1f} h left"
        return out

    def show(self, done):
        now = time.monotonic()
        if self.tty:
            if now - self.last < .25 and done != self.total:
                return
            self.last = now
            pct = done * 100 // self.total if self.total else 0
            print("\r  " + (f"[{'#' * (pct // 4):<25}] {pct:3d}%  " if self.total else "") + self.text(done) + "\033[K", end="", flush=True)
        elif self.total >= 2**28 and done * 10 // self.total > self.tenth:
            self.tenth = done * 10 // self.total
            print(f"  {self.tenth * 10}%  {self.text(done)}", flush=True)

    def end(self):
        if self.tty and self.last:
            print()


def download(url, dest, digest=None, limit=MAX_DOWNLOAD, ask_unverified=True, quiet=False, progress=None):
    """Download url to dest with a progress bar; verify SHA256 when a 'sha256:<hex>' digest is given.
    A mismatch always aborts; a missing digest asks before keeping the file. A cut download keeps dest.part and
    the next call continues it (HTTP Range) instead of starting again."""
    algo = (digest or "").split(":", 1)[0].lower() if ":" in (digest or "") else "sha256"
    if algo not in ("sha256", "sha512"):
        raise ValueError(f"unknown checksum type {algo}")
    h = hashlib.new(algo)
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.isfile(part) else 0
    try:
        r = http_open(url, 60, headers={"Range": f"bytes={have}-"} if have else None)
    except urllib.error.HTTPError as e:
        if e.code != 416 or not have:
            raise
        r = http_open(url, 60)          # the old part no longer matches the file: start again
        have = 0
    with r:
        length = int(r.headers.get("Content-Length") or 0)
        m = re.match(r"bytes (\d+)-", r.headers.get("Content-Range") or "")
        resumed = have and getattr(r, "status", 200) == 206 and m and int(m.group(1)) == have
        if not resumed:
            have = 0
        total = (have + length) if length else 0
        if total > limit:
            raise RuntimeError(f"download refused: {human_mb(total / 2**20)} is larger than the "
                               f"{human_mb(limit / 2**20)} limit.")
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(dest)) or ".").free
        if length and free < length * 1.2 + 2**30:
            raise RuntimeError(f"not enough free disk space: need about {human_mb(length * 1.2 / 2**20)}, "
                               f"have {human_mb(free / 2**20)}.")
        if resumed and not quiet:
            info(f"Continuing the earlier download from {human_mb(have / 2**20)} ...")
        if resumed:                         # the checksum covers the whole file, so the part that is there counts too
            with open(part, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        done = have
        bar = DownloadBar(have, total) if not quiet else None
        try:
            with open(part, "ab" if resumed else "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    if done + len(chunk) > limit:
                        raise RuntimeError("download refused: larger than announced and above the size limit.")
                    f.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    if progress is not None:
                        progress[dest] = (done, total)
                    if bar:
                        bar.show(done)
            if bar:
                bar.end()
            if total and done < total:
                raise DownloadCut("the download was cut off before the end; run it again to continue.")
            if total and done > total:
                raise RuntimeError("the server sent more data than it announced; the download was discarded.")
        except (DownloadCut, OSError, http.client.HTTPException, KeyboardInterrupt, SystemExit) as e:
            if bar:
                bar.end()
            if isinstance(e, OSError) and getattr(e, "errno", None) == errno.ENOSPC:
                with contextlib.suppress(OSError):
                    os.remove(part)     # a full disk breaks everything else too: give the space back at once
                free = shutil.disk_usage(os.path.dirname(os.path.abspath(dest)) or ".").free
                raise RuntimeError(f"the disk is full ({human_mb(free / 2**20)} free after removing the unfinished "
                                   "file). Free some space (Manual Settings -> Free disk space, or delete models "
                                   "you do not use in menu 5) and try again.") from e
            if done:                    # keep what arrived; the next try continues it
                if isinstance(e, (KeyboardInterrupt, SystemExit, DownloadCut)):
                    raise
                raise DownloadCut(f"the download stopped at {human_mb(done / 2**20)}"
                                  + (f" of {human_mb(total / 2**20)}" if total else "")
                                  + f" ({e}); run it again to continue from there.") from e
            raise
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(part)
            raise
    want = (digest or "").split(":", 1)[-1].lower()
    if want:
        if h.hexdigest() != want:
            os.remove(part)
            raise RuntimeError(f"{algo.upper()} mismatch - download discarded (corrupt or tampered).")
        if not quiet:
            ok(f"{algo.upper()} verified.")
    elif ask_unverified:
        warn("No checksum is published for this file, so it cannot be verified.")
        if not yes("Keep the unverified file anyway?", False):
            os.remove(part)
            raise RuntimeError("download refused: no checksum to verify it against.")
    os.replace(part, dest)
    return h.hexdigest()


def safe_extract(archive, dest):
    """Extract a zip/tar archive, refusing paths, links or devices that would escape the destination."""
    dest = os.path.abspath(dest)
    if archive.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                t = os.path.abspath(os.path.join(dest, n))
                if os.path.commonpath([t, dest]) != dest:
                    raise RuntimeError(f"unsafe path in archive: {n}")
            z.extractall(dest)  # nosec B202 - checked above
        return
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            tp = os.path.abspath(os.path.join(dest, m.name))
            bad = os.path.commonpath([tp, dest]) != dest or m.isdev()
            if m.issym():
                lt = os.path.abspath(os.path.join(os.path.dirname(tp), m.linkname))
                bad = bad or os.path.isabs(m.linkname) or os.path.commonpath([lt, dest]) != dest
            elif m.islnk():
                lt = os.path.abspath(os.path.join(dest, m.linkname))
                bad = bad or os.path.commonpath([lt, dest]) != dest
            if bad:
                raise RuntimeError(f"unsafe path in archive: {m.name}")
        if hasattr(tarfile, "data_filter"):
            t.extractall(dest, filter="data")  # nosec B202 - checked above, plus Python's own filter
        else:
            t.extractall(dest)  # nosec B202 - members checked above


def git_cmd(*args, cwd=None, timeout=600):
    """Run git without ever asking for a password (a private or wrong URL fails instead of hanging)."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="true")
    # a folder moved on a USB drive to another PC belongs to another user id there: git would call it "dubious
    # ownership" and refuse. Misa's own folders are trusted for this one command (command-line config, nothing saved).
    safe = ["-c", f"safe.directory={os.path.abspath(cwd)}"] if cwd else []
    return subprocess.run(["git"] + safe + list(args), cwd=cwd, capture_output=True, text=True, timeout=timeout,
                          env=env, errors="replace")


def _semver(tag):
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", tag.strip())
    return tuple(int(x) for x in m.groups()) if m else None


def latest_comfy_release():
    """(tag, commit) of the newest ComfyUI release (vX.Y.Z), read with `git ls-remote` (no GitHub API, no rate
    limit). The commit pins the update: what is installed must be exactly this commit."""
    r = git_cmd("ls-remote", "--tags", COMFY_GIT, timeout=60)
    if r.returncode != 0:
        raise RuntimeError("cannot reach GitHub to look for ComfyUI updates" +
                           (": " + r.stderr.strip().splitlines()[-1][:160] if r.stderr.strip() else ""))
    sha = {}
    for ln in r.stdout.splitlines():
        if "\trefs/tags/" not in ln:
            continue
        h, ref = ln.split("\t", 1)
        name = ref.rsplit("/", 1)[-1]
        if name.endswith("^{}"):                 # an annotated tag: the line with ^{} names the commit itself
            sha[name[:-3]] = h
        else:
            sha.setdefault(name, h)
    good = sorted((t for t in sha if _semver(t)), key=_semver)
    if not good:
        raise RuntimeError("no ComfyUI release tags found")
    return good[-1], sha[good[-1]]


def latest_comfy_tag():
    return latest_comfy_release()[0]


# --------------------------------------------------------------------------
# Engine: ComfyUI + its own Python + PyTorch
# --------------------------------------------------------------------------
TORCH_INDEXES = {   # newest first; the first one pip accepts is used
    # cu130 is PyTorch's stable CUDA build (also what plain PyPI ships on Linux), so PyPI is the fallback when
    # download.pytorch.org is blocked
    "cuda": ["https://download.pytorch.org/whl/cu130", None],
    # PyTorch 2.15 ships ROCm 10.0 and 7.14 wheels (built on AMD's TheRock; the ROCm libraries come as a pip
    # dependency, so only the amdgpu kernel driver is needed from the system). Older indexes stay as a last resort
    # (they serve older PyTorch releases). Checked 2026-12-06 against the 2.15 release notes.
    "rocm": ["https://download.pytorch.org/whl/rocm10.0", "https://download.pytorch.org/whl/rocm7.14",
             "https://download.pytorch.org/whl/rocm7.2", "https://download.pytorch.org/whl/rocm6.4"],
    "xpu": ["https://download.pytorch.org/whl/xpu"],
    "cpu": ["https://download.pytorch.org/whl/cpu", None],     # PyPI's build is bigger but runs on the CPU too
    "mps": [None],          # macOS: the normal PyPI wheels include Metal (MPS)
}


# CUDA 13 builds need a driver for CUDA 13 (>= 580) and a Turing or newer card; PyTorch 2.14 is the last release with
# CUDA 12.6 wheels, which still run on Maxwell/Pascal/Volta and on any driver for CUDA 12.x (minor-version compatibility)
TORCH_LEGACY_CUDA = ("https://download.pytorch.org/whl/cu126", "torch<2.15")


def _cc(gpu):
    m = re.fullmatch(r"(\d+)\.(\d+)", str((gpu or {}).get("compute_cap") or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def torch_choice(backend, gpu=None, drv=None):
    """(index list, torch requirement, why) for this card and driver. Pure: unit-tested over a hardware matrix."""
    if backend != "cuda":
        return None, "torch", ""
    cc = _cc(gpu)
    dcuda = _ver_tuple((drv or {}).get("driver_cuda")) if (drv or {}).get("driver_cuda") else None
    if cc and cc < (7, 5):
        return [TORCH_LEGACY_CUDA[0]], TORCH_LEGACY_CUDA[1], (
            f"this card (compute {cc[0]}.{cc[1]}) is older than the newest PyTorch supports: PyTorch 2.14 with CUDA 12.6")
    if dcuda and dcuda < (12, 0):
        return None, "torch", (f"the NVIDIA driver only runs CUDA {drv.get('driver_cuda')}; PyTorch needs at least "
                               "CUDA 12 (driver 525 or newer). Update the driver, then Manual Settings -> Repair engine")
    if dcuda and dcuda < (13, 0):
        if cc and cc >= (10, 0):
            return None, "torch", (f"an RTX 50-series / Blackwell card needs a driver for CUDA 13 (580 or newer); this "
                                   f"one runs CUDA {drv.get('driver_cuda')}. Update the driver, then Repair engine")
        return [TORCH_LEGACY_CUDA[0]], TORCH_LEGACY_CUDA[1], (
            f"the NVIDIA driver runs CUDA up to {drv.get('driver_cuda')}: PyTorch 2.14 with CUDA 12.6 "
            "(a driver update to 580+ allows the newest PyTorch)")
    return None, "torch", ""


def torch_indexes(backend, channel="stable"):
    over = os.environ.get("MISA_TORCH_INDEX")
    if over:
        return [None if over == "pypi" else over]
    idx = TORCH_INDEXES.get(backend, TORCH_INDEXES["cpu"])
    if channel == "nightly":
        return [u.replace("/whl/", "/whl/nightly/") if u else None for u in idx[:1]]
    return idx


def _py_in(prefix):
    for rel in (("bin", "python3"), ("bin", "python"), ("python.exe",), ("Scripts", "python.exe")):
        p = os.path.join(prefix, *rel)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def engine_python():
    """The Python that runs ComfyUI: Misa's portable one (packages installed into it) or the venv."""
    return _py_in(PATHS.py_portable) or _py_in(PATHS.venv)


def py_version(py, patient=False):
    """(major, minor, micro) of a Python, or None when it does not start. patient=True tries twice with a long wait
    (a cold drive or a virus scanner can make the first start slow) before calling it broken."""
    for wait in ((30, 120) if patient else (30,)):
        out = run_quiet([py, "-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])"], timeout=wait).strip()
        m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", out.splitlines()[-1] if out else "")
        if m:
            return tuple(int(x) for x in m.groups())
    return None


def system_python():
    """A system Python ComfyUI can use (3.10 or newer, with venv + ensurepip), or None."""
    cands = []
    for name in ("python3.12", "python3.13", "python3.11", "python3.14", "python3.10", "python3"):
        p = shutil.which(name)
        if p and os.path.realpath(p) not in [os.path.realpath(x) for x in cands]:
            cands.append(p)
    for p in cands:
        v = py_version(p)
        if v and v >= MIN_ENGINE_PY:
            if "ok" in run_quiet([p, "-c", "import venv, ensurepip; print('ok')"], timeout=30):
                return p
    return None


def portable_triple():
    m = platform.machine().lower()
    arch = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}.get(m)
    if not arch:
        return None
    if IS_MAC:
        return f"{arch}-apple-darwin"
    if sys.platform.startswith("linux"):
        return f"{arch}-unknown-linux-gnu"
    return None


def install_portable_python():
    """Fetch python-build-standalone (relocatable CPython) into runtime/python, SHA256-verified from the
    release's SHA256SUMS file. Returns the python path."""
    triple = portable_triple()
    if not triple:
        raise RuntimeError("no portable Python is published for this system")
    base = f"https://github.com/{PY_STANDALONE_REPO}/releases/latest/download/"
    sums = fetch_text(base + "SHA256SUMS")
    pat = re.compile(r"^([0-9a-f]{64})\s+(cpython-" + re.escape(ENGINE_PY) + r"\.\d+\+\d+-" + re.escape(triple)
                     + r"-install_only\.tar\.gz)$", re.M)
    found = pat.findall(sums)
    if not found:
        raise RuntimeError("the portable Python release has no build for " + triple)
    digest, name = sorted(found, key=lambda x: int(re.search(r"3\.\d+\.(\d+)", x[1]).group(1)))[-1]
    tmp = tempfile.mkdtemp(prefix="misa-py-", dir=PATHS.bin)
    try:
        arch = os.path.join(tmp, name)
        info(f"Downloading portable Python ({name.split('-install')[0]})...")
        download(base + name, arch, "sha256:" + digest)
        safe_extract(arch, tmp)
        src = os.path.join(tmp, "python")
        if not _py_in(src):
            raise RuntimeError("the portable Python archive did not contain python/bin/python3")
        os.makedirs(PATHS.runtime, exist_ok=True)
        if os.path.exists(PATHS.py_portable):
            shutil.rmtree(PATHS.py_portable)
        os.replace(src, PATHS.py_portable)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    py = _py_in(PATHS.py_portable)
    ok(f"Portable Python {'.'.join(map(str, py_version(py) or ()))} installed in runtime/python.")
    return py


def ensure_engine_python(settings):
    """Make sure a Python for ComfyUI exists; returns its path. Picks portable or system per the setting."""
    py = engine_python()
    if py and py_version(py, patient=True):
        for old in glob.glob(PATHS.py_portable + ".broken-*"):       # a working Python again: old copies can go
            shutil.rmtree(old, ignore_errors=True)
        return py
    if py:
        warn("The Python environment for ComfyUI does not start on this PC (it was made on another system).")
        if _py_in(PATHS.venv) == py:
            shutil.rmtree(PATHS.venv, ignore_errors=True)
        elif _py_in(PATHS.py_portable) == py:
            try:
                os.replace(PATHS.py_portable, f"{PATHS.py_portable}.broken-{time.strftime('%Y%m%d-%H%M%S')}")
            except OSError as e:
                raise RuntimeError(f"cannot move the broken runtime/python aside ({e.strerror or e}); "
                                   "delete runtime/python by hand and start Misa again") from None
    choice = settings.get("python")
    sysp = system_python() if choice != "portable" else None
    if choice == "system" and not sysp:
        raise RuntimeError("no suitable system Python (3.10+ with venv) was found; set Python to 'auto' or 'portable'")
    if sysp and choice in ("auto", "system"):
        info(f"Creating a Python environment for ComfyUI from {sysp} ...")
        r = subprocess.run([sysp, "-m", "venv", PATHS.venv], capture_output=True, text=True, errors="replace")
        if r.returncode != 0 or not _py_in(PATHS.venv):
            raise RuntimeError("could not create the Python environment: " + (r.stderr.strip()[-300:] or "unknown error"))
        return _py_in(PATHS.venv)
    return install_portable_python()


def engine_env(settings=None, hw=None):
    """Environment for the ComfyUI process and for pip: offline-first, no telemetry, own caches."""
    env = os.environ.copy()
    for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(k, None)
    env.update({"PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "DO_NOT_TRACK": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1", "COMFYUI_DISABLE_PRODUCT_TIPS": "1",
                "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_CACHE_DIR": PATHS.pip_cache,
                "HF_HOME": os.path.join(PATHS.data, "hf-home"), "TORCH_HOME": os.path.join(PATHS.data, "torch-home")})
    if settings is None or settings.get("offline"):
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    if hw:
        g = pick_gpu(hw) or {}
        ov = hsa_override(g)
        if ov and "HSA_OVERRIDE_GFX_VERSION" not in env:
            env["HSA_OVERRIDE_GFX_VERSION"] = ov
    return env


def _log_line(text):
    with contextlib.suppress(OSError):
        os.makedirs(PATHS.logs, exist_ok=True)
        with open(PATHS.install_log, "a", encoding="utf-8") as f:
            f.write(text if text.endswith("\n") else text + "\n")


def run_logged(cmd, env=None, cwd=None, timeout=7200, label=""):
    """Run a long command (pip, git), keep its whole output in logs/install.log and show one live status line."""
    _log_line(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {label}: {' '.join(shlex.quote(str(x)) for x in cmd)}")
    tail_ = []
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=cwd, text=True,
                             errors="replace", bufsize=1, start_new_session=not IS_WIN)
    except OSError as e:
        _log_line(f"could not start: {e}")
        return 127, str(e)

    def kill_all():
        # the whole process group: git-remote-https under git, build steps under pip keep the pipe open otherwise
        try:
            os.killpg(p.pid, signal.SIGKILL) if not IS_WIN else p.kill()
        except OSError:
            with contextlib.suppress(OSError):
                p.kill()
    tty = sys.stdout.isatty()
    watchdog = threading.Timer(timeout, kill_all)    # a command that hangs without printing anything is stopped too
    watchdog.daemon = True
    watchdog.start()
    try:
        with p.stdout:
            for line in p.stdout:
                _log_line(line.rstrip("\n"))
                tail_ = (tail_ + [line.rstrip()])[-40:]
                if tty and line.strip():
                    print("\r  " + c(clean_text(line.strip())[:max(20, shutil.get_terminal_size((100, 20)).columns - 4)],
                                     "dim") + "\033[K", end="", flush=True)
        rc = p.wait()
    except (KeyboardInterrupt, SystemExit):
        kill_all()                  # its own session does not get the terminal's Ctrl+C, so stop it here
        raise
    finally:
        watchdog.cancel()
    if tty:
        print("\r\033[K", end="")
    _log_line(f"=== exit {rc}")
    return rc, "\n".join(tail_)


def log_gist(tail, keep=4):
    """The lines of a pip/git log that say what went wrong (ERROR/fatal), not the pages of retries before them.
    The whole output stays in logs/install.log."""
    lines = [ln.strip() for ln in (tail or "").splitlines() if ln.strip()]
    errs = [ln for ln in lines if re.match(r"(ERROR|error|fatal|FATAL)\b", ln)]
    pick = errs or [ln for ln in lines if not ln.startswith(("WARNING", "Retrying", "  "))] or lines
    net = next((ln for ln in lines if any(h in ln.lower() for h in NET_FAIL_HINTS)), None)
    out = [net[-240:]] if net and net not in pick else []     # keeps the "you are offline" advice possible
    for ln in pick:
        if ln not in out:
            out.append(ln[:240])
    return "\n".join("    " + ln for ln in out[-keep:]) + "\n    (the whole output is in logs/install.log)"


def pip_install(py, args, settings=None, label="pip"):
    cmd = [py, "-m", "pip", "install", "--disable-pip-version-check", "--cache-dir", PATHS.pip_cache] + args
    return run_logged(cmd, env=engine_env(settings), label=label)


TORCH_PROBE = r"""
import json, sys
out = {"python": "%d.%d.%d" % sys.version_info[:3]}
try:
    import torch
    out["torch"] = torch.__version__
    out["hip"] = getattr(torch.version, "hip", None)
    out["cuda"] = getattr(torch.version, "cuda", None)
    if out["hip"]:
        try:
            out["arch_list"] = list(torch.cuda.get_arch_list())    # the gfx targets this ROCm build has code for
        except Exception:
            pass
    devs = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            devs.append({"type": "cuda", "name": p.name, "vram_total": total, "vram_free": free,
                         "cc": "%d.%d" % (p.major, p.minor), "arch": getattr(p, "gcnArchName", "")})
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        for i in range(torch.xpu.device_count()):
            p = torch.xpu.get_device_properties(i)
            devs.append({"type": "xpu", "name": p.name, "vram_total": p.total_memory, "vram_free": p.total_memory})
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        devs.append({"type": "mps", "name": "Apple GPU", "vram_total": 0, "vram_free": 0})
    out["devices"] = devs
    for mod in ("xformers", "sageattention", "flash_attn"):
        try:
            __import__(mod)
            out.setdefault("extras", []).append(mod)
        except Exception:
            pass
except Exception as e:
    out["error"] = "%s: %s" % (type(e).__name__, e)
print("MISA_PROBE " + json.dumps(out))
"""


def probe_torch(py, settings=None, hw=None):
    """Ask the engine's PyTorch what it sees. Returns a dict (with 'error' when PyTorch is missing or broken)."""
    out = run_quiet([py, "-I", "-c", TORCH_PROBE], timeout=180, env=engine_env(settings, hw))
    m = re.search(r"^MISA_PROBE (\{.*\})$", out, re.M)
    if not m:
        return {"error": (out.strip().splitlines() or ["no answer"])[-1][:300]}
    try:
        return json.loads(m.group(1))
    except ValueError:
        return {"error": "unreadable probe answer"}


def comfy_version():
    m = re.search(r'__version__\s*=\s*"([^"]+)"', read_small(os.path.join(PATHS.comfy, "comfyui_version.py")))
    return m.group(1) if m else None


def comfy_at_least(version, have=None):
    """True when the installed ComfyUI (or `have`) is this version or newer ('0.48.0'). Unknown counts as no."""
    have = comfy_version() if have is None else have
    a, b = _semver("v" + str(have or "").lstrip("v")), _semver("v" + str(version).lstrip("v"))
    return bool(a and b) and a >= b


def background_removal_problem(have=None):
    """None when this ComfyUI has native background removal (BiRefNet), else what to do in plain words."""
    if comfy_at_least(MIN_COMFY_BIREFNET, have):
        return None
    return (f"background removal (BiRefNet) needs ComfyUI {MIN_COMFY_BIREFNET} or newer; this one is "
            f"{have or comfy_version() or 'unknown'}. Menu 7 (Update) moves ComfyUI to the newest release.")


def engine_installed():
    """ComfyUI and its Python are there and the first install finished (a cut install is not 'installed')."""
    return (os.path.isfile(os.path.join(PATHS.comfy, "main.py")) and bool(engine_python())
            and not os.path.exists(PATHS.install_mark))


def engine_help(settings=None):
    """Which options this ComfyUI understands (read from its own argument table, no Python start needed)."""
    if RT.engine_help is None:
        RT.engine_help = read_small(os.path.join(PATHS.comfy, "comfy", "cli_args.py"))
    return RT.engine_help


def comfy_has_flag(flag):
    return ('"%s"' % flag) in engine_help() or ("'%s'" % flag) in engine_help()


def _expected_torch_kind(backend):
    return {"cuda": "cuda", "rocm": "hip", "xpu": "xpu", "mps": "mps", "cpu": "cpu"}.get(backend, "cpu")


def torch_matches(probe, backend):
    """True when the installed PyTorch is the build for this backend (a CUDA build on an AMD card is not)."""
    if not probe or probe.get("error") or not probe.get("torch"):
        return False
    kind = _expected_torch_kind(backend)
    if kind == "hip":
        return bool(probe.get("hip"))
    if kind == "cuda":
        return bool(probe.get("cuda")) and not probe.get("hip")
    if kind == "xpu":
        return "xpu" in str(probe.get("torch"))
    if kind == "cpu":
        return True
    return True


def install_torch(py, backend, settings, hw=None):
    """Install the PyTorch build for this backend (and, on NVIDIA, for this card and driver), newest index first."""
    last = ""
    idxs, req = torch_indexes(backend, settings.get("torch_channel")), "torch"
    if hw and not os.environ.get("MISA_TORCH_INDEX"):
        chosen, req, why = torch_choice(backend, pick_gpu(hw), driver_info(hw))
        if why and not chosen:
            warn("PyTorch would not be able to use this card: " + why + ".")
        elif why:
            info("PyTorch choice: " + why + ".")
        idxs = chosen or idxs
    target = rocm_device_target(backend, hw)
    for idx in idxs:
        if target and idx and "/rocm" in idx and req == "torch" and settings.get("torch_channel") != "nightly":
            if install_torch_one_card(py, idx, target, settings):
                return True
        args = ["--upgrade", req, "torchvision", "torchaudio"]
        if settings.get("torch_channel") == "nightly":
            args.insert(0, "--pre")
        if idx:
            args += ["--index-url", idx] if backend != "cuda" else ["--extra-index-url", idx]
        if last and not idx:
            info("PyTorch's own download server did not work; trying the standard Python package index (PyPI).")
        info(f"Installing PyTorch for {backend}" + (f" from {idx.rsplit('/', 1)[-1]}" if idx else " from PyPI") +
             " (a large download the first time; kept in bin/pip-cache) ...")
        rc, tail_ = pip_install(py, args, settings, label=f"torch {backend}")
        if rc == 0:
            return True
        last = tail_
    raise RuntimeError("PyTorch could not be installed:\n" + log_gist(last))


def rocm_device_target(backend, hw):
    """The gfx target of the AMD card PyTorch will run on (e.g. 'gfx1100'), or None."""
    if backend != "rocm" or not hw:
        return None
    g = pick_gpu(hw) or {}
    gfx = str(g.get("gfx") or "")
    return gfx if g.get("vendor") == "amd" and re.fullmatch(r"gfx[0-9a-f]{3,4}", gfx) else None


TORCH_DEPS_PROBE = r"""
import importlib.metadata as m, json, re
out = []
for d in ("torch", "torchvision", "torchaudio"):
    for r in m.requires(d) or []:
        if "extra ==" in r.replace("'", '"').replace("extra==", "extra =="):
            continue
        if re.match(r"\s*(torch|torchvision|torchaudio)\b", r):
            continue
        out.append(r)
print("MISA_DEPS " + json.dumps(out))
"""


ROCM_META_FIX = r"""
import importlib.metadata as m, json, os, re
out = {"fixed": [], "why": ""}
def have(name):
    try:
        m.distribution(name)
        return True
    except m.PackageNotFoundError:
        return False
try:
    rocm = m.distribution("rocm")
except m.PackageNotFoundError:
    rocm = None
devs = sorted({(d.metadata["Name"] or "").lower().replace("_", "-") for d in m.distributions()
               if (d.metadata["Name"] or "").lower().replace("_", "-").startswith("rocm-sdk-device-")})
if rocm is None:
    out["why"] = "no rocm package"
else:
    need = [r.split(";")[0].split("==")[0].strip() for r in (rocm.requires or [])
            if re.search(r"extra\s*==\s*['\"]device-all['\"]", r)]
    missing = [n for n in need if not have(n)]
    if not missing:
        out["why"] = "device-all complete"
    elif len(devs) != 1:
        out["why"] = "devices installed: %s" % devs
    else:
        target = devs[0][len("rocm-sdk-device-"):]
        for name in ("torch", "torchvision", "torchaudio"):
            try:
                d = m.distribution(name)
            except m.PackageNotFoundError:
                continue
            path = getattr(d, "_path", None)
            meta = os.path.join(str(path), "METADATA") if path else ""
            if not meta or not os.path.isfile(meta):
                continue
            with open(meta, encoding="utf-8") as f:
                text = f.read()
            new = re.sub(r"(?im)^(Requires-Dist:\s*rocm\[[^\]]*?)\bdevice-all\b", r"\g<1>device-" + target, text)
            if new != text:
                if not os.path.isfile(meta + ".misa-orig"):
                    with open(meta + ".misa-orig", "w", encoding="utf-8") as f:
                        f.write(text)
                with open(meta, "w", encoding="utf-8") as f:
                    f.write(new)
                out["fixed"].append(name)
        out["target"] = target
print("MISA_ROCMMETA " + json.dumps(out))
"""


def fix_rocm_metadata(py, settings):
    """After a one-card ROCm install, PyTorch's own metadata still asks for rocm[device-all] (every AMD card's
    libraries, served only by AMD's index). Any later pip run from PyPI (ComfyUI's or a node's requirements) then
    cannot satisfy it and fails with a misleading ResolutionImpossible. Point that line at the card's library set
    that is installed (only when exactly one is installed and device-all is incomplete). Returns what was fixed."""
    out = run_quiet([py, "-I", "-c", ROCM_META_FIX], timeout=120, env=engine_env(settings))
    mm = re.search(r"^MISA_ROCMMETA (\{.*\})\s*$", out, re.M)
    try:
        res = json.loads(mm.group(1)) if mm else {}
    except ValueError:
        res = {}
    if res.get("fixed"):
        _log_line(f"ROCm metadata: {', '.join(res['fixed'])} now ask for rocm[device-{res.get('target')}]")
    return res


def install_torch_one_card(py, idx, target, settings):
    """ROCm 10 PyTorch with the GPU libraries of this card only. PyTorch's torch requires rocm[device-all], which
    downloads the libraries of every AMD generation (about 6 GB; this card needs about 0.2 GB). So: torch,
    torchvision and torchaudio without dependencies, then their own dependency list with device-all replaced by
    this card's target. False (and the caller does the normal full install) when anything does not fit."""
    info(f"Installing PyTorch for rocm from {idx.rsplit('/', 1)[-1]}, with the GPU libraries for {target} only ...")
    rc, _ = pip_install(py, ["--upgrade", "--no-deps", "torch", "torchvision", "torchaudio", "--index-url", idx],
                        settings, label="torch rocm (no deps)")
    if rc != 0:
        return False
    out = run_quiet([py, "-c", TORCH_DEPS_PROBE], timeout=120, env=engine_env(settings))
    m = re.search(r"^MISA_DEPS (\[.*\])\s*$", out, re.M)
    deps = json.loads(m.group(1)) if m else []
    rocm = [d for d in deps if re.match(r"rocm\[[^\]]*\bdevice-all\b", d)]
    if len(rocm) != 1:
        dbg(f"one-card ROCm install: no rocm[device-all] requirement found in {deps}")
        return False
    deps[deps.index(rocm[0])] = re.sub(r"\bdevice-all\b", "device-" + target, rocm[0])
    rc, _ = pip_install(py, deps + ["--index-url", idx], settings, label=f"torch rocm deps ({target})")
    if rc != 0:
        warn(f"PyTorch's ROCm libraries for {target} alone did not install; installing the full set instead.")
        return False
    fix_rocm_metadata(py, settings)
    return True


def fetch_comfy_tag(tag, expect=None):
    """Fetch a release tag into the existing ComfyUI clone (nothing changes in the working files yet).
    Returns (commit, commit_time). Refuses when the tag points to another commit than ls-remote announced."""
    r = git_cmd("fetch", "--depth", "1", "origin", "tag", tag, "--no-tags", cwd=PATHS.comfy)
    if r.returncode != 0:
        raise RuntimeError("git fetch failed: " + (r.stderr.strip().splitlines() or ["?"])[-1][:200])
    got = git_cmd("rev-parse", f"{tag}^{{commit}}", cwd=PATHS.comfy).stdout.strip()
    if expect and got != expect:
        raise RuntimeError(f"ComfyUI {tag} changed between the check and the download ({expect[:10]} -> {got[:10]}); "
                           "not installed. Try again later.")
    when = git_cmd("log", "-1", "--format=%ct", got, cwd=PATHS.comfy).stdout.strip()
    return got, int(when) if is_uint(when) else 0


def checkout_comfy(tag, expect=None):
    """Get ComfyUI at a release tag: a fresh shallow clone, or a fetch + checkout in the existing one
    (custom_nodes/ and other untracked files stay). `expect` pins the commit. Returns the commit that was checked
    out before (or None)."""
    if not shutil.which("git"):
        raise RuntimeError("git is needed to download ComfyUI (CachyOS/Arch: sudo pacman -S git; Debian/Ubuntu: sudo apt install git)")
    if os.path.isdir(os.path.join(PATHS.comfy, ".git")):
        clear_stale_git_lock(PATHS.comfy)
        prev = git_cmd("rev-parse", "HEAD", cwd=PATHS.comfy).stdout.strip() or None
        fetch_comfy_tag(tag, expect)
        r = git_cmd("checkout", "-q", "--force", tag, cwd=PATHS.comfy)
        if r.returncode != 0:
            raise RuntimeError("git checkout failed: " + (r.stderr.strip().splitlines() or ["?"])[-1][:200])
        return prev
    if os.path.exists(PATHS.comfy) and os.listdir(PATHS.comfy):
        if os.path.isfile(os.path.join(PATHS.comfy, "main.py")):
            raise RuntimeError("bin/ComfyUI is a ComfyUI copy without git; Misa cannot update it in place. "
                               "Move it away (keep custom_nodes/) and run the update again.")
        raise RuntimeError("bin/ComfyUI exists but is not a ComfyUI folder; move it away first")
    tmp = PATHS.comfy + ".new"
    shutil.rmtree(tmp, ignore_errors=True)
    rc, tail_ = run_logged(["git", "-c", "advice.detachedHead=false", "clone", "--depth", "1", "--branch", tag,
                            COMFY_GIT, tmp], env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), label="git clone")
    if rc != 0:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError("downloading ComfyUI failed:\n" + log_gist(tail_))
    got = git_cmd("rev-parse", "HEAD", cwd=tmp).stdout.strip()
    if expect and got != expect:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"ComfyUI {tag} is not the commit that was announced ({expect[:10]} vs {got[:10]}); not installed.")
    if os.path.isdir(PATHS.comfy):
        os.rmdir(PATHS.comfy)
    os.replace(tmp, PATHS.comfy)
    return None


def pip_freeze(py, settings=None):
    out = subprocess.run([py, "-m", "pip", "freeze", "--exclude-editable"], capture_output=True, text=True,
                         env=engine_env(settings), errors="replace", timeout=300)
    return out.stdout if out.returncode == 0 else ""


TORCH_PACKAGES = ("torch", "torchvision", "torchaudio")


def torch_constraints(py, settings):
    """A pip constraints file that holds PyTorch at the build installed for this card, so a requirements.txt
    (ComfyUI's or a custom node's) can never swap it for a different build (e.g. a CUDA build on an AMD card)."""
    freeze = pip_freeze(py, settings)
    if re.search(r"(?im)^rocm-sdk-device-", freeze):
        fix_rocm_metadata(py, settings)     # older one-card installs (before 0.1.1) still carry device-all
    pins = [ln.strip() for ln in freeze.splitlines()
            if ln.split("==")[0].strip().lower() in TORCH_PACKAGES and "==" in ln]
    if not pins:
        return []
    path = os.path.join(PATHS.data, "torch-constraints.txt")
    os.makedirs(PATHS.data, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(pins) + "\n")
    return ["-c", path]


def install_requirements(py, settings):
    req = os.path.join(PATHS.comfy, "requirements.txt")
    info("Installing ComfyUI's Python packages ...")
    rc, tail_ = pip_install(py, ["-r", req] + torch_constraints(py, settings), settings, label="requirements")
    if rc != 0:
        if re.search(r"\btorch(vision|audio)?\b.*(conflict|Cannot install|ResolutionImpossible)|"
                     r"(conflict|ResolutionImpossible).*\btorch", tail_, re.I | re.S):
            # Misa keeps the PyTorch built for the card; this ComfyUI asks for another one
            raise RuntimeError("this ComfyUI needs a newer PyTorch than the one installed for your card. Use menu 7 -> "
                               "'ComfyUI and PyTorch' (it installs the matching PyTorch build first).\n" + log_gist(tail_))
        raise RuntimeError("ComfyUI's packages could not be installed:\n" + log_gist(tail_))
    if settings.get("manager") and os.path.isfile(os.path.join(PATHS.comfy, "manager_requirements.txt")):
        pip_install(py, ["-r", os.path.join(PATHS.comfy, "manager_requirements.txt")], settings, label="manager")


def node_requirements(py, settings):
    """Install requirements.txt of each enabled custom node (the owner put them there; ComfyUI needs them)."""
    if not os.path.isdir(PATHS.custom_nodes):
        return
    reqs = [(d, os.path.join(PATHS.custom_nodes, d, "requirements.txt")) for d in sorted(os.listdir(PATHS.custom_nodes))]
    reqs = [(d, r) for d, r in reqs if os.path.isfile(r)]
    cons = torch_constraints(py, settings) if reqs else []
    for d, req in reqs:
        info(f"Packages for custom node {d} ...")
        rc, tail_ = pip_install(py, ["-r", req] + cons, settings, label=f"node {d}")
        if rc != 0:
            torch_clash = re.search(r"\btorch(vision|audio)?\b.*(conflict|Cannot install|ResolutionImpossible)|"
                                    r"(conflict|ResolutionImpossible).*\btorch", tail_, re.I | re.S)
            warn(f"The packages of custom node {d} did not install"
                 + (": it asks for a different PyTorch than the one built for your card, which Misa keeps. The node "
                    "may not work; switch it off in menu 8 -> Custom nodes if ComfyUI complains." if torch_clash else
                    " (see logs/install.log)."))


def record_engine(settings, hw, py, tag=None, probe=None):
    st = load_state()
    eng = st.setdefault("engine", {})
    if tag:
        eng["tag"] = tag
    eng["version"] = comfy_version()
    eng["python"] = rel_to_root(py)
    eng["installed"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if probe:
        st["torch"] = {k: probe.get(k) for k in ("torch", "hip", "cuda", "python", "extras", "arch_list")}
        st["torch"]["backend"] = effective_backend(settings, hw)
    save_state(st)
    if probe and probe.get("devices") is not None:
        hwc = load_hw_cache()
        hwc["engine_devices"] = {"devices": probe["devices"], "torch": probe.get("torch")}
        save_json(PATHS.hw_f, hwc)
        hw["engine_devices"] = hwc["engine_devices"]


# rough room a first install needs (ComfyUI + Python + PyTorch wheel, its unpacked copy and the pip cache)
INSTALL_NEED_GB = {"cuda": 12, "rocm": 25, "cpu": 4, "mps": 4, "xpu": 12}


def install_preflight(backend):
    """Problems that would only show up halfway through a long install: no room, or a drive that cannot run programs."""
    root = PATHS.root
    if os.name == "posix" and hasattr(os, "ST_NOEXEC"):
        with contextlib.suppress(OSError):
            if os.statvfs(root).f_flag & os.ST_NOEXEC:
                raise RuntimeError(f"the drive holding {root} is mounted 'noexec', so the engine's Python cannot run "
                                   "there. Move the Misa folder to your home folder (or remount without noexec).")
    if engine_installed():
        return
    need = INSTALL_NEED_GB.get(backend, 12) * 2**30
    with contextlib.suppress(OSError):
        free = shutil.disk_usage(root).free
        if free < need:
            raise RuntimeError(f"not enough free disk space for the engine: about {human_mb(need / 2**20)} needed "
                               f"({backend} PyTorch), {human_mb(free / 2**20)} free on {root}'s drive.")


def install_engine(settings, hw, tag=None):
    """First install (or repair): ComfyUI at the newest release, a Python for it, the right PyTorch, packages,
    then a real start test. Returns True on success."""
    backend = effective_backend(settings, hw)
    try:
        install_preflight(backend)
        if not engine_installed():
            os.makedirs(PATHS.bin, exist_ok=True)
            with open(PATHS.install_mark, "w", encoding="utf-8") as f:      # removed only when the install finishes
                f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        sha = None
        if not tag:
            tag, sha = latest_comfy_release()
        if not os.path.isfile(os.path.join(PATHS.comfy, "main.py")):
            info(f"Downloading ComfyUI {tag} ...")
            checkout_comfy(tag, sha)
        restore_kept_nodes()
        RT.engine_help = None
        py = ensure_engine_python(settings)
        probe = probe_torch(py, settings, hw)
        if not torch_matches(probe, backend):
            install_torch(py, backend, settings, hw)
            probe = probe_torch(py, settings, hw)
            if probe.get("error"):
                raise RuntimeError("PyTorch was installed but does not start: " + probe["error"])
        install_requirements(py, settings)
        node_requirements(py, settings)
        record_engine(settings, hw, py, tag, probe)
        with contextlib.suppress(FileNotFoundError):
            os.remove(PATHS.install_mark)
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        err(str(e))
        dbg("install_engine", e)
        print("  " + install_failure_advice(str(e)))
        return False
    _report_devices(probe, backend)
    ok(f"ComfyUI {comfy_version() or tag} is installed.")
    return True


NET_FAIL_HINTS = ("connection refused", "could not resolve", "unable to access", "failed to connect", "name resolution",
                  "network is unreachable", "timed out", "connection reset", "connection broken", "no route to host",
                  "cannot reach", "proxy", "ssl", "temporary failure", "max retries exceeded")


def install_failure_advice(msg):
    """What to do after a failed install, in one line: an internet problem gets 'run again when online'."""
    if "no space left" in msg.lower() or "disk is full" in msg.lower():
        return ("The disk is full. Free some space (at least 15 GB for the first install), then run ./misa.sh again; "
                "the install continues where it stopped.")
    if any(h in msg.lower() for h in NET_FAIL_HINTS):
        return ("The internet connection failed (or a proxy/firewall blocks GitHub or PyPI). Nothing is lost: run "
                "./misa.sh again when you are online and the install continues where it stopped.")
    return ("Run ./misa.sh --yes 7 again (it continues where it stopped). If it fails the same way, send "
            "logs/install.log (see docs/TROUBLESHOOTING.md).")


def restore_kept_nodes():
    """Custom nodes that --uninstall moved to custom_nodes-kept/ go back on the next install (their packages are
    installed by node_requirements right after, with the same PyTorch protection as any other node)."""
    kept = os.path.join(PATHS.root, "custom_nodes-kept")
    if not os.path.isdir(kept) or not os.path.isdir(PATHS.custom_nodes):
        return
    back = []
    for n in sorted(os.listdir(kept)):
        target = os.path.join(PATHS.custom_nodes, n)
        if not os.path.exists(target):
            with contextlib.suppress(OSError):
                shutil.move(os.path.join(kept, n), target)
                back.append(n)
    with contextlib.suppress(OSError):
        os.rmdir(kept)              # only when everything went back
    if back:
        info(f"Custom nodes kept from the uninstall are back: {', '.join(back)}.")


def _report_devices(probe, backend):
    devs = probe.get("devices") or []
    if devs:
        d = devs[0]
        ok(f"PyTorch {probe.get('torch')} sees {d.get('name')}"
           + (f" ({human_mb(d['vram_total'] / 2**20)})" if d.get("vram_total") else ""))
    elif backend != "cpu":
        warn(f"PyTorch {probe.get('torch')} does not see a graphics card; ComfyUI will run on the CPU (slow). "
             "Check the graphics driver (ROCm/CUDA), then Manual Settings -> Repair engine.")


def ensure_engine(settings, hw):
    """Before anything that needs ComfyUI: offer the install when it is missing."""
    if engine_installed():
        return True
    warn("ComfyUI is not installed yet.")
    print("  Misa downloads ComfyUI (from GitHub), a Python for it if needed and PyTorch for your graphics card\n"
          "  (several GB the first time). After that everything works offline.")
    if not yes("Install it now?", True):
        return False
    return install_engine(settings, hw)


# --------------------------------------------------------------------------
# ComfyUI server management
# --------------------------------------------------------------------------
def server_url(settings, port=None):
    host = settings.get("host")
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{port or active_port(settings)}"


def active_port(settings):
    """The port our server really uses (it may have moved off a busy port this session)."""
    srv = load_state().get("server") or {}
    if srv.get("pid") and _is_our_server(srv.get("pid"), srv.get("port")):
        return srv.get("port")
    return settings.get("port")


def extra_model_paths_yaml():
    """config/extra_model_paths.yaml: tells an older ComfyUI (without --models-directory) where models/ is."""
    lines = ["misa:", f"    base_path: {json.dumps(PATHS.models)}"]
    for sub in MODEL_DIRS:
        if sub in ("unet", "clip"):
            continue
        alias = {"diffusion_models": "|\n        diffusion_models\n        unet",
                 "text_encoders": "|\n        text_encoders\n        clip"}.get(sub, sub)
        lines.append(f"    {sub}: {alias}")
    p = os.path.join(PATHS.conf, "extra_model_paths.yaml")
    text = "\n".join(lines) + "\n"
    if read_small(p) != text:
        os.makedirs(PATHS.conf, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
    return p


def build_server_cmd(settings, plan, port=None):
    py = engine_python()
    main = os.path.join(PATHS.comfy, "main.py")
    for d in (PATHS.user_dir, PATHS.temp_dir, PATHS.outputs, PATHS.inputs):
        os.makedirs(d, exist_ok=True)
    cmd = [py, "-s", main, "--listen", settings.get("host"), "--port", str(port or settings.get("port")),
           "--disable-auto-launch", "--output-directory", PATHS.outputs, "--input-directory", PATHS.inputs,
           "--temp-directory", PATHS.temp_dir]
    if comfy_has_flag("--user-directory"):
        cmd += ["--user-directory", PATHS.user_dir]
    if comfy_has_flag("--models-directory"):
        cmd += ["--models-directory", PATHS.models]
    else:
        cmd += ["--extra-model-paths-config", extra_model_paths_yaml()]
    if settings.get("offline") and comfy_has_flag("--offline"):
        cmd.append("--offline")
    if not settings.get("custom_nodes"):
        cmd.append("--disable-all-custom-nodes")
    if settings.get("manager") and comfy_has_flag("--enable-manager"):
        cmd.append("--enable-manager")
    if comfy_has_flag("--disable-product-tips"):
        cmd.append("--disable-product-tips")
    skip = False
    for i, tok in enumerate(plan["launch"]):        # options this ComfyUI does not know are left out
        if skip:
            skip = False
            continue
        if tok.startswith("--") and not comfy_has_flag(tok):
            warn(f"This ComfyUI does not know {tok}; leaving it out.")
            skip = i + 1 < len(plan["launch"]) and not plan["launch"][i + 1].startswith("--")
            continue
        cmd.append(tok)
    return cmd


def _cmdline(pid):
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            return [a.decode("utf-8", "replace") for a in f.read().split(b"\0") if a]
    except (OSError, ValueError):
        if IS_WIN or not shutil.which("ps"):
            return []
        out = run_quiet(["ps", "-o", "args=", "-p", str(int(pid))], timeout=5).strip()
        return shlex.split(out) if out else []


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except PermissionError:
        return True
    except (OSError, ValueError, TypeError):
        return False


def _is_our_server(pid, port=None):
    """Ours = a live process running THIS folder's ComfyUI main.py (on the recorded port). /proc can be empty right
    after a start, so it is read a few times before saying no."""
    if not pid or not pid_alive(pid):
        return False
    main = os.path.join(PATHS.comfy, "main.py")
    for _ in range(5):
        argv = _cmdline(pid)
        if argv:
            if main not in argv:
                return False
            return port is None or str(port) in argv
        time.sleep(0.05)
    return False


def server_health(settings, port=None, timeout=1.5):
    """The /system_stats answer of whatever ComfyUI listens on the port, or None."""
    try:
        with http_open(server_url(settings, port) + "/system_stats", timeout, local=True) as r:
            data = json.load(r)
            return data if isinstance(data, dict) and "system" in data else None
    except NET_ERRORS:
        return None


def port_busy(host, port):
    import socket
    h = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    try:
        with socket.create_connection((h, int(port)), timeout=0.5):
            return True
    except OSError:
        return False


def server_status(settings):
    """'ours' (running, Misa started it), 'starting', 'foreign' (something else on the port) or 'stopped'."""
    srv = load_state().get("server") or {}
    if srv.get("pid") and _is_our_server(srv["pid"], srv.get("port")):
        return "ours" if server_health(settings, srv.get("port")) else "starting"
    if port_busy(settings.get("host"), settings.get("port")):
        return "foreign"
    return "stopped"


def server_env(settings, hw):
    env = engine_env(settings, hw)
    env["MISA_OWNER"] = PATHS.root
    if settings.get("hipblaslt") == "off":
        env["TORCH_BLAS_PREFER_HIPBLASLT"] = "0"
    return env


def start_server_background(settings, hw, plan, port=None):
    port = port or settings.get("port")
    cmd = build_server_cmd(settings, plan, port)
    os.makedirs(PATHS.logs, exist_ok=True)
    if os.path.exists(PATHS.server_log) and os.path.getsize(PATHS.server_log) > 5 * 2**20:
        os.replace(PATHS.server_log, PATHS.server_log + ".1")
    logf = open(PATHS.server_log, "a", encoding="utf-8", errors="replace")
    logf.write(f"\n===== Misa {MISA_VERSION} starting ComfyUI {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
               f"===== {' '.join(shlex.quote(x) for x in cmd)}\n")
    logf.flush()
    kw = {"start_new_session": True} if not IS_WIN else {}
    try:
        p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             cwd=PATHS.comfy, env=server_env(settings, hw), **kw)
    finally:
        logf.close()
    RT.server_proc = p
    st = load_state()
    st["server"] = {"pid": p.pid, "port": port, "started": time.time(), "sig": server_sig(settings, plan),
                    "log_offset": os.path.getsize(PATHS.server_log)}
    save_state(st)
    return p


def server_sig(settings, plan):
    """What the server was started with: a different signature means a restart is needed."""
    return hashlib.sha256(json.dumps([plan["launch"], settings.get("offline"), settings.get("custom_nodes"),
                                      settings.get("manager"), settings.get("host"), comfy_version(),
                                      settings.get("hipblaslt")]).encode()).hexdigest()[:16]


def log_since_start():
    srv = load_state().get("server") or {}
    off = srv.get("log_offset", 0)
    try:
        with open(PATHS.server_log, "rb") as f:
            size = f.seek(0, 2)
            f.seek(max(off - 400, 0, size - 400_000) if off <= size else max(0, size - 400_000))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def wait_for_server(settings, port, timeout=600):
    """Wait until ComfyUI answers. Returns (True, '') or (False, log text since the start)."""
    t0 = time.time()
    srv = load_state().get("server") or {}
    shown = False
    while time.time() - t0 < timeout:
        if server_health(settings, port):
            if shown:
                print("\r\033[K", end="")
            return True, ""
        pid = srv.get("pid")
        if pid and not pid_alive(pid) or (RT.server_proc and RT.server_proc.poll() is not None):
            return False, log_since_start()
        if sys.stdout.isatty():
            shown = True
            print(f"\r  {c('Starting ComfyUI', 'dim')} {int(time.time() - t0)}s", end="", flush=True)
        time.sleep(0.5)
    return False, log_since_start() + "\n(ComfyUI did not answer within %d s)" % timeout


def stop_server(settings, quiet=False):
    """Stop the ComfyUI that THIS Misa folder started. A ComfyUI started by hand is never touched."""
    st = load_state()
    srv = st.get("server") or {}
    pid = srv.get("pid")
    if not pid or not _is_our_server(pid, srv.get("port")):
        st.pop("server", None)
        save_state(st)
        if not quiet:
            info("Misa's ComfyUI is not running.")
        return False
    import signal
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGTERM)
    for _ in range(150):
        if not pid_alive(pid) or (RT.server_proc and RT.server_proc.poll() is not None):
            break
        time.sleep(0.1)
    else:
        with contextlib.suppress(OSError):
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    if RT.server_proc:
        with contextlib.suppress(subprocess.SubprocessError, OSError):
            RT.server_proc.wait(timeout=5)
        RT.server_proc = None
    st = load_state()
    st.pop("server", None)
    save_state(st)
    if not quiet:
        ok("ComfyUI stopped.")
    return True


def own_server_alive():
    srv = load_state().get("server") or {}
    return bool(srv.get("pid") and _is_our_server(srv["pid"], srv.get("port")))


def _stop_own_server_at_exit():
    if RT.lock is None or RT.keep_server_on_exit or RT.read_only:
        return
    if RT.server_proc is not None and RT.server_proc.poll() is None:
        with contextlib.suppress(Exception):
            stop_server(load_settings(), quiet=True)


def install_exit_hooks():
    atexit.register(_stop_own_server_at_exit)
    install_signal_handlers()


def install_signal_handlers():
    if not IS_WIN:
        def _term(signum, frame):
            with contextlib.suppress(ValueError, OSError):      # a second signal must not cut the clean-up short
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                signal.signal(signal.SIGHUP, signal.SIG_IGN)
            raise SystemExit(128 + signum)
        with contextlib.suppress(ValueError, OSError):
            signal.signal(signal.SIGTERM, _term)
            signal.signal(signal.SIGHUP, _term)


FAILURES = (   # (kind, pattern, plain message)
    ("memory", r"out of memory|OutOfMemoryError|HIP out of memory|CUDA out of memory|Allocation on device|"
               r"hipErrorOutOfMemory|MPS backend out of memory|DefaultCPUAllocator: can't allocate",
     "the graphics card (or RAM) ran out of memory"),
    ("gpu_fault", r"Memory access fault by GPU|HW Exception by GPU node|hipErrorLaunchFailure|unspecified launch failure|"
                  r"GPU Hang|hipErrorIllegalAddress|illegal memory access",
     "the graphics card stopped with a fault (on AMD often a wrong HSA override or a too-old kernel/firmware)"),
    ("port", r"address already in use|Errno 98|Errno 48|only one usage of each socket address",
     "the port is already used by another program"),
    ("hipblas", r"HIPBLAS_STATUS_INVALID_VALUE|HIPBLAS_STATUS_NOT_SUPPORTED|hipblasLt.*(?:error|fail)",
     "AMD's hipBLASLt maths library refused an operation (known on some RDNA3 setups)"),
    ("int8", r"convrot[^\n]*(?:not supported|unsupported|failed|error)|No module named 'triton'|"
             r"int8[^\n]*(?:not (?:implemented|supported)|unsupported)",
     "the INT8 model weights need maths this card or PyTorch build does not have"),
    ("module", r"ModuleNotFoundError: No module named|ImportError: cannot import name|"
               r"Please install the missing dependencies|not installed properly|requirements are missing",
     "a Python package ComfyUI needs is missing or too old"),
    ("gfx", r"invalid device function|hipErrorNoBinaryForGpu|HSA_STATUS_ERROR|no kernel image is available",
     "this PyTorch build has no code for this graphics card"),
    ("device", r"Torch not compiled with CUDA enabled|No HIP GPUs are available|Found no NVIDIA driver|"
               r"no CUDA-capable device|CUDA driver version is insufficient",
     "PyTorch cannot use the graphics card (driver or wrong PyTorch build)"),
    ("flag", r"unrecognized arguments:|error: argument", "ComfyUI does not understand one of its start options"),
    ("model", r"SafetensorError|HeaderTooLarge|Error while deserializing header|invalid load key|"
              r"PytorchStreamReader failed|could not detect model type|ERROR: Could not detect model type",
     "the model file is damaged or of a type ComfyUI cannot load"),
    ("exec", r"Permission denied|Exec format error", "a program could not be started (noexec drive or permissions)"),
)


GPU_FAULT_HELP = ("    Next: ./misa.sh --gpu-check (it tests the card's maths and memory and writes one log). If you set\n"
                  "    HSA_OVERRIDE_GFX_VERSION yourself, remove it (Misa sets the right value). Update the kernel and\n"
                  "    linux-firmware, then reboot. If it only happens with big pictures, Tune (menu 11) finds safe limits.")


def classify_failure(text):
    """(kind, plain message, detail line) for the last known failure in a ComfyUI log or error text."""
    text = text or ""
    best = None
    for kind, pat, msg in FAILURES:
        for m in re.finditer(pat, text):
            if best is None or m.start() > best[3]:
                line = text[text.rfind("\n", 0, m.start()) + 1: text.find("\n", m.end()) if text.find("\n", m.end()) > 0 else None]
                best = (kind, msg, line.strip()[:240], m.start())
    if best:
        return best[:3]
    tail_ = [ln for ln in text.strip().splitlines() if ln.strip()]
    return "unknown", "ComfyUI stopped", (tail_[-1][:240] if tail_ else "")


def _free_port(host, start):
    for p in range(start + 1, start + 50):
        if not port_busy(host, p):
            return p
    return None


def ensure_server(settings, hw, plan=None, quiet=False):
    """Make sure OUR ComfyUI runs with the current plan. Restarts it when the plan changed. Returns the port or None."""
    if not ensure_engine(settings, hw):
        return None
    mi = current_model_info(settings)
    plan = plan or compute_plan(settings, hw, mi)
    srv = load_state().get("server") or {}
    if srv.get("pid") and _is_our_server(srv["pid"], srv.get("port")):
        if srv.get("sig") == server_sig(settings, plan):
            ok_, _ = wait_for_server(settings, srv.get("port"), timeout=600)
            if ok_:
                return srv.get("port")
        if not quiet:
            info("Restarting ComfyUI with the new settings ...")
        stop_server(settings, quiet=True)
    return start_with_recovery(settings, hw, plan, quiet=quiet)


def start_with_recovery(settings, hw, plan, quiet=False):
    """Start ComfyUI; on a known failure fix what can be fixed automatically and try again (at most 3 times)."""
    port = settings.get("port")
    plan = dict(plan, launch=list(plan["launch"]))
    tried_repair = False
    for attempt in range(4):
        if port_busy(settings.get("host"), port):
            alt = _free_port(settings.get("host"), port)
            if not alt:
                err(f"Port {port} is in use and no free port was found nearby. Close the program using it, or choose "
                    "another port in Manual Settings -> Port (advanced).")
                return None
            warn(f"Port {port} is used by another program (not Misa's ComfyUI); using port {alt} this time.")
            port = alt
        stage("start_engine", "Starting ComfyUI")
        if not quiet:
            info(f"Starting ComfyUI on {server_url(settings, port)} ...")
        start_server_background(settings, hw, plan, port)
        good, log = wait_for_server(settings, port)
        if good:
            if not quiet:
                ok(f"ComfyUI is ready: {server_url(settings, port)}")
            return port
        stop_server(settings, quiet=True)
        kind, msg, line = classify_failure(log)
        err(f"ComfyUI did not start: {msg}." + (f"\n    {line}" if line else ""), code="engine_start")
        if kind == "port":
            port = _free_port(settings.get("host"), port) or port
            continue
        if kind == "flag":
            m = re.search(r"unrecognized arguments: (.+)", log)
            bad = set(m.group(1).split()) if m else set()
            if bad:
                plan["launch"] = [t for t in plan["launch"] if t not in bad]
                warn("Leaving out: " + " ".join(sorted(bad)))
                continue
        if kind == "memory" and plan.get("vram_mode") not in ("low", "no", "cpu"):
            warn("Retrying with ComfyUI's low-memory mode.")
            plan["launch"] = [t for t in plan["launch"] if t not in ("--highvram", "--gpu-only", "--normalvram")]
            plan["launch"].append("--lowvram")
            plan["vram_mode"] = "low"
            continue
        if kind == "module" and not tried_repair:
            tried_repair = True
            warn("Repairing ComfyUI's Python packages, then trying again.")
            try:
                install_requirements(engine_python(), settings)
                node_requirements(engine_python(), settings)
                continue
            except RuntimeError as e:
                err(str(e))
        if kind == "gfx":
            g = pick_gpu(hw) or {}
            print(f"    This card ({g.get('gfx') or g.get('name')}) is not in this PyTorch build. Run ./misa.sh --gpu-check:\n"
                  "    it names the reason and the fix (see docs/TROUBLESHOOTING.md).")
        if kind == "device":
            print("    Manual Settings -> Repair engine reinstalls the PyTorch build for your card.")
        if kind == "gpu_fault":
            print(GPU_FAULT_HELP)
        print(f"    The full log is {rel_to_root(PATHS.server_log)}.")
        return None
    return None


def current_model_info(settings):
    m = settings.get("model")
    return model_info(abs_from_root(m)) if m and os.path.isfile(abs_from_root(m)) else None


# --------------------------------------------------------------------------
# ComfyUI API client
# --------------------------------------------------------------------------
def api(settings, path, body=None, timeout=30, port=None, raw=False):
    url = server_url(settings, port) + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json",
                                                          "User-Agent": f"Misa/{MISA_VERSION}"},
                                 method="POST" if body is not None else "GET")
    try:
        with http_open(req, timeout, local=True) as r:
            payload = r.read()
    except urllib.error.HTTPError as e:
        payload = e.read()
        try:
            j = json.loads(payload.decode("utf-8", "replace"))
        except ValueError:
            j = {"error": {"message": payload.decode("utf-8", "replace")[:500]}}
        raise ComfyError(e.code, j) from None
    if raw:
        return payload
    return json.loads(payload.decode("utf-8", "replace")) if payload else {}


class ComfyError(Exception):
    def __init__(self, code, body):
        self.code, self.body = code, body if isinstance(body, dict) else {}
        super().__init__(explain_comfy_error(self.body) or f"HTTP {code}")


def explain_comfy_error(body):
    """Turn ComfyUI's validation answer into one or two plain lines."""
    lines = []
    e = body.get("error")
    if isinstance(e, dict) and e.get("message"):
        lines.append(str(e["message"]))
    for nid, ne in (body.get("node_errors") or {}).items():
        if not isinstance(ne, dict):
            continue
        for er in ne.get("errors") or []:
            det = (er.get("details") or er.get("message") or "")
            lines.append(f"{ne.get('class_type', 'node ' + str(nid))}: {det}"[:300])
    return "\n    ".join(dict.fromkeys(lines))


def object_info(settings, node, port=None):
    """Input definition of a node type, or None when this ComfyUI does not have it."""
    try:
        data = api(settings, "/object_info/" + urllib.parse.quote(node), port=port, timeout=60)
        return data.get(node)
    except (ComfyError,) + NET_ERRORS:
        return None


def node_choices(settings, node, field, port=None):
    oi = object_info(settings, node, port) or {}
    for section in ("required", "optional"):
        spec = (oi.get("input") or {}).get(section, {}).get(field)
        if isinstance(spec, list) and spec and isinstance(spec[0], list):
            return spec[0]
        if isinstance(spec, list) and len(spec) > 1 and isinstance(spec[1], dict) and isinstance(spec[1].get("options"), list):
            return spec[1]["options"]
    return None


def queue_prompt(settings, graph, port=None):
    body = {"prompt": graph, "client_id": "misa-" + uuid.uuid4().hex[:12]}
    ans = api(settings, "/prompt", body, timeout=60, port=port)
    pid = ans.get("prompt_id")
    if not pid:
        raise ComfyError(400, ans)
    return pid


def _log_after(since, limit=6000):
    try:
        with open(PATHS.server_log, "rb") as f:
            size = f.seek(0, 2)
            f.seek(max(since if since <= size else 0, size - limit))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return None


def progress_from_log(since=0):
    """(done, total) of the sampler, read from ComfyUI's progress bar in its log (only text after `since`)."""
    tailtxt = _log_after(since)
    if tailtxt is None:
        return None
    m = None
    for m in re.finditer(r"(\d+)/(\d+) \[", tailtxt):
        pass
    return (int(m.group(1)), int(m.group(2))) if m else None


class ProgressLine:
    """What a running job is doing, in words: loading the model, step n/N with time left, decoding."""
    def __init__(self, since):
        self.since, self.t0, self.first = since, time.time(), None

    def text(self):
        el = int(time.time() - self.t0)
        pr = progress_from_log(self.since)
        if pr and pr[0] > 0:
            done, total = pr
            if self.first is None or done < self.first[0]:
                self.first = (done, time.time())
            left = ""
            if done > self.first[0]:
                per = (time.time() - self.first[1]) / (done - self.first[0])
                left = f", about {int(per * (total - done)) + 1} s left" if done < total else ""
            if done >= total:
                return f"  decoding the picture  {el}s"
            return f"  step {done}/{total}{left}  {el}s"
        log = _log_after(self.since) or ""
        if re.search(r"Requested to load|loading in lowvram|Loading model|model weight dtype", log) and not pr:
            return f"  loading the model (the first picture after a start takes longer)  {el}s"
        return f"  working {el}s"


def log_size():
    try:
        return os.path.getsize(PATHS.server_log)
    except OSError:
        return 0


def wait_result(settings, prompt_id, port=None, timeout=3600, show=True, since=None):
    """Wait for a queued prompt. Returns the history entry; raises RuntimeError with ComfyUI's error. When Misa is
    cancelled meanwhile, ComfyUI drops the job too (it may go on running for other programs, menu 3).
    `since` = size of the ComfyUI log before the job was queued (progress is read from there on)."""
    try:
        return _wait_result(settings, prompt_id, port, timeout, show, since)
    except (KeyboardInterrupt, SystemExit):
        for path, body in (("/queue", {"delete": [prompt_id]}), ("/interrupt", {"prompt_id": prompt_id})):
            with contextlib.suppress(ComfyError, *NET_ERRORS):
                api(settings, path, body, timeout=5, port=port)
        raise


def _wait_result(settings, prompt_id, port, timeout, show, since):
    t0 = time.time()
    last = ""
    since = log_size() if since is None else since
    pl = ProgressLine(since)
    while time.time() - t0 < timeout:
        try:
            h = api(settings, "/history/" + prompt_id, port=port, timeout=30)
        except NET_ERRORS as e:
            if not server_health(settings, port):
                raise RuntimeError("ComfyUI stopped while working: " + " ".join(classify_failure(log_since_start())[1:]))
            dbg("history poll", e)
            h = {}
        entry = h.get(prompt_id) if isinstance(h, dict) else None
        if entry:
            stat = entry.get("status") or {}
            if stat.get("status_str") == "error" or (stat.get("completed") is False and stat.get("messages") and
                                                     any(m[0] == "execution_error" for m in stat["messages"] if isinstance(m, list) and m)):
                msg = next((m[1] for m in stat.get("messages", []) if isinstance(m, list) and m and m[0] == "execution_error"), {})
                text = f"{msg.get('node_type', '')}: {msg.get('exception_message', 'failed')}".strip(": ")
                raise RuntimeError(text.strip())
            if stat.get("completed", True) and entry.get("outputs") is not None:
                if show and last:
                    print("\r\033[K", end="")
                return entry
        if show and sys.stdout.isatty():
            line = pl.text()
            if line != last:
                print("\r" + c(line, "dim") + "\033[K", end="", flush=True)
                last = line
        time.sleep(0.4)
    raise RuntimeError(f"no result after {timeout} s")


def output_files(entry):
    """Paths of the images a finished prompt saved (they are in Misa's outputs/ folder)."""
    out = []
    for node in (entry.get("outputs") or {}).values():
        for im in node.get("images") or []:
            if im.get("type", "output") != "output":
                continue
            p = os.path.join(PATHS.outputs, im.get("subfolder") or "", im.get("filename") or "")
            p = os.path.abspath(p)
            if os.path.commonpath([p, os.path.abspath(PATHS.outputs)]) == os.path.abspath(PATHS.outputs):
                out.append(p)
    return out


class MemSampler:
    """Polls ComfyUI's /system_stats while a job runs and keeps the lowest free graphics memory seen."""
    def __init__(self, settings, port=None, every=0.3):
        self.settings, self.port, self.every = settings, port, every
        self.min_free = self.total = self.initial_free = self.device = None
        self.count = self.missed = 0
        self.max_gap = 0.0
        self.previous = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def sample(self, response, stamp):
        # ComfyUI normally reports the device visible to the worker. Never combine two devices' readings.
        devices = [d for d in (response or {}).get("devices") or [] if isinstance(d, dict)
                   and d.get("type") != "cpu" and d.get("vram_total")]
        if len(devices) != 1:
            self.missed += 1
            return
        dev = devices[0]
        total, free = dev["vram_total"], dev.get("vram_free")
        key = (dev.get("name"), dev.get("type"), dev.get("index"), total)
        if (not isinstance(total, int) or not isinstance(free, int) or not 0 <= free <= total
                or (self.device is not None and self.device != key)):
            self.missed += 1
            return
        free /= 2**20
        if self.previous is None:
            self.initial_free = free
        else:
            self.max_gap = max(self.max_gap, stamp - self.previous)
        self.previous = stamp
        self.device, self.total = key, total / 2**20
        self.min_free = free if self.min_free is None else min(self.min_free, free)
        self.count += 1

    def summary(self):
        return dict(source="ComfyUI system_stats", device=self.device[0] if self.device else None,
                    samples=self.count, missed=self.missed, interval_s=self.every,
                    longest_gap_s=round(self.max_gap, 3) if self.count > 1 else None,
                    total_mib=self.total, first_free_mib=self.initial_free, min_free_mib=self.min_free)

    def _run(self):
        while not self._stop.is_set():
            self.sample(server_health(self.settings, self.port, timeout=1.0), time.monotonic())
            self._stop.wait(self.every)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=3)

    @property
    def peak_used(self):
        return None if self.min_free is None or self.total is None else self.total - self.min_free


# --------------------------------------------------------------------------
# Workflows (ComfyUI API format, built from what the model file is)
# --------------------------------------------------------------------------
LATENT_NODE = {"sd": "EmptyLatentImage", "sd3": "EmptySD3LatentImage", "flux2": "EmptyFlux2LatentImage"}


MAX_LORAS = 4                 # LoRAs chained in one graph (node ids below)
LORA_IDS = ("10", "16", "17", "18")
MAX_REFS = {"qwen_image": 3, "flux2": 4}   # reference pictures per edit (TextEncodeQwenImageEditPlus has image1..3)
REF_METHODS = ("offset", "index", "uxo/uno", "index_timestep_zero")


def lora_list(settings, loras=None):
    """[(file name under models/loras, strength)] for a graph: `loras` when given (names or (name, strength) pairs),
    else the one LoRA chosen in the settings."""
    if loras is None:
        name = (settings or {}).get("lora") if settings else ""
        return [(name, to_num((settings or {}).get("lora_strength"), 1.0))] if name else []
    out = []
    for item in loras:
        name, st = (item, 1.0) if isinstance(item, str) else (item[0], item[1])
        if name:
            out.append((str(name), float(st)))
    if len(out) > MAX_LORAS:
        raise ValueError(f"at most {MAX_LORAS} LoRAs per picture")
    return out


def build_graph(mi, plan, prompt, negative="", seed=0, settings=None, comps=None, prefix="Misa", init=None, denoise=1.0,
                upscale=None, refs=None, loras=None, ref_method="index_timestep_zero"):
    """The ComfyUI graph for one picture with this model. Pure function (testable without ComfyUI).
    refs: names of pictures in inputs/ (stage_init_image) for a reference edit: Qwen-Image-Edit (1-3, through
    TextEncodeQwenImageEditPlus) or FLUX.2 (1-4, through ReferenceLatent). The picture keeps the first reference's
    proportions at about one megapixel, as in ComfyUI's own edit templates. loras: see lora_list."""
    fam = family_spec(mi)
    g = plan["gen"]
    nodes = {}
    refs = list(refs or [])
    edit_qwen = bool(refs) and mi.get("family") == "qwen_image"
    if refs:
        if mi.get("family") not in REF_FAMILIES:
            raise ValueError(f"{fam['label']} cannot take reference pictures (Qwen-Image-Edit and FLUX.2 can)")
        if edit_qwen and not mi.get("edit"):
            raise ValueError(f"{mi.get('name')} is Qwen-Image, not Qwen-Image-Edit: reference pictures need the edit "
                             "model (a file name with 'edit' in it, or \"edit\": true for it in config/profiles.json)")
        if len(refs) > MAX_REFS[mi["family"]]:
            raise ValueError(f"{fam['label']} takes 1 to {MAX_REFS[mi['family']]} reference pictures")
        if init:
            raise ValueError("a reference edit and picture-to-picture cannot be combined")
        if ref_method not in REF_METHODS:
            raise ValueError("ref_method must be one of " + ", ".join(REF_METHODS))
    if mi.get("all_in_one"):
        nodes["1"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": comfy_name(mi["path"])}}
        model, clip, vae = ["1", 0], ["1", 1], ["1", 2]
    else:
        nodes["1"] = {"class_type": "UNETLoader", "inputs": {"unet_name": comfy_name(mi["path"]),
                                                             "weight_dtype": g["weights"]}}
        model = ["1", 0]
        loader, typ = fam["loader"]
        files = [comfy_name(comps[r]) for r in fam["needs"]]
        if loader == "TripleCLIPLoader":
            nodes["11"] = {"class_type": loader, "inputs": {"clip_name1": files[0], "clip_name2": files[1],
                                                            "clip_name3": files[2]}}
        elif loader == "DualCLIPLoader":
            nodes["11"] = {"class_type": loader, "inputs": {"clip_name1": files[0], "clip_name2": files[1], "type": typ}}
        else:
            nodes["11"] = {"class_type": loader, "inputs": {"clip_name": files[0], "type": typ}}
        clip = ["11", 0]
        vae = None
    if comps and comps.get("vae"):
        nodes["12"] = {"class_type": "VAELoader", "inputs": {"vae_name": comfy_name(comps["vae"])}}
        vae = ["12", 0]
    for i, (name, st) in enumerate(lora_list(settings, loras)):
        nid = LORA_IDS[i]
        nodes[nid] = {"class_type": "LoraLoader", "inputs": {"model": model, "clip": clip, "lora_name": name,
                                                             "strength_model": st, "strength_clip": st}}
        model, clip = [nid, 0], [nid, 1]
    if g.get("shift"):
        nodes["13"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": model, "shift": g["shift"]}}
        model = ["13", 0]
    for i, name in enumerate(refs):
        nodes[str(50 + i)] = {"class_type": "LoadImage", "inputs": {"image": name}}
    if edit_qwen:
        # Qwen-Image-Edit 2511 as in ComfyUI's template: CFGNorm, the edit text encoder sees the references,
        # and the reference method is set explicitly (needed for repackaged files, harmless for Comfy's own)
        nodes["58"] = {"class_type": "CFGNorm", "inputs": {"model": model, "strength": 1.0}}
        model = ["58", 0]
        imgs = {f"image{i + 1}": [str(50 + i), 0] for i in range(len(refs))}
        nodes["2"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": dict({"clip": clip, "prompt": prompt,
                                                                                    "vae": vae}, **imgs)}
        nodes["56"] = {"class_type": "FluxKontextMultiReferenceLatentMethod",
                       "inputs": {"conditioning": ["2", 0], "reference_latents_method": ref_method}}
        positive = ["56", 0]
    else:
        nodes["2"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip}}
        positive = ["2", 0]
    if g.get("guidance"):
        nodes["8"] = {"class_type": "FluxGuidance", "inputs": {"conditioning": positive, "guidance": g["guidance"]}}
        positive = ["8", 0]
    if fam["neg"] and g["cfg"] > 1.0 and edit_qwen:
        nodes["3"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": dict({"clip": clip, "prompt": negative or "",
                                                                                    "vae": vae}, **imgs)}
        nodes["57"] = {"class_type": "FluxKontextMultiReferenceLatentMethod",
                       "inputs": {"conditioning": ["3", 0], "reference_latents_method": ref_method}}
        neg = ["57", 0]
    elif fam["neg"] and g["cfg"] > 1.0:
        nodes["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative or "", "clip": clip}}
        neg = ["3", 0]
    else:
        nodes["3"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["2", 0]}}
        neg = ["3", 0]
    nodes["4"] = {"class_type": LATENT_NODE[fam["latent"]],
                  "inputs": {"width": g["width"], "height": g["height"], "batch_size": int(g.get("batch") or 1)}}
    size = (g["width"], g["height"])
    if edit_qwen:
        # the picture is drawn over the first reference, scaled to a size the model was trained on
        nodes["55"] = {"class_type": "FluxKontextImageScale", "inputs": {"image": ["50", 0]}}
        nodes["4"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["55", 0], "vae": vae}}
    elif refs:
        # FLUX.2: each reference is scaled to ~1 MP, encoded and attached to both conditionings (ReferenceLatent);
        # the picture takes the first reference's size, as in ComfyUI's klein edit templates
        for i in range(len(refs)):
            nodes[str(60 + i)] = {"class_type": "ImageScaleToTotalPixels", "inputs": {
                "image": [str(50 + i), 0], "upscale_method": "nearest-exact", "megapixels": 1.0, "resolution_steps": 1}}
            nodes[str(70 + i)] = {"class_type": "VAEEncode", "inputs": {"pixels": [str(60 + i), 0], "vae": vae}}
            nodes[str(80 + i)] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": positive,
                                                                               "latent": [str(70 + i), 0]}}
            positive = [str(80 + i), 0]
            if g["cfg"] > 1.0:     # klein base: the negative side sees the same references
                nodes[str(90 + i)] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": neg,
                                                                                   "latent": [str(70 + i), 0]}}
                neg = [str(90 + i), 0]
        nodes["65"] = {"class_type": "GetImageSize", "inputs": {"image": ["60", 0]}}
        size = (["65", 0], ["65", 1])
        nodes["4"]["inputs"].update({"width": size[0], "height": size[1]})
    if init:
        # picture to picture: the start picture (in inputs/), fitted to the planned size, encoded instead of noise
        nodes["30"] = {"class_type": "LoadImage", "inputs": {"image": init}}
        nodes["31"] = {"class_type": "ImageScale", "inputs": {"image": ["30", 0], "upscale_method": "lanczos",
                                                              "width": g["width"], "height": g["height"], "crop": "center"}}
        nodes["4"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["31", 0], "vae": vae}}
    if mi["family"] == "flux2" and not init:
        # FLUX.2 samples with its own resolution-aware schedule (Flux2Scheduler), as in ComfyUI's templates
        nodes["20"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
        nodes["21"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": g["sampler"]}}
        nodes["22"] = {"class_type": "Flux2Scheduler", "inputs": {"steps": int(g["steps"]), "width": size[0],
                                                                  "height": size[1]}}
        if g["cfg"] > 1.0:
            nodes["23"] = {"class_type": "CFGGuider", "inputs": {"model": model, "positive": positive,
                                                                 "negative": neg, "cfg": float(g["cfg"])}}
        else:
            nodes["23"] = {"class_type": "BasicGuider", "inputs": {"model": model, "conditioning": positive}}
        nodes["5"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["20", 0], "guider": ["23", 0], "sampler": ["21", 0], "sigmas": ["22", 0], "latent_image": ["4", 0]}}
    else:
        nodes["5"] = {"class_type": "KSampler", "inputs": {
            "model": model, "seed": int(seed), "steps": int(g["steps"]), "cfg": float(g["cfg"]),
            "sampler_name": g["sampler"], "scheduler": g["scheduler"], "positive": positive, "negative": neg,
            "latent_image": ["4", 0], "denoise": float(denoise) if init else 1.0}}
    if g["vae_tiled"]:
        nodes["6"] = {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["5", 0], "vae": vae, "tile_size": 512,
                                                                 "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}}
    else:
        nodes["6"] = {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": vae}}
    image = ["6", 0]
    if upscale:
        # 2x larger: an upscale model (4x ESRGAN-type, then halved = sharper than plain resizing), else lanczos
        if upscale != "lanczos":
            nodes["40"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": upscale}}
            nodes["41"] = {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["40", 0], "image": image}}
            nodes["42"] = {"class_type": "ImageScaleBy", "inputs": {"image": ["41", 0], "upscale_method": "lanczos",
                                                                    "scale_by": 0.5}}
        else:
            nodes["42"] = {"class_type": "ImageScaleBy", "inputs": {"image": image, "upscale_method": "lanczos",
                                                                    "scale_by": 2.0}}
        image = ["42", 0]
    nodes["7"] = {"class_type": "SaveImage", "inputs": {"images": image, "filename_prefix": prefix}}
    return nodes


def upscaler_name():
    """The upscale model to use (the first in models/upscale_models), or 'lanczos' when there is none."""
    found = _walk_models("upscale_models")
    return comfy_name(found[0]) if found else "lanczos"


def graph_problems(graph):
    """Links that point at missing nodes or None inputs (a broken graph is caught before ComfyUI sees it)."""
    out = []
    for nid, n in graph.items():
        for k, v in (n.get("inputs") or {}).items():
            if v is None:
                out.append(f"{nid}.{k} is empty")
            elif isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in graph:
                out.append(f"{nid}.{k} -> missing node {v[0]}")
    return out


def load_user_workflow(path):
    """An API-format workflow from workflows/. Raises ValueError with a plain reason."""
    data = load_json(path, None) if os.path.isfile(path) else None
    if not isinstance(data, dict):
        raise ValueError("not a JSON workflow file")
    if "nodes" in data and "links" in data:
        raise ValueError("this is the GUI format; in ComfyUI use Workflow -> Export (API) and save that file instead")
    if "prompt" in data and isinstance(data["prompt"], dict):
        data = data["prompt"]
    if not data or not all(isinstance(v, dict) and "class_type" in v for v in data.values()):
        raise ValueError("not an API-format ComfyUI workflow")
    return data


TEXT_ENCODERS = ("CLIPTextEncode", "TextEncodeQwenImageEditPlus", "TextEncodeQwenImageEdit")


def _text_key(node):
    """The input that holds a text encoder's prompt ('text', or 'prompt' for the Qwen edit encoders), else None."""
    ins = node.get("inputs") or {}
    if isinstance(ins.get("text"), str):
        return "text"
    if node.get("class_type") in TEXT_ENCODERS and isinstance(ins.get("prompt"), str):
        return "prompt"
    return None


def _node_order(nid):
    return (0, int(nid), "") if str(nid).isdigit() else (1, 0, str(nid))


def fill_workflow(graph, prompt=None, negative=None, seed=None, width=None, height=None, prefix="Misa", images=None,
                  lora_strengths=None):
    """Put the prompt, seed and size into a user's workflow: the text encoder feeding a sampler's 'positive' gets
    the prompt, the one feeding 'negative' the negative prompt; every seed input gets the seed.
    images: picture names in inputs/ for the LoadImage nodes, a list (in node-id order) or {node id: name}.
    lora_strengths: one number for every LoRA loader, or {lora file name or node id: number}."""
    g = json.loads(json.dumps(graph))
    if images is not None:
        loads = sorted((nid for nid, n in g.items() if n.get("class_type") == "LoadImage"), key=_node_order)
        pairs = images.items() if isinstance(images, dict) else zip(loads, images)
        for nid, name in pairs:
            nid = str(nid)
            if nid not in g or g[nid].get("class_type") != "LoadImage":
                raise ValueError(f"node {nid} is not a LoadImage node")
            g[nid].setdefault("inputs", {})["image"] = str(name)
        if not isinstance(images, dict) and len(images) > len(loads):
            raise ValueError(f"{len(images)} pictures given but the workflow has {len(loads)} LoadImage node(s)")
    if lora_strengths is not None:
        for nid, n in g.items():
            ins = n.get("inputs") or {}
            if not str(n.get("class_type", "")).startswith("LoraLoader") or "lora_name" not in ins:
                continue
            if isinstance(lora_strengths, dict):
                st = lora_strengths.get(nid, lora_strengths.get(ins.get("lora_name")))
            else:
                st = lora_strengths
            if st is None:
                continue
            for k in ("strength_model", "strength_clip"):
                if k in ins:
                    ins[k] = float(st)
    pos_ids, neg_ids = set(), set()

    def trace(nid, seen=()):
        """Follow conditioning back to the CLIPTextEncode-like node that has a 'text' (or, for the Qwen edit
        encoder, 'prompt') input."""
        n = g.get(nid)
        if not n or nid in seen:
            return None
        if _text_key(n):
            return nid
        for k in ("conditioning", "conditioning_1", "positive", "cond"):
            v = (n.get("inputs") or {}).get(k)
            if isinstance(v, list) and len(v) == 2:
                r = trace(str(v[0]), seen + (nid,))
                if r:
                    return r
        return None
    for nid, n in g.items():
        ins = n.get("inputs") or {}
        for key, bucket in (("positive", pos_ids), ("negative", neg_ids)):
            v = ins.get(key)
            if isinstance(v, list) and len(v) == 2:
                t = trace(str(v[0]))
                if t:
                    bucket.add(t)
        for sk in ("seed", "noise_seed"):
            if seed is not None and isinstance(ins.get(sk), int):
                ins[sk] = int(seed)
        if (width or height) and "width" in ins and "height" in ins and n.get("class_type", "").startswith("Empty"):
            ins["width"], ins["height"] = int(width or ins["width"]), int(height or ins["height"])
        if n.get("class_type") == "SaveImage":
            ins["filename_prefix"] = prefix
    if prompt is not None:
        targets = pos_ids or {nid for nid, n in g.items() if n.get("class_type") in TEXT_ENCODERS
                              and nid not in neg_ids}
        for nid in list(targets)[:4]:
            g[nid]["inputs"][_text_key(g[nid])] = prompt
    if negative is not None:
        for nid in neg_ids - pos_ids:
            g[nid]["inputs"][_text_key(g[nid])] = negative
    return g, bool(pos_ids or prompt is None)


# --------------------------------------------------------------------------
# PNG (read finished pictures to check them; write them in tests)
# --------------------------------------------------------------------------
def png_write(path, width, height, pixels):
    """8-bit RGB PNG from a bytes-like of width*height*3."""
    raw = b"".join(b"\x00" + bytes(pixels[y * width * 3:(y + 1) * width * 3]) for y in range(height))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(data)


def png_read(path, max_bytes=200 * 2**20):
    """(width, height, channels, bytearray of pixels) for an 8-bit non-interlaced PNG (what ComfyUI saves)."""
    with open(path, "rb") as f:
        data = f.read(max_bytes)
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, w = 8, [], None
    while pos + 8 <= len(data):
        n, t = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if t == b"IHDR":
            w, h, depth, ctype, _, _, inter = struct.unpack(">IIBBBBB", body)
            if depth != 8 or inter or ctype not in (0, 2, 4, 6):
                raise ValueError("unsupported PNG kind")
            ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
        elif t == b"IDAT":
            idat.append(body)
        elif t == b"IEND":
            break
        pos += 12 + n
    if w is None:
        raise ValueError("PNG without header")
    raw = zlib.decompress(b"".join(idat))
    stride = w * ch
    out = bytearray(h * stride)
    prev = bytearray(stride)
    p = 0
    for y in range(h):
        ft = raw[p]
        line = bytearray(raw[p + 1:p + 1 + stride])
        p += 1 + stride
        if ft == 1:
            for i in range(ch, stride):
                line[i] = (line[i] + line[i - ch]) & 255
        elif ft == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif ft == 3:
            for i in range(stride):
                left = line[i - ch] if i >= ch else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif ft == 4:
            for i in range(stride):
                a = line[i - ch] if i >= ch else 0
                b_ = prev[i]
                c_ = prev[i - ch] if i >= ch else 0
                pa, pb, pc = abs(b_ - c_), abs(a - c_), abs(a + b_ - 2 * c_)
                pr = a if pa <= pb and pa <= pc else (b_ if pb <= pc else c_)
                line[i] = (line[i] + pr) & 255
        out[y * stride:(y + 1) * stride] = line
        prev = line
    return w, h, ch, out


def image_stats(path, step=7):
    """Mean and spread of brightness (sampled): tells a black or flat (failed) picture from a real one."""
    w, h, ch, px = png_read(path)
    vals = [sum(px[i:i + min(ch, 3)]) / min(ch, 3) for i in range(0, len(px), ch * step)]
    n = len(vals) or 1
    mean = sum(vals) / n
    sd = (sum((v - mean) ** 2 for v in vals) / n) ** 0.5
    return {"w": w, "h": h, "mean": mean, "sd": sd}


def image_is_blank(path):
    """A failed picture (NaN on the card comes out as exact 0 or 255 everywhere). Deliberately strict: a night scene
    or a nearly black background still has some spread and is NOT called blank."""
    s = image_stats(path)
    return s["sd"] < 0.5 and (s["mean"] < 1.0 or s["mean"] > 254.0)


def psnr(path_a, path_b, step=3):
    """Similarity of two same-size pictures in dB (higher = closer; above ~30 dB is hard to tell apart)."""
    import math
    wa, ha, ca, a = png_read(path_a)
    wb, hb, cb, b = png_read(path_b)
    if (wa, ha) != (wb, hb):
        return 0.0
    se = n = 0
    for i in range(0, wa * ha, step):
        for k in range(3 if min(ca, cb) >= 3 else 1):
            d = a[i * ca + k] - b[i * cb + k]
            se += d * d
            n += 1
    if not se:
        return 99.0
    return 10 * math.log10(255 * 255 / (se / n))


def open_file(path):
    if RT.noninteractive:
        return
    opener = "open" if IS_MAC else ("xdg-open" if shutil.which("xdg-open") else None)
    if opener:
        with contextlib.suppress(OSError):
            subprocess.Popen([opener, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


# --------------------------------------------------------------------------
# Generating pictures (with self-adjustment on failure)
# --------------------------------------------------------------------------
def history_add(rec):
    if RT.read_only:
        return
    with contextlib.suppress(OSError):
        os.makedirs(PATHS.data, exist_ok=True)
        with open(PATHS.history_f, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def perf_add(rec):
    data = load_json(PATHS.perf_f, [])
    data.append(rec)
    save_json(PATHS.perf_f, data[-200:])


def perf_last(model=None, kind=None):
    for r in reversed(load_json(PATHS.perf_f, [])):
        if isinstance(r, dict) and (model is None or r.get("model") == model) and (kind is None or r.get("kind") == kind):
            return r
    return None


def prepare_model(settings, hw, mi=None, quiet=False):
    """Check the chosen model and find its companion files. Returns (mi, comps) or (None, None) with a message."""
    mi = mi or current_model_info(settings)
    if not mi:
        err("No model is chosen. Put a model in models/checkpoints (or models/diffusion_models) and pick it "
            "(Manual Settings -> Model, or menu 5).", code="models_missing")
        return None, None
    why = model_problem(mi)
    if why:
        err(f"{mi['name']}: {why}.")
        return None, None
    folder = comfy_folder(mi["path"])
    if mi.get("all_in_one") and folder not in ("checkpoints",):
        err(f"{mi['name']} is a full checkpoint: move it to models/checkpoints/.")
        return None, None
    if not mi.get("all_in_one") and folder not in ("diffusion_models", "unet"):
        err(f"{mi['name']} contains only the diffusion model: move it to models/diffusion_models/.")
        return None, None
    comps, missing = companions(mi, settings, hw)
    if missing:
        err(f"{mi['name']} ({family_spec(mi)['label']}) also needs:", code="models_missing")
        for r in missing:
            print("     - " + role_help(r))
        print("    Menu 5 (Models) can download the usual files.")
        return None, None
    return mi, comps


def remember_fix(settings, key, value, why, scope="model"):
    """A setting Misa changed by itself after a failure: saved (for this picture model, or for 3D on this PC) and
    said once, plainly."""
    settings[key] = value
    save_settings(settings)
    label = next((lab for lab, k, _ in SETTING_ROWS if k == key), key)
    if scope == "3d":
        st = load_state()
        st.setdefault("fixes_3d", {})[key] = {"value": value, "why": why, "time": time.strftime("%Y-%m-%d %H:%M")}
        save_state(st)
        warn(f"Adjusted for 3D on this PC: {label} = {_fmt(value)} ({why}). Manual Settings can change it back.")
        return
    remember_profile(settings, fix=(key, value, why))
    warn(f"Adjusted for this model: {label} = {_fmt(value)} ({why}). Manual Settings can change it back.")


def active_fixes(settings):
    """Automatic changes still in force for the current model (a fix the user changed back no longer counts)."""
    p = load_profiles().get(model_key(settings.get("model"))) or {}
    out = []
    for k, f in (p.get("auto_fixes") or {}).items():
        if isinstance(f, dict) and k in DEFAULT_SETTINGS and settings.get(k) == f.get("value"):
            out.append((k, f.get("value"), f.get("why", ""), f.get("time", "")))
    return out


def generate_once(settings, hw, prompt, negative="", seed=None, count=1, graph=None, quiet=False, plan=None,
                  mi=None, comps=None, prefix="Misa", check=True, init=None, denoise=0.6, upscale=False):
    """Make `count` pictures. Self-adjusts once per failure kind (memory, black image) and remembers the fix.
    Returns a list of saved file paths (empty on failure)."""
    tried = set()
    blank_was = None
    if prefix == "Misa" and settings.get("date_folders"):
        prefix = time.strftime("%Y-%m-%d") + "/Misa"
    seed = random.randint(0, 2**31 - 1) if seed is None else int(seed)
    if upscale and graph is not None:
        warn("--upscale works with Misa's own pictures, not with a saved workflow (add an upscale node to the workflow).")
        upscale = False
    up = upscaler_name() if upscale else None
    if up == "lanczos" and not quiet:
        info("No upscale model in models/upscale_models, so the picture is enlarged by plain resizing "
             "(menu 5 -> Download a starter model -> upscaler for a sharper result).")
    files = []
    first = 0                                    # pictures before this one are done (a retry does not repeat them)
    while True:
        if graph is None:
            mi, comps = (mi, comps) if mi else prepare_model(settings, hw, quiet=quiet)
            if not mi:
                return []
        plan_now = plan or compute_plan(settings, hw, mi)
        port = ensure_server(settings, hw, plan_now, quiet=quiet)
        if not port:
            return []
        try:
            for i in range(first, count):
                s = seed + i
                g = graph if graph is not None else build_graph(mi, plan_now, prompt, negative, s, settings, comps, prefix,
                                                                init=init, denoise=denoise, upscale=up)
                if graph is not None:
                    g, _ = fill_workflow(graph, prompt, negative or None, s, prefix=prefix)
                if not quiet:
                    info(f"Picture {i + 1}/{count}, seed {s} ...")
                t0 = time.time()
                before = log_size()
                stage("picture", f"Making picture {i + 1} of {count}", before)
                pid = queue_prompt(settings, g, port)
                entry = wait_result(settings, pid, port, show=not quiet, since=before)
                dt = time.time() - t0
                new = output_files(entry)
                blank = check and new and graph is None and image_is_blank(new[0])
                if blank and "blank" not in tried and settings.get("vae_precision") != "fp32":
                    tried.add("blank")
                    blank_was = settings.get("vae_precision")
                    warn("The picture came out black (a known half-precision VAE problem on some cards).")
                    remember_fix(settings, "vae_precision", "fp32", "black pictures with the default VAE precision")
                    plan = None
                    raise _Retry()
                if blank and "blank" in tried and blank_was is not None:
                    settings["vae_precision"] = blank_was          # fp32 did not help: the fix was wrong, undo it
                    save_settings(settings)
                    remember_profile(settings)
                    warn("Still blank with a full-precision VAE, so that was not the cause (setting restored). "
                         "Check the model file and the prompt; menu 10 shows other problems.")
                    blank_was = None
                elif not blank and "blank" in tried and blank_was is not None:
                    blank_was = None                               # the fix worked: keep it
                files += new
                for p in new:
                    if not quiet:
                        ok(f"Saved {rel_to_root(p)}  ({dt:.1f} s)")
                history_add({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "prompt": prompt, "negative": negative,
                             "seed": s, "model": model_key(mi["name"]) if mi else "workflow", "files": [rel_to_root(p) for p in new],
                             "seconds": round(dt, 2), "gen": plan_now["gen"] if graph is None else None})
                if graph is None:
                    perf_add({"kind": "generate", "model": model_key(mi["name"]), "gpu": plan_now.get("gpu"),
                              "seconds": round(dt, 2), "steps": plan_now["gen"]["steps"],
                              "size": f"{plan_now['gen']['width']}x{plan_now['gen']['height']}",
                              "time": time.strftime("%Y-%m-%d %H:%M:%S")})
                first = i + 1
            return files
        except _Retry:
            continue
        except ComfyError as e:
            err("ComfyUI refused the job: " + str(e))
            print("    " + ("Open the workflow in the ComfyUI GUI (menu 2): the node marked red is the problem." if graph is not None
                            else "Menu 10 (Status) lists missing model files; Manual Settings -> Diagnostic report "
                                 "makes a file to send."))
            return files
        except RuntimeError as e:
            kind, msg, _ = classify_failure(str(e) + "\n" + log_since_start()[-3000:])
            if kind == "memory" and graph is None:
                fix = memory_fallback(settings, plan_now, tried)
                if fix:
                    key, value, why = fix
                    with contextlib.suppress(ComfyError, *NET_ERRORS):
                        api(settings, "/free", {"unload_models": True, "free_memory": True}, port=port)
                    remember_fix(settings, key, value, why)
                    plan = None
                    continue
            err(f"The picture failed: {e}", code=kind if kind != "unknown" else None)
            if kind != "unknown":
                print(f"    ({msg})")
            if kind == "gpu_fault":
                print(GPU_FAULT_HELP)
            if kind == "memory" and "width" in RT.overrides:
                print("    The size given with --size is too big for this card; try a smaller one.")
            elif kind == "memory" and graph is None:
                print("    Misa already tried everything it can change for this model" + (f" ({', '.join(sorted(tried))})" if tried else "")
                      + ".\n    Next: close other programs that use the graphics card, pick a smaller or fp8 model (menu 5),\n"
                      "    or set a smaller picture size in Manual Settings.")
            return files


class _Retry(Exception):
    pass


def memory_fallback(settings, plan, tried):
    """Next thing to try after running out of graphics memory, cheapest loss first."""
    g = plan["gen"]
    steps = []
    if not g["vae_tiled"]:
        steps.append(("vae_tiled", "on", "ran out of memory; decode in tiles"))
    if g["weights"] == "default" and plan["family"] in ("flux_dev", "flux_schnell", "chroma", "flux2", "zimage",
                                                         "qwen_image", "lumina2") and settings.get("weights") == "auto":
        steps.append(("weights", "fp8_e4m3fn", "ran out of memory; store the weights in fp8"))
    if plan["vram_mode"] in ("normal", "high", "gpu_only"):
        steps.append(("vram_mode", "low", "ran out of memory; ComfyUI low-memory mode"))
    if max(g["width"], g["height"]) > 640 and "width" not in RT.overrides:
        steps.append(("width", str(_round8(g["width"] * 0.75)), "ran out of memory; smaller picture"))
    for key, value, why in steps:
        if key not in tried:
            tried.add(key)
            if key == "width":
                settings["height"] = str(_round8(g["height"] * 0.75))
            return key, value, why
    return None


# --------------------------------------------------------------------------
# 3D models: TRELLIS.2 through ComfyUI's own nodes (no custom nodes, no CUDA-only extensions)
# --------------------------------------------------------------------------
MIN_COMFY_3D = (0, 34, 0)          # first ComfyUI release with native TRELLIS.2 / Pixal3D nodes

# (role, folders it may live in, header keys that identify it (any of them, matched as a name suffix), plain label)
ROLES_3D = (
    ("trellis2", ("diffusion_models", "unet"), ("img2shape.t_embedder.mlp.0.weight",), "TRELLIS.2 diffusion model"),
    ("shape_vae", ("vae",), ("shape_dec.blocks.1.16.to_subdiv.weight",), "TRELLIS.2 shape VAE"),
    ("texture_vae", ("vae",), ("txt_dec.blocks.3.4.conv2.weight",), "TRELLIS.2 texture VAE"),
    ("dino", ("clip_vision",), ("layer.23.attention.o_proj.bias",), "DINOv3 image encoder (clip_vision)"),
    ("bg_removal", ("background_removal",), ("bb.layers.1.blocks.0.attn.relative_position_index",
                                             "decoder.pyramid_necks.0.weight"), "background removal (BiRefNet)"),
)
# Pixal3D (pixel-aligned, same decoders as TRELLIS.2): its own diffusion models plus MoGe for the camera angle.
ROLES_PIXAL3D = (
    ("pixal3d", ("diffusion_models", "unet"), (), "Pixal3D diffusion model"),
    ("pixal3d_mv", ("diffusion_models", "unet"), (), "Pixal3D multi-view diffusion model"),
    ("moge", ("geometry_estimation",), (), "MoGe camera/geometry model"),
)
ROLE_LABEL_3D = {r: lab for r, _, _, lab in ROLES_3D + ROLES_PIXAL3D}


def _has_key(keys, suffix):
    return any(k == suffix or k.endswith("." + suffix) for k in keys)


def info_3d(path):
    """What a file is for the 3D pipeline: {'role', 'int8', 'pixal3d', 'texture', 'error'} from its header only."""
    try:
        st = os.stat(path)
    except OSError as e:
        return {"path": path, "error": f"cannot read it ({e.strerror or e})"}
    ck = ("3d", path, st.st_size, int(st.st_mtime))
    if ck in RT.model_cache:
        return RT.model_cache[ck]
    out = {"path": path, "name": os.path.basename(path), "mb": st.st_size / 2**20}
    try:
        hdr = read_safetensors_header(path)
    except (ValueError, OSError) as e:
        out["error"] = str(e)
        RT.model_cache[ck] = out
        return out
    keys = [k for k in hdr if k != "__metadata__"]
    folder = comfy_folder(path)
    for role, folders, ids, _ in ROLES_3D:
        if folder in folders and any(_has_key(keys, s) for s in ids):
            out["role"] = role
            break
    if out.get("role") == "trellis2":
        out["pixal3d"] = _has_key(keys, "img2shape.blocks.0.cross_attn.proj_linear.weight")
        out["texture"] = _has_key(keys, "shape2txt.t_embedder.mlp.0.weight")
        out["int8"] = any(isinstance(v, dict) and v.get("dtype") in ("I8", "U8") for k, v in hdr.items()
                          if k != "__metadata__") or "int8" in out["name"].lower()
        # Record stored tensor formats, not a claim about the inference device's math.
        dtypes = {v.get("dtype") for k, v in hdr.items() if k != "__metadata__" and isinstance(v, dict)}
        out["precision"] = ("int8" if dtypes & {"I8", "U8"} else "bf16" if "BF16" in dtypes
                            and dtypes <= {"BF16", "F32", "I64", "I32", "BOOL"} else "other")
        if out["pixal3d"]:                    # same layout for one and four views; the file name tells them apart
            out["role"] = "pixal3d_mv" if re.search(r"multi[-_ ]?view", out["name"], re.I) else "pixal3d"
    elif not out.get("role") and folder == "geometry_estimation" and any(
            k.startswith(("backbone.", "encoder.backbone.")) for k in keys):
        out["role"] = "moge"
    RT.model_cache[ck] = out
    return out


def scan_3d():
    """Every usable file per role: {role: [info, ...]} (shape-only TRELLIS.2/Pixal3D files are left out)."""
    found = {}
    seen = set()
    for _, folders, _, _ in ROLES_3D + ROLES_PIXAL3D:
        for sub in folders:
            if sub in seen:
                continue
            seen.add(sub)
            for p in _walk_models(sub):
                if not p.lower().endswith(".safetensors"):
                    continue
                mi = info_3d(p)
                r = mi.get("role")
                if not r or mi.get("error") or (r in ("trellis2", "pixal3d", "pixal3d_mv") and not mi.get("texture")):
                    continue
                found.setdefault(r, []).append(mi)
    return found


def models_3d(settings):
    """(chosen {role: info}, missing roles) for the current settings. The TRELLIS.2 file is the one set in Manual
    Settings, else the INT8 one (smaller, the ComfyUI template's choice), else any."""
    found = scan_3d()
    chosen = {}
    want = settings.get("model_3d")
    for role, items in found.items():
        items = sorted(items, key=lambda m: m["name"])
        if role == "trellis2":
            pick = next((m for m in items if want and os.path.abspath(os.path.join(PATHS.root, want)) == os.path.abspath(m["path"])), None)
            pick = pick or next((m for m in items if m.get("int8")), None) or items[0]
        elif role in ("pixal3d", "pixal3d_mv"):
            pick = next((m for m in items if m.get("int8")), None) or items[0]
        elif role == "moge":
            pick = next((m for m in items if "moge_2" in m["name"]), None) or items[0]
        elif role == "bg_removal":
            pick = next((m for m in items if m["name"] == "birefnet.safetensors"), items[0])
        else:
            pick = items[0]
        precision = RT.overrides.get("precision_3d")
        if precision and role in ("pixal3d", "pixal3d_mv", "trellis2") and pick.get("precision") != precision:
            pick = next((m for m in items if m.get("precision") == precision), pick)
        chosen[role] = pick
    eng = engine_3d(settings, chosen)
    needed = [r for r, _, _, _ in ROLES_3D if r != "bg_removal" or settings.get("remove_bg_3d")]
    if eng == "pixal3d":                      # Pixal3D replaces the TRELLIS.2 diffusion model and adds MoGe
        needed = [r for r in needed if r != "trellis2"] + ["pixal3d", "moge"]
    return chosen, [r for r in needed if r not in chosen]


def engine_3d(settings, chosen=None):
    """'pixal3d' or 'trellis2'. auto = Pixal3D when its files are there (its front matches the picture pixel for
    pixel; same decoders and memory as TRELLIS.2), else TRELLIS.2. A hand-set engine is kept even when files are
    missing, so the message names them."""
    want = (RT.overrides.get("engine_3d") or settings.get("engine_3d") or "auto")
    if want in ("pixal3d", "trellis2"):
        return want
    chosen = scan_3d() if chosen is None else chosen
    return "pixal3d" if chosen.get("pixal3d") and chosen.get("moge") else "trellis2"


def multiview_3d(settings, chosen):
    """True when view sets go to Pixal3D multi-view. It needs its own file and the files shared with TRELLIS.2, not
    Pixal3D's single-picture model or MoGe (its cameras are fixed). Off when TRELLIS.2 is chosen by hand."""
    want = RT.overrides.get("engine_3d") or settings.get("engine_3d") or "auto"
    return want != "trellis2" and "pixal3d_mv" in chosen


def comfy_version_tuple():
    v = comfy_version()
    m = re.match(r"v?(\d+)\.(\d+)\.(\d+)", v or "")
    return tuple(int(x) for x in m.groups()) if m else None


def compute_plan3d(settings, hw, plan):
    """The 3D job's values from settings + the card: resolution, texture size, triangle budget. Pure function.
    Hand-set values win; RT.overrides (command line) win over both."""
    if RT.overrides:
        settings = dict(settings, **RT.overrides)
    free = plan.get("free_mb") or 0
    cpu = plan.get("vram_mode") == "cpu"
    notes = []
    # Cap automatic 3D detail at the OS snapshot. The desktop reserve already covers some usage.
    # Cached torch free memory may be from another session. APU carve-outs exclude shared RAM.
    gpu = pick_gpu(hw) or {}
    available = gpu.get("free_mb")
    cards = [g for g in (hw.get("gpus") or []) if g.get("vendor") == "amd"]
    capped = (not cpu and gpu.get("vendor") == "amd" and not gpu.get("unified") and len(cards) == 1
            and isinstance(available, int) and 0 <= available < free
            and (settings.get("res3d") == "auto" or settings.get("texture_size_3d") == "auto"))
    if capped:
        free = available
        notes.append(f"automatic 3D detail uses the AMD memory reading at detection ({free} MiB free)")
    res = settings.get("res3d")
    if res == "auto":
        # 1536 is the resolution ComfyUI's own template uses (the most detail); it needs a 24 GB-class card. 1024 is
        # the middle, small cards and the CPU start at 512. Running out of memory steps down once and is remembered.
        res = 512 if cpu or ((capped or free) and free < 14000) else (1536 if free >= 20000 else 1024)
        if res == 512 and not cpu:
            notes.append(f"3D resolution 512 (the card has {human_mb(free)} free; 1024 wants about 14 GB)")
        elif not free and not cpu:            # unknown free memory is not plenty: the middle, never 1536
            notes.append("3D resolution 1024 (the card's free memory is unknown; running out steps down by itself)")
    res = int(res)
    tex = settings.get("texture_size_3d")
    if tex == "auto":
        tex = 1024 if cpu or not free or free < 10000 else 2048
    tex = int(tex)
    texture = bool(settings.get("texture_3d"))
    faces = int(settings.get("faces_3d"))
    return {"res": res, "texture": texture, "texture_size": tex, "faces": faces,
            "bake": bool(settings.get("bake_3d")) and texture, "remove_bg": bool(settings.get("remove_bg_3d")),
            "remesh": (1024 if RT.overrides.get("character_3d") else 768) if res >= 1024 else 512,
            "engine": engine_3d(settings), "notes": notes}


MV_VIEWS = ("front", "left", "back", "right")    # Pixal3DMultiViewConditioning's inputs, 90 degrees apart


def build_graph3d(models, p3, image, seed, prefix="misa-3d/asset", views=None):
    """ComfyUI API graph for picture -> textured mesh -> GLB, following ComfyUI's own templates
    (3d_pixal3d_trellis2_image_to_model: TRELLIS.2 or Pixal3D branch; 3d_pixal3d_multi_views when `views` maps
    front/left/back/right to staged pictures): structure -> shape (-> upsample) -> texture, then remesh, decimate
    to the triangle budget, UV unwrap, bake PBR + normal + AO maps from the dense mesh, save GLB."""
    n = {}

    def add(nid, cls, **inputs):
        n[str(nid)] = {"class_type": cls, "inputs": inputs}
        return str(nid)

    name = lambda role: comfy_name(models[role]["path"])
    pixal = p3.get("engine") == "pixal3d"
    views = {k: v for k, v in (views or {}).items() if v and k in MV_VIEWS} if pixal else {}

    def cut_out(img_id, base):
        """(cropped 1024 x 1024 picture) for one LoadImage: background removed (or its own alpha), square crop."""
        if p3["remove_bg"]:
            if "2" not in n:
                add(2, "LoadBackgroundRemovalModel", bg_removal_name=name("bg_removal"))
            add(base + 1, "RemoveBackground", bg_removal_model=["2", 0], image=[img_id, 0])
            mask = [str(base + 1), 0]
        else:                                 # the picture's own transparency (LoadImage's mask is 1 - alpha)
            add(base + 2, "InvertMask", mask=[img_id, 1])
            mask = [str(base + 2), 0]
        add(base + 3, "ImageCropToMask", images=[img_id, 0], masks=mask, width=1024, height=1024, pad_factor=1.1,
            grow_mask=0, background="#000000")
        return [str(base + 3), 0]

    add(5, "CLIPVisionLoader", clip_name=name("dino"))
    if views:                                 # Pixal3D multi-view: one LoadImage + cut-out per view
        conds = {}
        for i, v in enumerate(MV_VIEWS):
            if v in views:
                add(60 + 10 * i, "LoadImage", image=views[v])
                conds[v] = cut_out(str(60 + 10 * i), 60 + 10 * i)
        add(6, "Pixal3DMultiViewConditioning", clip_vision_model=["5", 0], fov=20.0, **conds)
        add(7, "UNETLoader", unet_name=name("pixal3d_mv"), weight_dtype="default")
    else:
        add(1, "LoadImage", image=image)
        src = ["1", 0]
        if p3.get("upscale") and p3["remove_bg"]:   # a small subject: 4x real detail before the 1024 px crop
            add(45, "UpscaleModelLoader", model_name=p3["upscale"])
            add(46, "ImageUpscaleWithModel", upscale_model=["45", 0], image=["1", 0])
            src = ["46", 0]
        if p3["remove_bg"]:
            add(2, "LoadBackgroundRemovalModel", bg_removal_name=name("bg_removal"))
            add(3, "RemoveBackground", bg_removal_model=["2", 0], image=src)
            mask = ["3", 0]
        else:                                 # the picture's own transparency (LoadImage's mask is 1 - alpha)
            add(41, "InvertMask", mask=["1", 1])
            mask = ["41", 0]
        add(4, "ImageCropToMask", images=src, masks=mask, width=1024, height=1024, pad_factor=1.1, grow_mask=0,
            background="#000000")
        if pixal:                             # the camera angle of the picture (MoGe) places each pixel in 3D
            add(50, "LoadMoGeModel", model_name=name("moge"))
            add(51, "MoGeInference", moge_model=["50", 0], image=["4", 0], resolution_level=9, fov_x_degrees=0.0,
                batch_size=4, force_projection=True, apply_mask=True, refine_steps=3)
            add(52, "MoGeGeometryToFOV", moge_geometry=["51", 0], axis="horizontal", unit="degrees")
            add(6, "Pixal3DConditioning", clip_vision_model=["5", 0], image=["4", 0], camera_angle_x=["52", 0])
            add(7, "UNETLoader", unet_name=name("pixal3d"), weight_dtype="default")
        else:
            add(6, "Trellis2Conditioning", clip_vision_model=["5", 0], image=["4", 0])
            add(7, "UNETLoader", unet_name=name("trellis2"), weight_dtype="default")
    # sampling as the template ("to match the original default pipeline behaviour")
    add(8, "CFGOverride", model=["7", 0], cfg=1.0, start_percent=0.667, end_percent=1.0)
    add(9, "RescaleCFG", model=["8", 0], multiplier=0.7)
    add(10, "ModelSamplingSD3", model=["9", 0], shift=5.0)
    add(11, "EmptyTrellis2LatentStructure", batch_size=1)
    add(12, "KSampler", model=["10", 0], seed=seed, steps=12, cfg=7.5, sampler_name="euler", scheduler="normal",
        positive=["6", 0], negative=["6", 1], latent_image=["11", 0], denoise=1.0)
    add(13, "VAELoader", vae_name=name("shape_vae"))
    add(14, "VaeDecodeStructureTrellis2", samples=["12", 0], vae=["13", 0], resolution="32")
    add(15, "Trellis2ShapeStage", positive=["6", 0], negative=["6", 1], voxel=["14", 0])
    add(16, "CFGOverride", model=["7", 0], cfg=1.0, start_percent=0.769, end_percent=1.0)
    add(17, "RescaleCFG", model=["16", 0], multiplier=0.5)
    add(18, "KSampler", model=["17", 0], seed=seed + 1, steps=20, cfg=7.5, sampler_name="euler", scheduler="normal",
        positive=["15", 0], negative=["15", 1], latent_image=["15", 2], denoise=1.0)
    shape, cond = ["18", 0], "15"
    if p3["res"] >= 1024:
        add(19, "Trellis2UpsampleStage", positive=["15", 0], negative=["15", 1], shape_latent=["18", 0], vae=["13", 0],
            target_resolution=int(p3["res"]))
        add(20, "KSampler", model=["17", 0], seed=seed + 2, steps=12, cfg=7.5, sampler_name="euler", scheduler="simple",
            positive=["19", 0], negative=["19", 1], latent_image=["19", 2], denoise=1.0)
        shape, cond = ["20", 0], "19"
    add(21, "VaeDecodeShapeTrellis", samples=shape, vae=["13", 0])
    add(30, "RemeshMesh", mesh=["21", 0], resolution=int(p3["remesh"]), sign_mode="solid", **{
        "sign_mode.fill": 20.0, "sign_mode.qef": False}, band=1.0, project_back=0.0, fix_poles=False, smooth_iters=20,
        drop_small_components=0.01, precluster_max_verts=20000000)
    add(31, "DecimateMesh", mesh=["30", 0], target_face_count=int(p3["faces"]), placement_mode="midpoint")
    add(32, "MeshSmoothNormals", mesh=["31", 0], crease_angle=180.0)
    final = ["32", 0]
    if p3["texture"]:
        tex = int(p3["texture_size"])
        add(22, "Trellis2TextureStage", positive=[cond, 0], negative=[cond, 1], shape_latent=shape)
        add(23, "KSampler", model=["7", 0], seed=seed + 3, steps=12, cfg=1.0, sampler_name="euler", scheduler="normal",
            positive=["22", 0], negative=["22", 1], latent_image=["22", 2], denoise=1.0)
        add(24, "VAELoader", vae_name=name("texture_vae"))
        add(25, "VaeDecodeTextureTrellis", samples=["23", 0], vae=["24", 0], shape_subdivides=["21", 1])
        add(33, "UnwrapMesh", mesh=["32", 0], segmenter="pec", resolution=tex, padding=1, weld_distance=0.0002)
        add(34, "BakeTextureFromVoxel", mesh=["33", 0], voxel_colors=["25", 0], texture_size=tex, reference_mesh=["21", 0])
        maps = {"base_color": ["34", 0], "metallic": ["34", 1], "roughness": ["34", 2]}
        if p3["bake"]:
            add(35, "BakeNormalMapFromMesh", low_poly=["33", 0], high_poly=["30", 0], resolution=tex, cage_distance=0.05,
                ignore_backfaces=True)
            add(36, "BakeAmbientOcclusion", low_poly=["33", 0], high_poly=["30", 0], resolution=min(tex, 1024),
                samples=64, max_distance=0.71, strength=1.0, bias=0.01)
            maps.update(normal_map=["35", 0], occlusion=["36", 0])
        add(37, "ApplyTextureToMesh", mesh=["33", 0], **maps)
        add(38, "MeshSmoothNormals", mesh=["37", 0], crease_angle=180.0)
        final = ["38", 0]
    add(40, "SaveGLB", mesh=final, filename_prefix=prefix)
    if p3.get("master"):
        # Preserve the original decoded surface before solidification, smoothing or decimation.
        add(100, "SaveGLB", mesh=["21", 0], filename_prefix=prefix + "_master")
    return n


def graph_views3d(graph):
    """{view: picture} that a 3D graph really gives the shape model, read back from its links. {"front": picture} for a
    model that takes one picture."""
    def picture(link):
        """The LoadImage behind a link. More than one, or none, is an error."""
        found, todo, seen = set(), [link], set()
        while todo:
            node = str(todo.pop()[0])
            if node in seen:
                continue
            seen.add(node)
            item = graph[node]
            if item["class_type"] == "LoadImage":
                found.add(item["inputs"]["image"])
            todo += [v for v in item["inputs"].values() if isinstance(v, list) and len(v) == 2 and str(v[0]) in graph]
        if len(found) != 1:
            raise ValueError(f"a view of the 3D job comes from {len(found)} pictures")
        return found.pop()
    cond = [x for x in graph.values() if x["class_type"] in
            ("Pixal3DMultiViewConditioning", "Pixal3DConditioning", "Trellis2Conditioning")]
    if len(cond) != 1:
        raise ValueError("the 3D job has no single place where the pictures enter")
    inputs = cond[0]["inputs"]
    if cond[0]["class_type"] == "Pixal3DMultiViewConditioning":
        return {v: picture(inputs[v]) for v in MV_VIEWS if v in inputs}
    return {"front": picture(inputs["image"])}


def check_views3d(views):
    """Refuse a set of named views that cannot be what it says: {view: file}. Returns pairs that are one picture: fine
    for a crate, a mistake for a person. Names alone cannot show that left and right are exchanged; feet can (see
    sheet_views)."""
    unknown = sorted(set(views) - set(MV_VIEWS))
    if unknown:
        raise ValueError("unknown view: " + ", ".join(unknown) + " (use front, left, back, right)")
    if "front" not in views:
        raise ValueError("the front view is missing")
    if len(views) < 2:
        raise ValueError("several views need the front and at least one more")
    seen, same = {}, []
    for v, path in views.items():
        sha = file_sha256(path)
        if sha in seen:
            same.append((seen[sha], v))
        seen.setdefault(sha, v)
    return same


def saved_files(entry, kind="images"):
    """Paths of the files a finished prompt saved under Misa's outputs/ ('images' or '3d')."""
    out = []
    for node in (entry.get("outputs") or {}).values():
        for im in node.get(kind) or []:
            if not isinstance(im, dict) or im.get("type", "output") != "output":
                continue
            p = os.path.abspath(os.path.join(PATHS.outputs, im.get("subfolder") or "", im.get("filename") or ""))
            if os.path.commonpath([p, os.path.abspath(PATHS.outputs)]) == os.path.abspath(PATHS.outputs) and os.path.isfile(p):
                out.append(p)
    return out


def reconstruction_outputs(entry, master):
    """Resolve both products by node ID. Never infer roles from completion order."""
    if not master:
        return saved_files(entry, "3d"), None
    def output(node):
        result = (entry.get("outputs") or {}).get(node, {})
        files = saved_files({"outputs": {node: result}}, "3d")
        if len(files) != 1 or not files[0].lower().endswith(".glb"):
            raise RuntimeError(f"Expected one GLB from output node {node}")
        return files[0]
    game, dense = output("40"), output("100")
    if os.path.samefile(game, dense) or file_sha256(game) == file_sha256(dense):
        raise RuntimeError("The master and game outputs are the same model")
    # Each save node writes under its own name (build_graph3d), so exchanged results show.
    stem = lambda p: re.sub(r"_\d+_?\.glb$", "", os.path.basename(p), flags=re.I)
    if stem(dense) != stem(game) + "_master":
        raise RuntimeError(f"The master and game outputs are exchanged ({os.path.basename(dense)} came from the master node)")
    report = glb_info(dense)
    if not report["ok"] or not report.get("triangles"):
        raise RuntimeError("Invalid dense GLB from the shape decoder")
    return [game], (dense, report["triangles"])


def memory_fallback3d(settings, p3, plan, tried):
    """Next thing to try after a 3D job ran out of graphics memory, cheapest loss first. Command-line values
    (--res, --texture-size) are the person's choice and are not changed."""
    steps = []
    if p3["res"] > 1024 and "res3d" not in RT.overrides:
        steps.append(("res3d", "1024", "ran out of memory; 3D resolution 1024"))
    if plan.get("vram_mode") in ("normal", "high", "gpu_only"):
        steps.append(("vram_mode", "low", "ran out of memory; ComfyUI low-memory mode"))
    if p3["res"] > 512 and "res3d" not in RT.overrides:
        steps.append(("res3d", "512", "ran out of memory; 3D resolution 512"))
    if p3["texture"] and p3["texture_size"] > 1024 and "texture_size_3d" not in RT.overrides:
        steps.append(("texture_size_3d", "1024", "ran out of memory; 1024 px textures"))
    if p3["bake"]:
        steps.append(("bake_3d", False, "ran out of memory; no normal/AO map bake"))
    for key, value, why in steps:
        if (key, str(value)) not in tried:
            tried.add((key, str(value)))
            return key, value, why
    return None


def asset_slug(text):
    s = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")[:40].strip("_")
    return s or "asset"


ASSET_ID = re.compile(r"^[a-z0-9][a-z0-9_]{0,59}$")


def valid_asset_id(aid):
    """An asset id is a folder name Misa made (asset_slug + _NNN): no paths, no dots, nothing else."""
    return isinstance(aid, str) and bool(ASSET_ID.match(aid))


def new_asset_id(base):
    base = asset_slug(base)
    os.makedirs(PATHS.assets, exist_ok=True)
    for i in range(1, 10000):
        aid = f"{base}_{i:03d}"
        if not os.path.exists(os.path.join(PATHS.assets, aid)):
            return aid
    raise RuntimeError("too many assets with this name")


def list_assets():
    """[(asset id, qa dict or {})] newest first."""
    out = []
    with contextlib.suppress(OSError):
        for d in os.listdir(PATHS.assets):
            p = os.path.join(PATHS.assets, d)
            if os.path.isdir(p) and os.path.isfile(os.path.join(p, "spec.json")):
                out.append((os.path.getmtime(p), d, load_json(os.path.join(p, "qa.json"), {})))
    return [(d, q if isinstance(q, dict) else {}) for _, d, q in sorted(out, reverse=True)]


def ready_3d(settings):
    """True when the engine and the 3D models are there; otherwise says what is missing and how to get it."""
    v = comfy_version_tuple()
    if not engine_installed():
        err("ComfyUI is not installed yet: start ./misa.sh once (or ./misa.sh --yes 7).", code="not_installed")
        return False
    if v and v < MIN_COMFY_3D:
        err(f"ComfyUI {comfy_version()} is too old for TRELLIS.2 (needs {'.'.join(map(str, MIN_COMFY_3D))} or newer): "
            "menu 7 (Update) installs the newest release, tested.", code="engine_old")
        return False
    _, missing = models_3d(settings)
    if missing:
        err("The 3D models are not all there. Missing:", code="models_missing")
        for r in missing:
            print(f"     - {ROLE_LABEL_3D[r]}")
        which = "Pixal3D 3D set" if set(missing) <= {"pixal3d", "moge"} else "TRELLIS.2 3D set"
        print(f"    Menu 5 -> Download a starter model -> '{which}' gets them (checked with SHA256)."
              + ("\n    Or Manual Settings -> 3D: engine = trellis2." if which.startswith("Pixal3D") else ""))
        return False
    return True


FIGURES_SCRIPT = r"""
# Misa: find separate figures side by side (a turnaround sheet). Columns that are all background split figures.
import json, sys
from PIL import Image
src, out = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
im = Image.open(src)
im.load()
rgba = im.convert("RGBA")
w, h = rgba.size
small = rgba.resize((max(1, min(w, 600)), max(1, round(h * min(w, 600) / w))))
sw, sh = small.size
px = small.load()
border = [px[x, 0] for x in range(sw)] + [px[x, sh - 1] for x in range(sw)] + [px[0, y] for y in range(sh)] + [px[sw - 1, y] for y in range(sh)]
opaque = [b for b in border if b[3] > 16]
transparent = len(opaque) < len(border) * 0.5
def med(i):
    v = sorted(b[i] for b in opaque) or [0]
    return v[len(v) // 2]
bg = (med(0), med(1), med(2))
def filled_px(x, y):
    r, g, b, a = px[x, y]
    return (a > 40) if transparent else (abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2]) > 60 and a > 40)
def filled(x):
    return sum(1 for y in range(sh) if filled_px(x, y)) > max(1, sh // 100)
cols = [filled(x) for x in range(sw)]
runs, start = [], None
for x, f in enumerate(cols + [False]):
    if f and start is None:
        start = x
    elif not f and start is not None:
        runs.append([start, x])
        start = None
merged = []
for r in runs:                               # gaps under 1.5 % of the width belong to the same figure
    if merged and r[0] - merged[-1][1] < sw * 0.015:
        merged[-1][1] = r[1]
    else:
        merged.append(r)
figs = [r for r in merged if r[1] - r[0] >= sw * 0.06]
def facing(x0, x1):
    # a side view: the toes point where the figure faces, so the feet's middle sits ahead of the shins' middle
    rows = [y for y in range(sh) if any(filled_px(x, y) for x in range(x0, x1))]
    if not rows:
        return None
    top, bot = rows[0], rows[-1]
    hgt = bot - top + 1
    def mid(y0, y1):
        xs = [x for y in range(y0, y1) for x in range(x0, x1) if filled_px(x, y)]
        return sum(xs) / len(xs) if xs else None
    feet, shins = mid(bot - max(2, hgt // 30), bot + 1), mid(top + int(hgt * 0.84), top + int(hgt * 0.91))
    if feet is None or shins is None:
        return None
    d = (feet - shins) / max(1, x1 - x0)
    return "right" if d > 0.06 else "left" if d < -0.06 else None
def shape(x0, x1):
    # a standing character: taller than wide, with legs (two runs of filled pixels near the bottom) or a head (the
    # top narrower than the shoulders below it). Cheap and rough: the menu asks, the command line has --kind.
    rows = [y for y in range(sh) if any(filled_px(x, y) for x in range(x0, x1))]
    if not rows:
        return None
    top, bot = rows[0], rows[-1]
    hgt, wid = bot - top + 1, x1 - x0
    def runs_at(y):
        n, inside, last_end, gaps = 0, False, None, []
        for x in range(x0, x1 + 1):
            f = x < x1 and filled_px(x, y)
            if f and not inside:
                if last_end is not None:
                    gaps.append(x - last_end)
                n, inside = n + 1, True
            elif not f and inside:
                inside, last_end = False, x
        return n, gaps
    def width(y0, y1):
        best = 0
        for y in range(max(top, y0), min(bot, y1) + 1):
            xs = [x for x in range(x0, x1) if filled_px(x, y)]
            if xs:
                best = max(best, xs[-1] - xs[0] + 1)
        return best
    legs = 0
    for f in (0.90, 0.93, 0.96):
        n, gaps = runs_at(top + int(hgt * f))
        if n >= 2 and max(gaps) >= max(2, wid * 0.04):
            legs += 1
    def narrowest(y0, y1):
        ws = []
        for y in range(max(top, y0), min(bot, y1) + 1):
            xs = [x for x in range(x0, x1) if filled_px(x, y)]
            if xs:
                ws.append(xs[-1] - xs[0] + 1)
        return min(ws) if ws else 0
    # a head: narrower than the shoulders AND a neck under it (a bottle's cap has no neck under it)
    head_w, shoulder_w = width(top, top + int(hgt * 0.12)), width(top + int(hgt * 0.16), top + int(hgt * 0.40))
    neck_w = narrowest(top + int(hgt * 0.08), top + int(hgt * 0.22))
    return {"aspect": round(hgt / max(1, wid), 2), "legs": legs >= 2, "rows": hgt,
            "head": bool(shoulder_w and head_w) and head_w < shoulder_w * 0.7 and neck_w < head_w * 0.8}
small_figs = figs
k = w / sw
figs = [[int(a * k), int(b * k)] for a, b in small_figs]
res = {"width": w, "height": h, "figures": figs, "facing": [facing(a, b) for a, b in small_figs],
       "shapes": [shape(a, b) for a, b in small_figs]}
for sh_ in res["shapes"]:
    if sh_:
        sh_["height_px"] = int(round(sh_.pop("rows") * h / sh)) if sh else 0
if out and len(figs) >= 2:
    res["crops"] = []
    for i, (a, b) in enumerate(figs):
        pad = int((b - a) * 0.12) + 4
        a, b = max(0, a - pad), min(w, b + pad)
        dst = out if i == 0 else out[:-4] + f"-{i + 1}.png"
        rgba.crop((a, 0, b, h)).save(dst)
        res["crops"].append(dst)
    res["crop"] = out
print("MISA_FIGURES " + json.dumps(res))
"""


def split_figures(settings, picture, crop_to=""):
    """{'figures': [[x0, x1], ...], 'crop': path} for a picture with several figures side by side (a character
    turnaround or a sheet of objects), read with ComfyUI's own Pillow; None when it cannot be checked."""
    py = engine_python()
    if not py:
        return None
    out = run_quiet([py, "-c", FIGURES_SCRIPT, os.path.expanduser(picture)] + ([crop_to] if crop_to else []),
                    timeout=120, env=engine_env(settings))
    m = re.search(r"^MISA_FIGURES (\{.*\})\s*$", out, re.M)
    if not m:
        dbg("figure check: " + out[-300:])
        return None
    with contextlib.suppress(ValueError):
        return json.loads(m.group(1))
    return None


VIEW_FILE = re.compile(r"^(?P<name>.+?)[_ -](?P<view>front|left|back|right)\.(png|jpe?g|webp|bmp)$", re.I)


def view_set(path):
    """A set of views delivered as files named <name>_front/_left/_back/_right.png: the _front file (its siblings
    are found next to it), a folder holding them, or a .zip of them. Returns (name, {view: path}) with a front view,
    else None. A zip is unpacked into inputs/ (pictures only, by base name; nothing outside that folder is written)."""
    path = os.path.expanduser(path)
    if os.path.isfile(path) and path.lower().endswith(".zip"):
        dest = os.path.join(PATHS.inputs, "misa-views-" + file_sha256(path)[:32])
        try:
            unpack_views_zip(path, dest)
        except (zipfile.BadZipFile, OSError, RuntimeError, EOFError) as e:
            shutil.rmtree(dest, ignore_errors=True)
            raise ValueError(f"cannot read {os.path.basename(path)}: {e}")
        folder, want = dest, None
    elif os.path.isdir(path):
        folder, want = path, None
    elif os.path.isfile(path) and VIEW_FILE.match(os.path.basename(path)):
        folder, want = os.path.dirname(os.path.abspath(path)), VIEW_FILE.match(os.path.basename(path)).group("name")
    else:
        return None
    sets = {}
    for f in sorted(os.listdir(folder)):
        m = VIEW_FILE.match(f)
        if m and os.path.isfile(os.path.join(folder, f)) and (want is None or m.group("name") == want):
            sets.setdefault(m.group("name"), {}).setdefault(m.group("view").lower(), os.path.join(folder, f))
    sets = {k: v for k, v in sets.items() if "front" in v}
    if not sets:
        return None
    if len(sets) > 1:                         # guessing could make the wrong object: say so and let the user choose
        names = sorted(sets)
        raise ValueError(f"{len(sets)} sets of views in {os.path.basename(path)} ({', '.join(names[:6])}"
                         + (", ..." if len(names) > 6 else "") + "): give one set per folder or zip, or give the "
                         f"<name>_front file of the one you want (e.g. {os.path.basename(sets[names[0]]['front'])}).")
    name = next(iter(sets))
    return name, sets[name]


VIEWS_ZIP_MAX_ENTRIES = 2000              # entries in the whole zip (anything more is not a delivery of 4 pictures)
VIEWS_ZIP_MAX_PICTURES = 64
VIEWS_ZIP_MAX_FILE = 200 * 2**20
VIEWS_ZIP_MAX_TOTAL = 800 * 2**20


def zips_inside(path):
    """Names of the zips in a zip (a delivery of several characters, each in its own zip), or []."""
    with contextlib.suppress(OSError, zipfile.BadZipFile), zipfile.ZipFile(path) as z:
        return sorted(os.path.basename(n) for n in z.namelist()[:VIEWS_ZIP_MAX_ENTRIES]
                      if n.lower().endswith(".zip") and not os.path.basename(n).startswith("."))
    return []


def unpack_views_zip(path, dest):
    """Unpack the view pictures of a zip into dest, by base name only (nothing outside dest is written). Refuses
    zips that are too big or too many files, links, and two pictures with the same name; sizes are counted while
    unpacking, not taken from the zip's own (forgeable) headers."""
    import stat as _stat
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        if len(infos) > VIEWS_ZIP_MAX_ENTRIES:
            raise RuntimeError(f"it has {len(infos)} entries; a set of views has 4 pictures")
        picks, seen = [], {}
        for zi in infos:
            base = os.path.basename(zi.filename.replace("\\", "/"))
            if zi.is_dir() or base.startswith(".") or not VIEW_FILE.match(base):
                continue
            if _stat.S_ISLNK(zi.external_attr >> 16):
                raise RuntimeError(f"{zi.filename} is a link, not a picture")
            if base.lower() in seen:
                raise RuntimeError(f"two pictures are named {base} ({seen[base.lower()]} and {zi.filename})")
            seen[base.lower()] = zi.filename
            picks.append((zi, base))
        if len(picks) > VIEWS_ZIP_MAX_PICTURES:
            raise RuntimeError(f"it has {len(picks)} view pictures; give one set (4 pictures) per zip")
        shutil.rmtree(dest, ignore_errors=True)       # a fresh folder: nothing left from an earlier or partial unpack
        os.makedirs(dest)
        total = 0
        for zi, base in picks:
            out_path = os.path.join(dest, base)
            written = 0
            with z.open(zi) as src, open(out_path, "xb") as out:
                while True:
                    block = src.read(1 << 20)
                    if not block:
                        break
                    written += len(block)
                    total += len(block)
                    if written > VIEWS_ZIP_MAX_FILE:
                        raise RuntimeError(f"{base} is larger than {VIEWS_ZIP_MAX_FILE >> 20} MB")
                    if total > VIEWS_ZIP_MAX_TOTAL:
                        raise RuntimeError(f"the pictures add up to more than {VIEWS_ZIP_MAX_TOTAL >> 20} MB")
                    out.write(block)


def sheet_views(r):
    """{view: crop path} for Pixal3D multi-view from a sheet's figures, read left to right: a figure whose feet point
    sideways is the left or right view (facing image-right = its right side), the others are the front, then the back.
    None when the figures do not make a front plus at least one more view."""
    views = {}
    for path, face in zip(r.get("crops") or [], r.get("facing") or []):
        slot = face if face in ("left", "right") else ("front" if "front" not in views else "back")
        if slot not in views:
            views[slot] = path
    return views if "front" in views and len(views) >= 2 else None


def one_figure(settings, picture, multiview=False):
    """TRELLIS.2 makes one object from one view. A sheet with several figures (front/side/back) would become several
    flat, low-detail figures in one model. With Pixal3D multi-view the figures are used together as the views of one
    object; otherwise the first figure (usually the front view). Asked in the menu, automatic on the command line.
    Returns (picture to use, {view: picture} or None)."""
    tmp = os.path.join(PATHS.inputs, "misa-first-figure-" + hashlib.sha256(os.path.abspath(picture).encode()).hexdigest()[:8] + ".png")
    os.makedirs(PATHS.inputs, exist_ok=True)
    r = split_figures(settings, picture, tmp)
    if not r or len(r.get("figures") or []) < 2 or not r.get("crop") or not os.path.isfile(tmp):
        return picture, None
    n = len(r["figures"])
    views = sheet_views(r) if multiview else None
    if views:
        info(f"This picture shows {n} views of one object side by side (a turnaround sheet): "
             + ", ".join(f"{v} = figure {r['crops'].index(p) + 1}" for v, p in views.items()) + ".")
        if RT.noninteractive or yes("Use them together (Pixal3D multi-view: real sides and back)?", True):
            ok(f"Using {len(views)} views together.")
            return tmp, views
    else:
        warn(f"This picture shows {n} separate figures side by side (a turnaround or reference sheet?). TRELLIS.2 makes "
             "one object from ONE view: all of them would become one wide, flat model with a third of the detail each.")
        if multiview is False and engine_3d(settings) == "pixal3d":
            print("    (Menu 5 -> 'Pixal3D multi-view' uses such a sheet's views together.)")
    if RT.noninteractive or yes("Use only the first figure (usually the front view)?", True):
        ok(f"Using the first figure only ({r['figures'][0][1] - r['figures'][0][0]} px wide).")
        return tmp, None
    return picture, None


CHARACTER_PRESET = {"faces_3d": 60000, "size_axis_3d": "height", "size_m": "1.8"}
CHARACTER_FLOATER_RATIO = 0.0005      # characters: only true crumbs go (a sword hilt, a hand, a strap stays)


def looks_like_character(shape):
    """A figure's shape from FIGURES_SCRIPT -> True for a standing character (taller than wide, legs or a head)."""
    if not isinstance(shape, dict):
        return False
    return 1.4 <= float(shape.get("aspect") or 0) <= 5.0 and bool(shape.get("legs") or shape.get("head"))


def asset_kind(settings, picture, look=None):
    """'character' or 'object' for the picture that goes to the 3D model: the setting / --kind, else a look at it."""
    want = RT.overrides.get("kind_3d") or settings.get("kind_3d") or "auto"
    if want in ("character", "object"):
        return want, False
    r = look if look is not None else (split_figures(settings, picture) or {})
    shapes = r.get("shapes") or []
    return ("character" if shapes and looks_like_character(shapes[0]) else "object"), True


UPSCALE_BELOW_PX = 900          # a subject shorter than this gets 4x Real-ESRGAN before the 1024 px crop
UPSCALE_MAX_SIDE = 1100         # ... when the whole picture is small enough that 4x stays near 4K


def upscale_for_3d(look, views=None):
    """The upscale model to put in front of the 3D cut-out, or None. The model sees a 1024 px crop of the subject:
    a subject of 400 px is stretched 2.5x and blurs (faces become smudges); Real-ESRGAN first draws real detail.
    Needs the upscaler (menu 5 -> Real-ESRGAN) and is skipped for view sets (each view is its own picture)."""
    if views:
        return None
    shapes = (look or {}).get("shapes") or []
    tall = (shapes[0] or {}).get("height_px") if shapes else None
    side = max((look or {}).get("width") or 0, (look or {}).get("height") or 0)
    if not tall or tall >= UPSCALE_BELOW_PX or not side or side > UPSCALE_MAX_SIDE:
        return None
    up = upscaler_name()
    return None if up == "lanczos" else up


def character_preset(settings):
    """The character values that are still at their defaults (a hand-set value or a command-line value wins)."""
    return {k: v for k, v in CHARACTER_PRESET.items()
            if k not in RT.overrides and settings.get(k) == DEFAULT_SETTINGS[k]}


def offer_multiview(settings):
    """In the menu, a set of views without the multi-view model: offer it now instead of quietly dropping three of
    the four pictures. True when it is there afterwards."""
    if RT.noninteractive or (RT.overrides.get("engine_3d") or settings.get("engine_3d")) == "trellis2":
        return False
    warn("Pixal3D multi-view is not installed: without it Misa uses the front picture only and guesses the rest.")
    if not yes("Download it now (5.6 GB, from Hugging Face, checked with SHA256)?", True):
        return False
    return bool(download_starter(next(x for x in STARTER if x["id"] == "pixal3d_mv")))


def make_3d(settings, hw, picture, name=None, seed=None, quiet=False, source=None):
    """make_3d with the per-asset preset kept to this asset (RT.overrides is put back afterwards)."""
    saved = dict(RT.overrides)
    RT.asset = None
    try:
        return _make_3d(settings, hw, picture, name=name, seed=seed, quiet=quiet, source=source)
    except (KeyboardInterrupt, SystemExit):
        drop_unfinished(RT.asset)
        raise
    finally:
        RT.overrides = saved


def drop_unfinished(aid):
    """After a cancel: an asset without a model goes away again (only a copy of the picture is in it). One that has
    its raw model stays, and --recheck finishes it; one that failed (qa.json says why) stays too."""
    if not valid_asset_id(aid) or os.path.isfile(os.path.join(PATHS.assets, aid, "qa.json")):
        return
    adir = os.path.join(PATHS.assets, aid)
    if not os.path.isfile(os.path.join(adir, "raw", f"{aid}_raw.glb")):
        shutil.rmtree(adir, ignore_errors=True)
        RT.asset = None
        return
    for f in glob.glob(os.path.join(glob.escape(adir), "exports", "*.tmp.glb")):
        with contextlib.suppress(OSError):
            os.remove(f)


def _make_3d(settings, hw, picture, name=None, seed=None, quiet=False, source=None):
    """Picture -> TRELLIS.2 in ComfyUI -> raw GLB -> Blender (clean, scale, previews, .blend) -> game GLB -> Godot
    import check -> qa.json, all in assets/<id>/. Self-adjusts once per failure kind and remembers the fix.
    Returns the asset id, or None (the message says why and what to do)."""
    if not ready_3d(settings):
        return None
    stage("prepare", "Reading the picture")
    models, _ = models_3d(settings)
    original = os.path.expanduser(picture)
    views = None
    multiview = multiview_3d(settings, models)
    try:
        vs = view_set(original)
    except ValueError as e:
        err(str(e), code="bad_picture")
        return None
    if vs:                                    # name_front.png (+ _left/_back/_right), a folder or a zip of them
        base, found = vs
        name = name or base
        original = picture = found["front"]
        info(f"Views of '{base}': " + ", ".join(v for v in MV_VIEWS if v in found) + ".")
        if len(found) > 1 and not multiview and offer_multiview(settings):
            models, _ = models_3d(settings)
            multiview = multiview_3d(settings, models)
        if len(found) > 1 and multiview:
            views = {v: found[v] for v in MV_VIEWS if v in found}
            ok(f"Using {len(views)} views together (Pixal3D multi-view).")
        elif len(found) > 1:
            warn("Only the front view is used, so the sides and the back are guessed: " + (
                "TRELLIS.2 is the chosen 3D engine and takes one picture." if "pixal3d_mv" in models else
                "the other views need Pixal3D multi-view (menu 5 -> Download a starter model -> Pixal3D multi-view)."))
    elif os.path.isfile(original) and zips_inside(original):
        inside = zips_inside(original)
        err(f"{os.path.basename(original)} holds {len(inside)} zip file(s), not pictures ({', '.join(inside[:6])}"
            + (", ..." if len(inside) > 6 else "") + "). Unpack it, then give Misa one of them, for example "
            f"{inside[0]}.", code="bad_picture")
        return None
    elif os.path.isdir(original) or original.lower().endswith(".zip"):
        err(f"No views found in {os.path.basename(original)}: name the pictures <name>_front.png, <name>_left.png, "
            "<name>_back.png, <name>_right.png (the front is needed).", code="bad_picture")
        return None
    elif os.path.isfile(original):
        picture, views = one_figure(settings, original, multiview=multiview)
    try:
        if views:
            for a, b in check_views3d(views):
                warn(f"The {a} and {b} views are the same picture. The model will be the same on both sides; if that is "
                     "a mistake, leave one of them out.")
        image = stage_init_image(picture)
        staged_views = {v: stage_init_image(p) for v, p in (views or {}).items()}
    except (ValueError, OSError) as e:
        err(str(e), code="bad_picture")
        return None
    unet_role = "pixal3d_mv" if views else ("pixal3d" if engine_3d(settings, models) == "pixal3d" else "trellis2")
    precision = RT.overrides.get("precision_3d")
    if precision and models.get(unet_role, {}).get("precision") != precision:
        err(f"No installed {unet_role} model with verified {precision} weights.", code="missing_model")
        return None
    forced_engine = RT.overrides.get("engine_3d") in ("pixal3d", "trellis2")
    look = split_figures(settings, picture) or {}
    kind, guessed = asset_kind(settings, picture, look)
    upscale = upscale_for_3d(look, views) if settings.get("remove_bg_3d") else None
    if upscale:
        info(f"The subject is only {look['shapes'][0]['height_px']} px tall: Real-ESRGAN draws it 4x larger first "
             "(sharper detail and face).")
    if kind == "character":
        preset = character_preset(settings)
        text = ", ".join(f"{label} {preset[k]}" for k, label in (("faces_3d", "triangles"), ("size_m", "height (m)"))
                         if k in preset)
        if guessed and not RT.noninteractive and not yes(
                "This looks like a standing character. Use the character settings (more triangles, finer surface, "
                "size by height, thin parts kept)?", True):
            kind = "object"
        else:
            info("Character settings" + (" (it looks like a standing character; --kind object to switch off)"
                                         if guessed else "") + (f": {text}" if text else "") + ".")
            RT.overrides = dict(RT.overrides, character_3d=True, **preset)
    aid = new_asset_id(name or os.path.splitext(os.path.basename(original))[0])
    adir = os.path.join(PATHS.assets, aid)
    RT.asset = aid
    note_job(asset=aid)
    for sub in ("reference", "raw", "work", "previews", "exports"):
        os.makedirs(os.path.join(adir, sub), exist_ok=True)
    ref = os.path.join(adir, "reference", os.path.basename(original))
    shutil.copy2(original, ref)
    cropped = os.path.abspath(os.path.expanduser(picture)) != os.path.abspath(original)
    kept = {"front": ref}
    if cropped or views:
        for v, p in (views or {"front": picture}).items():
            kept[v] = os.path.join(adir, "reference", f"used-{v}-" + os.path.basename(p))
            shutil.copy2(p, kept[v])
    seed = random.randint(0, 2**31 - 1) if seed is None else int(seed)
    spec = {"id": aid, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "reference": rel_to_root(ref), "seed": seed,
            "source": source or dict({"picture": os.path.basename(original)},
                                     **({"used": "views " + ", ".join(views) if views else "first figure of several"}
                                        if cropped or views else {})),
            "kind": kind, "size_axis": RT.overrides.get("size_axis_3d", settings.get("size_axis_3d")),
            "floater_ratio": CHARACTER_FLOATER_RATIO if kind == "character" else 0.005,
            "views": {v: rel_to_root(p) for v, p in kept.items()},
            "engine": unet_role, "engine_chosen_by": "command line" if forced_engine else
            ("setting" if settings.get("engine_3d") in ("pixal3d", "trellis2") else "auto"),
            "size_m": to_num(RT.overrides.get("size_m", settings.get("size_m")), 1.0),
            "triangle_budget": int(RT.overrides.get("faces_3d", settings.get("faces_3d"))),
            "misa": MISA_VERSION, "comfyui": comfy_version(),
            "models": {r: m["name"] for r, m in models.items()}}
    if RT.overrides.get("identity_3d"):
        spec["identity"] = RT.overrides["identity_3d"]
    save_json(os.path.join(adir, "spec.json"), spec)
    info(f"New asset {aid} (seed {seed}).")
    tried, plan = set(), None
    while True:
        plan = plan or compute_plan(settings, hw, None)
        p3 = compute_plan3d(settings, hw, plan)
        if upscale:
            p3["upscale"] = upscale
        if staged_views:                      # the multi-view model works without the single-picture one
            p3["engine"] = "pixal3d"
        models, _ = models_3d(settings)
        if precision and models.get(unet_role, {}).get("precision") != precision:
            err("Requested weight precision is unavailable.", code="missing_model")
            return None
        p3["master"] = bool(RT.overrides.get("master_3d"))
        port = ensure_server(settings, hw, plan, quiet=quiet)
        if not port:
            return None
        g = build_graph3d(models, p3, image, seed, prefix=f"misa-3d/{aid}", views=staged_views)
        reaches, wanted = graph_views3d(g), staged_views or {"front": image}
        if reaches != wanted:
            err("The 3D job would not get every picture in its place. Nothing was started.", code="bad_picture")
            return None
        for nt in p3["notes"]:
            info(nt)
        label = {"pixal3d_mv": "Pixal3D multi-view", "pixal3d": "Pixal3D"}.get(unet_role, "TRELLIS.2")
        info(f"Making the 3D model: {label} at {p3['res']}, "
             + (f"{p3['texture_size']} px PBR textures" + (" + normal/AO maps" if p3["bake"] else "") if p3["texture"] else "no texture")
             + f", up to {p3['faces']:,} triangles ...")
        t0 = time.time()
        before = log_size()
        stage("generate", "Making the 3D model", before)
        try:
            with MemSampler(settings, port) as ms:
                pid = queue_prompt(settings, g, port)
                entry = wait_result(settings, pid, port, timeout=7200, show=not quiet, since=before)
            files, master_output = reconstruction_outputs(entry, p3["master"])
            if not files:
                raise RuntimeError("ComfyUI finished but saved no 3D model (see logs/comfyui.log)")
            break
        except ComfyError as e:
            err("ComfyUI refused the 3D job: " + str(e))
            print("    Menu 10 (Status) lists missing model files; an outdated ComfyUI is updated in menu 7.")
            return None
        except RuntimeError as e:
            kind, msg, _ = classify_failure(str(e) + "\n" + log_since_start()[-3000:])
            fix = None
            if kind == "memory":
                fix = memory_fallback3d(settings, p3, plan, tried)
            elif kind == "hipblas" and settings.get("hipblaslt") != "off" and ("hipblaslt", "off") not in tried:
                tried.add(("hipblaslt", "off"))
                fix = ("hipblaslt", "off", "AMD's hipBLASLt refused an operation (known on RDNA3); use hipBLAS instead")
            elif kind == "int8" and not precision and ("model_3d", "bf16") not in tried:
                tried.add(("model_3d", "bf16"))
                bf = next((m for m in scan_3d().get("trellis2", []) if not m.get("int8")), None)
                # (Pixal3D INT8 failing: TRELLIS.2 full precision is the way through, below; not when the engine
                # was chosen on the command line: then it is used or it fails, and no setting changes)
                if forced_engine and unet_role != "trellis2":
                    bf = None
                if bf:
                    fix = ("model_3d", rel_to_root(bf["path"]), "the INT8 " + ROLE_LABEL_3D[unet_role].split(" diffusion")[0]
                           + " weights do not run on this card")
            if fix:
                key, value, why = fix
                with contextlib.suppress(ComfyError, *NET_ERRORS):
                    api(settings, "/free", {"unload_models": True, "free_memory": True}, port=port)
                remember_fix(settings, key, value, why, scope="3d")
                if key == "model_3d" and unet_role != "trellis2":
                    remember_fix(settings, "engine_3d", "trellis2", why, scope="3d")
                    unet_role, staged_views = "trellis2", {}
                plan = None
                continue
            err(f"The 3D model failed: {e}", code=kind if kind != "unknown" else None)
            if kind != "unknown":
                print(f"    ({msg})")
            if kind == "gpu_fault":
                print(GPU_FAULT_HELP)
            elif kind == "int8" and forced_engine and unet_role != "trellis2":
                print(f"    You chose --engine3d {RT.overrides.get('engine_3d')}; its INT8 weights do not run on this card. "
                      "Use --engine3d trellis2 (or leave --engine3d out and Misa picks one that works).")
            elif kind == "int8":
                print("    Menu 5 -> Download a starter model -> 'TRELLIS.2 full-precision weights' (10 GB) works on every card.")
            elif kind == "memory":
                print("    Misa already tried everything it can change" + (f" ({', '.join(sorted(k for k, _ in tried))})" if tried else "")
                      + ".\n    Next: close other programs that use the graphics card, or set a lower 3D resolution in Manual Settings.")
            save_json(os.path.join(adir, "qa.json"), {"verdict": "fail", "stage": "generate", "fails": [clean_text(str(e))[:400]],
                                                      "warnings": [], "error": clean_text(str(e))[:400]})
            return None
    dt = time.time() - t0
    raw = os.path.join(adir, "raw", f"{aid}_raw.glb")
    shutil.move(files[0], raw)
    if master_output:
        src, triangles = master_output
        dense = os.path.join(adir, "raw", f"{aid}_master.glb")
        shutil.move(src, dense)
        spec.update(master_sha256=file_sha256(dense), master_triangles=triangles)
        ok(f"Dense master saved before remeshing ({triangles:,} triangles).")
    for extra in files[1:]:
        with contextlib.suppress(OSError):
            os.remove(extra)
    peak = ms.peak_used
    ok(f"3D model made in {dt:.0f} s" + (f", peak graphics memory {human_mb(peak)}" if peak else "") + ".")
    spec.update({"generate": {"seconds": round(dt, 1), "engine": unet_role, "upscaled_with": p3.get("upscale"), "res": p3["res"], "texture_size": p3["texture_size"] if p3["texture"] else 0,
                              "bake": p3["bake"], "faces": p3["faces"], "peak_vram_mb": int(peak) if peak is not None else None, "memory": ms.summary(),
                              "gpu": plan.get("gpu")}})
    spec["generate"]["precision"] = models[unet_role].get("precision", "other")
    spec["generate"]["weights"] = models[unet_role]["name"]
    spec["raw_sha256"] = file_sha256(raw)
    spec["view_sha256"] = {v: file_sha256(path) for v, path in kept.items()}
    save_json(os.path.join(adir, "spec.json"), spec)
    perf_add({"kind": "3d", "model": models[unet_role]["name"], "gpu": plan.get("gpu"), "seconds": round(dt, 1),
              "res": p3["res"], "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    history_add({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": "3d", "asset": aid, "seed": seed,
                 "seconds": round(dt, 1), "files": [rel_to_root(raw)]})
    finish_asset(settings, hw, aid, quiet=quiet)
    if kind == "character" and RT.overrides.get("rig_3d", settings.get("rig_3d")) == "auto" and qa_state(aid)[0] == "ok":
        rig_asset(settings, hw, aid, quiet=quiet)
    return aid


# --------------------------------------------------------------------------
# GLB reader (stdlib): checks any GLB without Blender or Godot
# --------------------------------------------------------------------------
GLB_COMPONENTS = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
GLB_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


def _mat_mul(a, b):
    return [sum(a[r + 4 * k] * b[k + 4 * cidx] for k in range(4)) for cidx in range(4) for r in range(4)]


def _node_matrix(node):
    """Column-major 4x4 of a glTF node (matrix, or translation * rotation * scale)."""
    if isinstance(node.get("matrix"), list) and len(node["matrix"]) == 16:
        return [float(x) for x in node["matrix"]]
    tx, ty, tz = (node.get("translation") or [0, 0, 0])[:3]
    x, y, z, w = (node.get("rotation") or [0, 0, 0, 1])[:4]
    sx, sy, sz = (node.get("scale") or [1, 1, 1])[:3]
    r = [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
         2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
         2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]
    return [r[0] * sx, r[1] * sx, r[2] * sx, 0, r[3] * sy, r[4] * sy, r[5] * sy, 0,
            r[6] * sz, r[7] * sz, r[8] * sz, 0, tx, ty, tz, 1]


def _image_size(b):
    if b[:8] == b"\x89PNG\r\n\x1a\n" and len(b) >= 24:
        return struct.unpack(">II", b[16:24])
    if b[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(b):
            if b[i] != 0xFF:
                i += 1
                continue
            mk = b[i + 1]
            if mk in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", b[i + 5:i + 9])
                return w, h
            i += 2 + struct.unpack(">H", b[i + 2:i + 4])[0]
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP" and b[12:16] == b"VP8X" and len(b) >= 30:
        return 1 + int.from_bytes(b[24:27], "little"), 1 + int.from_bytes(b[27:30], "little")
    return None


def glb_info(path):
    """Facts and problems of a GLB file (see _glb_info). Never raises: a file that breaks the reader is a problem."""
    try:
        return _glb_info(path)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError, struct.error,
            RecursionError, MemoryError) as e:
        return {"ok": False, "file": os.path.basename(path),
                "problems": [f"the file's structure is broken ({type(e).__name__}: {str(e)[:120]})"]}


def _glb_refs(gl):
    """Problems with references between the parts of a glTF (an index that points to nothing). Godot and other
    readers fail or silently drop such parts; Misa's own checks would otherwise pass them."""
    pr = []

    def lst(key):
        v = gl.get(key)
        return v if isinstance(v, list) else []
    n = {k: len(lst(k)) for k in ("nodes", "meshes", "materials", "textures", "images", "samplers", "accessors",
                                  "bufferViews", "buffers", "scenes")}

    def bad(i, key):
        return not (isinstance(i, int) and not isinstance(i, bool) and 0 <= i < n[key])
    for key in n:
        if not all(isinstance(x, dict) for x in lst(key)):
            pr.append(f"an entry of '{key}' is not an object")
    seen = set()

    def note(text):
        if text not in seen:
            seen.add(text)
            pr.append(text)
    if "scene" in gl and bad(gl["scene"], "scenes"):
        note("the default scene does not exist")
    for sc in lst("scenes"):
        if isinstance(sc, dict) and any(bad(i, "nodes") for i in sc.get("nodes") or []):
            note("a scene lists a node that does not exist")
    for nd in lst("nodes"):
        if not isinstance(nd, dict):
            continue
        if "mesh" in nd and bad(nd["mesh"], "meshes"):
            note("a node points to a mesh that does not exist")
        if any(bad(i, "nodes") for i in nd.get("children") or []):
            note("a node has a child that does not exist")
    for m in lst("meshes"):
        for p in (m.get("primitives") or []) if isinstance(m, dict) else []:
            if not isinstance(p, dict):
                note("a mesh part is not an object")
                continue
            if "material" in p and bad(p["material"], "materials"):
                note("a mesh part uses a material that does not exist")
            if "indices" in p and bad(p["indices"], "accessors"):
                note("a mesh part's triangle list does not exist")
            if any(bad(i, "accessors") for i in (p.get("attributes") or {}).values()):
                note("a mesh part's vertex data does not exist")
    for mat in lst("materials"):
        if not isinstance(mat, dict):
            continue
        pbr = mat.get("pbrMetallicRoughness") or {}
        refs = [pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture"), mat.get("normalTexture"),
                mat.get("occlusionTexture"), mat.get("emissiveTexture")]
        if any(isinstance(t, dict) and bad(t.get("index"), "textures") for t in refs):
            note("a material uses a texture that does not exist")
    for t in lst("textures"):
        if isinstance(t, dict) and "source" in t and bad(t["source"], "images"):
            note("a texture uses an image that does not exist")
        if isinstance(t, dict) and "sampler" in t and bad(t["sampler"], "samplers"):
            note("a texture uses a sampler that does not exist")
    for im in lst("images"):
        if isinstance(im, dict) and "bufferView" in im and bad(im["bufferView"], "bufferViews"):
            note("an image's data does not exist")
    for a in lst("accessors"):
        if isinstance(a, dict) and "bufferView" in a and bad(a["bufferView"], "bufferViews"):
            note("vertex or index data points to a block that does not exist")
    for bv in lst("bufferViews"):
        if isinstance(bv, dict) and bad(bv.get("buffer", 0), "buffers") and n["buffers"]:
            note("a data block points to a buffer that does not exist")
    return pr


def _glb_info(path):
    """Facts and problems of a GLB file: triangles, vertices, materials, textures (with sizes), size in metres
    (Y up), UVs, normals, broken data (cut file, NaN positions, indices past the vertex list). Stdlib only."""
    out = {"ok": False, "problems": [], "file": os.path.basename(path)}
    pr = out["problems"]
    try:
        with open(path, "rb") as f:
            data = f.read(2 * 2**30)
    except OSError as e:
        pr.append(f"cannot read it ({e.strerror or e})")
        return out
    out["bytes"] = len(data)
    if len(data) < 20 or data[:4] != b"glTF":
        pr.append("not a GLB file")
        return out
    ver, total = struct.unpack_from("<II", data, 4)
    if ver != 2:
        pr.append(f"glTF version {ver} (Godot needs 2)")
    if total != len(data):
        pr.append("the file is cut short or has extra bytes (length does not match its header)")
    off, gl, binb = 12, None, b""
    while off + 8 <= len(data):
        clen, ctype = struct.unpack_from("<I4s", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if len(chunk) < clen:
            pr.append("a data block is cut short")
            break
        if ctype == b"JSON" and gl is None:
            try:
                gl = json.loads(chunk.decode("utf-8").rstrip(" \x00"))
            except (UnicodeDecodeError, ValueError):
                pr.append("the JSON part is damaged")
                return out
        elif ctype == b"BIN\x00" and not binb:
            binb = chunk
        off += 8 + ((clen + 3) & ~3) if clen % 4 else 8 + clen
    if not isinstance(gl, dict):
        pr.append("no JSON part")
        return out
    out["generator"] = clean_text(str((gl.get("asset") or {}).get("generator", "")))[:80]
    pr.extend(_glb_refs(gl))
    acc, views = gl.get("accessors") or [], gl.get("bufferViews") or []

    def read_acc(i, limit=50_000_000):
        a = acc[i]
        fmt, size = GLB_COMPONENTS[a["componentType"]]
        nc = GLB_NCOMP[a["type"]]
        cnt = int(a["count"])
        if "bufferView" not in a:
            return array.array(fmt, bytes(size * nc * cnt))
        bv = views[a["bufferView"]]
        if bv.get("buffer", 0) != 0:
            raise ValueError("external buffer")
        start = int(bv.get("byteOffset", 0)) + int(a.get("byteOffset", 0))
        stride = int(bv.get("byteStride", 0) or size * nc)
        end = start + stride * (cnt - 1) + size * nc if cnt else start
        if end > len(binb) or end > int(bv.get("byteOffset", 0)) + int(bv["byteLength"]):
            raise ValueError("data past the end of its buffer")
        if cnt * nc > limit:
            raise ValueError("too large to check")
        arr = array.array(fmt)
        if stride == size * nc:
            arr.frombytes(binb[start:end])
        else:
            for k in range(cnt):
                arr.frombytes(binb[start + k * stride: start + k * stride + size * nc])
        if sys.byteorder != "little":
            arr.byteswap()
        return arr

    meshes = gl.get("meshes") or []
    tris = verts = prims = 0
    has_uv = has_norm = True
    nan = bad_idx = False
    mesh_box = {}
    for mi_, m in enumerate(meshes):
        lo, hi = [math.inf] * 3, [-math.inf] * 3
        for p in m.get("primitives") or []:
            prims += 1
            attrs = p.get("attributes") or {}
            if p.get("mode", 4) != 4:
                pr.append("a part is not made of triangles (points or lines)")
                continue
            if "POSITION" not in attrs:
                pr.append("a part has no vertex positions")
                continue
            try:
                pa = acc[attrs["POSITION"]]
                n = int(pa["count"])
                verts += n
                pos = read_acc(attrs["POSITION"])
                if any(x != x or x in (math.inf, -math.inf) for x in pos):
                    nan = True
                for k in range(3):
                    vals = pos[k::3]
                    if vals:
                        lo[k], hi[k] = min(lo[k], min(vals)), max(hi[k], max(vals))
                if "indices" in p:
                    ia = acc[p["indices"]]
                    tris += int(ia["count"]) // 3
                    idx = read_acc(p["indices"])
                    if idx and max(idx) >= n:
                        bad_idx = True
                else:
                    tris += n // 3
            except (KeyError, IndexError, ValueError, TypeError, struct.error) as e:
                pr.append(f"a part's data is broken ({e})")
                continue
            has_uv = has_uv and "TEXCOORD_0" in attrs
            has_norm = has_norm and "NORMAL" in attrs
        if lo[0] <= hi[0]:
            mesh_box[mi_] = (lo, hi)
    if nan:
        pr.append("some vertex positions are not numbers (NaN/inf)")
    if bad_idx:
        pr.append("triangles point past the end of the vertex list")
    # size in the scene: every mesh's box through its node transforms (the default scene, or all root nodes)
    nodes = gl.get("nodes") or []
    scenes = gl.get("scenes") or []
    roots = (scenes[gl.get("scene", 0)].get("nodes") if scenes and isinstance(gl.get("scene", 0), int)
             and gl.get("scene", 0) < len(scenes) else None) or list(range(len(nodes)))
    lo, hi = [math.inf] * 3, [-math.inf] * 3
    stack = [(r, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 0) for r in roots if isinstance(r, int) and 0 <= r < len(nodes)]
    while stack:
        ni, parent, depth = stack.pop()
        if depth > 64:
            continue
        nd = nodes[ni]
        mw = _mat_mul(parent, _node_matrix(nd))
        if nd.get("mesh") in mesh_box:
            blo, bhi = mesh_box[nd["mesh"]]
            for cx in (blo[0], bhi[0]):
                for cy in (blo[1], bhi[1]):
                    for cz in (blo[2], bhi[2]):
                        wpt = [mw[r] * cx + mw[4 + r] * cy + mw[8 + r] * cz + mw[12 + r] for r in range(3)]
                        for k in range(3):
                            lo[k], hi[k] = min(lo[k], wpt[k]), max(hi[k], wpt[k])
        stack += [(ch, mw, depth + 1) for ch in nd.get("children") or [] if isinstance(ch, int) and 0 <= ch < len(nodes)]
    if lo[0] <= hi[0]:
        out["size_m"] = [round(hi[k] - lo[k], 4) for k in range(3)]
        out["min_y"] = round(lo[1], 4)
    images = []
    for im in gl.get("images") or []:
        e = {"mime": im.get("mimeType", "")}
        with contextlib.suppress(KeyError, IndexError, TypeError, ValueError):
            bv = views[im["bufferView"]]
            b = binb[int(bv.get("byteOffset", 0)): int(bv.get("byteOffset", 0)) + int(bv["byteLength"])]
            e["bytes"] = len(b)
            sz = _image_size(b)
            if sz:
                e["size"] = list(sz)
        if "uri" in im:
            e["external"] = True
        images.append(e)
    mats = gl.get("materials") or []
    textured = any((m.get("pbrMetallicRoughness") or {}).get("baseColorTexture") for m in mats if isinstance(m, dict))
    if textured and not has_uv:
        pr.append("the material has a texture but the mesh has no UV coordinates")
    if not tris:
        pr.append("no triangles")
    out.update({"triangles": tris, "vertices": verts, "meshes": len(meshes), "primitives": prims, "materials": len(mats),
                "textured": bool(textured), "images": images, "has_uv": has_uv and prims > 0, "has_normals": has_norm and prims > 0,
                "normal_map": any(m.get("normalTexture") for m in mats if isinstance(m, dict)),
                "occlusion_map": any(m.get("occlusionTexture") for m in mats if isinstance(m, dict))})
    out["ok"] = not pr
    return out


# --------------------------------------------------------------------------
# Blender and Godot: portable copies inside Misa's folder (downloaded, checksum-verified, never system-wide)
# --------------------------------------------------------------------------
BLENDER_RELEASES = "https://download.blender.org/release/"
GODOT_GIT = "https://github.com/godotengine/godot.git"
GODOT_DL = "https://github.com/godotengine/godot/releases/download/"
TOOL_LABEL = {"blender": "Blender", "godot": "Godot"}


def _tool_arch():
    m = platform.machine().lower()
    return "x64" if m in ("x86_64", "amd64") else "arm64" if m in ("aarch64", "arm64") else m


def _vtuple(text):
    return tuple(int(x) for x in re.findall(r"\d+", text or ""))


def latest_blender():
    """(version, archive url, checksum-file url) of the newest Blender for Linux, read from blender.org's release
    folders (newest series first)."""
    if IS_WIN or IS_MAC:
        raise RuntimeError("Misa's portable Blender is for Linux; on this system set Manual Settings -> Blender to your Blender")
    if _tool_arch() != "x64":
        raise RuntimeError(f"blender.org publishes Linux builds for x64 only (this PC is {platform.machine()}); "
                           "set Manual Settings -> Blender to a Blender you installed")
    with http_open(BLENDER_RELEASES, 30) as r:
        html = r.read(4_000_000).decode("utf-8", "replace")
    series = sorted({(int(a), int(b)) for a, b in re.findall(r'href="Blender(\d+)\.(\d+)/"', html)}, reverse=True)
    for a, b in series[:4]:
        base = f"{BLENDER_RELEASES}Blender{a}.{b}/"
        with http_open(base, 30) as r:
            page = r.read(4_000_000).decode("utf-8", "replace")
        vers = sorted({m for m in re.findall(r'href="blender-(\d+\.\d+\.\d+)-linux-x64\.tar\.xz"', page)}, key=_vtuple)
        if vers:
            ver = vers[-1]
            return ver, f"{base}blender-{ver}-linux-x64.tar.xz", f"{base}blender-{ver}.sha256"
    raise RuntimeError("no Linux Blender release found on blender.org")


def latest_godot():
    """(tag, archive url, checksum-file url) of the newest stable Godot 4 for this Linux PC (git ls-remote: no
    GitHub API, no rate limit)."""
    if IS_WIN or IS_MAC:
        raise RuntimeError("Misa's portable Godot is for Linux; on this system set Manual Settings -> Godot to your Godot")
    arch = {"x64": "x86_64", "arm64": "arm64"}.get(_tool_arch())
    if not arch:
        raise RuntimeError(f"no Godot build for this processor ({platform.machine()})")
    r = git_cmd("ls-remote", "--tags", GODOT_GIT, timeout=60)
    if r.returncode != 0:
        raise RuntimeError("cannot reach GitHub to look for Godot" + (": " + r.stderr.strip().splitlines()[-1][:160] if r.stderr.strip() else ""))
    tags = {m.group(1) for m in re.finditer(r"refs/tags/((\d+)\.(\d+)(?:\.(\d+))?-stable)$", r.stdout, re.M) if int(m.group(2)) >= 4}
    if not tags:
        raise RuntimeError("no stable Godot 4 release found")
    tag = max(tags, key=_vtuple)
    return tag, f"{GODOT_DL}{tag}/Godot_v{tag}_linux.{arch}.zip", f"{GODOT_DL}{tag}/SHA512-SUMS.txt"


def published_sum(url, filename):
    """The checksum for `filename` from a published sums file ('<hex>  <name>' lines)."""
    with http_open(url, 30) as r:
        text = r.read(2_000_000).decode("utf-8", "replace")
    for ln in text.splitlines():
        parts = ln.strip().split()
        if len(parts) >= 2 and parts[-1].lstrip("*") == filename and re.fullmatch(r"[0-9a-fA-F]{64}|[0-9a-fA-F]{128}", parts[0]):
            return parts[0].lower()
    raise RuntimeError(f"{filename} is not listed in {url.rsplit('/', 1)[-1]}")


def tool_env():
    """Blender and Godot keep their settings and caches inside Misa's folder, never in the home folder."""
    env = os.environ.copy()
    home = PATHS.tool_home
    for k, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"), ("XDG_CACHE_HOME", "cache"),
                   ("BLENDER_USER_RESOURCES", "blender")):
        env[k] = os.path.join(home, sub)
        os.makedirs(env[k], exist_ok=True)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


def tool_exe(settings, tool):
    """The Blender/Godot program Misa uses: the one set in Manual Settings, else Misa's own portable copy. None if
    there is none (or the set one is gone)."""
    s = settings.get(tool)
    if s and s != "auto":
        p = os.path.expanduser(s)
        return p if os.path.isfile(p) and os.access(p, os.X_OK) else None
    st = load_state().get(tool) or {}
    p = os.path.join(PATHS.root, st["exe"]) if st.get("exe") else None
    return p if p and os.path.isfile(p) and os.access(p, os.X_OK) else None


def tool_version(settings, tool):
    s = settings.get(tool)
    if s and s != "auto":
        exe = tool_exe(settings, tool)
        if not exe:
            return None
        try:
            ck = ("toolver", exe, int(os.stat(exe).st_mtime))
        except OSError:
            return None
        if ck in RT.model_cache:
            return RT.model_cache[ck]
        out = run_quiet([exe, "--version"] if tool == "godot" else [exe, "--background", "--factory-startup", "--version"],
                        timeout=60, env=tool_env())
        m = re.search(r"Blender (\d+\.\d+(?:\.\d+)?)", out) if tool == "blender" else re.search(r"(\d+\.\d+(?:\.\d+)?)\.\w+", out)
        RT.model_cache[ck] = m.group(1) if m else "?"
        return RT.model_cache[ck]
    return (load_state().get(tool) or {}).get("version")


def install_tool(settings, tool, quiet=False, local=None):
    """local=(version, archive, digest) installs an archive the owner downloaded. Otherwise: download the newest Blender/Godot into bin/<tool>/<version>/, verify its published checksum, prove that it
    starts, then switch to it (the previous copy is kept for rollback). Returns the program path or None."""
    try:
        if local:
            ver, url, sums = local[0], local[1], None
        else:
            ver, url, sums = latest_blender() if tool == "blender" else latest_godot()
    except (RuntimeError, *NET_ERRORS) as e:
        err(f"Cannot look up {TOOL_LABEL[tool]}: {e}")
        return None
    st = load_state().get(tool) or {}
    cur = tool_exe(settings, tool)
    if cur and st.get("version") == ver:
        if not quiet:
            ok(f"{TOOL_LABEL[tool]} {ver} is the newest and already installed.")
        return cur
    base = os.path.join(PATHS.bin, tool)
    os.makedirs(base, exist_ok=True)
    fname = url.rsplit("/", 1)[-1]
    archive = os.path.join(base, fname)
    try:
        if local:
            archive = local[1]
            if file_digest(archive, local[2]) != local[2]:
                raise RuntimeError("the archive does not match its published checksum")
        else:
            digest = published_sum(sums, fname)
            stage("install_tool", f"Downloading {TOOL_LABEL[tool]} {ver}")
            info(f"Downloading {TOOL_LABEL[tool]} {ver} ({fname}) ...")
            download(url, archive, ("sha512:" if len(digest) == 128 else "sha256:") + digest, quiet=quiet)
        tmp = os.path.join(base, f".extract-{ver}")
        shutil.rmtree(tmp, ignore_errors=True)
        stage("install_tool", f"Unpacking {TOOL_LABEL[tool]} {ver}")
        info(f"Unpacking {TOOL_LABEL[tool]} ...")
        safe_extract(archive, tmp)
        dest = os.path.join(base, ver)
        shutil.rmtree(dest, ignore_errors=True)
        inner = [os.path.join(tmp, d) for d in os.listdir(tmp)]
        if tool == "blender" and len(inner) == 1 and os.path.isdir(inner[0]):
            os.replace(inner[0], dest)
            shutil.rmtree(tmp, ignore_errors=True)
            exe = os.path.join(dest, "blender")
        else:
            os.replace(tmp, dest)
            exe = next((os.path.join(dest, f) for f in sorted(os.listdir(dest)) if f.startswith("Godot_v") and not f.endswith(".zip")), "")
        if not exe or not os.path.isfile(exe):
            raise RuntimeError("the archive does not contain the program")
        os.chmod(exe, os.stat(exe).st_mode | 0o755)
        out = run_quiet([exe, "--version"] if tool == "godot" else [exe, "--background", "--factory-startup", "--version"],
                        timeout=120, env=tool_env())
        if (tool == "blender" and "Blender" not in out) or (tool == "godot" and not re.search(r"\d+\.\d+", out)):
            raise RuntimeError(f"the new {TOOL_LABEL[tool]} does not start here: " + (out.strip().splitlines() or ["no output"])[-1][:160])
    except (RuntimeError, OSError, *NET_ERRORS) as e:
        err(f"{TOOL_LABEL[tool]} could not be installed: {e}")
        if isinstance(e, DownloadCut):
            print("    Run it again: the download continues where it stopped.")
        return None
    finally:
        if not local and os.path.isfile(archive) and not os.path.isfile(archive + ".part"):
            with contextlib.suppress(OSError):
                os.remove(archive)
    st_all = load_state()
    prev = st_all.get(tool)
    st_all[tool] = {"version": ver, "exe": rel_to_root(exe), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if prev and prev.get("version") != ver:
        st_all[tool + "_prev"] = prev
    save_state(st_all)
    keep = {ver, (prev or {}).get("version")}
    for d in os.listdir(base):                         # only the current and the previous copy stay
        if d not in keep and not d.startswith(".") and os.path.isdir(os.path.join(base, d)):
            shutil.rmtree(os.path.join(base, d), ignore_errors=True)
    if local:                                          # unpacked and proven: the archive is not needed any more
        with contextlib.suppress(OSError):
            os.remove(archive)
    ok(f"{TOOL_LABEL[tool]} {ver} is installed in {rel_to_root(dest)}.")
    return exe


def rollback_tool(settings, tool):
    st = load_state()
    prev = st.get(tool + "_prev")
    if not prev or not os.path.isfile(os.path.join(PATHS.root, prev.get("exe", ""))):
        info(f"There is no earlier {TOOL_LABEL[tool]} to go back to.")
        return False
    st[tool], st[tool + "_prev"] = prev, st.get(tool)
    save_state(st)
    ok(f"Back to {TOOL_LABEL[tool]} {prev.get('version')}.")
    return True


def ensure_tool(settings, tool, why):
    """The program, installing Misa's portable copy first if there is none (asks; --yes answers yes)."""
    exe = tool_exe(settings, tool)
    if exe or RT.read_only:
        return exe
    if settings.get(tool) not in ("", "auto"):
        warn(f"Manual Settings -> {TOOL_LABEL[tool]} points to {settings.get(tool)}, which is not a program here.")
        return None
    size = "about 400 MB" if tool == "blender" else "about 70 MB"
    if not yes(f"{TOOL_LABEL[tool]} is needed {why}. Download Misa's own copy ({size}, from "
               f"{'blender.org' if tool == 'blender' else 'GitHub'}, checksum-verified)?", True):
        return None
    return install_tool(settings, tool)


BLENDER_SCRIPT = r'''# Misa's Blender step (runs inside Blender: blender --background --factory-startup --python this.py -- job.json).
# Written out by misa.py; do not edit the copy in data/ (it is replaced on every run).
# Job: import the raw GLB, make it one clean game object (scale in metres, base at the origin, triangle budget),
# save an editable .blend, export the game GLB, render previews, and write a JSON report. Every step that fails
# is reported, never hidden: the report's "errors" list is empty only when everything worked.
import contextlib, json, math, os, sys, time, traceback

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix

job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
rep = {"blender": bpy.app.version_string, "errors": [], "warnings": [], "steps": {}}


def save_report():
    tmp = job["report"] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    os.replace(tmp, job["report"])


def step(name):
    def wrap(fn):
        def run(*a, **k):
            t0 = time.time()
            try:
                out = fn(*a, **k)
                rep["steps"][name] = round(time.time() - t0, 2)
                return out
            except Exception as e:    # noqa: BLE001 - every failure goes into the report
                rep["errors"].append(f"{name}: {type(e).__name__}: {e}")
                rep["steps"][name] = "failed"
                traceback.print_exc()
                return None
        return run
    return wrap


def tri_count(me):
    return sum(len(p.vertices) - 2 for p in me.polygons)


def world_bbox(obj):
    mw = obj.matrix_world
    pts = [mw @ v.co for v in obj.data.vertices] or [mw @ Vector(c) for c in obj.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


@step("import")
def do_import():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=job["input"])
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("the GLB has no mesh")
    stand_relief_up()
    return meshes


def reversed_relief(path):
    """(reversed, standard) normal pictures by image index: do their own tangents run down the picture instead of up?
    ComfyUI's baked normal maps do, and say so in TANGENT. Blender drops TANGENT on import and assumes the standard,
    so without this every bump would be lit from the wrong side."""
    with open(path, "rb") as f:
        data = f.read()
    n = int.from_bytes(data[12:16], "little")
    doc = json.loads(data[20:20 + n])
    base = 28 + n

    def read(i, width):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        kind = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        if v.get("byteStride", 0) not in (0, width * np.dtype(kind).itemsize) or "sparse" in a or a.get("normalized"):
            raise ValueError("an accessor layout this check does not read")
        return np.frombuffer(data, kind, a["count"] * width, base + v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, width)

    votes = {}
    for mesh in doc.get("meshes", []):
        for prim in mesh["primitives"]:
            at = prim["attributes"]
            slot = doc["materials"][prim["material"]].get("normalTexture") if "material" in prim else None
            if slot is None or slot.get("texCoord", 0) or prim.get("mode", 4) != 4 or not {"TANGENT", "TEXCOORD_0", "NORMAL"} <= set(at):
                continue
            xyz, nrm, uv, tan = (read(at[k], w).astype(float) for k, w in (("POSITION", 3), ("NORMAL", 3), ("TEXCOORD_0", 2), ("TANGENT", 4)))
            tri = (read(prim["indices"], 1)[:, 0] if "indices" in prim else np.arange(len(xyz))).reshape(-1, 3)
            p, t = xyz[tri], uv[tri]
            d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            facing = np.sign((np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * nrm[tri].sum(1)).sum(1))
            # glTF counts v downwards: an upright triangle has a negative area here and needs w = +1.
            want = -np.sign(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) * facing
            got = np.sign(tan[tri, 3].sum(1))
            image = doc["textures"][slot["index"]].get("source")
            good, bad = votes.get(image, (0, 0))
            votes[image] = good + int((want * got > 0).sum()), bad + int((want * got < 0).sum())
    wrong = [i for i, (good, bad) in votes.items() if bad > 9 * good]
    return wrong, [i for i in votes if i not in wrong]


def stand_relief_up():
    try:
        wrong, right = reversed_relief(job["input"])
    except (KeyError, IndexError, ValueError) as e:
        rep["warnings"].append(f"could not check which way the normal map runs ({type(e).__name__}: {e})")
        return
    rep["relief_turned"] = 0
    if wrong and right:
        rep["warnings"].append("only some normal maps run the other way up; they were left as they are")
    if not wrong or right:
        return
    done = set()
    for mat in bpy.data.materials:
        for node in (mat.node_tree.nodes if mat.node_tree else []):
            if node.type != "NORMAL_MAP" or not node.inputs["Color"].links:
                continue
            source = node.inputs["Color"].links[0].from_node
            img = getattr(source, "image", None)
            if img is None or img.name in done:
                continue
            px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
            img.pixels.foreach_get(px)
            px[1::4] = 1 - px[1::4]
            img.pixels.foreach_set(px)
            img.update()
            img.pack()
            done.add(img.name)
    rep["relief_turned"] = len(done)


@step("join")
def do_join(meshes):
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
        if o.parent:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in list(bpy.context.scene.objects):      # empties and cameras from the import are not part of the asset
        if o is not obj:
            bpy.data.objects.remove(o, do_unlink=True)
    obj.name = obj.data.name = job["name"]
    return obj


@step("clean")
def do_clean(obj):
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    before_v, before_f = len(bm.verts), len(bm.faces)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges[:], dist=1e-7)
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    # floaters: separate pieces much smaller than the main body (generators leave crumbs around the object)
    # a GLB splits its vertices along UV seams, so pieces are joined by position: a small UV patch is not a floater
    bm.faces.ensure_lookup_table()
    at = {}
    for f in bm.faces:
        for v in f.verts:
            at.setdefault((round(v.co.x, 6), round(v.co.y, 6), round(v.co.z, 6)), []).append(f)
    seen, parts = set(), []
    for f in bm.faces:
        if f.index in seen:
            continue
        stack, part = [f], []
        seen.add(f.index)
        while stack:
            cur = stack.pop()
            part.append(cur)
            for v in cur.verts:
                for nb in at.pop((round(v.co.x, 6), round(v.co.y, 6), round(v.co.z, 6)), ()):
                    if nb.index not in seen:
                        seen.add(nb.index)
                        stack.append(nb)
        parts.append(part)
    parts.sort(key=len, reverse=True)
    removed = 0
    if len(parts) > 1 and job.get("drop_floaters", True):
        keep = max(1, len(parts[0]))
        crumbs = [p for p in parts[1:] if len(p) < keep * job.get("floater_ratio", 0.005)]
        geom = [f for p in crumbs for f in p]
        removed = len(crumbs)
        if geom:
            bmesh.ops.delete(bm, geom=geom, context="FACES")
            loose = [v for v in bm.verts if not v.link_faces]
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(me)
    bm.free()
    me.update()
    rep["clean"] = {"verts_before": before_v, "faces_before": before_f, "parts": len(parts), "floaters_removed": removed}


@step("decimate")
def do_decimate(obj):
    budget = int(job.get("max_triangles") or 0)
    tris = tri_count(obj.data)
    rep["triangles_in"] = tris
    if budget and tris > budget * 1.05:
        mod = obj.modifiers.new("MisaDecimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.001, budget / tris)
        mod.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
        rep["decimated"] = {"from": tris, "to": tri_count(obj.data), "budget": budget}


# ---- colours and detail from the pictures ------------------------------------------------------------------------
# The 3D models return darker, shifted colours and a soft face. The pictures the asset was made from know better:
# (1) a colour curve fitted between the model as each picture's camera sees it and the picture itself, for the whole
# texture; (2) the picture's own pixels, only where the model shows the same thing in the same place. Shape is not
# changed. Pure numpy: every texel becomes a 3D point, the points are the depth buffer.
AZIMUTH = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}


def box_blur(a, r):
    """Mean over (2r+1)^2 pixels, edges repeated; a is [H,W] or [H,W,C]."""
    for ax in (0, 1):
        n = a.shape[ax]
        pad = [(0, 0)] * a.ndim
        pad[ax] = (r + 1, r)
        s = np.cumsum(np.pad(a, pad, mode="edge"), axis=ax, dtype=np.float64)
        hi = np.take(s, np.arange(2 * r + 1, n + 2 * r + 1), axis=ax)
        a = ((hi - np.take(s, np.arange(0, n), axis=ax)) / (2 * r + 1)).astype(np.float32)
    return a


def shrink(mask, r):
    return box_blur(mask.astype(np.float32), r) > 0.999


def pixels_of(img):
    w, h = img.size
    a = np.empty(w * h * img.channels, dtype=np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(h, w, img.channels)             # row 0 is the bottom


def load_picture(path):
    """(rgb, subject mask) of a picture, or raises when the background is neither transparent nor plain."""
    img = bpy.data.images.load(path, check_existing=False)
    try:
        a = pixels_of(img)
    finally:
        bpy.data.images.remove(img)
    if a.shape[2] < 3:
        raise ValueError("not a colour picture")
    if a.shape[2] == 4 and float((a[..., 3] < 0.1).mean()) > 0.05:
        return a[..., :3], a[..., 3] > 0.5
    a = a[..., :3]
    b = max(2, min(a.shape[:2]) // 100)
    rim = np.concatenate([a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    bg = np.median(rim, axis=0)
    if float((np.abs(rim - bg).max(1) < 0.06).mean()) < 0.9:
        raise ValueError("its background is not plain")
    m = box_blur((np.abs(a - bg).max(2) > 0.07).astype(np.float32), 1) > 0.5
    return a, m


def texel_points(obj, n):
    """For an n x n texture: (rows, cols, positions, normals) of every texel a triangle covers."""
    me = obj.data
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tl, tv = np.empty(nt * 3, np.int32), np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("loops", tl)
    me.loop_triangles.foreach_get("vertices", tv)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    T = uv.reshape(-1, 2)[tl].reshape(-1, 3, 2) * n - 0.5
    V = co.reshape(-1, 3)[tv].reshape(-1, 3, 3)
    N = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
    lo = np.floor(T.min(1)).astype(np.int64)
    span = (np.ceil(T.max(1)).astype(np.int64) - lo).max(1) + 1
    d1, d2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    ok = np.abs(det) > 1e-9
    out, size, prev = [], 2, 0
    while prev < span.max():
        ids = np.nonzero(ok & (span > prev) & (span <= size))[0]
        g = np.stack(np.meshgrid(np.arange(size), np.arange(size), indexing="ij"), -1).reshape(-1, 2)   # x, y
        per = max(1, 4_000_000 // len(g))
        for s in range(0, len(ids), per):
            i = ids[s:s + per]
            p = lo[i][:, None] + g[None]
            q = p - T[i, 0][:, None]
            b1 = (q[..., 0] * d2[i, 1][:, None] - q[..., 1] * d2[i, 0][:, None]) / det[i][:, None]
            b2 = (q[..., 1] * d1[i, 0][:, None] - q[..., 0] * d1[i, 1][:, None]) / det[i][:, None]
            k, m = np.nonzero((b1 >= -1e-4) & (b2 >= -1e-4) & (b1 + b2 <= 1.0001) & (p >= 0).all(2) & (p < n).all(2))
            w1, w2 = b1[k, m][:, None], b2[k, m][:, None]
            t = i[k]
            pos = V[t, 0] * (1 - w1 - w2) + V[t, 1] * w1 + V[t, 2] * w2
            out.append((p[k, m, 1].astype(np.int32), p[k, m, 0].astype(np.int32), pos.astype(np.float32), N[t]))
        prev, size = size, size * 2
    r, c, pos, nrm = (np.concatenate(x) for x in zip(*out))
    _, first = np.unique(r.astype(np.int64) * n + c, return_index=True)       # a texel on a shared edge once
    return r[first], c[first], pos[first], nrm[first]


def bilinear(a, x, y):
    h, w = a.shape[:2]
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x - x0)[:, None].astype(np.float32), (y - y0)[:, None].astype(np.float32)
    return ((a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx) * (1 - fy) + (a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx) * fy)


def curve_terms(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return np.stack([np.ones_like(r), r, g, b, r * g, g * b, r * b, r * r, g * g, b * b], -1)


def see(view, path, P, N, rig):
    """How one picture sees the model: a dict with the picture, the texels it shows, and both as half-size images."""
    pic, mask = load_picture(path)
    ys, xs = np.nonzero(mask)
    if len(xs) < 2000:
        raise ValueError("no subject found in it")
    x0, x1, y0, y1 = np.percentile(xs, 0.02), np.percentile(xs, 99.98), np.percentile(ys, 0.02), np.percentile(ys, 99.98)
    az = math.radians(AZIMUTH[view])
    right, back = np.array([math.cos(az), math.sin(az), 0], np.float32), np.array([math.sin(az), -math.cos(az), 0], np.float32)
    x, y, toward = P @ right, P[:, 2], P @ back
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if rig:                      # the camera the multi-view model was given: 20 degrees, the subject at 1/1.1 of the frame
        dist = 1.1 * 0.5 / math.tan(math.radians(10))
        s = 1.1 * max(x1 - x0, y1 - y0) / (2 * math.tan(math.radians(10)))
        depth = dist - toward
        px, py = cx + x / depth * s, cy + y / depth * s
        rays = np.stack([-P[:, 0] + back[0] * dist, -P[:, 1] + back[1] * dist, -P[:, 2]], 1)
        cos = (N * rays).sum(1) / np.linalg.norm(rays, axis=1)
    else:                        # no known camera: a long lens, fitted to the subject's height and middle
        unit = (y1 - y0) / max(float(np.ptp(y)), 1e-6)
        px, py = cx + (x - (x.min() + x.max()) / 2) * unit, cy + (y - (y.min() + y.max()) / 2) * unit
        depth, cos = -toward, N @ back
    k = max(1, int(round(max(x1 - x0, y1 - y0) / 700)))           # the comparison runs at about 700 px
    h, w = pic.shape[0] // k, pic.shape[1] // k
    small = pic[:h * k, :w * k].reshape(h, k, w, k, 3).mean((1, 3))
    m = mask[:h * k, :w * k].reshape(h, k, w, k).mean((1, 3)) > 0.5
    size = float(np.ptp(P[:, 2]))
    fits = [(px, py)]
    if rig:                      # the same camera, moved and zoomed so that the outlines' height and middle meet
        z = (y1 - y0) / max(float(np.ptp(py)), 1e-6)
        fits.append((cx + (px - (px.min() + px.max()) / 2) * z, cy + (py - (py.min() + py.max()) / 2) * z))
    iou = -1.0
    for qx, qy in fits:          # the one whose outline matches the picture better
        at = np.clip((qy / k).astype(np.int32), 0, h - 1).astype(np.int64) * w + np.clip((qx / k).astype(np.int32), 0, w - 1)
        zb = np.full(h * w, np.inf, np.float32)
        np.minimum.at(zb, at, depth.astype(np.float32))
        cover = box_blur(np.isfinite(zb.reshape(h, w)).astype(np.float32), 1) > 0.5
        score = float((cover & m).sum() / max(1, (cover | m).sum()))
        if score > iou:
            iou, px, py, cell, near, hit = score, qx, qy, at, zb, cover
    seen = (depth < near[cell] + 0.006 * size) & (cos > 0.05)
    near = near.reshape(h, w)
    # not at outlines or where one part passes in front of another: a pixel's shift there paints the wrong part
    d = np.where(np.isfinite(near), near, np.nan)
    pad = np.pad(d, 2, constant_values=np.nan)
    with np.errstate(invalid="ignore"):
        jump = np.zeros((h, w), bool)
        for dy, dx in ((0, 4), (4, 0), (0, 0), (4, 4), (2, 0), (0, 2), (2, 4), (4, 2)):
            jump |= np.abs(pad[dy:dy + h, dx:dx + w] - d) > 0.02 * size
    inner = shrink(m & hit, 3) & shrink(~jump, 1)
    front = near.copy()
    for _ in range(max(3, int(0.014 * (y1 - y0) / k))):           # the nearest depth around each pixel
        g = np.pad(front, 1, mode="edge")
        front = np.minimum.reduce([front, g[:-2, 1:-1], g[2:, 1:-1], g[1:-1, :-2], g[1:-1, 2:]])
    with np.errstate(invalid="ignore"):
        behind = near - front > 0.06 * size
    return {"view": view, "pic": pic, "small": small, "k": k, "px": px, "py": py, "cell": cell, "seen": seen, "cos": cos,
            "inner": inner, "behind": behind, "jump": jump,
            "solid": shrink(m, 2).astype(np.float32), "hw": (h, w), "iou": iou}


def clear_projection(jump, move):
    """Reject alignment paths crossing a depth break, including thin strands between endpoints."""
    h, w = jump.shape
    yy, xx = np.ogrid[:h, :w]
    clear = ~jump
    steps = int(np.ceil(np.abs(move).max()))
    for i in range(1, steps + 1):
        dx, dy = np.rint(move * (i / steps)).astype(np.int32).transpose(2, 0, 1)
        x, y = xx + dx, yy + dy
        clear &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
        clear &= ~jump[y.clip(0, h - 1), x.clip(0, w - 1)]
    return clear


def as_seen(v, colours):
    """The model in these texel colours, as this picture's camera sees it (half size), and where it is covered."""
    h, w = v["hw"]
    s = v["seen"]
    n = np.bincount(v["cell"][s], minlength=h * w).astype(np.float32)
    a = np.stack([np.bincount(v["cell"][s], weights=colours[s, c], minlength=h * w) for c in range(3)], 1).astype(np.float32)
    n = box_blur(n.reshape(h, w), 1)
    a = box_blur(a.reshape(h, w, 3), 1)
    return a / np.maximum(n, 1e-6)[..., None], n > 1e-3


def line_up(a, b, m, most):
    """How far to move in picture b, per pixel, to meet the same spot of a (the model as seen): [H,W,2] in x, y.
    Lucas-Kanade from coarse to fine with a wide window: a nudge for whole features, never more than `most` pixels."""
    H, W = m.shape
    f = np.zeros((1, 1, 2), np.float32)
    for k in (8, 4, 2):
        h, w = H // k, W // k
        def small(x):
            return x[:h * k, :w * k].reshape((h, k, w, k) + x.shape[2:]).mean((1, 3)).astype(np.float32)
        A, B, M = small(a), small(b), small(m.astype(np.float32)) > 0.99
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        f = bilinear(f, xx.ravel() * f.shape[1] / w, yy.ravel() * f.shape[0] / h).reshape(h, w, 2) if f.shape[0] > 1 else np.zeros((h, w, 2), np.float32)
        r = max(3, 40 // k)
        for _ in range(8):
            C = bilinear(B, (xx + f[..., 0] / k).ravel(), (yy + f[..., 1] / k).ravel()).reshape(A.shape)
            g = (A + C) / 2
            gy, gx = np.gradient(g, axis=(0, 1))
            d = np.clip(A - C, -0.2, 0.2)
            xx2, yy2, xy, xt, yt = (box_blur(box_blur((p * q).sum(2) * M, r), r) for p, q in ((gx, gx), (gy, gy), (gx, gy), (gx, d), (gy, d)))
            e = 2e-4 + 0.05 * (xx2 + yy2)
            xx2, yy2 = xx2 + e, yy2 + e
            det = xx2 * yy2 - xy * xy
            f[..., 0] += k * np.clip((yy2 * xt - xy * yt) / det, -1, 1)
            f[..., 1] += k * np.clip((xx2 * yt - xy * xt) / det, -1, 1)
            f = np.clip(box_blur(f, r // 2), -most, most)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return bilinear(f, xx.ravel() * f.shape[1] / W, yy.ravel() * f.shape[0] / H).reshape(H, W, 2)


def spread(P, col, change, known):
    """The mean change of the known texels near every texel, among those of about its own brightness and warmth."""
    lum = np.clip(col.mean(1) * 9.99, 0, 9).astype(np.int64) + 1
    warm = np.clip((col[:, 0] - col[:, 2] + 0.5) * 9.99, 0, 9).astype(np.int64) + 1
    at = ((P - P.min(0)) / (float(np.ptp(P[:, 2])) / 50)).astype(np.int64) + 1
    dims = tuple(at.max(0) + 2) + (12, 12)
    cell = np.ravel_multi_index((at[:, 0], at[:, 1], at[:, 2], lum, warm), dims)
    size = int(np.prod(dims))
    grid = np.stack([np.bincount(cell[known], weights=w, minlength=size)
                     for w in (np.ones(int(known.sum())), *change[known].T)], -1).reshape(dims + (4,)).astype(np.float32)
    for turn in range(5):                    # wide in space, one step in colour
        for ax in range(3 if turn else 5):
            pad = [(0, 0)] * 6
            pad[ax] = (1, 1)
            g = np.pad(grid, pad)
            cut = [slice(None)] * 6
            lo, mid, hi = (tuple(cut[:ax] + [x] + cut[ax + 1:]) for x in (slice(0, -2), slice(1, -1), slice(2, None)))
            grid = (g[lo] + 2 * g[mid] + g[hi]) / 4
    got = grid.reshape(-1, 4)[cell]
    return got[:, 1:] / (got[:, :1] + 0.5)


UNKNOWN, SKIN, HAIR = 0, 1, 2
_CLASSES = {"Face": SKIN, "Neck": SKIN, "Front hair": HAIR, "Back hair": HAIR, "Ponytail": HAIR,
            "Left eyebrow": 4, "Right eyebrow": 4, "Left eye": 4, "Right eye": 4, "Lips": 4, "Clothing": 4}
_LANDMARKS = {"Crown", "Chin", "Nose tip", "Left pupil", "Right pupil", "Left inner eye", "Left outer eye",
              "Right inner eye", "Right outer eye", "Left mouth corner", "Right mouth corner", "Upper lip",
              "Lower lip", "Hairline", "Ponytail tie", "Left ear", "Right ear", "Neck centre"}


def _point(p):
    return isinstance(p, list) and len(p) == 2 and all(type(v) in (float, int) and 0 <= v <= 1 for v in p)


def _check_masks(masks):
    if not isinstance(masks, dict) or not masks.keys() <= _CLASSES.keys():
        raise ValueError("Invalid reference regions")
    for region, poly in masks.items():
        if not isinstance(poly, list) or not 3 <= len(poly) <= 2048 or not all(map(_point, poly)):
            raise ValueError("Expected 3–2048 normalized points for " + region)
        area = sum(a[0]*b[1] - a[1]*b[0] for a, b in zip(poly, poly[1:]+poly[:1]))
        if abs(area) <= 1e-12:
            raise ValueError("Empty polygon for " + region)


def _size(w, h):
    if type(w) is not int or type(h) is not int or min(w,h) < 1 or max(w,h) > 8192 or w*h > 24000000:
        raise ValueError("Invalid reference dimensions")


def rasterize_masks(masks, width, height, *, bottom_up=False):
    """Even-odd pixel-centre fill. Overlap between owners and explicitly marked features stays unknown."""
    import numpy as np
    _size(width, height)
    _check_masks(masks)
    owners = np.zeros((height, width), dtype=np.uint8)
    for region, poly in masks.items():
        points = np.asarray(poly, dtype=np.float64) * (width, height) - .5
        (x0, y0), (x1, y1) = np.ceil([points.min(0), points.max(0)]).astype(int)
        if x0 >= x1 or y0 >= y1:
            continue
        # Toggle crossings in a bounding box. Each edge includes its top vertex and excludes its bottom.
        flags = np.zeros((y1-y0, x1-x0+1), dtype=np.uint8)
        for a, b in zip(points, np.roll(points, -1, axis=0)):
            if a[1] > b[1]:
                a, b = b, a
            start, end = int(np.ceil(a[1])), int(np.ceil(b[1]))
            if start == end:
                continue
            rows = np.arange(start, end)
            xs = a[0] + (rows-a[1])/(b[1]-a[1]) * (b[0]-a[0])
            cols = np.ceil(xs).astype(int).clip(x0, x1)
            flags[rows-y0, cols-x0] ^= _CLASSES[region]
        np.bitwise_xor.accumulate(flags, axis=1, out=flags)
        owners[y0:y1, x0:x1] |= flags[:, :-1]
    owners[owners > HAIR] = UNKNOWN
    return owners[::-1] if bottom_up else owners


def projected_owners(owners, x, y):
    """Sample in pixel indices (pixel 0 centred at 0). Only unanimous bilinear contributors count."""
    import numpy as np
    h, w = owners.shape
    x, y = np.broadcast_arrays(x, y)
    ok = (x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1)
    x, y = np.where(ok, x, 0), np.where(ok, y, 0)
    left, top = x.astype(np.intp), y.astype(np.intp)
    right, bottom = np.ceil(x).astype(np.intp), np.ceil(y).astype(np.intp)
    label = owners[top, left]
    ok &= (label == owners[bottom, left]) & (label == owners[top, right]) & (label == owners[bottom, right])
    return np.where(ok, label, np.uint8(UNKNOWN))


def temple_repair(P, r, c, base, new, allowed=None):
    """Repair local outliers using colour changes on nearby surfaces with similar original albedo."""
    height = float(np.ptp(P[:, 2]))
    if height <= 0:
        return 0
    down = (P[:, 2].max() - P[:, 2]) / height
    side = np.abs(P[:, 0] - np.median(P[:, 0])) / height
    mid = (down > .11) & (down < .18)
    if not mid.any():
        return 0
    # Exclude the forward facial plane so original brows and lashes cannot ghost through.
    front = np.percentile(P[mid, 1], 2)
    depth = np.clip(((P[:, 1] - front) / height - .033) / .012, 0, 1)
    ix = np.flatnonzero((down < .234) & (side > .032) & (side < .125) & (depth > 0))
    if len(ix) < 100:
        return 0
    r, c = r[ix], c[ix]
    original = np.sqrt(np.clip(base[r, c], 0, 1))
    painted = np.sqrt(np.clip(new[r, c], 0, 1))
    p = P[ix] / (.04 * height)
    palette = (original * 6).astype(np.int32) @ np.array([49, 7, 1], np.int32)
    corr = np.zeros_like(original)
    count = np.zeros(len(p), np.float32)
    delta = painted - original
    good = np.abs(delta).max(1) < .27
    # Two overlapping grids limit hard boundaries. Sparse groups keep their projection.
    for shift in (0., .5):
        cell = np.floor(p + shift).astype(np.int32)
        key = np.ravel_multi_index((cell - cell.min(0)).T, np.ptp(cell, axis=0) + 1) * 343 + palette
        idx = np.unique(key, return_inverse=True)[1].ravel()
        nums = np.bincount(idx, weights=good)
        total = np.bincount(idx)
        sums = np.stack([np.bincount(idx, weights=v * good) for v in delta.T], 1)
        means = sums / np.maximum(1, nums[:, None])
        valid = (nums >= 12) & (nums >= total * .3)
        corr += means[idx] * valid[idx, None]
        count += valid[idx]
    expect = original + corr / np.maximum(1, count[:, None])
    distance = np.abs(expect - painted).max(1)
    lateral = np.clip((side[ix] - .032) / .01, 0, 1) * np.clip((.125 - side[ix]) / .02, 0, 1)
    alpha = np.clip((distance - .15) / .16, 0, 1) * lateral * np.clip((.234 - down[ix]) / .035, 0, 1)
    alpha *= (count > 0) * depth[ix]
    if allowed is not None:
        alpha *= allowed[ix]
    new[r, c] += alpha[:, None] * (np.clip(expect, 0, 1)**2 - new[r, c])
    return int((alpha > .5).sum())


def do_pictures(obj):
    pics = {v: p for v, p in (job.get("pictures") or {}).items() if v in AZIMUTH and os.path.isfile(p)}
    if not pics:
        return
    t0 = time.time()
    mats = [m for m in obj.data.materials if m and m.node_tree]
    bsdf = next((n for n in mats[0].node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if len(mats) == 1 else None
    link = bsdf.inputs["Base Color"].links if bsdf else ()
    img = link[0].from_node.image if link and link[0].from_node.type == "TEX_IMAGE" else None
    if img is None or not obj.data.uv_layers or img.size[0] != img.size[1]:
        return
    tex = pixels_of(img)
    n = tex.shape[0]
    base = tex[..., :3].copy()
    r, c, P, N = texel_points(obj, n)
    col = base[r, c]
    out = rep["pictures"] = {"views": {}}
    views = []
    for name in AZIMUTH:
        if name in pics:
            try:
                v = see(name, pics[name], P, N, bool(job.get("rig_camera")))
            except (ValueError, RuntimeError) as e:
                out["views"][name] = {"skipped": str(e)}
                continue
            views.append(v)
            out["views"][name] = {"outline_match": round(v["iou"], 3)}
    # (1) one colour curve for the whole texture
    X, Y = [], []
    for v in views:
        if v["iou"] >= 0.6:
            a, on = as_seen(v, col)
            keep = on & v["inner"]
            X.append(box_blur(a, 2)[keep])
            Y.append(box_blur(v["small"], 2)[keep])
    if not X or sum(map(len, X)) < 3000:
        out["result"] = ("; ".join(f"the {k} picture was skipped, {d['skipped']}" for k, d in out["views"].items() if "skipped" in d)
                         or "the model's outline is too different from the picture")
        return
    X, Y = np.concatenate(X), np.concatenate(Y)
    step_ = max(1, len(X) // 200_000)
    X, Y = X[::step_].astype(np.float64), Y[::step_].astype(np.float64)
    F = curve_terms(X)
    same = np.zeros((10, 3))
    same[1:4] = np.eye(3)                             # little evidence pulls to "no change"
    ridge = np.eye(10) * 0.002 * len(X)
    w = np.ones(len(X))
    for _ in range(15):                               # parts that do not line up count less and less
        W = np.linalg.solve((F * w[:, None]).T @ F + ridge, (F * w[:, None]).T @ Y + ridge @ same)
        err = np.abs(F @ W - Y).max(1)
        w = 1 / (1 + (err / 0.06) ** 2)
    fits = float((err < 0.12).mean())
    out.update(colour_error_before=round(float(np.median(np.abs(X - Y).max(1))), 3),
               colour_error_after=round(float(np.median(err)), 3), fits=round(fits, 3))
    if fits < 0.5 or out["colour_error_after"] >= out["colour_error_before"]:
        out["result"] = "the colours do not follow the pictures"
        return
    new = np.clip(base + np.clip(curve_terms(base) @ W.astype(np.float32) - base, -0.3, 0.3), 0, 1)
    # (2) the pictures' own pixels, on everything a picture sees well. In patches the model's drawing would show through
    # between them, so a view is painted whole, nudged into place first, or not at all.
    col = new[r, c]
    num, den = np.zeros_like(col), np.zeros(len(col), np.float32)
    best = np.zeros(len(col), np.float32)
    painting = []
    for v in views:
        if v["iou"] < 0.85 or v["view"] not in (job.get("paint_views") or ()):
            continue
        a, on = as_seen(v, col)
        h, wd = v["hw"]
        rows = np.nonzero(on & v["inner"])[0]
        if not rows.size or np.ptp(rows) == 0:
            out["views"][v["view"]]["skipped"] = "no usable interior for alignment"
            continue
        tall = float(np.ptp(np.nonzero(v["inner"])[0]))
        move = line_up(a, v["small"], on & v["inner"], 0.02 * tall)
        at = v["px"] / v["k"] - 0.5, v["py"] / v["k"] - 0.5
        shift = bilinear(move, *at)
        x, y = v["px"] + shift[:, 0] * v["k"], v["py"] + shift[:, 1] * v["k"]
        # beside something well in front of it (a hand before the thigh) the picture may show that: there, colours must agree
        yy, xx = np.mgrid[0:h, 0:wd].astype(np.float32)
        there = bilinear(v["small"], (xx + move[..., 0]).ravel(), (yy + move[..., 1]).ravel()).reshape(h, wd, 3)
        odd = np.abs(box_blur(a, 1) - box_blur(there, 1)).max(2) > 0.16
        sure = on & v["inner"]
        agree = float((np.abs(box_blur(a, 3) - box_blur(there, 3)).max(2)[sure] < 0.16).mean())
        far = float(np.percentile(np.abs(move[v["inner"]]).max(1), 95)) / tall
        out["views"][v["view"]].update(agrees=round(agree, 3), moved=round(far, 4))
        clear = clear_projection(v["jump"], move)
        out["views"][v["view"]]["blocked_by_depth_or_frame"] = int((sure & ~clear).sum())
        v.update(clear=clear, at=at, x=x, y=y, lines_up=agree > 0.87 and far < 0.019,
                 good=box_blur(shrink(on & v["inner"] & ~(v["behind"] & odd), 1).astype(np.float32), 3))
        # how the surface around a texel faces the camera: a crease beside the nose belongs to the face, not to a side view
        turn, _on = as_seen(v, np.repeat(v["cos"][:, None], 3, 1).astype(np.float32))
        v["facing"] = bilinear(box_blur(turn[..., :1], max(2, int(0.006 * tall))), *at)[:, 0]
        painting.append(v)
    if sum(v["lines_up"] for v in painting) * 2 <= len(painting):     # another pose or drawing: only the colours are used
        painting = []
    masks = job.get("head_masks") or {}
    allowed = np.zeros(len(col), bool) if masks else None
    for v in painting:
        if not v["lines_up"]:
            continue
        at, x, y = v["at"], v["x"], v["y"]
        g = bilinear(v["good"][..., None], *at)[:, 0]
        g = g * bilinear(v["solid"][..., None], x / v["k"] - 0.5, y / v["k"] - 0.5)[:, 0]
        g = np.clip((g - 0.2) / 0.6, 0, 1) * v["seen"] * np.clip((np.maximum(v["cos"], v["facing"]) - 0.2) / 0.3, 0, 1)
        # Apply after feathering so adjacent colours cannot reopen a blocked path.
        g *= v["clear"].ravel()[v["cell"]]
        wt = g * np.maximum(np.maximum(v["cos"], v["facing"]), 0) ** 4
        s = wt > 0
        if masks.get(v["view"]):
            ids = np.flatnonzero(s)
            h, w = v["pic"].shape[:2]
            owners = rasterize_masks(masks[v["view"]], w, h, bottom_up=True)
            marked = ids[projected_owners(owners, x[s], y[s]) == HAIR]
            allowed[marked] = True
            out["views"][v["view"]]["hair_samples"] = len(marked)
        num[s] += bilinear(v["pic"], x[s], y[s]) * wt[s, None]
        den[s] += wt[s]
        best = np.maximum(best, g)
        out["views"][v["view"]]["painted"] = round(float((g[v["seen"]] > 0.5).mean()), 3)
    s = best > 0.7
    if s.any():                  # what no picture shows follows the painted parts of like colour around it
        paint = num / np.maximum(den, 1e-9)[:, None]
        col += np.clip(spread(P, col, paint - col, s), -0.12, 0.12) * (1 - best[:, None])
        new[r, c] = col
    s = den > 0
    new[r[s], c[s]] = col[s] * (1 - best[s, None]) + num[s] / den[s, None] * best[s, None]
    if job.get("character") and job.get("rig_camera") and sum(v["lines_up"] for v in painting) >= 2:
        out["temple_repaired"] = temple_repair(P, r, c, base, new, allowed)
    # the gutter between UV islands takes its neighbours' colour, else seams show
    known = np.zeros((n, n), bool)
    known[r, c] = True
    for _ in range(max(2, n // 512)):
        cnt = box_blur(known.astype(np.float32), 1) * 9
        ring = ~known & (cnt > 0.5)
        new[ring] = (box_blur(new * known[..., None], 1) * 9)[ring] / cnt[ring][:, None]
        known |= ring
    tex[..., :3] = np.clip(new, 0, 1)
    img.pixels.foreach_set(tex.ravel())
    img.update()
    img.pack()
    out["result"] = "matched"
    out["seconds"] = round(time.time() - t0, 1)


def match_pictures(obj):
    """Never a reason to lose the model: any failure leaves the texture as it was and is noted."""
    try:
        t0 = time.time()
        do_pictures(obj)
        rep["steps"]["pictures"] = round(time.time() - t0, 2)
    except Exception as e:    # noqa: BLE001 - it goes into the report
        traceback.print_exc()
        rep["steps"]["pictures"] = "failed"
        rep["warnings"].append(f"the colours were not matched to the picture ({type(e).__name__}: {e})")


@step("scale")
def do_scale(obj):
    lo, hi = world_bbox(obj)
    dims = hi - lo
    size = float(job.get("size_m") or 0)
    axis = job.get("size_axis", "longest")
    ref = dims.z if axis == "height" else max(dims)
    if size > 0 and ref > 1e-9:
        f = size / ref
        obj.data.transform(Matrix.Scale(f, 4))
        obj.data.update()
        lo, hi = world_bbox(obj)
    # base of the object at the origin, centred on X/Y (Blender is Z-up; Godot gets Y-up from the glTF export)
    shift = Vector((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z if job.get("origin", "bottom") == "bottom" else -(lo.z + hi.z) / 2))
    obj.data.transform(Matrix.Translation(shift))
    obj.data.update()
    obj.location = (0, 0, 0)
    lo, hi = world_bbox(obj)
    rep["size_m"] = {"x": round(hi.x - lo.x, 4), "y_depth": round(hi.y - lo.y, 4), "z_height": round(hi.z - lo.z, 4)}


@step("shading")
def do_shading(obj):
    # glTF carries its own normals; keep them. Only meshes without custom normals get smooth shading.
    me = obj.data
    if not me.has_custom_normals:
        for p in me.polygons:
            p.use_smooth = True


@step("inspect")
def do_inspect(obj):
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    nonman = sum(1 for e in bm.edges if not e.is_manifold)
    boundary = sum(1 for e in bm.edges if e.is_boundary)
    bm.free()
    imgs = []
    for img in bpy.data.images:
        if img.size[0]:
            imgs.append({"name": img.name, "size": [img.size[0], img.size[1]]})
    rep["mesh"] = {"triangles": tri_count(me), "vertices": len(me.vertices), "uv_layers": len(me.uv_layers),
                   "materials": [m.name for m in me.materials if m], "non_manifold_edges": nonman,
                   "boundary_edges": boundary, "images": imgs}


@step("save_blend")
def do_save_blend():
    if job.get("blend"):
        with_suppress = True
        try:
            bpy.ops.file.pack_all()
        except RuntimeError as e:
            rep["warnings"].append(f"could not pack textures into the .blend: {e}")
        bpy.ops.wm.save_as_mainfile(filepath=job["blend"], compress=True)
        return with_suppress


@step("export")
def do_export():
    kw = dict(filepath=job["output"], export_format="GLB", export_yup=True, export_apply=True)
    try:
        bpy.ops.export_scene.gltf(**kw, export_image_format="AUTO")
    except TypeError:
        bpy.ops.export_scene.gltf(**kw)
    if not os.path.isfile(job["output"]) or os.path.getsize(job["output"]) < 100:
        raise RuntimeError("the exporter wrote no file")


def pick_device(scene):
    """Cycles on the graphics card when Blender sees one (HIP on AMD, OptiX/CUDA on NVIDIA), else the CPU."""
    want = job.get("device", "auto")
    scene.cycles.device = "CPU"
    if want == "cpu":
        return "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return "CPU"
    for kind in ("HIP", "OPTIX", "CUDA", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.refresh_devices()
        devs = [d for d in prefs.devices if d.type == kind]
        if devs:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            return f"{kind}: " + ", ".join(d.name for d in devs)
    return "CPU"


def render_still(scene):
    try:
        bpy.ops.render.render(write_still=True)
    except RuntimeError as exc:
        if "denois" not in str(exc).lower() or not getattr(scene.cycles, "use_denoising", False):
            raise
        scene.cycles.use_denoising = False
        rep["preview_denoising"] = "unavailable"
        bpy.ops.render.render(write_still=True)


@step("render")
def do_render(obj):
    if not job.get("previews_dir"):
        return
    os.makedirs(job["previews_dir"], exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    rep["render_device"] = pick_device(scene)
    scene.cycles.samples = int(job.get("samples", 24))
    with_denoise = True
    try:
        scene.cycles.use_denoising = with_denoise
    except AttributeError:
        pass
    px = int(job.get("preview_px", 512))
    scene.render.resolution_x = scene.render.resolution_y = px
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    with contextlib.suppress(TypeError, AttributeError):          # true texture colours (AgX washes them out)
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    world = bpy.data.worlds.new("MisaWorld")
    scene.world = world
    if not world.node_tree:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.55, 0.56, 0.58, 1.0)
        bg.inputs[1].default_value = 0.8
    lo, hi = world_bbox(obj)
    center = (lo + hi) / 2
    radius = max((hi - lo).length / 2, 1e-3)
    # soft key, fill and rim lights scaled to the object; white cloth must not burn out
    for name, energy, d in (("Key", 130, Vector((0.7, -1.4, 1.0))), ("Fill", 80, Vector((-1.4, -0.8, 0.4))),
                            ("Rim", 130, Vector((0.2, 1.5, 1.0)))):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy * radius * radius
        ld.size = radius * 3
        lo_ = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo_)
        lo_.location = center + d.normalized() * radius * 4
        lo_.rotation_euler = (center - lo_.location).to_track_quat("-Z", "Y").to_euler()
    cam_d = bpy.data.cameras.new("MisaCam")
    cam_d.lens = 50
    cam = bpy.data.objects.new("MisaCam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam
    half = math.tan(cam_d.angle / 2) / 1.06              # 6 % air around the object
    pts = np.array([v.co for v in obj.data.vertices], dtype=np.float64) - np.array(center)
    views = {"front": (0, -1, 0.25), "right": (1, 0, 0.25), "back": (0, 1, 0.25), "three_quarter": (0.8, -0.8, 0.6)}
    files = []
    for name in job.get("views") or views:
        v = Vector(views[name]).normalized()
        turn = (-v).to_track_quat("-Z", "Y")
        right, up = np.array(turn @ Vector((1, 0, 0))), np.array(turn @ Vector((0, 1, 0)))
        toward = pts @ np.array(v)                       # as near as every point still fits in the picture
        dist = float((np.maximum(np.abs(pts @ right), np.abs(pts @ up)) / half + toward).max())
        cam.location = center + v * dist
        cam.rotation_euler = turn.to_euler()
        cam_d.clip_start, cam_d.clip_end = dist / 100, dist * 10
        path = os.path.join(job["previews_dir"], f"{job['name']}_{name}.png")
        scene.render.filepath = path
        try:
            render_still(scene)
        except RuntimeError as e:
            if scene.cycles.device != "GPU":
                raise
            scene.cycles.device = "CPU"           # a GPU that Blender lists but cannot render on: once more on the CPU
            rep["warnings"].append(f"the graphics card could not render ({e}); previews were rendered on the CPU")
            rep["render_device"] += " -> CPU"
            render_still(scene)
        files.append(path)
    rep["previews"] = files
    for o in [o for o in scene.objects if o.type in ("LIGHT", "CAMERA")]:
        bpy.data.objects.remove(o, do_unlink=True)


meshes = do_import()
if meshes:
    obj = do_join(meshes)
    if obj:
        do_clean(obj)
        do_decimate(obj)
        match_pictures(obj)
        do_scale(obj)
        do_shading(obj)
        do_inspect(obj)
        do_export()
        rep["exported"] = os.path.isfile(job["output"]) and not rep["errors"]
        save_report()                             # a crash while rendering must not lose the finished export
        do_render(obj)
        do_save_blend()
rep["ok"] = not rep["errors"]
rep["finished"] = True
save_report()
sys.exit(0 if rep["ok"] else 1)
'''

RIG_SCRIPT = r'''# Misa's rig step (runs inside Blender: blender --background --factory-startup --python this.py -- job.json).
# Written out by misa.py; do not edit the copy in data/ (it is replaced on every run).
# Job: take a finished standing character (game GLB: metres, base at the origin, facing -Y in Blender), rebuild it as
# a clean quad mesh with its textures baked over, find the joints from the body's shape, build a skeleton with
# Godot's humanoid bone names, skin it, add idle/walk/run clips, export the rigged GLB and an editable .blend, and
# render test poses. Steps that fail are reported, never hidden.
import contextlib, heapq, json, math, os, shutil, subprocess, sys, tempfile, time, traceback

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform
from mathutils.kdtree import KDTree

job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
rep = {"blender": bpy.app.version_string, "errors": [], "warnings": [], "steps": {}}
SIDES = (("Left", 1), ("Right", -1))         # the character's own left is +X when it faces -Y


class Stop(Exception):
    """A step the rest depends on failed; it is in the report already."""


def save_report():
    tmp = job["report"] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    os.replace(tmp, job["report"])


def step(name, fn, *a, needed=True):
    t0 = time.time()
    try:
        out = fn(*a)
        rep["steps"][name] = round(time.time() - t0, 2)
        return out
    except Exception as e:    # noqa: BLE001 - every failure goes into the report
        rep["errors" if needed else "warnings"].append(f"{name}: {type(e).__name__}: {e}")
        rep["steps"][name] = "failed"
        traceback.print_exc()
        if needed:
            raise Stop from e
        return None


def select_only(*objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[-1]


def verts_np(me):
    a = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3).astype(np.float64)


def tri_count(me):
    return sum(len(p.vertices) - 2 for p in me.polygons)


def bvh_of(me):
    return BVHTree.FromPolygons([v.co for v in me.vertices], [tuple(p.vertices) for p in me.polygons])


def do_import():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=job["input"])
    scene = bpy.context.scene
    if any(o.type == "ARMATURE" for o in scene.objects):
        raise RuntimeError("the model already has a skeleton")
    meshes = [o for o in scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("the GLB has no mesh")
    for o in meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    select_only(*meshes)
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in list(scene.objects):
        if o is not obj:
            bpy.data.objects.remove(o, do_unlink=True)
    obj.name = obj.data.name = "source"
    return obj


# ---- quad mesh --------------------------------------------------------------------------------------------------
def welded_copy(src, height, name):
    """The model without its UV seams and small holes: a voxel copy of it must not leak."""
    ob = bpy.data.objects.new(name, src.data.copy())
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.clear()
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=height * 1e-5)
    rep["open_edges"] = sum(1 for e in bm.edges if e.is_boundary)
    if rep["open_edges"]:
        bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def solid_copy(src, height):
    """A closed, single-surface copy: what the quad remesher, the voxel grid and the skinning all need."""
    ob = welded_copy(src, height, "solid")
    select_only(ob)
    ob.data.remesh_voxel_size = height / 300
    bpy.ops.object.voxel_remesh()
    if not ob.data.polygons:
        raise RuntimeError("the solid copy is empty")
    return ob


def quad_worker():
    """One attempt at the quad mesh, in its own Blender (see make_quads): npz in, npz out."""
    d = np.load(job["solid"])
    me = bpy.data.meshes.new("q")
    v, e = d["v"] * 100, np.unique(np.sort(half_edges(d["f"])[0], axis=1), axis=0)    # it calls edges under 0.1 mm "not manifold"
    rng = np.random.default_rng(0)
    for _i in range(10):                                 # a needle of a triangle gives edges without length: move them apart
        short = np.unique(e[np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) < 5e-4])
        if not len(short):
            break
        v[short] += rng.uniform(-2e-3, 2e-3, (len(short), 3))
    me.from_pydata(v.tolist(), [], d["f"].tolist())
    ob = bpy.data.objects.new("q", me)
    bpy.context.scene.collection.objects.link(ob)
    select_only(ob)
    res = bpy.ops.object.quadriflow_remesh(mode="FACES", target_faces=job["faces"], use_mesh_symmetry=False,
                                           use_preserve_sharp=False, use_preserve_boundary=False, seed=job["seed"])
    if "FINISHED" not in res:
        raise RuntimeError("the quad remesher refused the mesh")
    f = np.array([(list(p.vertices) + [-1])[:4] for p in ob.data.polygons], dtype=np.int32)
    np.savez(job["out"] + ".tmp.npz", v=verts_np(ob.data) / 100, f=f)
    os.replace(job["out"] + ".tmp.npz", job["out"])


def quad_mesh(name, v, f):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], [tuple(int(i) for i in q if i >= 0) for q in f])
    me.update()
    return me


def mend_points(v, f):
    """The remesher now and then returns a few points that are not numbers: each gets the middle of its neighbours.
    None when it is more than a few; then this attempt is no use, and the others still count."""
    v = np.array(v, dtype=np.float64)
    bad = ~np.isfinite(v).all(1)
    if not len(v) or bad.mean() > 0.01:
        return None
    for _i in range(20):
        if not bad.any():
            return v
        for p in np.where(bad)[0]:
            near = {int(q) for face in f[(f == p).any(1)] for q in face if q >= 0 and not bad[q]}
            if near:
                v[p] = v[sorted(near)].mean(0)
        bad = ~np.isfinite(v).all(1)
    return None


def free_gb():
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            return next(int(ln.split()[1]) for ln in f if ln.startswith("MemAvailable")) / 1048576
    except (OSError, StopIteration, ValueError):
        return 4.0


def ramp(a):
    """0 to 1 without corners."""
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a)


def kd_of(points):
    kd = KDTree(len(points))
    for i, p in enumerate(points):
        kd.insert(Vector(p), i)
    kd.balance()
    return kd


def nearest_voxels(body, P):
    """The filled voxel nearest to each point: (n, 3) indices. The voxels taken out by a cut still count; and close to
    a cut, where a voxel is too coarse to tell arm from body, the side of the cut that a point lies on decides."""
    occ = np.argwhere(body.whole)
    kd = kd_of(body.pos(occ))
    vox = occ[[kd.find(Vector(p))[1] for p in P]]
    for n, pts, out in body.sheets:
        kd = kd_of(pts)
        hit = [kd.find(Vector(p)) for p in P]
        near = np.array([h[2] for h in hit]) < 2 * body.s
        at = np.array([h[1] for h in hit])
        arm = ((P - pts[at]) * out[at]).sum(1) < 0
        is_arm = body.label[tuple(vox.T)] == n
        for want in (True, False):
            wrong = np.where(near & (arm == want) & (is_arm != want))[0]
            side = np.argwhere(body.label == n if want else body.whole & (body.label != n))
            if len(wrong) and len(side):
                kd = kd_of(body.pos(side))
                vox[wrong] = side[[kd.find(Vector(P[i]))[1] for i in wrong]]
    return vox


def edges_np(me):
    e = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", e)
    return e.reshape(-1, 2)


def hand_points(P, e, vox, side, J, marks):
    """Which points of a mesh belong to a hand. A finger can be thinner than a voxel, and beside a leg or a robe its
    points would count as that; so the hand spreads along the mesh, from the wrist outward."""
    has = marks["arm"][(side, "hand")][tuple(vox.T)].copy()
    axis = J[side + "HandEnd"] - J[side + "Hand"]
    d = P - J[side + "Hand"]
    free = (d @ (axis / np.linalg.norm(axis)) > 0.01 * marks["nz"]) & (np.linalg.norm(d, axis=1) < 0.17 * marks["nz"])
    e, wide = e[free[e].all(1)], has.copy()
    while True:
        new = e[wide[e[:, 0]] != wide[e[:, 1]]]
        if not len(new):
            return wide
        wide[new.ravel()] = True
        if wide.sum() > 1.6 * has.sum() + 50:            # it ran into the body: they are one piece there
            return has


def grow_parts(P, e, body, J, marks, by=2.3, head=1.5):
    """The same points with bigger hands and a bigger head. All quads of a mesh are one size, about 1 cm: too coarse for fingers, and on
    a wide robe coarser still. So the remesher gets a model with big hands, and to_real takes its result back."""
    out = P.copy()
    vox = None
    for side, _sd in SIDES:
        if (side, "hand") not in marks["arm"] or marks["arm_m"][side] > 0.66 * marks["nz"]:
            continue                                     # no hand found, or it holds something
        if vox is None:
            vox = nearest_voxels(body, P)
        axis = J[side + "HandEnd"] - J[side + "Hand"]
        d = P - J[side + "Hand"]
        far = d @ (axis / np.linalg.norm(axis))
        out += d * ((by - 1) * ramp(far / (0.035 * marks["nz"])) * hand_points(P, e, vox, side, J, marks))[:, None]
    # the head too, for the face and the hair: from just under the neck joint every level grows and moves up by an amount
    # that depends on its height alone, so nothing can run into anything else
    neck, nz = J["Neck"], marks["nz"]
    low = neck[2] - 0.07 * nz
    up = out[:, 2] > low
    if up.any():
        z = np.linspace(low, out[:, 2].max(), 2000)
        size = 1 + (head - 1) * ramp((z - low) / (0.07 * nz))
        rise = low + np.concatenate([[0], np.cumsum((size[1:] + size[:-1]) / 2 * np.diff(z))])
        out[up, :2] = neck[:2] + (out[up, :2] - neck[:2]) * np.interp(out[up, 2], z, size)[:, None]
        out[up, 2] = np.interp(out[up, 2], z, rise)
    return out


def no_needles(bm, height):
    """Faces without an area have no direction and no inside: nothing can be measured on them."""
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges[:], dist=height * 1e-4)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])


def close_up(me, height):
    """The remesher needs a surface without open or shared edges. Where the model has one, the faces around it are made
    new. False when that does not help."""
    bm = bmesh.new()
    bm.from_mesh(me)
    try:
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=height * 1e-4)
        for _i in range(6):
            no_needles(bm, height)
            bad = {v for v in bm.verts if not v.is_manifold} | {v for e in bm.edges if not e.is_manifold for v in e.verts}
            if not bad:
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
                bm.to_mesh(me)
                me.update()
                return True
            bmesh.ops.delete(bm, geom=list({f for v in bad for f in v.link_faces}), context="FACES")
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
            bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0)
        return False
    finally:
        bm.free()


def big_copy(src, height, body, J, marks):
    """What the remesher gets: the model's own surface with big hands and a big head. (The solid copy is made of voxels,
    which glue fingers together and make holes in a cape.) (points, where they are on the real model, quads), or None
    when the surface is not closed or an arm could not be cut free from it."""
    ob = welded_copy(src, height, "big")
    try:
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        no_needles(bm, height)
        bm.to_mesh(ob.data)
        bm.free()
        real, e = verts_np(ob.data), edges_np(ob.data)
        tris = np.array([tuple(p.vertices) for p in ob.data.polygons])
        big = grow_parts(real, e, body, J, marks)
        ob.data.vertices.foreach_set("co", big.astype(np.float32).ravel())
        ob.data.update()
        kd = kd_of(real) if marks["cuts"] else None
        for (_n, pts, _out), quads in zip(body.sheets, body.sheet_quads):
            at = [kd.find(Vector(p))[1] for p in pts]
            cut_solid(ob, pts + big[at] - real[at], quads, CUT_GAP * height)
        if not close_up(ob.data, height):
            return None
        select_only(ob)
        m = ob.modifiers.new("quads", "SUBSURF")         # each triangle becomes three quads, the shape stays
        m.subdivision_type, m.levels = "SIMPLE", 1
        bpy.ops.object.modifier_apply(modifier=m.name)
        f = np.array([tuple(p.vertices) for p in ob.data.polygons])
        v = verts_np(ob.data)

        def area(p):
            return np.linalg.norm(np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]]), axis=1)
        tris = tris[np.minimum(area(big), area(real)) > 1e-9 * height ** 2]        # the way back needs faces with an area
        tree = BVHTree.FromPolygons([Vector(p) for p in big], tris.tolist())
        size = np.sqrt(np.maximum(area(big), 1e-14) / np.maximum(area(real), 1e-14))
        back = np.empty_like(v)
        for i, p in enumerate(v):
            hit = tree.find_nearest(Vector(p))
            t = tris[hit[2]]
            at = barycentric_transform(hit[0], *(Vector(big[k]) for k in t), *(Vector(real[k]) for k in t))
            back[i] = np.array(at) + (p - np.array(hit[0])) / size[hit[2]]
        return v, back, f
    finally:
        bpy.data.objects.remove(ob, do_unlink=True)


def to_real(me, grown, real, quads):
    """Points of a quad mesh made on the model with big hands, taken back to the real one (through the solid's faces)."""
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    area = np.linalg.norm(np.cross(grown[tris[:, 1]] - grown[tris[:, 0]], grown[tris[:, 2]] - grown[tris[:, 0]]), axis=1)
    tris = tris[area > 1e-5 * np.median(area)]
    tree = BVHTree.FromPolygons([Vector(p) for p in grown], tris.tolist())

    def back(hit):
        a, b, c = tris[hit[2]]
        return np.array(barycentric_transform(hit[0], *(Vector(grown[k]) for k in (a, b, c)), *(Vector(real[k]) for k in (a, b, c))))

    def here(v):
        """The nearest place on the same side: from the outside of a cape, its inside can be nearer."""
        hit = tree.find_nearest(v.co)
        if hit[1].dot(v.normal) > 0:
            return hit
        near = [h for h in tree.find_nearest_range(v.co, reach / 2) if h[1].dot(v.normal) > 0.2]
        return min(near, key=lambda h: h[3]) if near else hit
    reach = float(np.ptp(real[:, 2])) * 0.03
    out = np.array([back(here(v)) for v in me.vertices])
    # a big hand can dip into the thigh or the robe beside it, and a point there lands on the wrong one: its edges are
    # far too long. Of all places nearby, it belongs to the one next to its neighbours.
    e = edges_np(me)
    for _i in range(4):
        long = np.linalg.norm(out[e[:, 0]] - out[e[:, 1]], axis=1)
        off = e[long > 4 * np.median(long)]
        if not len(off):
            break
        wrong = np.bincount(off.ravel(), minlength=len(out)) * 2 >= np.bincount(e.ravel(), minlength=len(out))
        wrong[off[~wrong[off].any(1)].ravel()] = True
        around = {}
        for a, b in e[wrong[e].any(1)]:
            for p, q in ((int(a), int(b)), (int(b), int(a))):
                if wrong[p] and not wrong[q]:
                    around.setdefault(p, []).append(out[q])
        for p, near in around.items():
            goal = np.mean(near, axis=0)
            spots = [back(h) for h in tree.find_nearest_range(me.vertices[p].co, reach)]
            out[p] = min(spots, key=lambda c: np.linalg.norm(c - goal)) if spots else goal
    return out


def mesh_distance(n, e, w, start, reach):
    """Distance along the mesh from the points in start (as far as reach); inf beyond."""
    d = np.full(n, np.inf)
    d[start] = 0
    while True:
        a, b = d[e[:, 0]] + w, d[e[:, 1]] + w
        new = d.copy()
        np.minimum.at(new, e[:, 1], np.where(a <= reach, a, np.inf))
        np.minimum.at(new, e[:, 0], np.where(b <= reach, b, np.inf))
        if (new == d).all():
            return d
        d = new


def half_edges(f):
    """Every face's edges in its own direction, (n, 2), and the face of each."""
    a = np.concatenate([np.stack([f[:, i], f[:, (i + 1) % 4]], 1) for i in range(4)])
    face = np.tile(np.arange(len(f)), 4)
    # a triangle is (a, b, c, -1): its third edge goes back to a
    third = a[2 * len(f):3 * len(f)]
    third[:, 1] = np.where(third[:, 1] < 0, f[:, 0], third[:, 1])
    ok = (a >= 0).all(1)
    return a[ok], face[ok]


def open_edges(f):
    he = half_edges(f)[0]
    n = int(he.max(initial=0)) + 1
    return {(int(a), int(b)) for a, b in he[~np.isin(he[:, 0] * n + he[:, 1], he[:, 1] * n + he[:, 0])]}


def rims(f, but=()):
    """The open borders of a piece of mesh as loops of points, in the direction of its faces. None if one crosses
    itself. but: open edges it had before."""
    nxt = {}
    for a, b in open_edges(f):
        if (a, b) not in but:
            if a in nxt:
                return None
            nxt[a] = b
    loops = []
    while nxt:
        a, b = nxt.popitem()
        loop = [a]
        while b != a:
            loop.append(b)
            if b not in nxt:
                return None
            b = nxt.pop(b)
        loops.append(loop)
    return loops


def zip_rims(v, a, b):
    """Faces between two borders that run side by side in the same direction: quads where both step on, else triangles."""
    A, B = v[a], v[b]
    k = np.linalg.norm(B - A[0], axis=1).argmin()
    b, B = b[k:] + b[:k], np.roll(B, -k, axis=0)
    a, b, A, B = a + a[:1], b + b[:1], np.vstack([A, A[:1]]), np.vstack([B, B[:1]])
    # the cheapest way through, by the length of the cross edges
    n, m = len(a), len(b)
    D = np.linalg.norm(A[:, None] - B[None], axis=2)
    cost, way = np.full((n, m), np.inf), np.zeros((n, m), dtype=np.int8)
    cost[0, 0] = 0
    for i in range(n):
        for j in range(m):
            if i + j:
                c = (cost[i - 1, j - 1] + 0.8 * D[i, j] if i and j else np.inf, cost[i - 1, j] + D[i, j] if i else np.inf,
                     cost[i, j - 1] + D[i, j] if j else np.inf)
                way[i, j] = w = int(np.argmin(c))
                cost[i, j] = c[w]
    out, i, j = [], n - 1, m - 1
    while i or j:
        w = way[i, j]
        if w == 0:
            out.append((a[i], a[i - 1], b[j - 1], b[j]))
            i, j = i - 1, j - 1
        elif w == 1:
            out.append((a[i], a[i - 1], b[j], -1))
            i -= 1
        else:
            out.append((b[j - 1], b[j], a[i], -1))
            j -= 1
    return out


def pieces(f, n):
    """A number per face: faces that hang together share it."""
    lab = np.arange(n)
    he, _face = half_edges(f)
    while True:
        new = lab.copy()
        np.minimum.at(new, he[:, 0], lab[he[:, 1]])
        np.minimum.at(new, he[:, 1], lab[he[:, 0]])
        new = new[new]
        if (new == lab).all():
            return lab[f[:, 0]]
        lab = new


def gap(tree, p, n, allowed):
    """How far the mesh is from a point, and the face there. Only its side with the same direction counts: when one side
    of a cape falls onto the other, it is lost even though the other is close."""
    hit = tree.find_nearest(Vector(p))
    if hit[3] is None or hit[3] > allowed or hit[1].dot(n) > -0.3:
        return (hit[3] or 0.0), hit[2]
    near = [h for h in tree.find_nearest_range(Vector(p), 2 * allowed) if h[1].dot(n) > -0.3]
    if not near:
        return 2 * allowed, hit[2]
    hit = min(near, key=lambda h: h[3])
    return hit[3], hit[2]


def gaps(tree, P, N, allowed):
    return np.array([gap(tree, p, Vector(n), float(a))[0] for p, n, a in zip(P, N, allowed)])


def tree_of(v, f):
    return BVHTree.FromPolygons([Vector(p) for p in v], [tuple(int(i) for i in q if i >= 0) for q in f])


def point_normals(v, f):
    c = np.where(f[:, 3] < 0, f[:, 0], f[:, 3])
    fn = np.cross(v[f[:, 2]] - v[f[:, 0]], v[c] - v[f[:, 1]])
    n = np.zeros_like(v)
    for i in range(4):
        np.add.at(n, np.where(f[:, i] < 0, f[:, 0], f[:, i]), fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def middles(v, f):
    return np.where(f[:, 3:] < 0, v[f[:, :3]].mean(1), v[f].mean(1))


class Solid:
    """The solid copy as the remesher gets it, and how far a quad mesh is from it. tol: how far each point may be off."""

    def __init__(self, v, f, tol):
        self.v, self.f, self.tol, self.tree = v, f, tol, tree_of(v, f)
        self.height = float(np.ptp(v[:, 2]))
        n = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 1]])
        self.normal = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        self.n = point_normals(v, f)
        self.e = np.unique(np.sort(half_edges(f)[0], axis=1), axis=0)
        self.w = np.linalg.norm(v[self.e[:, 0]] - v[self.e[:, 1]], axis=1)
        lab = np.zeros(len(v), dtype=np.int64)
        for i in range(4):
            lab[f[:, i]] = pieces(f, len(v))
        self.shown = np.where(np.bincount(lab, minlength=len(v))[lab] < 60, 0, -1)       # specks beside the model

    def forgive(self, off):
        """Nothing is lost where nobody can see it: in a pocket under the hair, or on a speck."""
        for i in np.where((off > 0.7) & (self.shown < 0))[0]:
            self.shown[i] = in_sight(self.tree, self.v[i], self.height * 3e-4)
        off[self.shown == 0] = 0

    def distance(self, start, reach):
        lo, hi = self.v[start].min(0) - reach, self.v[start].max(0) + reach
        near = ((self.v >= lo) & (self.v <= hi)).all(1)[self.e].all(1)
        return mesh_distance(len(self.v), self.e[near], self.w[near], start, reach)

    def face_at(self, p, n):
        """The face a point of a quad mesh stands for: near, and on the same side of a thin part."""
        hit = self.tree.find_nearest(Vector(p))
        if self.normal[hit[2]] @ n < 0.2:
            near = [h for h in self.tree.find_nearest_range(Vector(p), 0.007 * self.height) if self.normal[h[2]] @ n > 0.2]
            hit = min(near, key=lambda h: h[3]) if near else hit
        return hit[2]

    def webs(self, v, f):
        """What the remesher made up, such as a web between two fingers: (face of the solid copy, how far off)."""
        out = []
        c = np.where(f[:, 3] < 0, f[:, 0], f[:, 3])
        normal = np.cross(v[f[:, 2]] - v[f[:, 0]], v[c] - v[f[:, 1]])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
        for p, n in zip(middles(v, f), normal):
            allowed = float(self.tol[self.f[self.tree.find_nearest(Vector(p))[2]]].min())
            d, face = gap(self.tree, p, Vector(n), allowed)
            if d > allowed:
                out.append((face, d))
        return out

    def off(self, v, f):
        """For each point, how far the quad mesh is from it, as a share of what is allowed."""
        off = gaps(tree_of(v, f), self.v, self.n, self.tol) / self.tol
        for face, d in self.webs(v, f):
            q = self.f[face]
            off[q] = np.maximum(off[q], d / self.tol[q])
        self.forgive(off)
        return off


def mend_quads(v, f, solid, off, others, height):
    """Put back what the remesher lost. It has one size of quad for everything, so what is thinner (the tips of hair, a
    collar, a finger) collapses, often in every attempt. There the faces of another attempt take the place of the lost
    ones, or if they all lost it those of the solid copy; a narrow strip of faces joins the two.
    off, others: solid.off() of this mesh; and the other attempts as (points, faces, off)."""
    quad = float(np.median(np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1)))
    cache = {}

    def reached(v, f, d, box, key):
        """d, known on the solid copy, for the points of a quad mesh inside the box; inf for the others."""
        at, n = cache.setdefault(key, (np.full(len(v), -1), point_normals(v, f)))
        near = np.where(((v > box[0]) & (v < box[1])).all(1))[0]
        for i in near[at[near] < 0]:
            at[i] = solid.face_at(v[i], n[i])
        out = np.full(len(v) + 1, np.inf)
        out[near] = d[solid.f[at[near]]].mean(1)
        return out

    def holes(f, key):
        if (key, "holes") not in cache:
            cache[key, "holes"] = open_edges(f)
        return cache[key, "holes"]

    def tidy(take, f, d, r):
        """A bay or an island of a few faces at the border only makes trouble."""
        rest = np.where(~take & (d[f] < r + 2 * quad).all(1))[0]
        if len(rest):
            whole = np.where(~take & (d[f] < np.inf).any(1))[0]
            lab = pieces(f[whole], len(d))
            inside = (d[f[whole]] < r + 2 * quad).all(1)
            for one in np.unique(lab[inside]):
                if inside[lab == one].all():
                    take[whole[lab == one]] = True
        return take

    def patch(other, core, r):
        """The mesh with the faces of another one within r of the points in core, or None if they do not fit in."""
        d = solid.distance(core, r + 6 * quad)
        spots = solid.v[d < r + 4 * quad]
        box = spots.min(0) - 2 * quad, spots.max(0) + 2 * quad
        if other is None:
            nv, nf, nd = solid.v, solid.f, np.append(d, np.inf)
        else:
            nv, nf = others[other][:2]
            nd = reached(nv, nf, d, box, other)
        take = tidy((nd[nf] < r).all(1), nf, nd, r)
        if not take.any():
            return None
        new = nf[take]
        dq = reached(v, f, d, box, "this")
        gone = tidy((dq[f] < r + 0.6 * quad).any(1), f, dq, r)
        ends = rims(new, holes(nf, other) if other is not None else ())
        if not ends and (ends is None or gone.any() or other is not None):
            return None
        keep = f[~gone]
        ra = rims(keep, holes(f, "this"))
        if ra is None or len(ra) != len(ends):
            return None
        used = np.unique(new[new >= 0])
        at = np.full(len(nv) + 1, -1)
        at[used] = np.arange(len(used)) + len(v)
        allv = np.vstack([v, nv[used]])
        strips, open_ = [], [[int(at[i]) for i in loop][::-1] for loop in ends]
        for a in ra:
            gap = [np.linalg.norm(allv[a][:, None] - allv[b][None], axis=2) for b in open_]
            far = [max(g.min(0).max(), g.min(1).max()) for g in gap]
            k = int(np.argmin(far))
            if far[k] > 4 * quad:
                return None
            strips += zip_rims(allv, a, open_.pop(k))
        out = np.vstack([keep, at[new]] + ([np.array(strips)] if strips else []))
        used, back = np.unique(out, return_inverse=True)
        back = back.reshape(out.shape)
        if used[0] == -1:
            used, back = used[1:], back - 1
        return allv[used], back

    def better(got, near, box):
        mid = middles(*got)
        lo, hi = solid.v[box].min(0), solid.v[box].max(0)
        tree = tree_of(got[0], got[1][((mid > lo - 3 * quad) & (mid < hi + 3 * quad)).all(1)])
        if (gaps(tree, solid.v[near], solid.n[near], solid.tol[near]) > solid.tol[near]).sum() > 0.1 * (off[near] > 1).sum():
            return None
        new = off.copy()
        new[box] = gaps(tree, solid.v[box], solid.n[box], solid.tol[box]) / solid.tol[box]
        for face, d in solid.webs(got[0], got[1][((mid > lo) & (mid < hi)).all(1)]):
            q = solid.f[face]
            new[q] = np.maximum(new[q], d / solid.tol[q])
        solid.forgive(new)
        # judged by this place alone: other lost places in the box have their own turn, or had it
        gain = (off[box] > 1).sum() - (new[box] > 1).sum()
        return new if gain >= max(1, 0.5 * (off[near] > 1).sum()) else None

    off = off.copy()
    todo, mended, left = off.copy(), 0, []
    for _round in range(80):
        if todo.max() <= 1:
            break
        seed = int(todo.argmax())
        lost = np.where(todo > 0.7)[0]
        near = lost[solid.distance([seed], 0.035 * height)[lost] < np.inf]
        box = np.where((abs(solid.v - solid.v[seed]) < 0.1 * height).all(1))[0]
        good = sorted((k for k in range(len(others)) if others[k][2][near].max() <= 1), key=lambda k: others[k][2][near].mean())
        for other, r in [(k, r) for k in good[:3] for r in (1.5, 3, 5)] + [(None, r) for r in (1.5, 2.2, 3, 1, 4, 5.5, 7)]:
            got = patch(other, near, r * quad)
            new = better(got, near, box) if got else None
            if new is not None:
                (v, f), off = got, new
                cache.pop("this", None)
                cache.pop(("this", "holes"), None)
                todo[box] = np.minimum(todo[box], off[box])        # places given up stay given up
                mended += 1
                break
        else:
            left.append([*solid.v[seed].round(3).tolist(), round(float(todo[seed]), 1)])
        todo[near] = 0
    return v, f, off, mended, left


SPHERE = [Vector((math.cos(a) * math.sqrt(1 - z * z), math.sin(a) * math.sqrt(1 - z * z), z))        # 64 even directions
          for a, z in ((math.pi * (1 + 5 ** 0.5) * (k + 0.5), 1 - (2 * k + 1) / 64) for k in range(64))]


def in_sight(tree, p, reach):
    """Can a point be seen from anywhere outside, but for a slit?"""
    return sum(tree.ray_cast(Vector(p) + d * reach, d)[0] is None for d in SPHERE) >= 0.05 * len(SPHERE)


def quad_choice(options, budget):
    """Break equal coverage scores by excess triangles, then worst gap and seed."""
    return min(options, key=lambda item: (item["misses"], max(0, item["triangles"] - budget),
                                          item["gap"], item["seed"]))


def make_quads(solid, src, height, tris, body, J, marks, own=True):
    """QuadriFlow makes a good mesh most of the time, but now and then it pinches a finger or an arm shut. So several
    attempts run side by side, each is measured against the solid copy, the best one is mended and kept if it is close
    to the model (or none). They work on the model's own surface (own), or on the solid copy where that is refused."""
    tmp = tempfile.mkdtemp(prefix="quads-", dir=os.path.dirname(job["report"]))
    runs = []
    try:
        f = np.array([tuple(p.vertices) if len(p.vertices) == 4 else tuple(p.vertices) + (-1,) for p in solid.data.polygons])
        if (f < 0).any():
            raise RuntimeError("the solid copy is not all quads")
        real, e = verts_np(solid.data), edges_np(solid.data)
        big = big_copy(src, height, body, J, marks) if own else None
        rep["big_copy"] = big is not None
        if big:
            grown, real, f = big
            e = np.unique(np.sort(half_edges(f)[0], axis=1), axis=0)
        else:
            grown = grow_parts(real, e, body, J, marks, by=1.7)
        np.savez(os.path.join(tmp, "solid.npz"), v=grown, f=f)
        # what may be off: 0.7 % of the height, and less where the model is made bigger, so that no two fingers become one
        size = np.bincount(e.ravel(), np.repeat(np.linalg.norm(grown[e[:, 0]] - grown[e[:, 1]], axis=1), 2), len(real))
        size /= np.bincount(e.ravel(), np.repeat(np.linalg.norm(real[e[:, 0]] - real[e[:, 1]], axis=1), 2), len(real)) + 1e-12
        whole = Solid(grown, f, 0.007 * height / np.clip(size, 1, 4) ** 0.6)
        faces = max(500, tris // 2)
        n = int(job.get("quad_tries", 6))
        waiting = [{"seed": i, "faces": int(faces * (0.95, 0.95, 1.0, 0.9, 0.97, 0.93)[i % 6])} for i in range(n)]
        workers = max(1, min(6, os.cpu_count() or 1, int(free_gb() / 1.5)))    # an attempt takes about 1.2 GB
        samples = [Vector(p) for p in verts_np(src.data)[::max(1, len(src.data.vertices) // 15000)]]
        facing = [v.normal.copy() for v in list(src.data.vertices)[::max(1, len(src.data.vertices) // 15000)]]
        around = bvh_of(src.data)

        def score(v, f):
            """What the model has and the quads do not: (points, the worst)."""
            tree = tree_of(v, f)
            off = np.array([gap(tree, p, n, 0.007 * height)[0] for p, n in zip(samples, facing)]) / height
            for i in np.where(off > 0.007)[0]:
                if not in_sight(around, samples[i], height * 3e-4):          # a pocket that the solid copy closed
                    off[i] = 0
            return int((off > 0.007).sum()), float(off.max())
        running, t_end = [], time.time() + float(job.get("quad_timeout", 600))
        while (waiting or running) and time.time() < t_end:
            while waiting and len(running) < workers:
                w = waiting.pop(0)
                w.update(worker=True, solid=os.path.join(tmp, "solid.npz"), out=os.path.join(tmp, f"q{w['seed']}.npz"),
                         report=os.path.join(tmp, f"q{w['seed']}.json"))
                with open(w["report"] + ".job", "w", encoding="utf-8") as fh:
                    json.dump(w, fh)
                w["proc"] = subprocess.Popen([bpy.app.binary_path, "--background", "--factory-startup", "--python",
                                              os.path.abspath(__file__), "--", w["report"] + ".job"],
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                runs.append(w)
                running.append(w)
            time.sleep(0.2)
            for w in [w for w in running if w["proc"].poll() is not None]:
                running.remove(w)
                if not os.path.isfile(w["out"]):
                    continue
                d = np.load(w["out"])
                pts = mend_points(d["v"], d["f"])
                if pts is None:
                    continue
                w["v"], w["f"] = pts, d["f"].astype(np.int64)
                w["off"] = whole.off(w["v"], w["f"])
                w["score"] = (int((w["off"] > 1).sum()), float(w["off"].max()))
            if any(w["score"][0] == 0 and 200 <= len(w["f"]) <= tris // 2 for w in runs if "score" in w):
                break                                    # nothing lost anywhere: no need for the other attempts
        ranked = sorted((w for w in runs if "score" in w and len(w["f"]) >= 200), key=lambda w: w["score"])
        if not ranked and big:
            return make_quads(solid, src, height, tris, body, J, marks, own=False)
        if not ranked:
            raise RuntimeError("the quad remesher gave no mesh")
        rep["quad_tries"] = {str(w["seed"]): [w["score"][0], round(w["score"][1], 1)] for w in runs if "score" in w}
        for i, w in enumerate(ranked[:2]):
            if w["score"][0] and (not i or (ranked[0]["off"] > 1).sum() > 0.002 * len(real)):
                others = [(o["v"], o["f"], o["off"]) for o in ranked if o is not w and o["score"][0] < 0.1 * len(real)]
                w["v"], w["f"], w["off"], w["mended"], w["left"] = mend_quads(w["v"], w["f"], whole, w["off"], others, height)
        choices = [{"seed": w["seed"], "misses": int((w["off"] > 1).sum()),
                    "gap": float(w["off"].max()), "triangles": int((w["f"] >= 0).sum()) - 2 * len(w["f"])}
                   for w in ranked[:2]]
        pick = quad_choice(choices, tris)
        rep["quad_selection"] = {"candidates": choices, "selected": pick["seed"], "target": tris}
        best = next(w for w in ranked[:2] if w["seed"] == pick["seed"])
        me = quad_mesh("try", best["v"], best["f"])
        best["v"] = to_real(me, grown, real, f)
        bpy.data.meshes.remove(me)
        lost, worst = score(best["v"], best["f"])
        if lost > 0.004 * len(samples) or worst > 0.035:
            raise RuntimeError(f"the best of {len(rep['quad_tries'])} quad meshes loses parts (up to {worst * height * 1000:.0f} mm off)")
    finally:
        for w in runs:
            if w["proc"].poll() is None:
                w["proc"].kill()
                w["proc"].wait()
        shutil.rmtree(tmp, ignore_errors=True)
    ob, inner = fit_quads(best["v"], best["f"], src, height, marks["cuts"])
    quads = sum(1 for p in ob.data.polygons if len(p.vertices) == 4)
    rep["quads"] = {"faces": len(ob.data.polygons), "quad_share": round(quads / len(ob.data.polygons), 4),
                    "triangles": tri_count(ob.data), "worst_mm": round(worst * height * 1000, 1), "spots": lost,
                    "mended": best.get("mended", 0), "not_mended": best.get("left", [])}
    return ob, inner


def fit_quads(v, f, src, height, cuts):
    """The quad mesh, laid back onto the model's own surface. Also: which points lie on a cut (see free_arms), where the
    model has no surface to go back to."""
    ob = bpy.data.objects.new(job["name"], quad_mesh(job["name"], v, f))
    bpy.context.scene.collection.objects.link(ob)
    select_only(ob)
    # back onto the original surface, without the solid copy's small rounding
    before = verts_np(ob.data)
    shape = before.copy()
    around, thin, far = bvh_of(src.data), 0.002 * height, np.full(len(before), height)
    for i, n in enumerate(point_normals(before, np.array(f, dtype=np.int64))):
        p, n = Vector(before[i]), Vector(n)              # on the same side: a cape is thinner than a quad
        near = [h for h in around.find_nearest_range(p, 0.005 * height) if h[1].dot(n) > 0.3]
        if near:
            p, _n, _face, far[i] = min(near, key=lambda h: h[3])
            # quads are flat: on cloth of a millimetre the inside would show through the outside, so it gets a little thicker
            across = around.ray_cast(p - n * 1e-5 * height, -n, thin)
            if across[0] is not None and across[1].dot(n) < -0.3:
                p = p + n * (thin - across[3]) / 2
            shape[i] = p
    inner = np.zeros(len(before), dtype=bool)
    if cuts:
        sheet = np.concatenate(cuts)
        kd = kd_of(sheet)
        inner = np.array([kd.find(Vector(p))[2] < 0.008 * height for p in before]) & (far > 0.003 * height)
    shape[inner] = before[inner]
    ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    ob.data.vertices.foreach_set("co", shape.ravel())
    ob.data.update()
    return ob, inner


def paint_inner(me, img, inner, flat):
    """The faces of a cut (see split_arms) have nothing to bake from: they get the colours next to the cut."""
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    loops = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", loops)
    uv = np.empty(len(loops) * 2, dtype=np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2) * (w, h)
    P = verts_np(me)
    polys = [list(p.loop_indices) for p in me.polygons]
    todo = [ls for ls in polys if inner[loops[ls]].any()]
    unsafe = inner.copy()                                # the baked colour is only sure in faces away from the cut
    for ls in todo:
        unsafe[loops[ls]] = True
    kd = KDTree(int((~unsafe).sum()))
    for i in np.where(~unsafe)[0]:
        kd.insert(Vector(P[i]), int(i))
    kd.balance()
    first = {int(v): i for i, v in enumerate(loops)}
    color = {}
    for v in {int(v) for ls in todo for v in loops[ls]}:
        near = [uv[first[i]] for _co, i, _d in kd.find_n(Vector(P[v]), 6)]
        color[v] = np.mean([px[min(h - 1, int(b)), min(w - 1, int(a))] for a, b in near], axis=0)
    for ls in todo:
        for tri in ((0, k, k + 1) for k in range(1, len(ls) - 1)):
            q = np.array([uv[ls[k]] for k in tri], dtype=float)
            c = np.array([color[int(loops[ls[k]])] for k in tri])
            x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 2, 0)
            x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 3, (w, h))
            det = (q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (q[1, 1] - q[0, 1])
            if abs(det) < 1e-9:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1) + 0.5 - q[0, 0], np.arange(y0, y1) + 0.5 - q[0, 1])
            b1 = (X * (q[2, 1] - q[0, 1]) - Y * (q[2, 0] - q[0, 0])) / det
            b2 = (Y * (q[1, 0] - q[0, 0]) - X * (q[1, 1] - q[0, 1])) / det
            size = max(1.0, float(np.ptp(q, axis=0).max()))
            m = np.minimum(np.minimum(b1, b2), 1 - b1 - b2) > -1.5 / size     # a little over the edge, against seams
            t1, t2 = b1[m][:, None], b2[m][:, None]
            px[y0:y1, x0:x1][m] = (0.5, 0.5, 1, 1) if flat else (1 - t1 - t2) * c[0] + t1 * c[1] + t2 * c[2]
    img.pixels.foreach_set(px.ravel())
    img.update()


def fill_gaps(img, normal):
    """In a fold, such as between two fingers, some baked pixels find no surface and stay black. Fill them, and all
    around the patches, from the nearest colours: average down to one pixel, then back up where something is missing."""
    w, h = img.size
    a = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(a)
    a = a.reshape(h, w, 4)
    if normal:                                          # there, a normal that points into the surface: make it flat
        a[a[..., 2] < 0.55] = (0.5, 0.5, 1, 1)
        img.pixels.foreach_set(a.ravel())
        img.update()
        return
    a[..., 3] = a[..., 3] > 0.5
    a[..., :3] *= a[..., 3:]
    steps = [a]
    while min(steps[-1].shape[:2]) > 1:
        b = steps[-1]
        b = b[:b.shape[0] // 2 * 2, :b.shape[1] // 2 * 2]
        b = b[::2, ::2] + b[1::2, ::2] + b[::2, 1::2] + b[1::2, 1::2]
        b /= np.maximum(b[..., 3:], 1)
        steps.append(b)
    a[..., 3] = np.where(a[..., 3] > 0, 1, 0)
    for fine, coarse in zip(steps[-2::-1], steps[:0:-1]):
        y, x = np.where(fine[..., 3] == 0)
        fine[y, x] = coarse[np.minimum(y // 2, coarse.shape[0] - 1), np.minimum(x // 2, coarse.shape[1] - 1)]
    img.pixels.foreach_set(a.ravel())
    img.update()


def part_overlaps(me, grid=4096):
    """Smart UV Project looks at directions only: a cape and the sleeve under it, joined at the hem, land on the same
    spot of the texture and one gets the colours of the other. Such an island is taken apart into pieces that do not
    overlap (moved out of the way; the caller packs them). Returns how many pieces were split off."""
    uv = np.empty(len(me.loops) * 2, dtype=np.float32)
    layer = me.uv_layers.active.data
    layer.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2).astype(np.float64)
    polys = [list(p.loop_indices) for p in me.polygons]
    verts = [list(p.vertices) for p in me.polygons]
    cells = []
    for ls in polys:                                        # the grid points inside each face
        t = uv[ls] * grid
        lo, hi = np.floor(t.min(0)).astype(int), np.ceil(t.max(0)).astype(int)
        X, Y = (a.ravel() for a in np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1)))
        hit = np.zeros(len(X), dtype=bool)
        for k in range(1, len(ls) - 1):
            a, b, c = t[0], t[k], t[k + 1]
            det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(det) > 1e-9:
                u = ((X - a[0]) * (c[1] - a[1]) - (Y - a[1]) * (c[0] - a[0])) / det
                w = ((b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0])) / det
                hit |= (u > 0.02) & (w > 0.02) & (u + w < 0.98)
        cells.append((Y[hit] * (grid + 1) + X[hit]).tolist())
    owner, shared = {}, set()
    for i, own in enumerate(cells):
        for c in own:
            if owner.setdefault(c, i) != i:
                shared.update((i, owner[c]))
    if not shared:
        return 0
    edges = {}                                              # faces that hang together in the texture
    beside = [[] for _p in polys]
    for i, (ls, vs) in enumerate(zip(polys, verts)):
        for k in range(len(ls)):
            ends = sorted(((vs[j], *np.round(uv[ls[j]], 6)) for j in (k, (k + 1) % len(ls))))
            j = edges.setdefault(tuple(ends), i)
            if j != i:
                beside[i].append(j)
                beside[j].append(i)
    done, split = set(), 0
    for start in sorted(shared):
        if start in done:
            continue
        island, todo = {start}, [start]
        while todo:
            for j in beside[todo.pop()]:
                if j not in island:
                    island.add(j)
                    todo.append(j)
        first = True
        while island:                                       # grow a piece until it would cover itself
            seed = min(island)
            piece, taken, queue, seen = [], set(), [seed], {seed}
            while queue:
                i = queue.pop(0)
                if not taken.isdisjoint(cells[i]):
                    continue
                piece.append(i)
                taken.update(cells[i])
                for j in beside[i]:
                    if j in island and j not in seen:
                        seen.add(j)
                        queue.append(j)
            island.difference_update(piece)
            done.update(piece)
            if not first:
                split += 1
                uv[[k for i in piece for k in polys[i]]] += (1.5 * split, 0)
            first = False
    layer.foreach_set("uv", uv.astype(np.float32).ravel())
    return split


def merge_bake_pass(best, now, normal):
    """Prefer the closest valid hit. A rejected normal must leave room for the next ray."""
    free = best[:, 3] < 0.5
    accept = free & (now[:, 3] >= 0.5)
    if normal:
        accept &= now[:, 2] >= 0.55  # same tangent-space validity check as fill_gaps
    best[accept] = now[accept]
    return int(accept.sum())


def bake_textures(src, dst, height, inner):
    """New UVs for the quad mesh, then colour, metallic/roughness/occlusion and normals baked from the source."""
    select_only(dst)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.003, area_weight=0.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    rep["uv_split"] = part_overlaps(dst.data)
    if rep["uv_split"]:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(margin=0.003)
        bpy.ops.object.mode_set(mode="OBJECT")
    sizes = [max(i.size) for i in bpy.data.images if i.size[0]]
    if not sizes or not src.data.uv_layers:
        dst.data.materials.clear()
        for m in src.data.materials:
            dst.data.materials.append(m)
        rep["textures"] = 0
        return
    px = min(4096, max(sizes))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    mat = bpy.data.materials.new(job["name"])
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    dst.data.materials.clear()
    dst.data.materials.append(mat)
    has_orm = has_ao = has_nrm = False
    restore = []
    for m in {m for m in src.data.materials if m and m.node_tree}:
        t = m.node_tree
        bs = next((n for n in t.nodes if n.type == "BSDF_PRINCIPLED"), None)
        out = next((n for n in t.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if not bs or not out:
            continue
        em = t.nodes.new("ShaderNodeEmission")
        orm = t.nodes.new("ShaderNodeCombineColor")
        ao = next((n for g in t.nodes if g.type == "GROUP" for n in g.inputs if n.name == "Occlusion" and n.is_linked), None)
        for sock, ch in ((ao, 0), (bs.inputs["Roughness"], 1), (bs.inputs["Metallic"], 2)):
            if sock is not None and sock.is_linked:
                t.links.new(sock.links[0].from_socket, orm.inputs[ch])
                has_orm = True
                has_ao = has_ao or ch == 0
            else:
                orm.inputs[ch].default_value = 1.0 if sock is None else sock.default_value
        has_nrm = has_nrm or bs.inputs["Normal"].is_linked
        restore.append((t, bs, out, em, orm))
    # what the quads cannot hold (the finer source's shape) goes into a normal map even if the source had none
    jobs = [("color", "EMIT", "sRGB"), ("normal", "NORMAL", "Non-Color")] + ([("orm", "EMIT", "Non-Color")] if has_orm else [])
    select_only(src, dst)
    nodes = {}
    for name, kind, space in jobs:
        img = bpy.data.images.new(f"{job['name']}_{name}", px, px, alpha=True)
        img.colorspace_settings.name = space
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.nodes.active = tex
        for t, bs, out, em, orm in restore:
            if name == "color":
                c = bs.inputs["Base Color"]
                if c.is_linked:
                    t.links.new(c.links[0].from_socket, em.inputs["Color"])
                else:
                    em.inputs["Color"].default_value = c.default_value
            elif name == "orm":
                t.links.new(orm.outputs[0], em.inputs["Color"])
            t.links.new((bs if name == "normal" else em).outputs[0], out.inputs["Surface"])
        # from close by first: from further off, a ray to the cheek stops at the hair in front of it
        best = np.zeros((px * px, 4), dtype=np.float32)
        counts = rep.setdefault("bake_pass_pixels", {})[name] = {}
        for out_, ray in ((0.001, 0.0025), (0.003, 0.007), (0.008, 0.03)):
            bpy.ops.object.bake(type=kind, use_selected_to_active=True, cage_extrusion=height * out_,
                                max_ray_distance=height * ray, margin=0 if ray < 0.03 else max(4, px // 128))
            now = np.empty(px * px * 4, dtype=np.float32)
            img.pixels.foreach_get(now)
            now = now.reshape(-1, 4)
            key = "close" if ray < 0.003 else "medium" if ray < 0.03 else "far_with_margin"
            counts[key] = merge_bake_pass(best, now, name == "normal")
        counts["unfilled_including_background"] = int((best[:, 3] < 0.5).sum())
        img.pixels.foreach_set(best.ravel())
        img.update()
        fill_gaps(img, name == "normal")
        if inner.any():
            paint_inner(dst.data, img, inner, flat=name == "normal")
        img.pack()
        nodes[name] = tex
    nt.links.new(nodes["color"].outputs[0], bsdf.inputs["Base Color"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(nodes["normal"].outputs[0], nm.inputs["Color"])
    nt.links.new(nm.outputs[0], bsdf.inputs["Normal"])
    if has_orm:
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(nodes["orm"].outputs[0], sep.inputs[0])
        nt.links.new(sep.outputs[1], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs[2], bsdf.inputs["Metallic"])
        if has_ao:
            grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")   # the exporter's name for AO
            grp.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
            g = nt.nodes.new("ShaderNodeGroup")
            g.node_tree = grp
            nt.links.new(sep.outputs[0], g.inputs["Occlusion"])
    else:
        bs = restore[0][1] if restore else None
        for k in ("Roughness", "Metallic"):
            bsdf.inputs[k].default_value = bs.inputs[k].default_value if bs else (1.0 if k == "Roughness" else 0.0)
    rep["textures"] = px
    rep["maps"] = sorted(nodes)


# ---- where the joints are ---------------------------------------------------------------------------------------
class Body:
    """The character as filled voxels, and what can be measured on them. Indices are (x, y, z)."""

    def __init__(self, solid):
        v = verts_np(solid.data)
        self.lo, self.hi = v.min(0), v.max(0)
        self.h = float(self.hi[2] - self.lo[2])
        self.s = self.h / 150
        self.org = self.lo - 1.5 * self.s
        n = np.ceil((self.hi - self.org) / self.s).astype(int) + 2
        self.occ = np.zeros(n, dtype=bool)
        tree = bvh_of(solid.data)
        up, y0 = Vector((0, 1, 0)), float(self.lo[1]) - self.s
        for i in range(n[0]):
            x = self.org[0] + (i + 0.5) * self.s
            for k in range(n[2]):
                z = self.org[2] + (k + 0.5) * self.s
                hits, y = [], y0
                while len(hits) < 64:
                    loc = tree.ray_cast(Vector((x, y, z)), up)[0]
                    if loc is None:
                        break
                    hits.append(loc.y)
                    y = loc.y + 1e-5
                for a, b in zip(hits[::2], hits[1::2]):
                    ja, jb = int(math.floor((a - self.org[1]) / self.s)), int(math.floor((b - self.org[1]) / self.s))
                    self.occ[i, ja:jb + 1, k] = True
        self.n = n
        self.whole = self.occ                           # as modelled; `occ` can lose voxels where an arm is cut free
        self.sheet_quads = []
        self.label, self.sheets = None, []              # and what joints() found out about that cut
        # clearance: how many voxels deep inside the body (paths run through the middle of a limb)
        self.depth = np.zeros(n, dtype=np.int16)
        cur = self.occ.copy()
        while cur.any():
            self.depth += cur
            e = cur.copy()
            for ax in range(3):
                e &= np.roll(cur, 1, ax) & np.roll(cur, -1, ax)
            cur = e
        if self.depth.max() * self.s < 0.025 * self.h:
            raise RuntimeError("the model is hollow or has large holes, so no skeleton fits inside")

    def pos(self, idx):
        return self.org + (np.asarray(idx, dtype=float) + 0.5) * self.s

    def kz(self, z):
        return int(np.clip((z - self.org[2]) / self.s, 0, self.n[2] - 1))

    def ix(self, x):
        return (x - self.org[0]) / self.s - 0.5

    def parts(self, k):
        """The separate areas of the slice at height index k: list of (n, 2) arrays of (x, y), biggest first."""
        todo = {(int(a), int(b)) for a, b in np.argwhere(self.occ[:, :, k])}
        out = []
        while todo:
            st = [todo.pop()]
            part = []
            while st:
                a, b = st.pop()
                part.append((a, b))
                for da in (-1, 0, 1):
                    for db in (-1, 0, 1):
                        q = (a + da, b + db)
                        if q in todo:
                            todo.remove(q)
                            st.append(q)
            out.append(np.array(part))
        out.sort(key=len, reverse=True)
        return [p for p in out if len(p) >= 4]

    def walk(self, starts, allowed, centred=False):
        """Shortest ways through the body from `starts`: (cost array, previous-voxel dict). centred = prefer the
        middle of the limb over the skin."""
        steps = [(a, b, c_, math.sqrt(a * a + b * b + c_ * c_)) for a in (-1, 0, 1) for b in (-1, 0, 1) for c_ in (-1, 0, 1)
                 if (a, b, c_) != (0, 0, 0)]
        cost = np.full(self.n, np.inf)
        prev = {}
        heap = []
        for p in starts:
            p = tuple(int(i) for i in p)
            cost[p] = 0
            heap.append((0.0, p))
        heapq.heapify(heap)
        while heap:
            d, p = heapq.heappop(heap)
            if d > cost[p]:
                continue
            for a, b, c_, w in steps:
                q = (p[0] + a, p[1] + b, p[2] + c_)
                if not allowed[q]:
                    continue
                nd = d + (w * (1 + 6.0 / float(self.depth[q]) ** 2) if centred else w)
                if nd < cost[q]:
                    cost[q] = nd
                    prev[q] = p
                    heapq.heappush(heap, (nd, q))
        return cost, prev


def smooth(a, r=3):
    k = np.ones(2 * r + 1) / (2 * r + 1)
    return np.convolve(np.pad(a, r, mode="edge"), k, mode="valid")


def find_joints(body):
    """Joint positions (metres) from the shape: legs and crotch, neck, then the arms as the farthest reach from the
    chest. Anything that cannot be seen falls back to normal proportions, and says so."""
    h, s, notes = body.h, body.s, []
    base = body.lo[2]
    slices = {}

    def parts(k):
        if k not in slices:
            slices[k] = body.parts(k)
        return slices[k]

    # the trunk, followed from the head down: in each slice the area that continues the one above
    top = body.kz(base + h * 0.985)
    trunk, last = {}, None
    for k in range(top, body.kz(base + h * 0.30), -1):
        ps = parts(k)
        if not ps:
            continue
        if last is None:
            best = ps[0]
        else:
            keys = {(int(a), int(b)) for a, b in last}
            best = max(ps, key=lambda p: sum((int(a), int(b)) in keys for a, b in p))
        trunk[k] = last = best
    zs = np.array(sorted(trunk))
    width = smooth(np.array([np.ptp(trunk[k][:, 0]) + 1.0 for k in zs], dtype=float), 1) * s
    area = smooth(np.array([len(trunk[k]) for k in zs], dtype=float), 1)
    mid = np.array([trunk[k][:, 0].mean() for k in zs])

    # neck: the slimmest place between a head above it and shoulders below it
    best, neck = 0.0, None
    for i, k in enumerate(zs):
        f = (body.pos((0, 0, k))[2] - base) / h
        if not 0.5 < f < 0.93:
            continue
        above, below = area[i:].max(), area[max(0, i - int(0.14 * h / s)):i + 1].max()
        score = min(above, below) / max(area[i], 1.0)
        if score > best * 1.001:
            best, neck = score, k
    if neck is None or best < 1.25:
        neck = body.kz(base + h * 0.84)
        notes.append("the neck is hidden (hair, hood or armour); its height is a guess from normal proportions")
    zneck = float(body.pos((0, 0, neck))[2])
    nz = zneck - base                                  # floor to neck: the scale for everything below the head
    x0 = float(np.median(mid[(zs >= neck - 0.02 * h / s)]))
    x0m = body.org[0] + (x0 + 0.5) * s

    # legs: two areas, one on each side of the middle, up to where they join
    def legs(k):
        found = {}
        reach = (0.24 if k > body.kz(base + 0.25 * nz) else 0.36) * nz      # feet may stand wide
        for p in parts(k):
            if len(p) > 0.004 * (nz / s) ** 2 and p[:, 0].min() < x0 - 0.03 * nz / s and p[:, 0].max() > x0 + 0.03 * nz / s:
                return None                             # one area across the middle: the trunk or a robe
            cx = p[:, 0].mean() - x0
            sd = 1 if cx > 0 else -1
            if abs(cx) * s < reach and len(p) > 0.0012 * (nz / s) ** 2 and p[:, 0].min() - 1 <= x0 + (reach - 0.07 * nz) / s \
                    and p[:, 0].max() + 1 >= x0 - (reach - 0.07 * nz) / s:
                found.setdefault(sd, p)
        return found if len(found) == 2 else None

    crotch, seen, tried = None, 0, 0
    for k in range(body.kz(base + 0.10 * nz), body.kz(base + 0.68 * nz)):
        tried += 1
        if legs(k):
            seen += 1
            crotch = k
    zcrotch = float(body.pos((0, 0, crotch))[2]) if crotch else 0.0
    robe = seen < 0.45 * tried * 0.6
    cloth = None                                        # a skirt, robe or coat: from which height up it hides the legs
    if robe or zcrotch - base < 0.36 * nz:
        cloth = crotch + 1 if crotch else 0
    if robe or not 0.36 * nz < zcrotch - base < 0.68 * nz:
        if robe:
            notes.append("the legs are hidden (robe, skirt or long coat); leg bones are placed by normal proportions")
        zcrotch = base + 0.555 * nz
    zhip = max(zcrotch + 0.045 * nz, base + 0.56 * nz)
    J = {}

    def trunk_y(z):
        p = trunk.get(body.kz(z))
        if p is None:
            p = trunk[int(zs[np.argmin(abs(zs - body.kz(z)))])]
        core = p[abs(p[:, 0] - x0) < 0.06 * nz / s]
        core = core if len(core) else p
        return body.org[1] + ((core[:, 1].min() + core[:, 1].max()) / 2 + 0.5) * s

    # the trunk's half width without the arms: the narrow waist-to-chest slices
    a, b = body.kz(zhip + 0.25 * (zneck - zhip)), body.kz(zhip + 0.65 * (zneck - zhip))
    half = float(np.median(width[(zs >= a) & (zs <= b)])) / 2
    shx = float(np.clip(half * 1.12, 0.10 * nz, 0.16 * nz))

    # arms: from the chest, the farthest point on each side that is neither head nor leg
    allowed = body.occ.copy()
    allowed[:, :, neck:] = False
    kc = body.kz(zcrotch)
    leg_vox = {1: np.zeros(body.n, dtype=bool), -1: np.zeros(body.n, dtype=bool)}
    for k in range(0, kc + 1):
        lg = None if robe else legs(k)
        if lg:
            for sd, p in lg.items():
                leg_vox[sd][p[:, 0], p[:, 1], k] = True
        else:
            for p in parts(k):                          # feet or a hem: everything near the middle line belongs to the legs
                if k > body.kz(base + 0.15 * nz) and abs(p[:, 0] - x0).min() * s > 0.10 * nz:
                    continue                            # a hand beside a robe
                near = p[abs(p[:, 0] - x0) * s < 0.24 * nz]
                if len(near) * 2 > len(p):
                    for sd in (1, -1):
                        q = p[(p[:, 0] - x0) * sd > 0]
                        leg_vox[sd][q[:, 0], q[:, 1], k] = True
    allowed &= ~(leg_vox[1] | leg_vox[-1])
    zchest = zneck - 0.13 * nz
    kch = body.kz(zchest)
    ych = int(round((trunk_y(zchest) - body.org[1]) / s - 0.5))
    seeds = np.argwhere(allowed[:, :, kch])
    if not len(seeds):
        raise RuntimeError("no chest found: is this a standing character?")
    start = seeds[np.argmin((seeds[:, 0] - x0) ** 2 + (seeds[:, 1] - ych) ** 2)]
    start = (int(start[0]), int(start[1]), kch)
    dist, _ = body.walk([start], allowed)
    _, prev = body.walk([start], allowed, centred=True)
    arms = {}
    for name, sd in SIDES:
        side = (np.arange(body.n[0])[:, None, None] - x0) * sd > shx / s
        d = np.where(np.isfinite(dist) & side, dist, -1.0)
        tip = tuple(int(i) for i in np.unravel_index(np.argmax(d), d.shape))
        path = [tip]
        while path[-1] in prev:
            path.append(prev[path[-1]])
        pts = np.array([body.pos(p) for p in reversed(path)])
        for ax in range(3):
            pts[:, ax] = smooth(pts[:, ax], 3) if len(pts) > 7 else pts[:, ax]
        out = np.where((pts[:, 0] - x0m) * sd < shx)[0]
        arm = pts[out[-1] + 1 if len(out) else 0:]
        if len(arm) > 2:                                # the joint sits just under the top of the shoulder, not in the armpit
            i = int(round((x0 * s + sd * shx) / s))
            cols = np.argwhere(allowed[i - 1:i + 2, :, body.kz(zneck - 0.30 * nz):])
            if len(cols):
                topz = float(body.pos((0, 0, cols[:, 2].max() + body.kz(zneck - 0.30 * nz)))[2])
                cy = body.org[1] + (np.median(cols[cols[:, 2] >= cols[:, 2].max() - 3][:, 1]) + 0.5) * s
                sh = np.array([x0m + sd * shx, cy, topz - 0.05 * nz])
                arm = np.vstack([sh, arm[np.linalg.norm(arm - sh, axis=1).argmin():]])
                far = np.linalg.norm(arm - sh, axis=1) > 0.09 * nz
                arm = np.vstack([sh, arm[np.argmax(far):]]) if far.any() else arm
        length = float(np.linalg.norm(np.diff(arm, axis=0), axis=1).sum()) if len(arm) > 2 else 0.0
        arms[name] = (sd, arm, length)
    want = 0.53 * nz                                    # shoulder to fingertips on a normal body
    lens = {n: a_[2] for n, a_ in arms.items()}
    armset = {}
    for name, (sd, arm, length) in arms.items():
        other = lens["Right" if name == "Left" else "Left"]
        if length < 0.30 * nz:
            notes.append(f"the {name.lower()} arm is not separate from the body; its bones are a guess, and it will not "
                         "move cleanly. A picture with the arms held away from the body fixes that")
            y = trunk_y(zchest)
            sh = np.array([x0m + sd * shx, y, zneck - 0.035 * nz])
            J[name + "UpperArm"] = sh
            J[name + "LowerArm"] = sh + (sd * 0.05 * nz, 0, -0.20 * nz)
            J[name + "Hand"] = sh + (sd * 0.075 * nz, -0.02 * nz, -0.38 * nz)
            J[name + "HandEnd"] = sh + (sd * 0.08 * nz, -0.03 * nz, -0.48 * nz)
            continue
        use = length
        if length > 0.66 * nz:                          # reaches farther than an arm: a weapon, staff or long sleeve
            use = other if 0.36 * nz < other < 0.62 * nz else want
            notes.append(f"the {name.lower()} hand seems to hold something (it moves with the hand)")
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(arm, axis=0), axis=1))])

        def at(d, arm=arm, cum=cum):
            return np.array([np.interp(d, cum, arm[:, i]) for i in range(3)])
        J[name + "UpperArm"], J[name + "LowerArm"] = at(0), at(use * 0.42)
        J[name + "Hand"], J[name + "HandEnd"] = at(use * 0.755), at(use * 0.97)
        # everything beyond the shoulder / the wrist, so that a hand never drags the thigh next to it
        for part, frac in (("arm", 0.10), ("hand", 0.74)):
            c0 = at(use * frac)
            nrm = at(use * min(1, frac + 0.1)) - at(max(0, use * (frac - 0.1)))
            nrm /= np.linalg.norm(nrm) + 1e-9
            i0 = np.argwhere(body.occ)
            rel = body.pos(i0) - c0
            cut = (abs(rel @ nrm) < 1.2 * s) & (np.linalg.norm(rel, axis=1) < 0.09 * nz)
            free = allowed.copy()
            free[tuple(i0[cut].T)] = False
            left = np.argwhere(free)                    # the smoothed fingertip can lie just outside
            seed = tuple(int(i) for i in left[np.linalg.norm(body.pos(left) - arm[-1], axis=1).argmin()])
            if not (part == "arm" and cut.sum() == 0):
                reach, _ = body.walk([seed], free)
                got = np.isfinite(reach)
                if not got[start]:                      # the cut really separated it
                    armset[(name, part)] = got

    # shoulders: collar bones start next to the neck
    for name, sd in SIDES:
        up = J[name + "UpperArm"]
        J[name + "Shoulder"] = np.array([x0m + sd * 0.02 * nz, trunk_y(zchest), min(zneck - 0.03 * nz, up[2] + 0.03 * nz)])

    # legs
    turned = 0
    for name, sd in SIDES:
        def leg_at(z, sd=sd):
            lg = None if robe else legs(body.kz(z))
            if lg:
                p = lg[sd]
                return np.array([body.org[0] + (p[:, 0].mean() + 0.5) * s,
                                 body.org[1] + ((p[:, 1].min() + p[:, 1].max()) / 2 + 0.5) * s, z])
            return None
        zk, za = base + (zhip - base) * 0.53, base + 0.055 * nz
        thigh = leg_at(zcrotch - 0.04 * nz)
        knee, ank = leg_at(zk), leg_at(za)
        hx = float(np.clip(abs((thigh[0] if thigh is not None else x0m + sd * 0.062 * nz) - x0m), 0.045 * nz, 0.085 * nz))
        J[name + "UpperLeg"] = np.array([x0m + sd * hx, trunk_y(zhip), zhip])
        J[name + "LowerLeg"] = knee if knee is not None else np.array([x0m + sd * hx, trunk_y(zhip), zk])
        if ank is None:
            ank = np.array([J[name + "LowerLeg"][0], J[name + "LowerLeg"][1], za])
        foot = np.argwhere(leg_vox[sd][:, :, :body.kz(base + 0.045 * nz) + 1])
        if len(foot) > 5 and not robe:
            fy = body.org[1] + (foot[:, 1].min() + 0.5) * s
            front = foot[foot[:, 1] <= foot[:, 1].min() + 3]
            tx = body.org[0] + (front[:, 0].mean() + 0.5) * s
            heel = body.org[1] + (foot[:, 1].max() + 0.5) * s
            if ank[1] - fy < 0.55 * (heel - ank[1]):
                turned += 1
            fy = max(fy, heel - 0.24 * nz)
            ank[1] = heel + (fy - heel) * 0.27
        else:
            tx, fy = ank[0], ank[1] - 0.12 * nz
        J[name + "Foot"] = ank
        toe = np.array([tx, fy, base + 0.012 * nz])
        J[name + "Toes"] = ank + (toe - ank) * 0.68
        J[name + "Toes"][2] = base + 0.02 * nz
        J[name + "ToesEnd"] = toe

    if turned == 2:
        notes.append("the feet point backwards: the model may face away from the front, and would walk backwards")
    # spine: an even curve from the hips to the neck, through the middle of the trunk
    zh = zhip + 0.02 * nz
    for i, n in enumerate(("Hips", "Spine", "Chest", "UpperChest", "Neck")):
        z = zh + (zneck - zh) * (0, 0.16, 0.38, 0.62, 0.97)[i]
        J[n] = np.array([x0m, trunk_y(z), z])
    ys = smooth(np.array([J[n][1] for n in ("Hips", "Spine", "Chest", "UpperChest", "Neck")]), 1)
    for n, y in zip(("Hips", "Spine", "Chest", "UpperChest", "Neck"), ys):
        J[n][1] = y
    J["Head"] = np.array([x0m, (J["Neck"][1] + trunk_y(zneck + 0.03 * nz)) / 2, zneck + 0.035 * nz])
    J["HeadEnd"] = np.array([x0m, J["Head"][1], base + h * 0.995])
    measured = {"height_m": round(h, 3), "neck": round(nz / h, 3), "crotch": round((zcrotch - base) / h, 3),
             "legs_visible": not robe, "arm_m": {k: round(v, 3) for k, v in lens.items()}}
    return J, {"leg": leg_vox, "arm": armset, "kc": kc, "robe": robe, "cloth": cloth, "nz": nz, "arm_m": lens, "notes": notes, "body": measured}


CUT_GAP = 0.007                              # between a freed arm and the body, times the height


def split_arms(solid, body, J, marks):
    """Arms that touch the body are one lump with it in a generated model, but the crease between them is still there:
    along the right line, the body is thinner between trunk and arm. In every slice, try lines at several angles, and
    follow the thinnest one down each side. Returns the cuts; nothing is changed here. A cut is a sheet: its lines
    (rows of height, angle, distance from the middle, start and end along the line), the middle and the side."""
    nz, base = marks["nz"], body.lo[2]
    dx, mid = body.h / 300, np.array([J["Hips"][0], J["Chest"][1]])
    tree = bvh_of(solid.data)
    zs = np.arange(base + 0.87 * nz, base + 0.42 * nz, -body.s)     # from the armpit down to the fingertips
    xs = np.arange(0.04 * nz, 0.30 * nz, dx)
    angles = np.radians(np.arange(-45, 46, 15))
    first, lobe = int(0.04 * nz / dx), int(0.13 * nz / dx)          # not nearer the middle; an arm is not wider
    far = 0.20 * nz
    cuts = {}
    for side, sd in SIDES:
        if marks["arm_m"][side] > 0.42 * nz:
            continue                                                # this arm is free already
        thick = np.zeros((len(zs), len(angles), len(xs)))
        lo, hi = thick.copy(), thick.copy()
        for q, ang in enumerate(angles):
            n, t = np.array([math.cos(ang) * sd, math.sin(ang)]), np.array([-math.sin(ang) * sd, math.cos(ang)])
            for i, z in enumerate(zs):
                for j, x in enumerate(xs):
                    a = mid + n * x - t * far
                    inside, y, was = False, 0.0, 0.0
                    while y < 2 * far:
                        hit = tree.ray_cast(Vector((*(a + t * y), z)), Vector((*t, 0)), 2 * far - y)
                        if hit[0] is None:
                            break
                        y += hit[3]
                        inside = hit[1].dot(Vector((*t, 0))) < 0
                        if inside:
                            was = y
                            lo[i, q, j] = lo[i, q, j] or y - far
                        else:
                            thick[i, q, j] += y - was
                            hi[i, q, j] = y - far
                        y += 1e-5
        cost = np.ones_like(thick)
        for j in range(first, len(xs) - 2):
            low = np.minimum(thick[:, :, :j].max(2), thick[:, :, j + 1:j + 1 + lobe].max(2))
            real = low > 0.03 * nz                                  # something on both sides of the line
            cost[real, j] = np.minimum(1, thick[real, j] / low[real])
        cost[:, :, :first] = 9
        # the cheapest way from top to bottom that shifts and turns only a little per row
        moves = [(b, m) for b in (-1, 0, 1) for m in range(-3, 4)]
        total, way = cost.copy(), np.zeros(cost.shape, dtype=int)
        for i in range(len(zs) - 2, -1, -1):
            wide = np.pad(total[i + 1], ((1, 1), (3, 3)), constant_values=99.0)
            near = np.stack([wide[1 + b:1 + b + len(angles), 3 + m:3 + m + len(xs)] + 0.05 * abs(b) + 0.02 * abs(m) for b, m in moves])
            way[i] = near.argmin(0)
            total[i] += near.min(0)
        at = [np.unravel_index(total[0].argmin(), total[0].shape)]
        for i in range(len(zs) - 1):
            b, m = moves[way[i][at[-1]]]
            at.append((at[-1][0] + b, at[-1][1] + m))
        sel = (np.arange(len(zs)), np.array([p[0] for p in at]), np.array([p[1] for p in at]))
        joined = np.where((cost[sel] < 0.88) & (thick[sel] > 0))[0]
        if len(joined) < 3:
            continue
        a, b = joined[0], joined[-1] + 1
        f, k, none = lo[sel][a:b], hi[sel][a:b], thick[sel][a:b] <= 0
        f[none], k[none] = np.median(f[~none]), np.median(k[~none])
        cuts[side] = {"mid": mid.copy(), "side": sd, "rows": np.stack([
            zs[a:b], smooth(angles[sel[1]], 2)[a:b], smooth(xs[sel[2]], 2)[a:b], f - 0.02 * nz, k + 0.02 * nz], 1)}
    return cuts


def beside_cut(P, cut):
    """How far each point lies outside a cut, on the arm's side (negative: on the body's side); nan where the cut does
    not reach."""
    z, ang, x, f, k = cut["rows"][::-1].T
    d = P[:, :2] - cut["mid"]
    d[:, 0] *= cut["side"]
    a = np.interp(P[:, 2], z, ang)
    across, along = d[:, 0] * np.cos(a) + d[:, 1] * np.sin(a), d[:, 1] * np.cos(a) - d[:, 0] * np.sin(a)
    reach = z[1] - z[0]
    on = ((P[:, 2] > z[0] - reach) & (P[:, 2] < z[-1] + reach) & (along > np.interp(P[:, 2], z, f)) & (along < np.interp(P[:, 2], z, k)))
    return np.where(on, across - np.interp(P[:, 2], z, x), np.nan)


def part_voxels(solid, body, J, cuts, top):
    """Which voxels belong to an arm (1 left, 2 right) and which to the rest (3): a flood from the bones outward, the
    thick places first, so the areas meet in the crease between them, wherever it runs. Only below height index `top`:
    through the shoulder they are one, and the flood must not come down the other way there."""
    tree = bvh_of(solid.data)
    occ = body.occ.copy()
    occ[:, :, top + 1:] = False
    vox = np.argwhere(occ)
    pos = body.pos(vox)
    depth = np.zeros(body.n)
    depth[tuple(vox.T)] = [tree.find_nearest(Vector(p))[3] for p in pos]
    label = np.zeros(body.n, dtype=np.int8)

    def seed(a, b, n, reach=1.2 * body.s):
        t = np.clip((pos - a) @ (b - a) / max(1e-9, (b - a) @ (b - a)), 0, 1)
        hit = np.linalg.norm(pos - (a + t[:, None] * (b - a)), axis=1) < reach
        label[tuple(vox[hit].T)] = n
    for a, b in (("Hips", "Spine"), ("Spine", "Chest"), ("Chest", "UpperChest"), ("UpperChest", "Neck"), ("Neck", "Head"),
                 ("LeftUpperLeg", "LeftLowerLeg"), ("RightUpperLeg", "RightLowerLeg"), ("LeftUpperLeg", "RightUpperLeg")):
        seed(J[a], J[b], 3)
    for side, cut in cuts.items():
        up, lo = J[side + "UpperArm"], J[side + "LowerArm"]
        n = 1 if side == "Left" else 2
        seed(up + (lo - up) * 0.35, lo, n)
        seed(lo, J[side + "Hand"], n)
        seed(J[side + "Hand"], J[side + "HandEnd"], n)
        off = beside_cut(pos, cut) / body.s                 # the rough cut is right to a voxel or two
        label[tuple(vox[(off > 2) & (off < 9)].T)] = n
        label[tuple(vox[(off < -2.5) & (off > -9)].T)] = 3
    heap = [(-depth[tuple(p)], 0, tuple(int(i) for i in p)) for p in np.argwhere(label > 0)]
    heapq.heapify(heap)
    order = 0
    while heap:
        _d, _o, p = heapq.heappop(heap)
        for a, b, c_ in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            q = (p[0] + a, p[1] + b, p[2] + c_)
            if occ[q] and not label[q]:
                label[q] = label[p]
                order += 1
                heapq.heappush(heap, (-depth[q], order, q))
    return label


def spread(lab):
    """One more layer of voxels around the labelled ones, with the label of a neighbour."""
    out = lab.copy()
    for ax in range(3):
        for way in (1, -1):
            nb = np.roll(lab, way, ax)
            out = np.where((out == 0) & (nb > 0), nb, out)
    return out


def cut_sheet(body, label, n, top):
    """The surface between arm n and the rest below height index `top`, a little wider than the body: points,
    quads, and at each point the way out of the arm."""
    pad = 4
    lab = np.pad(np.where(label == n, 1, np.where(label > 0, 2, 0)).astype(np.int8), pad)
    for _i in range(3):
        lab = spread(lab)
    index, quads = {}, []
    for ax in range(3):
        nb = np.roll(lab, -1, ax)
        for p in np.argwhere(((lab == 1) & (nb == 2)) | ((lab == 2) & (nb == 1))):
            if p[2] - pad >= top:
                continue
            q = []
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):   # the corners of the face between the two voxels
                c = p.copy()
                c[ax] += 1
                c[(ax + 1) % 3] += a
                c[(ax + 2) % 3] += b
                q.append(index.setdefault(tuple(int(i) for i in c), len(index)))
            quads.append(q if lab[tuple(p)] == 1 else q[::-1])
    pts = body.org + (np.array(list(index), dtype=float) - pad) * body.s
    e = np.array([(q[i], q[(i + 1) % 4]) for q in quads for i in range(4)])
    deg = np.bincount(e.ravel(), minlength=len(pts))[:, None]
    for _i in range(12):                                    # from voxel steps to an even sheet
        acc = np.zeros_like(pts)
        np.add.at(acc, e[:, 0], pts[e[:, 1]])
        np.add.at(acc, e[:, 1], pts[e[:, 0]])
        pts = 0.5 * pts + 0.5 * acc / deg
    out = np.zeros_like(pts)                                # from the arm to the rest
    q = np.array(quads)
    face = np.cross(pts[q[:, 2]] - pts[q[:, 0]], pts[q[:, 3]] - pts[q[:, 1]])
    for i in range(4):
        np.add.at(out, q[:, i], face)
    return pts, quads, out


def cloth_over(src, body, pts, out):
    """The share of the border of a cut that runs over a flat place and not along a crease: 0 to 0.1 where an arm lies
    against the body, 0.4 and more where cloth hangs over both, which the cut would slice."""
    P, e = verts_np(src.data), edges_np(src.data)
    N = np.array([v.normal[:] for v in src.data.vertices])
    kd = kd_of(pts)
    hit = [kd.find(Vector(p)) for p in P]
    at, near = np.array([h[1] for h in hit]), np.array([h[2] for h in hit]) < 2.2 * body.s
    side = ((P - pts[at]) * out[at]).sum(1) / (np.linalg.norm(out[at], axis=1) + 1e-12)
    over = e[near[e].all(1) & (side[e[:, 0]] * side[e[:, 1]] < 0)]
    idx = np.where(near)[0]
    if not len(over):
        return 0.0
    kd = kd_of(P[idx])
    flat = []
    for m in P[over].mean(1):
        around = np.array([idx[i] for _co, i, _d in kd.find_range(Vector(m), 1.6 * body.s)], dtype=np.int64)
        a, b = (N[around[sel]] for sel in (side[around] > 0.4 * body.s, side[around] < -0.4 * body.s))
        if len(a) and len(b):
            a, b = a.mean(0), b.mean(0)
            flat.append(a @ b > 0.75 * np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.mean(flat)) if flat else 0.0


def cut_solid(solid, pts, quads, gap):
    """Take a sheet of thickness `gap` out of the solid copy."""
    me = bpy.data.meshes.new("cut")
    me.from_pydata(pts.tolist(), [], quads)
    ob = bpy.data.objects.new("cut", me)
    bpy.context.scene.collection.objects.link(ob)
    select_only(ob)
    m = ob.modifiers.new("thick", "SOLIDIFY")
    m.thickness, m.offset = gap, 0
    bpy.ops.object.modifier_apply(modifier=m.name)
    ob.data.remesh_voxel_size = gap / 4                     # closed and free of folds, as the solver needs it
    bpy.ops.object.voxel_remesh()
    select_only(solid)
    whole = solid.data.copy()
    available = bpy.types.BooleanModifier.bl_rna.properties["solver"].enum_items.keys()
    for solver in ("MANIFOLD", "EXACT"):
        if solver not in available:
            continue
        m = solid.modifiers.new("cut", "BOOLEAN")
        m.operation, m.object, m.solver = "DIFFERENCE", ob, solver
        bpy.ops.object.modifier_apply(modifier=m.name)
        if len(solid.data.vertices) > 0.8 * len(whole.vertices):
            break
        solid.data = whole.copy()
    else:
        raise RuntimeError("the arm could not be cut free")
    bpy.data.objects.remove(ob, do_unlink=True)


def joints(solid, body, src):
    """find_joints, after cutting free any arm that is stuck to the body. When that does not work out, the arm stays
    where it is, with the note find_joints makes about it."""
    whole = solid.data.copy()
    try:
        J, marks = free_arms(solid, body, src, *find_joints(body))
    except RuntimeError as e:
        print("arms not cut free:", e)
        solid.data = whole
        body.occ, body.label, body.sheets, body.sheet_quads = body.whole, None, [], []
        J, marks = find_joints(body)
        marks["cuts"] = []
    rep["warnings"] += marks["notes"]
    rep["body"] = marks["body"]
    return J, marks


def free_arms(solid, body, src, J, marks):
    """Find the arms that are stuck to the body, and cut them free, in the voxels and in the solid copy."""
    cuts, sheets = split_arms(solid, body, J, marks), []
    occ = body.occ
    while cuts:
        # first a rough cut, good enough to see how the arm runs; from that the exact border, and a second look
        body.occ = occ.copy()
        vox = np.argwhere(occ)
        for cut in cuts.values():
            body.occ[tuple(vox[abs(beside_cut(body.pos(vox), cut)) < body.s].T)] = False
        J2, marks2 = find_joints(body)
        bad = [side for side in cuts if not 0.36 * marks2["nz"] < marks2["arm_m"][side] < 0.70 * marks2["nz"]]
        if not bad:
            body.occ = occ.copy()
            top = max(max(body.kz(cut["rows"][0, 0]), body.kz(J2[side + "UpperArm"][2] - 0.045 * marks2["nz"])) for side, cut in cuts.items())
            for cut in cuts.values():                       # both cuts up to the same height
                more = np.arange(cut["rows"][0, 0] + body.s, body.pos((0, 0, top))[2] + body.s, body.s)[::-1]
                cut["rows"] = np.vstack([np.column_stack([more, np.repeat(cut["rows"][:1, 1:], len(more), 0)]), cut["rows"]])
            label = part_voxels(solid, body, J2, cuts, top)
            sheets = []
            for side in cuts:
                n = 1 if side == "Left" else 2
                arm = label == n
                near = arm.copy()
                for ax in range(3):                         # with the diagonal neighbours
                    near |= np.roll(near, 1, ax) | np.roll(near, -1, ax)
                near[:, :, top + 1:] = False
                body.occ[near & ~arm] = False
                sheets.append(cut_sheet(body, label, n, top))
            J2, marks2 = find_joints(body)
            bad = [side for side in cuts if not 0.36 * marks2["nz"] < marks2["arm_m"][side] < 0.70 * marks2["nz"]
                   or (side, "arm") not in marks2["arm"]]
            if not bad:
                J, marks = J2, marks2
                break
        for side in bad:                                    # not an arm after all: leave this side as it is
            del cuts[side]
    if not cuts:
        body.occ, sheets = occ, []
    whole = [cloth_over(src, body, pts, out) > 0.25 for pts, _q, out in sheets]
    for side, over in zip(cuts, whole):
        if over:
            marks["notes"].append(f"a cape or a sleeve lies over the {side.lower()} arm and the body; it was left in one piece, so it stretches when the arm moves")
    cuts = {side: c for (side, c), over in zip(cuts.items(), whole) if not over}
    sheets = [sh for sh, over in zip(sheets, whole) if not over]
    for side, (pts, quads, out) in zip(cuts, sheets):
        body.sheet_quads.append(quads)
        body.sheets.append((1 if side == "Left" else 2, pts, out))
        body.label = label
        cut_solid(solid, pts, quads, CUT_GAP * body.h)
        marks["notes"].append(f"the {side.lower()} arm lay against the body; it was cut free along the crease, so look at the armpit in the rig previews")
    if cuts:
        select_only(solid)
        solid.data.remesh_voxel_size = CUT_GAP * body.h / 3.2    # a coarser remesh fills the gap again
        bpy.ops.object.voxel_remesh()
        rep["split"] = {side: len(q) for side, (_p, q, _o) in zip(cuts, sheets)}
    marks["cuts"] = [p for p, _q, _o in sheets]
    return J, marks


def stand_on_origin(src, solid, body, J, marks):
    """A weapon or a cape shifts the middle of the model's box; a game character turns around its own hips."""
    move = np.array([-J["Hips"][0], -J["Hips"][1], 0.0])
    for ob in (src, solid):
        ob.data.transform(Matrix.Translation(Vector(move)))
        ob.data.update()
    for a in [body.org, body.lo, body.hi] + list(J.values()):
        a += move
    for pts in marks["cuts"]:
        pts += move
    rep["joints"] = {k: [round(float(c_), 4) for c_ in v] for k, v in J.items()}
    rep["moved_m"] = [round(float(c_), 3) for c_ in move]


FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")


FINGER_SHARES = {"Thumb": (0.165, 0.375), "Index": (0.15, 0.285, 0.43), "Middle": (0.15, 0.305, 0.5), "Ring": (0.155, 0.3, 0.47),
                 "Little": (0.115, 0.21, 0.335)}            # tip to each joint, over wrist to the longest tip


def finger_bones(finger):
    return ("Metacarpal", "Proximal", "Distal") if finger == "Thumb" else ("Proximal", "Intermediate", "Distal")


def find_fingers(src, body, J, marks):
    """Fingers as the places on a hand that are farthest from the wrist, along the skin. A hand where five stand out, or
    four (drawn characters often have no more, or two are fused), gets finger bones; a fist or a mitten does not. Adds
    the joints to J and returns, per hand, what the skin and the clips need."""
    nz, P0 = marks["nz"], verts_np(src.data)
    _u, one, same = np.unique(np.round(P0, 5), axis=0, return_index=True, return_inverse=True)
    P, e = P0[one], same.ravel()[edges_np(src.data)]
    found = {}
    rep["fingers"] = {}
    for side, sd in SIDES:
        if (side, "hand") not in marks["arm"] or marks["arm_m"][side] > 0.66 * nz:
            continue                                     # no hand found, or it holds something
        wrist, near = J[side + "Hand"], np.linalg.norm(P - J[side + "Hand"], axis=1) < 0.20 * nz
        idx = np.where(near)[0]
        num = np.full(len(P), -1)
        num[idx] = np.arange(len(idx))
        ee = num[e[near[e].all(1)]]
        Q = P[idx]
        on = hand_points(Q, ee, nearest_voxels(body, Q), side, J, marks)
        ee = ee[on[ee].all(1)]
        links = [[] for _ in Q]
        for a, b, w in zip(ee[:, 0].tolist(), ee[:, 1].tolist(), np.linalg.norm(Q[ee[:, 0]] - Q[ee[:, 1]], axis=1).tolist()):
            links[a].append((b, w))
            links[b].append((a, w))
        axis = J[side + "HandEnd"] - wrist
        axis /= np.linalg.norm(axis)
        dist = np.full(len(Q), np.inf)
        heap = [(0.0, int(i)) for i in np.where(on & (abs((Q - wrist) @ axis) < 0.012 * nz))[0]]
        for _d, i in heap:
            dist[i] = 0
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist[i]:
                continue
            for k, w in links[i]:
                if d + w < dist[k]:
                    dist[k] = d + w
                    heapq.heappush(heap, (d + w, k))
        # from the far end back to the wrist: every hill is a finger until it meets a higher one
        order = [int(i) for i in np.argsort(-np.where(np.isfinite(dist), dist, -1)) if np.isfinite(dist[i])]
        top, members, hills = {}, {}, []

        def root(i):
            while top[i] != i:
                top[i] = top[top[i]]
                i = top[i]
            return i
        for i in order:
            top[i], members[i] = i, [i]
            for k, _w in links[i]:
                if k not in top:
                    continue
                a, b = root(i), root(k)
                if a == b:
                    continue
                if dist[a] < dist[b]:
                    a, b = b, a
                if dist[b] - dist[i] > 0.005 * nz:       # b ends here, and so does a if it has not met another before
                    for h in (a, b):
                        if h not in [x[0] for x in hills]:
                            hills.append((h, float(dist[i]), list(members[h])))
                top[b] = a
                members[a] += members.pop(b)
        rep["fingers"][side] = len(hills)
        hills = sorted(hills, key=lambda h: h[1] - dist[h[0]])[:5]
        if len(hills) < 4:
            continue
        lines = []
        for tip, level, pts in hills:
            pts = np.array(pts)
            rings = np.linspace(level, dist[tip], 7)
            line = [Q[pts[(dist[pts] >= a) & (dist[pts] <= b)]].mean(0) for a, b in zip(rings, rings[1:])
                    if ((dist[pts] >= a) & (dist[pts] <= b)).any()]
            lines.append({"level": level, "line": np.array(line + [Q[tip]]), "pts": Q[pts]})
        lines.sort(key=lambda f: float((f["line"][0] - wrist) @ axis))
        thumb, rest = lines[0], lines[1:]                # the thumb branches off nearest to the wrist
        base = np.array([f["line"][0] for f in rest])
        across = np.linalg.svd(base - base.mean(0))[2][0]
        if (base.mean(0) - thumb["line"][0]) @ across < 0:
            across = -across
        rest = [rest[i] for i in np.argsort(base @ across)]
        ahead = np.mean([f["line"][-1] - f["line"][0] for f in rest], axis=0)
        ahead /= np.linalg.norm(ahead)
        palm = np.cross(across, ahead) * sd              # the way the fingers close
        palm /= np.linalg.norm(palm)
        size = max(float(np.linalg.norm(f["line"][-1] - wrist)) for f in rest)
        hand = found[side] = {"across": across, "palm": palm, "fingers": {}, "size": size}
        # joints by the proportions of a hand: how far a finger shows depends on how much its neighbours are fused to it
        for name, f in zip(FINGERS, [thumb] + rest):
            line = f["line"]
            cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
            shares = FINGER_SHARES[name]
            size_f = max(size, 1.1 * cum[-1] / shares[-1] if name != "Thumb" else size)
            root_ = wrist + (line[0] - wrist) * 0.25
            into = -0.7 * ahead + 0.3 * (wrist - line[0]) / np.linalg.norm(wrist - line[0]) if name != "Thumb" else root_ - line[0]
            into /= np.linalg.norm(into)

            def at(share, line=line, cum=cum, back=size_f, into=into):
                """The point that far from the tip; where the finger does not show any more, straight on into the palm."""
                left = cum[-1] - share * back
                if left >= 0:
                    return np.array([np.interp(left, cum, line[:, i]) for i in range(3)])
                return line[0] - into * left
            j = [root_] if name == "Thumb" else []
            j += [at(x) for x in shares[::-1]]
            for b, p in zip(finger_bones(name), j):
                J[side + name + b] = p
            J[side + name + "Tip"] = line[-1]
            hand["fingers"][name] = f["pts"]
    for side in found:
        for name in found[side]["fingers"]:
            b = [side + name + x for x in finger_bones(name)] + [side + name + "Tip"]
            BONES.extend((b[i], b[i - 1] if i else side + "Hand", b[i + 1]) for i in range(3))
    rep["bones"] = [b[0] for b in BONES]
    rep["joints"].update({k: [round(float(c_), 4) for c_ in v] for k, v in J.items() if k not in rep["joints"]})
    return found


# ---- skeleton and skin ------------------------------------------------------------------------------------------
BONES = [("Hips", None, "Spine"), ("Spine", "Hips", "Chest"), ("Chest", "Spine", "UpperChest"),
         ("UpperChest", "Chest", "Neck"), ("Neck", "UpperChest", "Head"), ("Head", "Neck", "HeadEnd")]
for _s in ("Left", "Right"):
    BONES += [(_s + "Shoulder", "UpperChest", _s + "UpperArm"), (_s + "UpperArm", _s + "Shoulder", _s + "LowerArm"),
              (_s + "LowerArm", _s + "UpperArm", _s + "Hand"), (_s + "Hand", _s + "LowerArm", _s + "HandEnd"),
              (_s + "UpperLeg", "Hips", _s + "LowerLeg"), (_s + "LowerLeg", _s + "UpperLeg", _s + "Foot"),
              (_s + "Foot", _s + "LowerLeg", _s + "Toes"), (_s + "Toes", _s + "Foot", _s + "ToesEnd")]


def make_armature(J):
    arm = bpy.data.armatures.new("Armature")
    ob = bpy.data.objects.new("Armature", arm)
    bpy.context.scene.collection.objects.link(ob)
    select_only(ob)
    bpy.ops.object.mode_set(mode="EDIT")
    for name, parent, end in BONES:
        b = arm.edit_bones.new(name)
        b.head, b.tail = Vector(J[name]), Vector(J[end])
        if b.length < 1e-3:
            b.tail = b.head + Vector((0, 0, 0.01))
        b.align_roll(Vector((0, -1, 0)) if abs(b.vector.normalized().y) < 0.8 else Vector((0, 0, 1)))
        if parent:
            b.parent = arm.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    return ob


def finger_weights(P, side, hand, J, col):
    """Weights of the points P of a hand on the hand bone and its fingers: by the finger each point belongs to and
    where along it the point lies, with soft joints."""
    w = np.zeros((len(P), len(col)))
    names = list(hand["fingers"])
    kd = KDTree(sum(len(f) for f in hand["fingers"].values()))
    for n, f in enumerate(hand["fingers"].values()):
        for p in f:
            kd.insert(Vector(p), n)
    kd.balance()
    size = hand["size"]
    dist, share = np.empty((len(P), len(names))), []
    for n, name in enumerate(names):
        bones = [side + name + b for b in finger_bones(name)]
        line = np.array([J[b] for b in bones] + [J[side + name + "Tip"]])
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        best, u = np.full(len(P), np.inf), np.zeros(len(P))
        for i in range(3):
            ab = line[i + 1] - line[i]
            t = (P - line[i]) @ ab / (ab @ ab)
            c = np.clip(t, 0, 1)
            d = np.linalg.norm(P - (line[i] + c[:, None] * ab), axis=1)
            t = np.where((i == 0) & (t < 0), t, c)       # before the first joint: how far into the palm
            hit = d < best
            best[hit], u[hit] = d[hit], cum[i] + t[hit] * (cum[i + 1] - cum[i])
        dist[:, n] = best
        wide = size * (0.11 if name == "Thumb" else 0.07)
        soft = 0.045 * size
        a = [ramp((u - cum[i]) / (2 * soft) + 0.5) for i in range(3)]
        a[0] = ramp((u - cum[0]) / (4 * soft) + 0.5)
        share.append((bones, a, ramp(2 - best / wide)))
    near = [kd.find(Vector(p)) for p in P]
    owner = np.array([n[1] if n[2] < 0.03 * size else -1 for n in near])
    own = owner >= 0
    owner = np.where(own, owner, dist.argmin(1))
    for n, (bones, a, close) in enumerate(share):
        m = owner == n
        # points of the palm follow only right at the knuckle; past it, a finger that was not told apart goes along
        on = np.where(own | ((a[0] > 0.9) & (names[n] != "Thumb")), 1.0, close) * a[0]
        for bone, v in zip(bones, (on * (1 - a[1]), on * a[1] * (1 - a[2]), on * a[1] * a[2])):
            w[m, col[bone]] = v[m]
    w[:, col[side + "Hand"]] = 1 - w.sum(1)
    return w


def heat_weights(solid, arm_ob, names):
    """Blender's heat weights of a closed mesh: (points, bones)."""
    col = {n: i for i, n in enumerate(names)}
    select_only(solid, arm_ob)
    thin = [b for b in arm_ob.data.bones if any(f in b.name for f in FINGERS)]
    for b in thin:
        b.use_deform = False                             # fingers get their own weights in skin()
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except RuntimeError as exc:
        rep["warnings"].append("Heat solver: " + str(exc)[:160])
        return np.zeros((len(solid.data.vertices), len(names)))
    finally:
        for b in thin:
            b.use_deform = True
    W = np.zeros((len(solid.data.vertices), len(names)))
    gi = {g.index: col[g.name] for g in solid.vertex_groups if g.name in col}
    for v in solid.data.vertices:
        for g in v.groups:
            if g.group in gi:
                W[v.index, gi[g.group]] = g.weight
    return W


def skin(obj, arm_ob, solid, body, marks, J):
    """Blender's heat weights, made on the closed solid copy (they need one), carried to the quad mesh; then the body
    parts found above keep every limb from pulling on what merely hangs next to it."""
    names = [b[0] for b in BONES]
    col = {n: i for i, n in enumerate(names)}
    # Not from the quads themselves: on the solid copy the layers of thin cloth over an arm are one, so they get the same
    # weights and the sleeve stays under the cape. Its points are even: a decimated flat side has none in its middle.
    select_only(solid)
    solid.data.remesh_voxel_size = body.h * CUT_GAP / 3.2 if marks["cuts"] else body.h / 180
    bpy.ops.object.voxel_remesh()
    W = heat_weights(solid, arm_ob, names)
    good = W.sum(1) > 1e-4
    rep["heat_initial"] = round(float(good.mean()), 4)
    if good.mean() <= .5:
        # Try a coarser closed proxy before resorting to distance weights.
        select_only(solid)
        bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
        solid.modifiers.clear()
        solid.vertex_groups.clear()
        solid.data.remesh_voxel_size *= 1.45
        bpy.ops.object.voxel_remesh()
        W = heat_weights(solid, arm_ob, names)
        good = W.sum(1) > 1e-4
        rep["heat_retried"] = True
    rep["heat_share"] = round(float(good.mean()), 4)
    P = verts_np(obj.data)
    seg = [(np.array(J[n]), np.array(J[e])) for n, _p, e in BONES]
    if good.mean() > 0.5:
        idx = np.where(good)[0]
        kd = KDTree(len(idx))
        for i in idx:
            kd.insert(solid.data.vertices[int(i)].co, int(i))
        kd.balance()
        w = np.zeros((len(P), len(names)))
        for i, p in enumerate(P):
            for _co, j, d in kd.find_n(Vector(p), 4):
                w[i] += W[j] / (d + 1e-4)
    else:
        rep["warnings"].append("Blender's heat weights failed; simple distance weights were used")
        d = np.stack([np.linalg.norm(P - (a + np.clip(((P - a) @ (b - a)) / max(1e-9, (b - a) @ (b - a)), 0, 1)[:, None] * (b - a)), axis=1)
                      for a, b in seg], 1)
        w = 1.0 / (d + 0.01) ** 6
    w /= w.sum(1, keepdims=True)

    vox = nearest_voxels(body, P)
    at = tuple(vox.T)
    full = w.copy()
    e = edges_np(obj.data)
    hands = {s_: hand_points(P, e, vox, s_, J, marks) for s_, _sd in SIDES if (s_, "hand") in marks["arm"]}
    for s_, sd in SIDES:
        inarm = marks["arm"].get((s_, "arm"))
        lower = [col[s_ + "LowerArm"], col[s_ + "Hand"]]
        if inarm is not None:
            inside = inarm[at] | hands.get(s_, False)
            w[np.ix_(~inside, lower)] = 0
            # the trunk follows the upper arm only close to the shoulder, not all along an arm that hangs beside it
            near = np.clip((0.19 * marks["nz"] - np.linalg.norm(P - J[s_ + "UpperArm"], axis=1)) / (0.09 * marks["nz"]), 0, 1)
            w[~inside, col[s_ + "UpperArm"]] *= near[~inside]
            others = [i for i, n in enumerate(names) if n not in (s_ + "Shoulder", s_ + "UpperArm", s_ + "LowerArm", s_ + "Hand",
                                                                  "UpperChest", "Chest")]
            w[np.ix_(inside, others)] = 0
        if s_ in hands:                                # the hand and what it holds move as one piece
            inside = hands[s_]
            w[inside] = 0
            w[inside, col[s_ + "Hand"]] = 1
            if s_ in marks["fingers"] and inside.any():
                w[inside] = finger_weights(P[inside], s_, marks["fingers"][s_], J, col)
        if marks["robe"]:
            continue
        inleg = marks["leg"][-sd][at] & (vox[:, 2] < marks["kc"] - 2)
        w[np.ix_(inleg, [col[s_ + b] for b in ("UpperLeg", "LowerLeg", "Foot", "Toes")])] = 0
    lost = w.sum(1) < 1e-4
    w[lost] = full[lost]
    w /= w.sum(1, keepdims=True)
    if marks["cloth"] is not None:
        # a robe or skirt is one piece of cloth over two legs. Its weights follow from the place alone, changing evenly
        # from leg to leg and from hip to hem, so that it swings as one piece instead of tearing in the middle
        nz, x, z = marks["nz"], P[:, 0] - J["Hips"][0], P[:, 2]
        zhip, zknee = J["LeftUpperLeg"][2], J["LeftLowerLeg"][2]
        zhem = float(body.pos((0, 0, marks["cloth"]))[2]) - 2.5 * body.s      # the whole hem, also where it hangs lower
        arms = np.zeros(len(P), dtype=bool)
        for (_s, _part), inside in marks["arm"].items():
            arms |= inside[at]
        for inside in hands.values():
            arms |= inside
        cloth = ~arms & (z > zhem) & (z < zhip)
        half = max(0.10 * nz, float(np.percentile(abs(x[cloth]), 98))) if cloth.any() else 0.2 * nz
        if not marks["robe"]:
            half = min(half, 0.13 * nz)                  # bare legs come out below: stay close to what they do
        left = ramp(x / half / 2 + 0.5)
        hips, shin = ramp((z - zhip + 0.18 * nz) / (0.22 * nz)), ramp((zknee + 0.12 * nz - z) / (0.24 * nz))
        c = np.zeros_like(w)
        c[:, col["Hips"]] = hips
        for s_, share in (("Left", left), ("Right", 1 - left)):
            c[:, col[s_ + "UpperLeg"]] = (1 - hips) * share * (1 - shin)
            c[:, col[s_ + "LowerLeg"]] = (1 - hips) * share * shin
        mix = np.where(arms | (z < zhem), 0, 1 - ramp((z - zhip) / (0.08 * nz)))[:, None]
        w = mix * c + (1 - mix) * w
    # a few rounds of smoothing over the edges, then the 4 strongest bones
    # points split along texture seams are one point here, or the skin opens at the seams
    _u, one, same = np.unique(np.round(P, 5), axis=0, return_index=True, return_inverse=True)
    same = same.ravel()
    e = same[e]
    many = np.bincount(same)[:, None]
    joined = np.zeros((len(one), len(names)))
    np.add.at(joined, same, w)
    w = joined / many
    deg = np.bincount(e.ravel(), minlength=len(w))[:, None].clip(1)
    for _i in range(4):
        acc = np.zeros_like(w)
        np.add.at(acc, e[:, 0], w[e[:, 1]])
        np.add.at(acc, e[:, 1], w[e[:, 0]])
        w = 0.5 * w + 0.5 * acc / deg
    drop = np.argsort(w, axis=1)[:, :-4]
    np.put_along_axis(w, drop, 0, axis=1)
    w[w < 0.01] = 0
    w /= w.sum(1, keepdims=True)
    w = w[same]
    obj.vertex_groups.clear()
    for i, n in enumerate(names):
        g = obj.vertex_groups.new(name=n)
        for v in np.where(w[:, i] > 0)[0]:
            g.add([int(v)], float(w[v, i]), "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_ob
    obj.parent = arm_ob
    rep["skin"] = {"vertices": len(P), "bones": len(names), "unused_bones": [n for i, n in enumerate(names) if not (w[:, i] > 0.05).any()]}
    bpy.data.objects.remove(solid, do_unlink=True)


# ---- clips --------------------------------------------------------------------------------------------------------
def make_clips(arm_ob, J, marks):
    """idle, walk and run, in place, looping: rotations in the character's own axes so they fit any proportions."""
    scene = bpy.context.scene
    scene.render.fps = 30
    pb = arm_ob.pose.bones
    rest = {b.name: b.bone.matrix_local.to_3x3() for b in pb}
    leg = float(J["LeftUpperLeg"][2])
    X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))

    def R(ax, deg):
        return Matrix.Rotation(math.radians(deg), 3, ax)

    def hang(side, sd, out):
        """The turn that brings an arm from its modelled pose to hanging at the side."""
        d = Vector(J[side + "LowerArm"] - J[side + "UpperArm"]).normalized()
        t = Vector((sd * math.sin(math.radians(out)), 0, -math.cos(math.radians(out))))
        return d.rotation_difference(t).to_matrix()

    def straight(side, sd, bend):
        up = Vector(J[side + "LowerArm"] - J[side + "UpperArm"]).normalized()
        lo = Vector(J[side + "Hand"] - J[side + "LowerArm"]).normalized()
        return hang(side, sd, 9).inverted() @ R(X, -bend) @ hang(side, sd, 9) @ lo.rotation_difference(up).to_matrix()

    def curl(amount):
        """Both hands closed by so much: 0 as modelled, 1 a fist."""
        p = {}
        for side, hand in marks["fingers"].items():
            palm, across = Vector(hand["palm"]), Vector(hand["across"])
            for name in hand["fingers"]:
                b = [side + name + x for x in finger_bones(name)]
                ahead = Vector(J[b[1]] - J[b[0]]).normalized()
                goal, turns = (palm, (70, 85, 50)) if name != "Thumb" else (palm + across, (12, 30, 35))
                for bone, deg in zip(b, turns):
                    p[bone] = R(ahead.cross(goal).normalized(), deg * amount)
        return p

    # +X turns lift the front of a downward limb backwards; forward swing is a negative turn about X
    def idle(t):
        b = math.sin(2 * math.pi * t)
        p = {"Spine": R(X, 0.6 * b), "UpperChest": R(X, -1.0 * b), "Head": R(X, 0.5 * b) @ R(Z, 1.5 * math.sin(2 * math.pi * t + 0.8))}
        for side, sd in SIDES:
            p[side + "UpperArm"] = R(Y, -sd * 0.8 * b) @ hang(side, sd, 9)
            p[side + "LowerArm"] = straight(side, sd, 12)
        p.update(curl(0.16 + 0.02 * b))
        return p, Vector((0, 0, -0.002 * leg * (1 + b)))

    def gait(t, stride, knee, armsw, elbow, lean, bob, push):
        p = {}
        a = 2 * math.pi * t
        if marks["cloth"] is not None:                    # smaller steps: the cloth follows both legs
            stride, knee = (stride * 0.5, knee * 0.35) if marks["robe"] else (stride * 0.75, knee * 0.8)
        for side, sd in SIDES:
            ph = a + (0 if sd > 0 else math.pi)
            sw = math.sin(ph)
            p[side + "UpperLeg"] = R(X, -stride * sw - push)
            lift = max(0.0, math.cos(ph)) ** 1.5              # the leg swings forward while cos > 0
            p[side + "LowerLeg"] = R(X, knee * lift + 5 + 0.25 * push)
            p[side + "Foot"] = R(X, (stride * sw * 0.55 if sw > 0 else stride * sw * 0.2) + (-10 * lift) + 0.5 * push)
            p[side + "UpperArm"] = R(X, armsw * sw) @ hang(side, sd, 10)
            p[side + "LowerArm"] = straight(side, sd, elbow + 8 * max(0.0, -sw))
        s1 = math.sin(a)
        p["Hips"] = R(Z, -4 * s1) @ R(X, lean * 0.4)
        p["Spine"] = R(Z, 3 * s1) @ R(X, lean * 0.3)
        p["UpperChest"] = R(Z, 5 * s1) @ R(X, lean * 0.3)
        p["Head"] = R(Z, -4 * s1) @ R(X, -lean * 0.8)
        p.update(curl(0.75 if elbow > 45 else 0.22))
        return p, Vector((0, 0, leg * (bob * abs(math.cos(a)) - bob - 0.012)))

    clips = (("idle-loop", 90, idle), ("walk-loop", 32, lambda t: gait(t, 24, 48, 20, 14, 3, 0.02, 0)),
             ("run-loop", 20, lambda t: gait(t, 40, 85, 38, 75, 12, 0.05, 6)))
    arm_ob.animation_data_create()
    made = []
    for name, frames, fn in clips:
        act = bpy.data.actions.new(name)
        act.use_fake_user = True
        arm_ob.animation_data.action = act
        last = {}
        for f in range(0, frames + 1, 2):
            pose, move = fn(f / frames)
            for b in pb:
                b.rotation_mode = "QUATERNION"
                m = rest[b.name]
                b.rotation_quaternion = (m.inverted() @ pose.get(b.name, Matrix.Identity(3)) @ m).to_quaternion()
                if f:                                       # the short way round between keys
                    q0 = last[b.name]
                    if q0.dot(b.rotation_quaternion) < 0:
                        b.rotation_quaternion.negate()
                last[b.name] = b.rotation_quaternion.copy()
                b.keyframe_insert("rotation_quaternion", frame=f)
            hips = pb["Hips"]
            hips.location = rest["Hips"].inverted() @ move
            hips.keyframe_insert("location", frame=f)
        tr = arm_ob.animation_data.nla_tracks.new()
        tr.name = name
        tr.strips.new(name, 0, act)
        tr.mute = True
        made.append(name)
    arm_ob.animation_data.action = None
    for b in pb:
        b.rotation_quaternion, b.location = Quaternion(), Vector()
    rep["clips"] = made


def budget_rig(obj, limit):
    """Collapse only body edges. Never silently drop the face to hit a target."""
    before = tri_count(obj.data)
    if before <= limit:
        return
    select_only(obj)
    z = verts_np(obj.data)[:,2]
    cutoff = z.max() - .23*np.ptp(z)
    protected = verts_np(obj.data)[z >= cutoff]
    group = obj.vertex_groups.new(name="MisaBudget")
    group.add(np.flatnonzero(z < cutoff).tolist(),1.,'REPLACE')
    mod = obj.modifiers.new("Misa body only","DECIMATE")
    bpy.ops.object.modifier_move_to_index(modifier=mod.name,index=0)
    mod.vertex_group = group.name
    mod.vertex_group_factor = 1000
    mod.ratio = max(.001,(limit-2)/before)
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.vertex_groups.remove(obj.vertex_groups["MisaBudget"])
    after = tri_count(obj.data)
    points = verts_np(obj.data)
    if not 0 < after <= limit or not set(map(tuple,protected)).issubset(map(tuple,points)):
        raise RuntimeError("Cannot preserve head within triangle budget")
    rep["rig_budget"] = dict(before=before, after=after, limit=limit, protected=len(protected))


def improve_motion(obj, arm, actions):
    """Test local skin corrections with the actual Blender deformation stack."""
    hotspots = set()
    current = scan_motion(obj, arm, actions, hotspots)
    rep["motion_before"] = current
    if not hotspots:
        return current
    p = verts_np(obj.data)
    _, weld = np.unique(p, axis=0, return_inverse=True)
    weld = weld.ravel()
    edges = weld[edges_np(obj.data)]
    groups = list(obj.vertex_groups)
    weights = np.zeros((len(p), len(groups)))
    for v in obj.data.vertices:
        for g in v.groups:
            weights[v.index,g.group] = g.weight
    def install(ids, w):
        for i in ids.tolist():
            for index in [g.group for g in obj.data.vertices[i].groups]:
                groups[index].remove([i])
            for k in np.flatnonzero(w[i]):
                groups[k].add([i],float(w[i,k]),'REPLACE')
        obj.data.update()
        bpy.context.view_layer.update()
    history = rep["weight_trials"] = []
    for _ in range(10):
        if not hotspots:
            break
        active = np.unique(weld[list(hotspots)])
        chosen = np.isin(edges,active).any(1)
        ids = np.flatnonzero(np.isin(weld,np.unique(edges[chosen])))
        if len(ids)>len(p)*.15:
            rep["warnings"].append("Skin correction exceeds local scope")
            break
        merged = np.zeros((int(weld.max())+1,len(groups)))
        np.add.at(merged,weld,weights)
        merged /= np.bincount(weld)[:,None]
        a,b = edges.T
        adj = np.zeros_like(merged)
        np.add.at(adj,a,merged[b])
        np.add.at(adj,b,merged[a])
        adj /= np.maximum(1,np.bincount(edges.ravel(),minlength=len(merged)))[:,None]
        accepted = False
        for strength in (.65,.3):
            trial = weights.copy()
            local = ((1-strength)*merged+strength*adj)[weld[ids]]
            np.put_along_axis(local,np.argsort(local,axis=1)[:,:-4],0.,axis=1)
            if np.any(local.sum(1)<1e-6):
                continue
            trial[ids] = local/local.sum(1,keepdims=True)
            install(ids,trial)
            next_hot = set()
            candidate = scan_motion(obj,arm,actions,next_hot)
            accepted = motion_better(current,candidate)
            history.append(dict(vertices=len(ids),strength=strength,accepted=accepted,
                                peaks={k:v["worst"] for k,v in candidate.items()}))
            if accepted:
                current,weights,hotspots = candidate,trial,next_hot
                break
            install(ids,weights)
        if not accepted:
            break
    return current


def motion_better(before, after):
    return bool(before and before.keys()==after.keys()
                and all(v["worst"]<=before[k]["worst"] and v["max_count"]<=before[k]["max_count"]
                        for k,v in after.items())
                and max(v["worst"] for v in after.values()) < max(v["worst"] for v in before.values()))


def scan_motion(obj, arm, actions, hotspots=None):
    """Measure evaluated edges against undeformed geometry. Restore the caller's action and time."""
    scene = bpy.context.scene
    anim = arm.animation_data
    saved = anim.action, anim.use_nla, scene.frame_current, scene.frame_subframe
    edges = edges_np(obj.data)
    base = verts_np(obj.data)

    def lengths(points):
        return np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)

    rest = lengths(base)
    if not len(rest) or not np.isfinite(rest).all() or np.median(rest) <= 0:
        raise ValueError("invalid bind mesh")
    ref = np.maximum(rest, np.median(rest))
    result = {}
    try:
        anim.use_nla = False
        for action in actions:
            anim.action = action
            start, end = map(float, action.frame_range)
            if end - start > 10000:
                raise ValueError("clip exceeds replay limit")
            times = {start, end, *range(math.ceil(start), math.floor(end) + 1)}
            # Blender 4.4+ stores action curves in channel bags.
            if getattr(action, "layers", None):
                curves = [fc for layer in action.layers for strip in layer.strips
                          for bag in strip.channelbags for fc in bag.fcurves]
            else:
                curves = action.fcurves
            times.update(float(k.co.x) for fc in curves for k in fc.keyframe_points if start <= k.co.x <= end)
            worst, counts, trace = -1, 0, []
            for t in sorted(times):
                scene.frame_set(math.floor(t), subframe=t - math.floor(t))
                mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
                if len(mesh.vertices) != len(base):
                    raise ValueError("vertex count changed during animation")
                ratio = lengths(verts_np(mesh)) / ref
                if not np.isfinite(ratio).all():
                    raise ValueError("nonfinite animated geometry")
                if hotspots is not None:
                    hotspots.update(edges[ratio>2.0].ravel().tolist())
                j = int(ratio.argmax())
                n = int((ratio > 2.5).sum())
                counts = max(counts, n)
                trace.append([float(t), round(float(ratio[j]), 5), n])
                if ratio[j] > worst:
                    worst, frame, edge = float(ratio[j]), float(t), j
            result[action.name] = dict(worst=round(worst, 4), frame=frame, edge=edges[edge].tolist(),
                                       bind_xyz=base[edges[edge]].mean(0).round(5).tolist(),
                                       stretched_edges=round(counts / len(edges), 7), max_count=counts,
                                       samples=len(trace), trace=trace)
    finally:
        anim.action, anim.use_nla = saved[:2]
        scene.frame_set(saved[2], subframe=saved[3])
    return result


def pose_stretch(obj, arm_ob):
    actions = [bpy.data.actions[name] for name in ("idle-loop", "walk-loop", "run-loop")]
    rep["stretch"] = improve_motion(obj, arm_ob, actions)
    for clip, row in rep["stretch"].items():
        if row["max_count"]:
            rep["warnings"].append(f"{clip}: inspect skin near frame {row['frame']:g}, peak stretch {row['worst']:.2f}x")


def rest_pose(arm_ob):
    arm_ob.animation_data.action = None
    for b in arm_ob.pose.bones:
        b.rotation_quaternion, b.location = Quaternion(), Vector()
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()


def do_export(obj, arm_ob):
    rest_pose(arm_ob)
    select_only(obj, arm_ob)
    for t in arm_ob.animation_data.nla_tracks:
        t.mute = False
    bpy.ops.export_scene.gltf(filepath=job["output"], export_format="GLB", export_yup=True, use_selection=True,
                              export_apply=False, export_animations=True, export_animation_mode="NLA_TRACKS",
                              export_skins=True, export_def_bones=False, export_tangents=False)
    for t in arm_ob.animation_data.nla_tracks:
        t.mute = True
    if not os.path.isfile(job["output"]) or os.path.getsize(job["output"]) < 100:
        raise RuntimeError("the exporter wrote no file")


def do_blend(arm_ob):
    rest_pose(arm_ob)
    with contextlib.suppress(RuntimeError):
        bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=job["blend"], compress=True)


def portrait_frame(neck, crown, height):
    """Rest-space framing shared by all angles, including margin for the collar and hairstyle."""
    span = min(0.42 * height, max(0.12 * height, crown - neck))
    return crown - 0.60 * span, 1.55 * span


def render_still(scene):
    try:
        bpy.ops.render.render(write_still=True)
    except RuntimeError as exc:
        if "denois" not in str(exc).lower() or not getattr(scene.cycles, "use_denoising", False):
            raise
        scene.cycles.use_denoising = False
        rep["preview_denoising"] = "unavailable"
        bpy.ops.render.render(write_still=True)


def do_render(obj, arm_ob):
    os.makedirs(job["previews_dir"], exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(job.get("samples", 16))
    scene.render.resolution_x = scene.render.resolution_y = int(job.get("preview_px", 512))
    scene.render.image_settings.file_format = "PNG"
    with contextlib.suppress(TypeError, AttributeError):
        scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("MisaWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value, bg.inputs[1].default_value = (0.42, 0.44, 0.47, 1), 0.8
    h = max(obj.dimensions)
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 2.5
    sun.rotation_euler = (math.radians(50), 0, math.radians(35))
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    for o in (sun, cam):
        scene.collection.objects.link(o)
    scene.camera = cam
    cam.data.lens = 60
    mid = Vector((0, 0, h * 0.5))
    files = []
    shots = [("rest", None, 0, (0, -1, 0.1)), ("walk", "walk-loop", 8, (0.9, -0.6, 0.15)),
                                 ("run", "run-loop", 5, (0.9, -0.6, 0.15)), ("idle", "idle-loop", 20, (0, -1, 0.1))]
    neck = arm_ob.data.bones.get("Neck")
    if neck:
        pivot = arm_ob.matrix_world @ neck.head_local
        crown = max((obj.matrix_world @ Vector(p)).z for p in obj.bound_box)
        z, width = portrait_frame(pivot.z, crown, obj.dimensions.z)
        head = Vector((pivot.x, pivot.y, z))
        shots.extend([("face", None, 0, (0, -1, 0)), ("temple_a", None, 0, (-1, -1, 0)),
                      ("temple_b", None, 0, (1, -1, 0)), ("hair", None, 0, (0, 1, 0))])
    for name, clip, frame, d in shots:
        rest_pose(arm_ob)
        if clip:
            arm_ob.animation_data.action = bpy.data.actions[clip]
            scene.frame_set(frame)
        v = Vector(d).normalized()
        portrait = clip is None and name != "rest"
        if portrait:
            cam.data.type = "ORTHO"
            sun.data.angle = math.radians(40)  # soft shadows across the eyes and hairline
            cam.data.ortho_scale = width
            cam.data.clip_start, cam.data.clip_end = h * 0.01, h * 6
        cam.location = (head if portrait else mid) + v * h * 2.25
        cam.rotation_euler = (-v).to_track_quat("-Z", "Y").to_euler()
        path = os.path.join(job["previews_dir"], f"{job['name']}_rig_{name}.png")
        scene.render.filepath = path
        render_still(scene)
        files.append(path)
    rest_pose(arm_ob)
    for o in (sun, cam):
        bpy.data.objects.remove(o, do_unlink=True)
    rep["previews"] = files


if job.get("worker"):
    quad_worker()
    sys.exit(0)
try:
    src = step("import", do_import)
    size = verts_np(src.data)
    height = float(np.ptp(size[:, 2]))
    tris = int(job.get("max_triangles") or 0) or tri_count(src.data)
    solid = step("solid", solid_copy, src, height)
    body = step("voxels", Body, solid)
    J, marks = step("joints", joints, solid, body, src)
    step("stand", stand_on_origin, src, solid, body, J, marks)
    marks["fingers"] = step("fingers", find_fingers, src, body, J, marks, needed=False) or {}
    if not job.get("joints_only"):
        obj = None
        if job.get("quads", True):
            obj = step("quads", make_quads, solid, src, height, tris, body, J, marks, needed=False)
        if obj is not None:
            obj, inner = obj
            step("textures", bake_textures, src, obj, height, inner)
            bpy.data.objects.remove(src, do_unlink=True)
        else:
            if job.get("quads", True):
                rep["warnings"].append("no clean quad mesh for this model; the original triangles are rigged instead"
                                       + (", and there the arms still stick to the body" if marks["cuts"] else ""))
            obj = src
            obj.name = obj.data.name = job["name"]
        step("rig_budget", budget_rig, obj, tris)
        arm = step("skeleton", make_armature, J)
        step("skin", skin, obj, arm, solid, body, marks, J)
        step("clips", make_clips, arm, J, marks)
        step("stretch", pose_stretch, obj, arm)
        rep["triangles"] = tri_count(obj.data)
        step("export", do_export, obj, arm)
        rep["exported"] = True
        save_report()                             # a crash while rendering must not lose the finished export
        if job.get("previews_dir"):
            step("render", do_render, obj, arm, needed=False)
        if job.get("blend"):
            step("save_blend", do_blend, arm, needed=False)
except Stop:
    pass
rep["ok"] = not rep["errors"]
rep["finished"] = True
save_report()
sys.exit(0 if rep["ok"] else 1)
'''

GODOT_CHECK_SCRIPT = r'''extends SceneTree
# Misa's Godot import check: loads the imported GLB the way a game would and reports what Godot sees.

func _walk(n: Node, xf: Transform3D, acc: Dictionary) -> void:
	var t := xf
	if n is Node3D:
		t = xf * (n as Node3D).transform
	if n is MeshInstance3D and (n as MeshInstance3D).mesh != null:
		var mi := n as MeshInstance3D
		var mesh := mi.mesh
		acc["meshes"] += 1
		for s in range(mesh.get_surface_count()):
			acc["surfaces"] += 1
			var arr := mesh.surface_get_arrays(s)
			var idx = arr[Mesh.ARRAY_INDEX]
			var vtx = arr[Mesh.ARRAY_VERTEX]
			acc["vertices"] += vtx.size()
			acc["triangles"] += (idx.size() if idx != null and idx.size() > 0 else vtx.size()) / 3
			if arr[Mesh.ARRAY_TEX_UV] == null or arr[Mesh.ARRAY_TEX_UV].size() == 0:
				acc["surfaces_without_uv"] += 1
			var mat = mi.get_active_material(s)
			if mat == null:
				acc["surfaces_without_material"] += 1
			elif mat is BaseMaterial3D:
				var bm := mat as BaseMaterial3D
				if bm.albedo_texture != null:
					acc["textures"]["albedo"] = true
				if bm.normal_enabled and bm.normal_texture != null:
					acc["textures"]["normal"] = true
				if bm.metallic_texture != null or bm.roughness_texture != null:
					acc["textures"]["orm"] = true
				if bm.ao_enabled and bm.ao_texture != null:
					acc["textures"]["ao"] = true
		var box: AABB = t * mesh.get_aabb()
		if acc["has_box"]:
			acc["box"] = (acc["box"] as AABB).merge(box)
		else:
			acc["box"] = box
			acc["has_box"] = true
	for ch in n.get_children():
		_walk(ch, t, acc)

func _skeleton(root: Node, out: Dictionary) -> void:
	var found := root.find_children("*", "Skeleton3D", true, false)
	if found.is_empty():
		return
	var sk := found[0] as Skeleton3D
	var profile := SkeletonProfileHumanoid.new()
	var missing := []
	for i in range(profile.bone_size):
		if profile.is_required(i) and sk.find_bone(profile.get_bone_name(i)) < 0:
			missing.append(String(profile.get_bone_name(i)))
	var skinned := 0
	for m in root.find_children("*", "MeshInstance3D", true, false):
		if (m as MeshInstance3D).skin != null:
			skinned += 1
	var clips := {}
	for p in root.find_children("*", "AnimationPlayer", true, false):
		for n in (p as AnimationPlayer).get_animation_list():
			var a := (p as AnimationPlayer).get_animation(n)
			var lost := 0
			for t in range(a.get_track_count()):
				var np := a.track_get_path(t)
				if np.get_subname_count() > 0 and sk.find_bone(np.get_subname(0)) < 0:
					lost += 1
			clips[String(n)] = {"seconds": a.length, "loops": a.loop_mode != Animation.LOOP_NONE,
				"tracks": a.get_track_count(), "lost_tracks": lost}
	out["skeleton"] = {"bones": sk.get_bone_count(), "missing": missing, "skinned_meshes": skinned, "clips": clips,
		"humanoid": sk.name == &"GeneralSkeleton"}

func _init() -> void:
	var path := "res://asset.glb"
	var out := {"ok": false, "godot": Engine.get_version_info()["string"]}
	var res = load(path)
	if res == null or not (res is PackedScene):
		out["error"] = "Godot could not load the imported GLB"
		print("MISA_CHECK " + JSON.stringify(out))
		quit(1)
		return
	var root: Node = (res as PackedScene).instantiate()
	var acc := {"meshes": 0, "surfaces": 0, "vertices": 0, "triangles": 0, "surfaces_without_uv": 0,
		"surfaces_without_material": 0, "textures": {}, "has_box": false, "box": AABB()}
	_walk(root, Transform3D.IDENTITY, acc)
	_skeleton(root, out)
	root.free()
	var box: AABB = acc["box"]
	out["meshes"] = acc["meshes"]
	out["surfaces"] = acc["surfaces"]
	out["vertices"] = acc["vertices"]
	out["triangles"] = acc["triangles"]
	out["surfaces_without_uv"] = acc["surfaces_without_uv"]
	out["surfaces_without_material"] = acc["surfaces_without_material"]
	out["textures"] = (acc["textures"] as Dictionary).keys()
	out["size_m"] = [box.size.x, box.size.y, box.size.z]
	out["min_y"] = box.position.y
	out["ok"] = acc["meshes"] > 0 and acc["triangles"] > 0
	print("MISA_CHECK " + JSON.stringify(out))
	quit(0 if out["ok"] else 1)
'''


def write_tool_script(name, text):
    p = os.path.join(PATHS.data, name)
    if read_small(p, None) != text:
        os.makedirs(PATHS.data, exist_ok=True)
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(p + ".tmp", p)
    return p


def kill_group(pid):
    """End a program Misa started in its own process group, together with the helpers it started."""
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGTERM) if IS_WIN else os.killpg(pid, signal.SIGKILL)


def run_tool(cmd, timeout):
    """subprocess.run for Blender and Godot. A timeout or a cancel also ends what they started (the rig step runs
    several Blenders side by side)."""
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         errors="replace", env=tool_env(), start_new_session=not IS_WIN)
    try:
        note_job(tool=p.pid)
        out, errs = p.communicate(timeout=timeout)
    except BaseException:
        kill_group(p.pid)
        p.communicate()
        raise
    finally:
        note_job(tool=None)
    return subprocess.CompletedProcess(cmd, p.returncode, out, errs)


def run_blender(exe, job, log_path, timeout=1800, script=None):
    """Run a Misa Blender script (the clean-up unless told otherwise) on a job; returns (report dict or None, short
    error text or '')."""
    script = write_tool_script(*(script or ("misa_blender.py", BLENDER_SCRIPT)))
    jobf = os.path.splitext(log_path)[0] + "-job.json"
    save_json(jobf, job)
    with contextlib.suppress(OSError):
        os.remove(job["report"])
    cmd = [exe, "--background", "--factory-startup", "--python", script, "--", jobf]
    try:
        r = run_tool(cmd, timeout)
        text = (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return None, f"Blender did not finish in {timeout // 60} min"
    except OSError as e:
        return None, f"Blender could not start ({e.strerror or e})"
    with contextlib.suppress(OSError):
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(text)
    rep = load_json(job["report"], None)
    last = [ln for ln in text.strip().splitlines() if ln.strip()]
    if not isinstance(rep, dict):
        return None, "Blender stopped without a report" + (f": {last[-1][:200]}" if last else "")
    if not rep.get("finished"):
        what = f"Blender stopped before it finished (exit code {r.returncode}" + (f": {last[-1][:160]}" if last else "") + ")"
        if not rep.get("exported"):
            return None, what
        rep.setdefault("warnings", []).append(what + "; the model was already exported, previews or the .blend may be missing")
    return rep, "; ".join(rep.get("errors") or [])


FINGER_BONES = tuple(s + f + b for s in ("Left", "Right") for f in ("Thumb", "Index", "Middle", "Ring", "Little")
                     for b in (("Metacarpal", "Proximal", "Distal") if f == "Thumb" else ("Proximal", "Intermediate", "Distal")))
HUMANOID_BONES = ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head") + tuple(
    s + b for s in ("Left", "Right") for b in ("Shoulder", "UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot", "Toes"))


def glb_bones(path):
    """The names in a GLB that are bones of Godot's humanoid, fingers included; just the 22 body bones if unreadable."""
    try:
        with open(path, "rb") as f:
            head = f.read(20)
            nodes = json.loads(f.read(struct.unpack("<I", head[12:16])[0]))["nodes"]
        names = {n.get("name") for n in nodes}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error):
        names = set()
    return HUMANOID_BONES + tuple(b for b in FINGER_BONES if b in names)


def godot_rig_import(res_path, names=HUMANOID_BONES):
    """The .import file for a rigged GLB: Godot's humanoid bone map plus the T-pose fix, so animations made for any
    humanoid (another Misa character, Mixamo, an animation library) fit. Godot adds every other option itself."""
    bones = ",".join(f'"bone_map/{b}":&"{b}"' for b in names)
    return ('[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[deps]\n\n'
            f'source_file="{res_path}"\n\n[params]\n\n_subresources={{\n"nodes": {{\n"PATH:Armature/Skeleton3D": {{\n'
            '"retarget/rest_fixer/fix_silhouette/enable": true,\n'
            '"retarget/bone_map": Object(BoneMap,"resource_local_to_scene":false,"resource_name":"",'
            '"profile":Object(SkeletonProfileHumanoid,"resource_local_to_scene":false,"resource_name":"","script":null)\n,'
            f'{bones},"script":null)\n}}\n}}\n}}\n')


def godot_check(exe, glb, timeout=600, rigged=False):
    """Import a GLB into a scratch Godot project (headless) and load it the way a game does. Returns a dict:
    ok, what Godot sees (meshes, triangles, size, textures), and Godot's own ERROR lines."""
    proj = PATHS.godot_check
    shutil.rmtree(proj, ignore_errors=True)
    os.makedirs(proj, exist_ok=True)
    with open(os.path.join(proj, "project.godot"), "w", encoding="utf-8") as f:
        f.write('; Misa import check (rebuilt for every check)\nconfig_version=5\n\n[application]\n'
                'config/name="Misa import check"\n')
    with open(os.path.join(proj, "misa_check.gd"), "w", encoding="utf-8") as f:
        f.write(GODOT_CHECK_SCRIPT)
    shutil.copy2(glb, os.path.join(proj, "asset.glb"))
    if rigged:
        with open(os.path.join(proj, "asset.glb.import"), "w", encoding="utf-8") as f:
            f.write(godot_rig_import("res://asset.glb", glb_bones(glb)))
    out = {"ok": False, "errors": []}
    logs, codes = [], []
    for step, args, t in (("import", ["--headless", "--path", proj, "--import"], timeout),
                          ("check", ["--headless", "--path", proj, "--script", "res://misa_check.gd"], 300)):
        try:
            r = run_tool([exe] + args, t)
        except subprocess.TimeoutExpired:
            out["errors"].append(f"Godot did not finish in {t} s")
            return out
        except OSError as e:
            out["errors"].append(f"Godot could not start ({e.strerror or e})")
            return out
        logs.append(re.sub(r"\x1b\[[0-9;]*m", "", (r.stdout or "") + (r.stderr or "")))
        codes.append((step, r.returncode))
    text = "\n".join(logs)
    out["errors"] = [ln.strip()[:240] for ln in text.splitlines() if re.match(r"\s*(ERROR|SCRIPT ERROR):", ln)][:20]
    out["exit_codes"] = {step: rc for step, rc in codes}
    for step, rc in codes:
        if rc != 0:         # a crash or a failed import that printed no ERROR line still fails the check
            out["errors"].append(f"Godot's {step} step ended with exit code {rc}")
    m = re.search(r"^MISA_CHECK (\{.*\})\s*$", text, re.M)
    if not m:
        out["errors"].append("Godot gave no result" + (f" (last line: {text.strip().splitlines()[-1][:160]})" if text.strip() else ""))
        return out
    try:
        res = json.loads(m.group(1))
    except ValueError:
        res = None
    if not isinstance(res, dict):
        out["errors"].append("Godot's result could not be read")
        return out
    out.update({k: v for k, v in res.items() if k not in ("errors", "exit_codes")})
    if res.get("error"):
        out["errors"].insert(0, str(res["error"])[:240])
    out["ok"] = res.get("ok") is True and not out["errors"]
    return out


def reference_views(adir, spec):
    """{view: picture} an asset was made from. Assets from before 0.1.8 recorded only the first picture."""
    ref = os.path.join(adir, "reference")
    views = spec.get("views")
    if not isinstance(views, dict):
        used = sorted(glob.glob(os.path.join(glob.escape(ref), "used-front-*")))
        views = {"front": used[0] if used else str(spec.get("reference") or "")}
        for v in MV_VIEWS[1:]:
            for p in sorted(glob.glob(os.path.join(glob.escape(ref), f"used-{v}-*")))[:1]:
                views[v] = p
    out = {v: os.path.join(ref, os.path.basename(str(p))) for v, p in views.items() if v in MV_VIEWS and p}
    return {v: p for v, p in out.items() if os.path.isfile(p)}


def stage_previews(adir, aid, rigged):
    names = ("rig_rest", "rig_idle", "rig_walk", "rig_run",
             "rig_face", "rig_temple_a", "rig_temple_b", "rig_hair") if rigged else ("front", "right", "back", "three_quarter")
    return [os.path.join(adir, "previews", f"{aid}_{name}.png") for name in names]


def blender_stage(exe, job, log, final, rigged=False, resume=False):
    """Cache only finished Blender work. File validation and Godot import always run downstream."""
    script = ("misa_rig.py", RIG_SCRIPT) if rigged else ("misa_blender.py", BLENDER_SCRIPT)
    adir = os.path.dirname(os.path.dirname(final))
    stamp = log + ".cache.json"
    previews = stage_previews(adir, job["name"], rigged)
    def hashes(paths):
        return {os.path.relpath(p, adir): file_sha256(p) for p in paths if os.path.isfile(p)}

    start = time.monotonic()
    signature = None
    try:
        stat = os.stat(exe)
        signature = {"schema": 1, "worker": hashlib.sha256(script[1].encode()).hexdigest(),
                     "tool": [os.path.realpath(exe), stat.st_size, stat.st_mtime_ns],
                     "job": job, "inputs": hashes([job["input"], *job.get("pictures", {}).values()])}
        if resume:
            cache = load_json(stamp, {})
            if (cache.get("signature") == signature and os.path.isfile(final) and os.path.isfile(job["blend"])
                    and cache.get("outputs") == hashes([final, job["blend"], job["report"], *previews])):
                rep = load_json(job["report"], {})
                if rep.get("finished") and not rep.get("errors"):
                    shutil.copyfile(final, job["output"])
                    info("Reusing verified " + ("rig" if rigged else "clean-up") + ". Checking the export again.")
                    return dict(rep, reused=True), ""
    except OSError as exc:
        dbg("stage fingerprint", exc)
        signature = None
    for p in [*previews, job["output"], stamp]:
        with contextlib.suppress(FileNotFoundError):
            os.remove(p)
    rep, why = run_blender(exe, job, log, script=script)
    if (signature and rep and rep.get("finished") and not why and not rep.get("errors")
            and os.path.isfile(job["output"]) and os.path.isfile(job["blend"])):
        try:
            outputs = hashes([job["blend"], job["report"], *previews])
            outputs[os.path.relpath(final, adir)] = file_sha256(job["output"])
            save_json(stamp, dict(signature=signature, outputs=outputs,
                                  seconds=round(time.monotonic()-start, 3), blender=rep.get("blender")))
        except OSError as exc:
            dbg("stage output hash", exc)
    return rep, why


def motion_review(stretch):
    """Surface local deformation even when too few edges stretch to fail the rig."""
    return [f"{clip} frame {row['frame']:g}: an edge stretches to {row['worst']:.2f}x its rest length"
            for clip, row in (stretch or {}).items()
            if isinstance(row, dict) and isinstance(row.get("frame"), (int, float))
            and isinstance(row.get("worst"), (int, float)) and row["worst"] >= 2.0]


UNKNOWN, SKIN, HAIR = 0, 1, 2
_CLASSES = {"Face": SKIN, "Neck": SKIN, "Front hair": HAIR, "Back hair": HAIR, "Ponytail": HAIR,
            "Left eyebrow": 4, "Right eyebrow": 4, "Left eye": 4, "Right eye": 4, "Lips": 4, "Clothing": 4}
_LANDMARKS = {"Crown", "Chin", "Nose tip", "Left pupil", "Right pupil", "Left inner eye", "Left outer eye",
              "Right inner eye", "Right outer eye", "Left mouth corner", "Right mouth corner", "Upper lip",
              "Lower lip", "Hairline", "Ponytail tie", "Left ear", "Right ear", "Neck centre"}


def _point(p):
    return isinstance(p, list) and len(p) == 2 and all(type(v) in (float, int) and 0 <= v <= 1 for v in p)


def _check_masks(masks):
    if not isinstance(masks, dict) or not masks.keys() <= _CLASSES.keys():
        raise ValueError("Invalid reference regions")
    for region, poly in masks.items():
        if not isinstance(poly, list) or not 3 <= len(poly) <= 2048 or not all(map(_point, poly)):
            raise ValueError("Expected 3–2048 normalized points for " + region)
        area = sum(a[0]*b[1] - a[1]*b[0] for a, b in zip(poly, poly[1:]+poly[:1]))
        if abs(area) <= 1e-12:
            raise ValueError("Empty polygon for " + region)


def _size(w, h):
    if type(w) is not int or type(h) is not int or min(w,h) < 1 or max(w,h) > 8192 or w*h > 24000000:
        raise ValueError("Invalid reference dimensions")


def validated_masks(profile, images):
    """Bind parsed profile annotations to the original PNG bytes before resizing or view conversion."""
    if (not isinstance(profile, dict) or type(profile.get("schema")) is not int or profile["schema"] != 1
            or profile.get("coordinates") != "normalized image xy, origin top left"
            or not isinstance(profile.get("identity"), str)
            or not re.fullmatch("[a-z][a-z0-9_]{0,47}", profile["identity"])
            or type(profile.get("total_height_m")) not in (float, int) or not .01 <= profile["total_height_m"] <= 1000):
        raise ValueError("Invalid reference profile")
    views = profile.get("views")
    if (not isinstance(views, dict) or not isinstance(images, dict) or views.keys() != images.keys()
            or "front" not in views or not views.keys() <= {"front", "left", "back", "right"}):
        raise ValueError("Reference view set changed")
    result, seen = {}, set()
    for name, view in views.items():
        data = images[name]
        if isinstance(data, (str, os.PathLike)):
            with open(data, "rb") as f:
                data = f.read((32 << 20) + 1)
        if (not isinstance(data, bytes) or not 24 <= len(data) <= 32 << 20
                or data[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"):
            raise ValueError("Expected original PNG for " + name)
        sha = hashlib.sha256(data).hexdigest()
        if not isinstance(view, dict) or view.get("sha256") != sha or sha in seen:
            raise ValueError("Changed or duplicate reference for " + name)
        seen.add(sha)
        w, h = struct.unpack(">II", data[16:24])
        _size(w, h)
        if min(w,h) < 64 or view.get("pixels") != [w,h]:
            raise ValueError("Reference dimensions changed for " + name)
        points = view.get("landmarks")
        if not isinstance(points, dict) or not points.keys() <= _LANDMARKS or not all(map(_point, points.values())):
            raise ValueError("Invalid landmarks for " + name)
        _check_masks(view.get("masks"))
        result[name] = view["masks"]
    return result


def head_regions(profile, images):
    masks = validated_masks(profile, images)
    chosen = {}
    for name, regions in masks.items():
        classes = {_CLASSES[k] for k in regions}
        if HAIR in classes:
            chosen[name] = regions
    if not chosen:
        raise ValueError("Mark a hair region in at least one view and save the profile.")
    return chosen


def read_character_profile(path, adir, spec):
    with open(os.path.expanduser(path), "rb") as f:
        data = f.read(2000001)
    if len(data) > 2000000:
        raise ValueError("Reference profile exceeds 2 MB")
    profile = json.loads(data)
    head_regions(profile, reference_views(adir, spec))
    # Store only the checked fields. Never reopen a path supplied by asset metadata.
    return {**{k: profile[k] for k in ("identity", "schema", "coordinates", "total_height_m")},
            "views": {k: {key: v[key] for key in ("sha256", "pixels", "masks", "landmarks")}
                      for k, v in profile["views"].items()}}


def resume_character(settings, hw, aid, height=None, profile=None):
    """Keep a recovery copy before refreshing the character. A failed retry cannot replace the last good rig."""
    if not valid_asset_id(aid):
        err("Expected a character asset ID.")
        return False
    adir = os.path.join(PATHS.assets, aid)
    spec = load_json(os.path.join(adir, "spec.json"), {})
    if spec.get("kind") != "character" or not os.path.isfile(os.path.join(adir, "raw", aid + "_raw.glb")):
        err("Resume needs a character with its original raw GLB.")
        return False
    if height is not None and setting_problem("size_m", height):
        err("Invalid character height.")
        return False
    if not all(tool_exe(settings, t) for t in ("blender", "godot")):
        err("Resume needs installed Blender and Godot. Use menu 6 to configure them.")
        return False
    if os.path.islink(adir) or any(os.path.islink(os.path.join(d, n))
                                   for d, dirs, files in os.walk(adir) for n in dirs + files):
        err("Resume requires a self-contained asset folder without symbolic links.")
        return False
    if profile == "off":
        spec.pop("reference_profile", None)
    elif profile is not None:
        try:
            spec["reference_profile"] = read_character_profile(profile, adir, spec)
        except (OSError, ValueError, RecursionError) as exc:
            err(f"Cannot apply reference profile: {exc}")
            return False
    history = os.path.join(PATHS.assets, ".history", aid)
    os.makedirs(history, exist_ok=True)
    backup = tempfile.mkdtemp(prefix="before-", dir=history)
    try:
        shutil.copytree(adir, backup, dirs_exist_ok=True)
    except OSError:
        shutil.rmtree(backup, ignore_errors=True)
        raise
    success = False
    unchanged = False
    try:
        if height is not None:
            spec.update(size_m=float(height), size_axis="height")
        if height is not None or profile is not None:
            if not save_json(os.path.join(adir, "spec.json"), spec):
                return False
        qa = finish_asset(settings, hw, aid, resume=True)
        if (not qa.get("godot", {}).get("ok") or qa_state(aid)[0] != "ok"
                or not qa.get("blender", {}).get("finished") or qa["blender"].get("errors")):
            return False
        rig = rig_asset(settings, hw, aid, resume=True)
        if not rig or not rig.get("godot", {}).get("ok") or rig.get("verdict") not in QA_PASSED or rig_state(aid)[0] != "ok":
            return False
        if height is not None:
            measured = (rig["export"].get("size_m") or [0, 0, 0])[1]
            if abs(measured - float(height)) > 0.02 * float(height):
                err(f"Rig height {measured:.3f} m misses the requested {height} m.")
                return False
        unchanged = profile is None and height is None and qa["blender"].get("reused") and rig["blender"].get("reused")
        success = True
        return True
    finally:
        if not success:
            failed = backup + ".failed"
            os.rename(adir, failed)
            try:
                os.rename(backup, adir)
            except OSError:
                os.rename(failed, adir)
                raise
            warn("Restored previous files. Failed run retained at " + failed)
        elif unchanged:
            shutil.rmtree(backup, ignore_errors=True)
        else:
            info("Previous files retained at " + backup)


def finish_asset(settings, hw, aid, quiet=False, resume=False):
    """Blender clean-up + previews + .blend, the game GLB, the Godot import check and qa.json for an asset whose
    raw GLB exists. Safe to run again (menu 6 -> Check an asset again)."""
    adir = os.path.join(PATHS.assets, aid)
    spec = load_json(os.path.join(adir, "spec.json"), {})
    raw = os.path.join(adir, "raw", f"{aid}_raw.glb")
    export = os.path.join(adir, "exports", f"{aid}.glb")
    qa = {"asset": aid, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "misa": MISA_VERSION, "fails": [], "warnings": []}
    qa["raw"] = glb_info(raw)
    if not qa["raw"]["ok"]:
        qa["fails"].append("the generated model is broken: " + "; ".join(qa["raw"]["problems"]))
    budget = int(spec.get("triangle_budget") or settings.get("faces_3d"))
    size_m = to_num(spec.get("size_m"), 1.0)
    exe = ensure_tool(settings, "blender", "to clean the model up, set its size and render previews")
    blend_ok = False
    if exe and qa["raw"]["ok"]:
        stage("clean_up", "Blender: clean-up, size and previews")
        info("Blender: clean-up, size, previews ...")
        job = {"input": raw, "output": export + ".tmp.glb", "blend": os.path.join(adir, "work", f"{aid}.blend"),
               "previews_dir": os.path.join(adir, "previews") if settings.get("previews_3d") else "",
               "report": os.path.join(adir, "work", "blender-report.json"), "name": aid, "size_m": size_m,
               "size_axis": spec.get("size_axis") or settings.get("size_axis_3d"), "max_triangles": budget, "preview_px": 1024, "samples": 24,
               "drop_floaters": True, "floater_ratio": to_num(spec.get("floater_ratio"), 0.005), "device": "auto"}
        if settings.get("match_picture_3d"):
            job["pictures"] = reference_views(adir, spec)
            used = (spec.get("generate") or {}).get("engine") or spec.get("engine")
            if used == "pixal3d_mv":          # made to fit these pictures from known cameras: their detail fits too
                job.update(rig_camera=True, character=spec.get("kind") == "character", paint_views=sorted(job["pictures"]))
        if "reference_profile" in spec:
            try:
                if not job.get("rig_camera") or spec.get("kind") != "character":
                    raise ValueError("Profile masks require Pixal3D multi-view character colour matching.")
                job["head_masks"] = head_regions(spec["reference_profile"], job["pictures"])
            except (ValueError, OSError) as exc:
                err(str(exc))
                qa["fails"].append(str(exc))
                return qa
        rep, why = blender_stage(exe, job, os.path.join(adir, "work", "blender.log"), export, resume=resume)
        qa["blender"] = rep or {"errors": [why]}
        if job.get("head_masks"):
            pictures = (rep or {}).get("pictures", {})
            if "temple_repaired" not in pictures or pictures.get("result") != "matched" or any(
                    not pictures.get("views", {}).get(k, {}).get("hair_samples") for k in job["head_masks"]):
                err("Blender could not align all marked head regions. Check the masks and view alignment.")
                qa["fails"].append("head masks not applied")
                return qa
        if rep and not rep.get("errors") and os.path.isfile(job["output"]) and os.path.getsize(job["output"]) > 100:
            os.replace(job["output"], export)
            blend_ok = True
            for w in rep.get("warnings") or []:
                qa["warnings"].append("Blender: " + w)
            if why:
                qa["warnings"].append("Blender: " + why)
        else:
            qa["warnings"].append(f"Blender clean-up failed ({why or 'no output'}); the export is the raw model "
                                  "(not scaled or checked). Details: " + rel_to_root(os.path.join(adir, "work", "blender.log")))
        with contextlib.suppress(OSError):
            os.remove(job["output"])
    elif not exe:
        qa["warnings"].append("no Blender: the export is the raw model, not scaled to size and without previews")
    if not blend_ok and qa["raw"]["ok"]:
        shutil.copy2(raw, export)
    qa["export"] = glb_info(export) if os.path.isfile(export) else {"ok": False, "problems": ["no export"]}
    ex = qa["export"]
    if os.path.isfile(export) and not ex["ok"]:
        qa["fails"].append("the exported GLB is broken: " + "; ".join(ex["problems"]))
    if ex.get("triangles") and budget and ex["triangles"] > budget * 1.10:
        qa["warnings"].append(f"{ex['triangles']:,} triangles, more than the budget of {budget:,}")
    tex_max = max([max(i.get("size") or [0]) for i in ex.get("images") or []] or [0])
    want_tex = int(spec.get("generate", {}).get("texture_size") or 0)
    if want_tex and tex_max > want_tex:
        qa["warnings"].append(f"textures are {tex_max} px, larger than the {want_tex} px asked for")
    if blend_ok and ex.get("size_m"):
        got = ex["size_m"][1] if (spec.get("size_axis") or settings.get("size_axis_3d")) == "height" else max(ex["size_m"])
        if size_m and abs(got - size_m) > size_m * 0.02:
            qa["warnings"].append(f"size {got:.3f} m instead of {size_m:g} m")
        if abs(ex.get("min_y", 0)) > 0.005:
            qa["warnings"].append("the base of the model is not at height 0")
    if spec.get("generate", {}).get("texture_size") and not ex.get("textured"):
        qa["warnings"].append("the model has no texture although one was asked for")
    gexe = ensure_tool(settings, "godot", "to check that the model imports into a Godot game")
    if gexe and os.path.isfile(export):
        stage("godot_check", "Godot: import check")
        info("Godot: import check ...")
        g = godot_check(gexe, export)
        qa["godot"] = g
        if not g.get("ok"):
            qa["fails"].append("Godot could not import the model: " + "; ".join(g.get("errors") or ["no result"]))
    else:
        qa["warnings"].append("not checked in Godot (no Godot program)")
    qa["previews"] = [rel_to_root(p) for p in stage_previews(adir, aid, False) if os.path.isfile(p)]
    qa["verdict"] = "fail" if qa["fails"] else ("pass" if not qa["warnings"] else "pass with notes")
    if os.path.isfile(export):
        qa["export_sha256"] = file_sha256(export)      # the QA verdict holds for this exact file only
    save_json(os.path.join(adir, "qa.json"), qa)
    if not quiet:
        print_asset_summary(aid, qa)
    return qa


def rig_paths(aid):
    adir = os.path.join(PATHS.assets, aid)
    return os.path.join(adir, "exports", f"{aid}_rigged.glb"), os.path.join(adir, "rig.json")


def rig_attachment_error(rep):
    """Arm cuts are made on the solid proxy. Falling back to the source discards them."""
    if rep.get("split") and not rep.get("quads") and rep.get("exported"):
        sides = ", ".join(str(side).lower() for side in rep["split"])
        return f"arm separation lost on triangle fallback ({sides}). Keep the preview for inspection and re-rig before use."
    return None


def rig_asset(settings, hw, aid, quiet=False, resume=False):
    """A finished character -> exports/<id>_rigged.glb: a clean quad mesh with its textures baked over, a skeleton with
    Godot's humanoid bone names, skin weights and idle/walk/run clips; checked in Godot. The verdict goes to rig.json.
    The plain model (exports/<id>.glb) is never touched. Returns the rig result, or None when it could not start."""
    adir = os.path.join(PATHS.assets, aid)
    src = os.path.join(adir, "exports", f"{aid}.glb")
    out, result = rig_paths(aid)
    state, _qa, why = qa_state(aid)
    if state != "ok":
        err(f"Not rigged: {aid} {why}. Check it again first (menu 6, or --recheck {aid}).")
        return None
    exe = ensure_tool(settings, "blender", "to rig the character")
    if not exe:
        err("Rigging needs Blender (menu 6 -> Install or update Blender and Godot).")
        return None
    spec = load_json(os.path.join(adir, "spec.json"), {})
    if spec.get("kind") == "object":
        warn(f"{aid} was made as an object. Rigging is for standing characters with two arms and two legs.")
    stage("rig", "Blender: quad mesh, skeleton and animations")
    info("Blender: quad mesh, skeleton, skin, idle/walk/run (two to four minutes) ...")
    rig = {"asset": aid, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "misa": MISA_VERSION, "fails": [], "warnings": [],
           "source_sha256": file_sha256(src)}
    work = os.path.join(adir, "work")
    os.makedirs(work, exist_ok=True)
    if not resume:
        for p in (out, result):
            with contextlib.suppress(FileNotFoundError):
                os.remove(p)
    job = {"input": src, "output": out + ".tmp.glb", "blend": os.path.join(work, f"{aid}_rigged.blend"),
           "previews_dir": os.path.join(adir, "previews") if settings.get("previews_3d") else "",
           "report": os.path.join(work, "rig-report.json"), "name": aid,
           "max_triangles": int(spec.get("triangle_budget") or settings.get("faces_3d"))}
    rep, why = blender_stage(exe, job, os.path.join(work, "rig.log"), out, rigged=True, resume=resume)
    rig["blender"] = rep or {"errors": [why]}
    if rep and not rep.get("errors") and os.path.isfile(job["output"]):
        os.replace(job["output"], out)
        rig["warnings"] += [str(w) for w in rep.get("warnings") or []]
        rig["warnings"].extend(motion_review(rep.get("stretch")))
        rig["export"] = glb_info(out)
        if not rig["export"]["ok"]:
            rig["fails"].append("the rigged GLB is broken: " + "; ".join(rig["export"]["problems"]))
        actual = rig["export"].get("triangles") or 0
        if actual > job["max_triangles"] > 0:
            rig["fails"].append(f"rigged export exceeds the {job['max_triangles']:,} triangle target by "
                                   f"{actual-job['max_triangles']:,}")
        rig["export_sha256"] = file_sha256(out)
    else:
        rig["fails"].append(f"rigging failed: {why or 'no output'} (details: {rel_to_root(os.path.join(work, 'rig.log'))})")
        with contextlib.suppress(OSError):
            os.remove(job["output"])
    if not rig["fails"]:
        gexe = ensure_tool(settings, "godot", "to check the rig the way a game loads it")
        if gexe:
            stage("rig_check", "Godot: rig check")
            info("Godot: rig check ...")
            g = rig["godot"] = godot_check(gexe, out, rigged=True)
            sk = g.get("skeleton") or {}
            clips = sk.get("clips") or {}
            if not g.get("ok"):
                rig["fails"].append("Godot could not import it: " + "; ".join(g.get("errors") or ["no result"]))
            elif not sk.get("skinned_meshes"):
                rig["fails"].append("Godot sees no skinned character")
            elif sk.get("missing"):
                rig["fails"].append("bones missing in Godot: " + ", ".join(sk["missing"]))
            elif not clips or any(k.get("lost_tracks") for k in clips.values()):
                rig["fails"].append("the animations do not reach the skeleton in Godot")
            elif not sk.get("humanoid"):
                rig["warnings"].append("Godot did not apply the humanoid bone map; sharing animations needs it set by hand")
        else:
            rig["warnings"].append("not checked in Godot (no Godot program)")
    attachment = rig_attachment_error(rep or {})
    if attachment:
        rig["fails"].append(attachment)
    rig["previews"] = [rel_to_root(p) for p in sorted(glob.glob(os.path.join(glob.escape(os.path.join(adir, "previews")), "*_rig_*.png")))]
    rig["verdict"] = "fail" if rig["fails"] else ("pass" if not rig["warnings"] else "pass with notes")
    save_json(result, rig)
    if not quiet:
        print_rig_summary(aid, rig)
    return rig


def print_rig_summary(aid, rig):
    rep = rig.get("blender") or {}
    q = rep.get("quads")
    clips = ((rig.get("godot") or {}).get("skeleton") or {}).get("clips") or {}
    hands = sum(b.endswith("ThumbDistal") for b in rep.get("bones") or [])
    line = (f"{(rep.get('skin') or {}).get('bones', 0)} bones{('', ' (fingers on one hand)', ' (with fingers)')[hands]}, "
            + (f"{q['faces']:,} quads ({q['triangles']:,} triangles in the game)" if q else f"{rep.get('triangles', 0):,} triangles, no quads")
            + (f", clips: {', '.join(clips)}" if clips else ""))
    print()
    (ok if rig["verdict"] != "fail" else err)(f"Rig {rig['verdict'].upper()} - {aid}" + (f": {line}" if rig["verdict"] != "fail" else ""))
    for f in rig["fails"]:
        err(f)
    for w in rig["warnings"]:
        warn(w[0].upper() + w[1:] if w else w)
    if rig["verdict"] == "fail":
        print("    The model without a skeleton is still there and unchanged.")
        return
    out, _ = rig_paths(aid)
    print(f"    Game file:  {rel_to_root(out)}")
    print(f"    Blender:    {rel_to_root(os.path.join(PATHS.assets, aid, 'work', aid + '_rigged.blend'))} (quads and skeleton, editable)")
    if rig.get("previews"):
        print(f"    Previews:   {rel_to_root(os.path.join(PATHS.assets, aid, 'previews'))}/{aid}_rig_*.png")


def rig_state(aid):
    """('none' | 'ok' | 'fail' | 'stale', reason) of an asset's rigged file. Fails closed, like qa_state: only the
    exact file that passed, made from the exact model that is there now, is ok."""
    out, result = rig_paths(aid)
    rig = load_json(result, None)
    if not isinstance(rig, dict):
        return ("stale", "its check result is missing") if os.path.isfile(out) else ("none", "it has no rig")
    attachment = rig_attachment_error(rig.get("blender") or {})
    if attachment:
        return "fail", attachment
    if rig.get("verdict") not in QA_PASSED:
        return "fail", "the rig failed" + (f": {str(rig['fails'][0])[:160]}" if rig.get("fails") else "")
    if not os.path.isfile(out) or file_sha256(out) != rig.get("export_sha256"):
        return "stale", "the rigged file changed after its check"
    src = os.path.join(PATHS.assets, aid, "exports", f"{aid}.glb")
    if not os.path.isfile(src) or file_sha256(src) != rig.get("source_sha256"):
        return "stale", "the model changed after it was rigged"
    return "ok", ""


def retry_benchmark_import(settings, aid, expected):
    """Repeat only a failed Godot check on the exact benchmark export."""
    base = os.path.join(PATHS.assets, aid)
    path = os.path.join(base, "qa.json")
    export = os.path.join(base, "exports", aid + ".glb")
    qa = load_json(path, {})
    failures = qa.get("fails")
    if (not aid.startswith("bench_") or qa.get("asset") != aid or qa.get("verdict") != "fail"
            or qa.get("blender", {}).get("finished") is not True
            or qa.get("godot", {}).get("ok") is not False
            or not isinstance(failures, list) or len(failures) != 1
            or not str(failures[0]).startswith("Godot could not import the model: ")
            or qa.get("export_sha256") != expected or file_sha256(export) != expected):
        return False
    exe = ensure_tool(settings, "godot", "to retry the benchmark import")
    if not exe:
        return False
    check = godot_check(exe, export)
    if check.get("ok") is not True or file_sha256(export) != expected or load_json(path, {}) != qa:
        return False
    qa.update(godot=check, fails=[], verdict="pass with notes" if qa.get("warnings") else "pass")
    return save_json(path, qa) and qa_state(aid)[0] == "ok"


def recheck_asset(settings, hw, aid):
    """Blender, Godot and QA again; a rig belongs to the exact model, so it is made again too."""
    had = rig_state(aid)[0] != "none"
    qa = finish_asset(settings, hw, aid)
    if had and not qa.get("fails") and qa_state(aid)[0] == "ok":
        rig_asset(settings, hw, aid)
    return qa


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


QA_PASSED = ("pass", "pass with notes")


def qa_state(aid):
    """Whether an asset's game file may go into a game: ('ok' | 'fail' | 'unchecked' | 'stale', qa dict, reason).
    Fails closed: no qa.json, an unknown verdict, or a game file that changed after the check all count as not ok."""
    if not valid_asset_id(aid):
        return "unchecked", {}, "it is not an asset name"
    adir = os.path.join(PATHS.assets, aid)
    qa = load_json(os.path.join(adir, "qa.json"), None)
    if not isinstance(qa, dict) or not qa.get("verdict"):
        return "unchecked", {}, "it has no QA result"
    verdict = str(qa.get("verdict")).lower()
    if verdict in ("fail", "failed"):
        return "fail", qa, "it failed QA" + (": " + str((qa.get("fails") or [qa.get("error") or ""])[0])[:160]
                                             if (qa.get("fails") or qa.get("error")) else "")
    if verdict not in QA_PASSED:
        return "unchecked", qa, f"its QA result is unknown ({verdict[:40]})"
    export = os.path.join(adir, "exports", f"{aid}.glb")
    want = qa.get("export_sha256")
    if not want:
        return "stale", qa, "its QA result is from before Misa 0.1.1 (no checksum of the game file)"
    if not os.path.isfile(export) or file_sha256(export) != want:
        return "stale", qa, "the game file changed after its QA check"
    return "ok", qa, ""


def print_asset_summary(aid, qa):
    ex = qa.get("export") or {}
    adir = os.path.join(PATHS.assets, aid)
    print()
    line = (f"{aid}: {ex.get('triangles', 0):,} triangles, {ex.get('materials', 0)} material(s)"
            + (f", textures {', '.join(str(max(i['size'])) for i in ex.get('images', []) if i.get('size'))} px" if ex.get("images") else "")
            + (f", {' x '.join(f'{v:.2f}' for v in ex['size_m'])} m (W x H x D)" if ex.get("size_m") else ""))
    (ok if qa["verdict"] != "fail" else err)(f"QA {qa['verdict'].upper()} - {line}")
    for f in qa["fails"]:
        err(f)
    for w in qa["warnings"]:
        warn(w)
    pics = (qa.get("blender") or {}).get("pictures") or {}
    if pics.get("result") == "matched":
        painted = [v for v, d in (pics.get("views") or {}).items() if d.get("painted")]
        ok("Colours matched to your picture" + ("s; detail painted on from: " + ", ".join(painted) if painted else "") + ".")
        if "temple_repaired" in pics:
            mode = "profile" if any("hair_samples" in d for d in pics["views"].values()) else "automatic"
            info(f"Temple colour correction ({mode}) adjusted {pics['temple_repaired']:,} texels above half strength.")
    elif pics.get("result"):
        info(f"Colours left as the 3D model made them: {pics['result']}.")
    g = qa.get("godot")
    if g and g.get("ok"):
        ok(f"Godot {g.get('godot', '')} imports it: {g.get('meshes')} mesh, {g.get('triangles'):,} triangles"
           + (f", maps: {', '.join(g.get('textures') or [])}" if g.get("textures") else ""))
    print(f"    Game file:  {rel_to_root(os.path.join(adir, 'exports', aid + '.glb'))}")
    if os.path.isfile(os.path.join(adir, "work", aid + ".blend")):
        print(f"    Blender:    {rel_to_root(os.path.join(adir, 'work', aid + '.blend'))}")
    if qa.get("previews"):
        print(f"    Previews:   {rel_to_root(os.path.join(adir, 'previews'))}/")
    print(f"    Report:     {rel_to_root(os.path.join(adir, 'qa.json'))}")


def godot_project_problem(path):
    if not path:
        return "no Godot project folder is set"
    p = os.path.expanduser(path)
    if not os.path.isfile(os.path.join(p, "project.godot")):
        return f"{p} has no project.godot (choose the folder that contains it)"
    return None


def send_to_godot(settings, aid, quiet=False):
    """Copy an asset's game GLB into the Godot project (settings: godot_project / godot_folder). Never overwrites a
    different file without asking. Returns the destination path or None."""
    if not valid_asset_id(aid):
        err(f"'{clean_text(str(aid))[:60]}' is not an asset name (see menu 6 or assets/).")
        return None
    project = RT.overrides.get("godot_project") or settings.get("godot_project")
    why = godot_project_problem(project)
    if why:
        err(f"Cannot send to Godot: {why}. Menu 6 -> Choose the Godot project folder (or --godot-project PATH).",
            code="no_project")
        return None
    src = os.path.join(PATHS.assets, aid, "exports", f"{aid}.glb")
    if not os.path.isfile(src):
        err(f"{aid} has no game file yet (assets/{aid}/exports/{aid}.glb).")
        return None
    state, _qa, why = qa_state(aid)
    if state != "ok":
        fix = ("menu 6 -> Check an asset again (or --recheck " + aid + ")") if state != "fail" else \
              "fix it (assets/" + aid + "/qa.json lists why) or make it again"
        if RT.noninteractive:
            err(f"Not sent: {aid} {why}. {fix[0].upper() + fix[1:]}.", code="not_sent")
            return None
        warn(f"{aid}: {why}. Usually: {fix}.")
        if not yes(f"Send {aid} to the Godot project anyway?", False):
            return None
    name, rs = aid, rig_state(aid)
    if rs[0] == "ok":                                   # a rigged character goes as the rigged file
        name, src = f"{aid}_rigged", rig_paths(aid)[0]
    elif rs[0] != "none":
        warn(f"{aid}: {rs[1]}; sending the model without a skeleton. To rig it again: --rig {aid} (or menu 6).")
    proj = os.path.abspath(os.path.expanduser(project))
    sub = (settings.get("godot_folder") or "assets/misa").strip("/\\")
    dest_dir = os.path.abspath(os.path.join(proj, sub))
    if os.path.commonpath([dest_dir, proj]) != proj:
        err("The Godot folder must be inside the project.")
        return None
    stage("send", "Copying the model into the Godot project")
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, f"{name}.glb")
    if os.path.isfile(dest):
        if filecmp.cmp(src, dest, shallow=False):
            ok(f"Already in the project: res://{sub}/{name}.glb")
            RT.sent = {"file": dest, "res_path": f"res://{sub}/{name}.glb"}
            return dest
        if not yes(f"res://{sub}/{name}.glb exists and is different. Replace it?", False):
            i = 2
            while os.path.exists(os.path.join(dest_dir, f"{name}_v{i}.glb")):
                i += 1
            dest = os.path.join(dest_dir, f"{name}_v{i}.glb")
    try:
        shutil.copy2(src, dest + ".tmp")
        os.replace(dest + ".tmp", dest)
    except BaseException:                               # cancelled or a full disk: nothing half-copied stays in the game
        with contextlib.suppress(OSError):
            os.remove(dest + ".tmp")
        raise
    rel = os.path.relpath(dest, proj).replace(os.sep, "/")
    if name != aid and not os.path.exists(dest + ".import"):     # never over import settings that are already there
        with open(dest + ".import", "w", encoding="utf-8") as f:
            f.write(godot_rig_import("res://" + rel, glb_bones(dest)))
    ok(f"Sent to Godot: res://{rel} (Godot imports it when the editor next has focus).")
    if name != aid:
        print("    Drag it into a scene; its AnimationPlayer has idle, walk and run.")
    RT.sent = {"file": dest, "res_path": "res://" + rel}
    return dest


def ask_picture(prompt="Picture (drag it into this window, or type its path)"):
    """A picture path from the person: quotes and file:// from drag-and-drop are removed."""
    v = ask(prompt, "").strip()
    if v.startswith("file://"):
        v = urllib.parse.unquote(v[7:])
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        v = v[1:-1]
    return os.path.expanduser(v.replace("\\ ", " ")) if v else ""


def offer_pixal3d(settings):
    """Once: Pixal3D makes the model's front match the picture (characters, faces). Asked, never assumed."""
    st = load_state()
    if RT.noninteractive or settings.get("engine_3d") != "auto" or engine_3d(settings) == "pixal3d" or st.get("pixal3d_offered"):
        return
    st["pixal3d_offered"] = time.strftime("%Y-%m-%d")
    save_state(st)
    info("New: Pixal3D builds on TRELLIS.2 but ties every pixel of the picture to the model, so the front matches the "
         "picture (faces, proportions). 6.2 GB more; the multi-view model (5.6 GB) also uses turnaround sheets.")
    if yes("Download the Pixal3D 3D set now (from Hugging Face, checked with SHA256)?", False):
        got = download_starter(next(x for x in STARTER if x["id"] == "pixal3d"))
        if yes("Also the multi-view model for turnaround sheets (5.6 GB)?", False):
            got = download_starter(next(x for x in STARTER if x["id"] == "pixal3d_mv")) and got
        if not got:                 # this offer comes only once, so say where to try again
            info("To finish it: menu 5 -> Download a starter model -> the same Pixal3D set. Finished files are kept.")
    else:
        info("Later: menu 5 -> Download a starter model -> Pixal3D 3D set.")


def run_character_review(aid, split=False):
    """Do not turn a missing optional analysis environment into a generation failure."""
    folder = os.path.join(PATHS.assets,aid)
    dest = os.path.join(folder,"review")
    script = os.path.join(PATHS.root,"tools","character_review.py")
    try:
        cmd = [engine_python() or sys.executable,script,folder,dest] + (["--split"] if split else [])
        result = subprocess.run(cmd,stdin=subprocess.DEVNULL,capture_output=True,timeout=300,text=True,errors="replace")
        if result.returncode:
            raise RuntimeError((result.stderr.strip().splitlines() or ["no result"])[-1][:240])
        data = load_json(os.path.join(dest,"report.json"),{})
        for key in ("face","hair"):
            if not data.get(key):
                raise RuntimeError("incomplete review")
            info(f"{key}: {data[key]['status']}")
        info("Review material: "+rel_to_root(dest))
        return data
    except (ValueError,KeyError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
        warn(f"Optional character review unavailable: {exc}. Needs NumPy and Pillow.")
        return {}


def character_result(aid, seed, needs_rig):
    row = dict(asset=aid,seed=seed,eligible=False)
    if not aid:
        return row
    folder = os.path.join(PATHS.assets,aid)
    spec = load_json(os.path.join(folder,"spec.json"),{})
    qa = load_json(os.path.join(folder,"qa.json"),{})
    rig = load_json(os.path.join(folder,"rig.json"),{})
    gen = spec.get("generate") or {}
    blend = rig.get("blender") or {}
    motion = blend.get("stretch") or {}
    peaks = [x.get("worst") for x in motion.values()]
    measured = ({"idle-loop","walk-loop","run-loop"}<=motion.keys() and
                all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in peaks))
    triangles = (rig if needs_rig else qa).get("export",{}).get("triangles")
    row.update(views=spec.get("view_sha256"),engine=spec.get("engine"),weights=gen.get("weights"),
               precision=gen.get("precision"),resolution=gen.get("res"),texture=gen.get("texture_size"),
               height=spec.get("size_m"),triangles=triangles,seconds=gen.get("seconds"),
               master=spec.get("master_sha256"),heat=blend.get("heat_share"),
               peak=max(peaks) if measured else None,notes=rig.get("warnings",[]))
    valid = (spec.get("seed")==seed and qa_state(aid)[0]=="ok" and qa.get("godot",{}).get("ok") is True
             and triangles and triangles<=spec.get("triangle_budget",0))
    if needs_rig:
        valid = (valid and measured and rig_state(aid)[0]=="ok" and rig.get("godot",{}).get("ok") is True)
    row["eligible"] = bool(valid)
    return row


def best_character(rows):
    candidates = [r for r in rows if r["eligible"]]
    if not candidates:
        return None
    keys = ("views","engine","weights","precision","resolution","texture","height")
    if any(not r.get(k) or r[k]!=candidates[0][k] for r in candidates for k in keys):
        return None
    return min(candidates,key=lambda r:(r["peak"] is None,r["peak"] or 0,
                                        len(r["notes"]),r["seed"]))["asset"]


def character_batch(settings, hw, picture, name, identity, seeds, split, master):
    """Sequential independent assets. Never replace one attempt with a later one."""
    records = []
    needs_rig = settings.get("rig_3d")=="auto"
    saved = RT.overrides
    try:
        RT.overrides = dict(saved, master_3d=master, identity_3d=identity)
        for seed in seeds:
            info(f"Character {len(records)+1}/{len(seeds)} — seed {seed}")
            aid = make_3d(settings,hw,picture,name=name,seed=seed)
            if aid and qa_state(aid)[0]=="ok":
                run_character_review(aid,split)
            row = character_result(aid,seed,needs_rig)
            if master and (not row.get("master") or
                           not os.path.isfile(os.path.join(PATHS.assets,aid,"raw",aid+"_master.glb")) or
                           file_sha256(os.path.join(PATHS.assets,aid,"raw",aid+"_master.glb"))!=row["master"]):
                row["eligible"] = False
            records.append(row)
    finally:
        RT.overrides = saved
    winner = best_character(records)
    report = dict(identity=identity,attempts=records,technical_pick=winner,visual_approval=False)
    for row in records:
        if row["asset"]:
            save_json(os.path.join(PATHS.assets,row["asset"],"comparison.json"),report)
            info(f"{row['asset']}: {row.get('triangles')} triangles, peak stretch {row.get('peak')}, eligible {row['eligible']}")
    if winner:
        ok("Technical pick: "+winner+". Review likeness and motion separately.")
    else:
        warn("No comparable verified pick. Outputs retained for review.")
    return winner


def new_character(settings, hw, create, *args, **kwargs):
    """Menu-only preset. Never persist this asset's height into settings or another job."""
    saved = RT.overrides
    default = saved.get("size_m", character_preset(settings).get("size_m", settings["size_m"]))
    identity = kwargs.get("identity")
    if identity:
        profile = os.path.join(PATHS.conf,"characters",asset_slug(identity)+".json")
        previous = load_json(profile,{})
        if previous.get("identity")==identity and not setting_problem("size_m",previous.get("height")):
            default = previous["height"]
            info(f"Remembered height for {identity}: {default} m")
    while True:
        height = ask("Character height in metres (including hair and shoes)", default)
        why = setting_problem("size_m", height)
        if not why:
            break
        warn(why)
    try:
        if identity:
            save_json(profile,dict(identity=identity,height=height))
        RT.overrides = dict(saved, kind_3d="character", size_axis_3d="height", size_m=height,master_3d=True)
        return create(settings, hw, *args, **kwargs)
    finally:
        RT.overrides = saved


def act_make3d(settings, hw):
    """Menu 1: picture -> game-ready 3D model."""
    print(c("  Create a character", "b") + c("  (one full figure on a plain background, including hair and feet)", "dim"))
    if not ensure_engine(settings, hw):
        return pause()
    _, miss = models_3d(settings)
    if miss and not RT.noninteractive:
        info("The 3D models are not all here yet (" + ", ".join(ROLE_LABEL_3D[r] for r in miss) + ").")
        if yes("Download the TRELLIS.2 3D set now (8.7 GB once, from Hugging Face, checked with SHA256)?", True):
            download_starter(next(x for x in STARTER if x["id"] == "trellis2"))
    if not ready_3d(settings):
        return pause()
    offer_pixal3d(settings)
    pic = ask_picture("Picture, turnaround sheet, <name>_front.png, or a folder/.zip of views (drag it in, or type its path)")
    if not pic:
        return
    if not os.path.exists(pic):
        err(f"Not found: {pic}")
        return pause()
    base = os.path.basename(os.path.abspath(pic))          # abspath: a dragged folder can end with "/"
    name = ask("Name for the asset (letters, numbers, _)",
               asset_slug(base if os.path.isdir(pic) else os.path.splitext(base)[0]))
    identity = ask("Character identity (reuse this name for other outfits)",name).strip() or name
    master = yes("Keep dense master before simplification (extra disk space)?",True)
    split = yes("Create a separate editable hair preview for inspection?",False)
    while True:
        raw = ask("Seeds, comma separated (one reconstruction per seed, Enter for one random seed)","")
        try:
            seeds = [int(n) for n in raw.split(",")] if raw else [random.randint(0,2**31-1)]
            if 1<=len(seeds)<=9 and len(set(seeds))==len(seeds) and all(0<=n<2**31 for n in seeds):
                break
        except ValueError:
            pass
        warn("Enter one to nine distinct seeds between 0 and 2147483647.")
    aid = new_character(settings,hw,character_batch,pic,name=name,identity=identity,seeds=seeds,split=split,master=master)
    if aid:
        qa = load_json(os.path.join(PATHS.assets, aid, "qa.json"), {})
        if isinstance(qa, dict) and qa.get("previews") and settings.get("open_images"):
            open_file(os.path.join(PATHS.root, qa["previews"][-1]))
        if not godot_project_problem(settings.get("godot_project")) and yes("Send it to your Godot project now?", True):
            send_to_godot(settings, aid)
    return pause() if aid else (pause() or False)


PROMPT3D_STYLE = ("{p}, single object, centered, whole object fully visible, plain light grey background, soft even studio "
                  "lighting, no cast shadow, three-quarter view, game asset")
PROMPT3D_NEG = "multiple objects, cropped, cut off, text, watermark, busy background, cast shadow, blurry"


def prompt_to_3d(settings, hw, prompt, count=4, seed=None, name=None):
    """Make reference pictures with the picture model, let the person pick one (the first when nobody is asked),
    then make the 3D asset from it."""
    mi, comps = prepare_model(settings, hw)
    if not mi:
        print("    Prompt to 3D needs a picture model as well (menu 5 -> Download a starter model).")
        return None
    info(f"Making {count} reference picture(s) with {mi['name']} ...")
    style = PROMPT3D_STYLE
    if RT.overrides.get("kind_3d") == "character":
        style = ("{p}, one full-body character, neutral front view, relaxed A pose, hands clear of torso, "
                 "hair and shoes entirely visible, plain light grey background, soft even light")
    files = generate_once(settings, hw, style.format(p=prompt), PROMPT3D_NEG, seed=seed, count=count, mi=mi, comps=comps)
    if not files:
        return None
    pick = 0
    if len(files) > 1 and not RT.noninteractive:
        for i, f in enumerate(files, 1):
            print(f"   {c(str(i).rjust(2) + '.-', 'cyn')} {rel_to_root(f)}")
        if settings.get("open_images"):
            for f in files:
                open_file(f)
        v = ask("Which picture becomes the 3D model (0 = none)", "1")
        if not is_uint(v) or int(v) == 0 or int(v) > len(files):
            return None
        pick = int(v) - 1
    return make_3d(settings, hw, files[pick], name=name or prompt, seed=seed,
                   source={"prompt": prompt, "picture_model": mi["name"], "picture": rel_to_root(files[pick])})


def act_pictures(settings, hw):
    """Menu 4: pictures (the reference pictures for 3D, or pictures on their own) and saved workflows."""
    while True:
        print(c("  Pictures", "b"))
        i = choose("What", ["Prompt to 3D (make reference pictures, pick one, make the 3D model)", "Make pictures",
                            "Run a saved workflow"])
        if i is None:
            return
        if i == 0:
            p = ask("Describe the character, clothing and hairstyle", "")
            if p:
                new_character(settings, hw, prompt_to_3d, p)
            pause()
        elif i == 1:
            act_generate(settings, hw)
        else:
            act_workflows(settings, hw)
        if RT.noninteractive:
            return


def pick_asset(label="Which asset"):
    items = list_assets()
    if not items:
        info("No assets yet: menu 1 makes the first one.")
        return None
    rows = [f"{a}  ({(q.get('verdict') or 'not checked')})" for a, q in items[:30]]
    i = choose(label, rows)
    return items[i][0] if i is not None else None


def act_godot(settings, hw):
    """Menu 6: Godot and Blender."""
    while True:
        print(c("  Godot and Blender", "b"))
        print(f"    Godot project: {settings.get('godot_project') or '(not set)'}   folder: res://{settings.get('godot_folder')}")
        print(f"    Blender: {tool_version(settings, 'blender') or 'not installed'}   Godot: {tool_version(settings, 'godot') or 'not installed'}")
        i = choose("What", ["Send an asset to the Godot project", "Choose the Godot project folder",
                            "Open the Godot project in Godot", "Check an asset again (Blender + Godot + QA)",
                            "Install or update Blender and Godot", "Go back to the previous Blender or Godot",
                            "Rig a character (quad mesh, skeleton, idle/walk/run)",
                            "Resume a character or change height (reuse verified stages)"])
        if i is None:
            return
        if i == 0:
            aid = pick_asset()
            if aid:
                send_to_godot(settings, aid)
        elif i == 1:
            v = ask_picture("Godot project folder (the one with project.godot)")
            if v:
                why = godot_project_problem(v)
                if why:
                    err(why)
                else:
                    settings["godot_project"] = os.path.abspath(v)
                    save_settings(settings)
                    ok(f"Godot project: {settings['godot_project']}")
        elif i == 2:
            why = godot_project_problem(settings.get("godot_project"))
            exe = None if why else ensure_tool(settings, "godot", "to open the project")
            if why:
                err(why)
            elif exe:
                subprocess.Popen([exe, "--editor", "--path", os.path.expanduser(settings.get("godot_project"))],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, env=tool_env())
                ok("Godot is opening.")
        elif i == 3:
            aid = pick_asset()
            if aid and os.path.isfile(os.path.join(PATHS.assets, aid, "raw", f"{aid}_raw.glb")):
                recheck_asset(settings, hw, aid)
            elif aid:
                err(f"{aid} has no raw model to work from.")
        elif i == 4:
            install_tool(settings, "blender")
            install_tool(settings, "godot")
        elif i == 5:
            rollback_tool(settings, "blender")
            rollback_tool(settings, "godot")
        elif i == 6:
            aid = pick_asset("Which character")
            if aid:
                rig_asset(settings, hw, aid)
        else:
            aid = pick_asset("Which character")
            if aid:
                height = ask("New total height in metres, or Enter to keep the current height", "")
                try:
                    resume_character(settings, hw, aid, height or None)
                except OSError as exc:
                    err(f"Could not resume {aid}: {exc}")
        pause()
        if RT.noninteractive:
            return


# --------------------------------------------------------------------------
# Menu actions: generate, GUI, server, workflows
# --------------------------------------------------------------------------
def choose(prompt, options, default=1):
    """Numbered list -> index (0-based) or None for 'back'."""
    for i, o in enumerate(options, 1):
        print(f"   {c(str(i) + '.-', 'cyn')} {o}")
    print(f"   {c('0.-', 'cyn')} Back")
    while True:
        v = ask(prompt, default)
        if v in ("0", "", "q") and not (v == "" and default):
            return None
        if is_uint(v) and 1 <= int(v) <= len(options):
            return int(v) - 1
        if RT.noninteractive:
            return None
        warn("Type one of the numbers.")


def act_generate(settings, hw):
    mi, comps = prepare_model(settings, hw)
    if not mi:
        if not settings.get("model") and list_models() and not RT.noninteractive:
            select_model(settings, hw)
            mi, comps = prepare_model(settings, hw)
        if not mi:
            return pause()
    plan = compute_plan(settings, hw, mi)
    print(c(f"  {mi['name']}", "b") + c(f"  ({family_spec(mi)['label']})", "dim"))
    for ln in plan_summary(plan, mi)[2:3]:
        print("  " + c(ln, "dim"))
    say_lossy_choices(plan)
    lm = lora_mismatch(settings)
    if lm:
        warn(lm)
    last = (load_state().get("last_prompt") or "").strip()
    print(c("  Type a prompt and press Enter. Empty line = back to the menu. Options at the end of the line:\n"
            "  --seed N  --count N  --neg \"text\"  --upscale (2x larger)  --init picture.png --denoise 0.6 (change a picture).\n"
            "  + = the last prompt again (new seed)", "dim"))
    if last:
        print(c(f"  last: {last[:100]}", "dim"))
    while True:
        line = ask("Prompt", "")
        if not line:
            return
        again = line.strip() == "+" or line.strip().startswith("+ ")
        if again:
            if not last:
                warn("There is no earlier prompt yet.")
                continue
            extra = line.strip()[1:]
            line = last + extra
        else:
            last = line.strip()
        prompt, opts = parse_prompt_options(line)
        if again and "--seed" not in extra:
            opts.pop("seed", None)              # "+" promises a new seed, even when the last line fixed one
        if not prompt:
            warn("The prompt is empty.")
            continue
        init = None
        if opts.get("init"):
            try:
                init = stage_init_image(opts["init"])
            except (ValueError, OSError) as e:
                err(str(e))
                continue
        files = generate_once(settings, hw, prompt, opts.get("neg", settings.get("negative")),
                              seed=opts.get("seed"), count=opts.get("count", 1), plan=None,
                              init=init, denoise=opts.get("denoise", 0.6), upscale=opts.get("upscale", False))
        if files:
            st = load_state()
            st["last_prompt"] = last[:4000]
            save_state(st)
        if files and settings.get("open_images"):
            open_file(files[-1])
        if RT.noninteractive:
            return


def stage_init_image(path):
    """Copy a start picture into inputs/ (ComfyUI only reads from there) and return the name ComfyUI knows it by."""
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        raise ValueError(f"start picture not found: {path}")
    if os.path.splitext(path)[1].lower() not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        raise ValueError("the start picture must be a .png, .jpg, .webp or .bmp file")
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:10]
    name = f"misa-init-{digest}{os.path.splitext(path)[1].lower()}"
    os.makedirs(PATHS.inputs, exist_ok=True)
    dest = os.path.join(PATHS.inputs, name)
    if not os.path.isfile(dest):
        shutil.copy2(path, dest)
    return name


def say_lossy_choices(plan):
    """The planner's choices that cost quality are always said out loud (never a silent downgrade)."""
    for n in plan.get("notes") or []:
        if "fp8" in n or n.startswith("picture size") or n.startswith("no graphics card found although"):
            print("  " + c("note: " + n, "yel"))


def parse_prompt_options(line):
    """'a cat --seed 5 --count 2 --neg "blurry"' -> ('a cat', {...}). Unknown --words stay in the prompt."""
    opts = {}
    try:
        toks = shlex.split(line)
    except ValueError:
        return line.strip(), opts
    rest, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t == "--upscale":
            opts["upscale"] = True
            i += 1
            continue
        if t in ("--seed", "--count", "--neg", "--init", "--denoise") and i + 1 < len(toks):
            v = toks[i + 1]
            if t in ("--neg", "--init"):
                opts[t[2:]] = v
            elif t == "--denoise":
                with contextlib.suppress(ValueError):
                    opts["denoise"] = min(1.0, max(0.05, float(v)))
            elif is_uint(v):
                opts[t[2:]] = max(1, min(int(v), 64)) if t == "--count" else int(v)
            i += 2
            continue
        rest.append(t)
        i += 1
    return " ".join(rest).strip(), opts


def act_gui(settings, hw):
    """ComfyUI's own web interface: start (or reuse) Misa's server, open the browser, keep it until Enter."""
    was = own_server_alive()
    port = ensure_server(settings, hw)
    if not port:
        return pause()
    url = server_url(settings, port)
    info(f"ComfyUI GUI: {url}")
    if settings.get("host") in ("0.0.0.0", "::"):
        warn("ComfyUI listens on every network address and has no password: anyone on your network can use it.")
    if not RT.noninteractive:
        with contextlib.suppress(webbrowser.Error):
            webbrowser.open(url)
        print(c("  Your models are in models/, pictures go to outputs/. Press Enter here when you are done.", "dim"))
        with contextlib.suppress(EOFError):
            input()
        keep = settings.get("keep_server")
        if keep == "stop" or (keep == "auto" and not was):
            stop_server(settings)
        else:
            info("ComfyUI keeps running in the background (menu 3 stops it).")


def act_server(settings, hw):
    st = server_status(settings)
    if st in ("ours", "starting"):
        port = active_port(settings)
        print(f"  Misa's ComfyUI is running at {server_url(settings, port)} (API: POST /prompt, GET /history/<id>).")
        i = choose("What now", ["Stop it", "Restart it", "Show the last lines of its log", "Open the GUI"])
        if i == 0:
            stop_server(settings)
        elif i == 1:
            stop_server(settings, quiet=True)
            ensure_server(settings, hw)
        elif i == 2:
            print(c(tail(PATHS.server_log, 30), "dim"))
        elif i == 3:
            with contextlib.suppress(webbrowser.Error):
                webbrowser.open(server_url(settings, port))
        return pause()
    if st == "foreign":
        warn(f"Another program (a ComfyUI you started yourself?) uses port {settings.get('port')}. Misa leaves it alone "
             "and would start its own on the next free port.")
    port = ensure_server(settings, hw)
    if port:
        RT.keep_server_on_exit = True
        st = load_state()
        if st.get("server"):
            st["server"]["keep"] = True
            save_state(st)
        print(f"  API: {server_url(settings, port)}  (it keeps running after Misa closes; choose 3 again to stop it)")
    pause()


def tail(path, n=20, max_bytes=262144):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - max_bytes))
            return clean_text("\n".join(f.read().decode("utf-8", "replace").splitlines()[-n:]))
    except OSError:
        return "(no log yet)"


def list_workflows():
    return sorted(glob.glob(os.path.join(PATHS.workflows, "*.json")))


def act_workflows(settings, hw):
    wfs = list_workflows()
    if not wfs:
        info("No workflows yet. In the ComfyUI GUI build one, then Workflow -> Export (API) and save the file in "
             f"{rel_to_root(PATHS.workflows)}/. Misa then fills in your prompt and seed and runs it here.")
        return pause()
    i = choose("Workflow", [os.path.basename(p) for p in wfs])
    if i is None:
        return
    try:
        graph = load_user_workflow(wfs[i])
    except ValueError as e:
        err(f"{os.path.basename(wfs[i])}: {e}.")
        return pause()
    while True:
        line = ask("Prompt (empty = keep the workflow's own text, 'q' = back)", "")
        if line == "q":
            return
        prompt, opts = parse_prompt_options(line) if line else (None, {})
        files = generate_once(settings, hw, prompt, opts.get("neg"), seed=opts.get("seed"),
                              count=opts.get("count", 1), graph=graph)
        if files and settings.get("open_images"):
            open_file(files[-1])
        if RT.noninteractive or not line:
            return pause()


# --------------------------------------------------------------------------
# Models: choose, check, download the usual files
# --------------------------------------------------------------------------
# Well-known files (Hugging Face, ungated). The SHA256 comes from Hugging Face's own file list at download time.
STARTER = [
    {"id": "trellis2", "label": "TRELLIS.2 3D set: picture to textured 3D model (8.7 GB, 12 GB+ card)", "min_vram": 0,
     "files": [("Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_int8_convrot.safetensors", "diffusion_models"),
               ("Comfy-Org/Pixal3D", "vae/trellis_2_shape_vae_bf16.safetensors", "vae"),
               ("Comfy-Org/Pixal3D", "vae/trellis_2_texture_vae_bf16.safetensors", "vae"),
               ("Comfy-Org/Pixal3D", "clip_vision/dino_v3_L_naf_fp32.safetensors", "clip_vision"),
               ("Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors", "background_removal")]},
    {"id": "pixal3d", "label": "Pixal3D 3D set: front matches the picture, best for characters (6.2 GB, adds to TRELLIS.2)",
     "min_vram": 0, "files": [("Comfy-Org/Pixal3D", "diffusion_models/pixal3d_int8_convrot.safetensors", "diffusion_models"),
                              ("Comfy-Org/MoGe", "geometry_estimation/moge_2_vitl_normal_fp16.safetensors", "geometry_estimation")]},
    {"id": "pixal3d_mv", "label": "Pixal3D multi-view: front/side/back pictures or a turnaround sheet together (5.6 GB)",
     "min_vram": 0, "files": [("Comfy-Org/Pixal3D", "diffusion_models/pixal3d_multiview_int8_convrot.safetensors", "diffusion_models")]},
    {"id": "trellis2_bf16", "label": "TRELLIS.2 full-precision weights (10.3 GB; for cards where the INT8 file fails)",
     "min_vram": 0, "files": [("Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_bf16.safetensors", "diffusion_models")]},
    {"id": "sd15", "label": "Stable Diffusion 1.5 (2 GB, any card with 4 GB+)", "min_vram": 3000,
     "files": [("Comfy-Org/stable-diffusion-v1-5-archive", "v1-5-pruned-emaonly-fp16.safetensors", "checkpoints")]},
    {"id": "sdxl", "label": "Stable Diffusion XL base (7 GB, 8 GB+ card)", "min_vram": 7000,
     "files": [("stabilityai/stable-diffusion-xl-base-1.0", "sd_xl_base_1.0.safetensors", "checkpoints")]},
    {"id": "zimage", "label": "Z-Image Turbo (20 GB with text encoder, fast, 12 GB+ card)", "min_vram": 11000,
     "files": [("Comfy-Org/z_image_turbo", "split_files/diffusion_models/z_image_turbo_bf16.safetensors", "diffusion_models"),
               ("Comfy-Org/z_image_turbo", "split_files/text_encoders/qwen_3_4b.safetensors", "text_encoders"),
               ("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", "vae")]},
    {"id": "flux2_klein", "label": "FLUX.2 [klein] 4B (16 GB with text encoder, 4 steps, 8 GB+ card)", "min_vram": 7500,
     "files": [("Comfy-Org/flux2-klein", "split_files/diffusion_models/flux-2-klein-4b.safetensors", "diffusion_models"),
               ("Comfy-Org/flux2-klein", "split_files/text_encoders/qwen_3_4b.safetensors", "text_encoders"),
               ("Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors", "vae")]},
    {"id": "flux_schnell", "label": "FLUX.1 schnell fp8 all-in-one (17 GB, 12 GB+ card)", "min_vram": 11000,
     "files": [("Comfy-Org/flux1-schnell", "flux1-schnell-fp8.safetensors", "checkpoints")]},
    {"id": "qwen_image", "label": "Qwen-Image fp8 (29 GB, 24 GB card)", "min_vram": 22000,
     "files": [("Comfy-Org/Qwen-Image_ComfyUI", "split_files/diffusion_models/qwen_image_fp8_e4m3fn.safetensors", "diffusion_models"),
               ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders"),
               ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "vae")]},
    {"id": "qwen_edit", "label": "Qwen-Image-Edit 2511 fp8 (29 GB with text encoder, picture editing, 24 GB card)",
     "min_vram": 22000,
     "files": [("Comfy-Org/Qwen-Image-Edit_ComfyUI", "split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors", "diffusion_models"),
               ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders"),
               ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "vae")]},
    {"id": "qwen_edit_lightning", "label": "Qwen-Image-Edit 2511 Lightning LoRA (4 steps instead of 40)", "min_vram": 0,
     "files": [("lightx2v/Qwen-Image-Edit-2511-Lightning", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", "loras")]},
    {"id": "qwen_edit_angles", "label": "Qwen-Image-Edit 2511 Multiple Angles LoRA (turn the camera around a subject)",
     "min_vram": 0,
     "files": [("fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA", "qwen-image-edit-2511-multiple-angles-lora.safetensors", "loras")]},
    {"id": "birefnet_v2", "label": "BiRefNet v2 background removal (needs ComfyUI 0.48+)", "min_vram": 0,
     "files": [("Comfy-Org/BiRefNet-v2", "background_removal/birefnet_v2_dis5k_bf16.safetensors", "background_removal")]},
    {"id": "upscaler", "label": "Real-ESRGAN x4 upscaler (64 MB, for --upscale: sharper 2x pictures)", "min_vram": 0,
     "files": [("Comfy-Org/Real-ESRGAN_repackaged", "RealESRGAN_x4plus.safetensors", "upscale_models")]},
    {"id": "flux_te", "label": "FLUX.1 text encoders + VAE (for a FLUX.1 diffusion model you already have)", "min_vram": 0,
     "files": [("comfyanonymous/flux_text_encoders", "clip_l.safetensors", "text_encoders"),
               ("comfyanonymous/flux_text_encoders", "t5xxl_fp8_e4m3fn.safetensors", "text_encoders"),
               ("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", "vae")]},
]


STARTER_NOT_A_MODEL = ("flux_te", "upscaler", "qwen_edit_lightning", "qwen_edit_angles", "birefnet_v2", "trellis2",
                       "trellis2_bf16", "pixal3d", "pixal3d_mv")   # helpers, not picture models


# The 3D files Misa's pipeline was verified with: (repo, path) -> (commit, sha256, bytes). Downloaded from that exact
# commit and checked against that checksum, whatever the repository's newest state is (a changed file is refused, so a
# new Misa version has to be tested with it first). Read from Hugging Face on 2026-12-19.
HF_PINNED = {
    ("Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_int8_convrot.safetensors"):
        ("430a9d09b2416687018c8fe8edced2ad4858a439", "d01952ad137213f6a868f86b6b877026276f84af5eec23069217475a0bad3a31", 5253048192),
    ("Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_bf16.safetensors"):
        ("430a9d09b2416687018c8fe8edced2ad4858a439", "bf8ebe29f2d73722ca8a17b7aa65ef07650eb26d04799ae600482058f96921b5", 10338297616),
    ("Comfy-Org/Pixal3D", "diffusion_models/pixal3d_int8_convrot.safetensors"):
        ("18e1dedea2294d98e81a74897e6e760fb268ac07", "4621eac3b715484f79303c7152af641fe0b2b14f4d0e3d394fd6922d00f955ec", 5584555824),
    ("Comfy-Org/Pixal3D", "diffusion_models/pixal3d_multiview_int8_convrot.safetensors"):
        ("18e1dedea2294d98e81a74897e6e760fb268ac07", "6b1eb3328930d921d3b57508d9c46cceec1c174dcedeebc14f176ab67d49f477", 5584555824),
    ("Comfy-Org/Pixal3D", "vae/trellis_2_shape_vae_bf16.safetensors"):
        ("18e1dedea2294d98e81a74897e6e760fb268ac07", "de0cb4949a76c59ee5c091a995a69bcc8c51d5aeda939f0c641a50d2a72341f4", 1095844024),
    ("Comfy-Org/Pixal3D", "vae/trellis_2_texture_vae_bf16.safetensors"):
        ("18e1dedea2294d98e81a74897e6e760fb268ac07", "714e5ebf094a610e12a8e3b5175c18a62f37f6ea4218acb6073644456b73ab0e", 948461364),
    ("Comfy-Org/Pixal3D", "clip_vision/dino_v3_L_naf_fp32.safetensors"):
        ("18e1dedea2294d98e81a74897e6e760fb268ac07", "4ad2ec4e0879a5b5b04cd97325cc37da954a7b6edca5170b86510f17f2b2290f", 1215214176),
    ("Comfy-Org/MoGe", "geometry_estimation/moge_2_vitl_normal_fp16.safetensors"):
        ("1484985258ba7ef45c314144fcf0e90924ffbf44", "cb1a692d03235671e959e81360d7b4d9f44aefadb1f852d6ca6aa17799d5e31f", 661859924),
    ("Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors"):
        ("884af709e9b795d89dafbf97f29c8d6a2386f5c6", "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154", 444473596),
}


def hf_revision(repo):
    """The commit a Hugging Face repository's main branch is at now, so its file list and download agree."""
    with http_open(f"https://huggingface.co/api/models/{repo}/revision/main", 30) as r:
        sha = (json.load(r) or {}).get("sha") or ""
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError(f"Hugging Face gave no commit for {repo}")
    return sha


def hf_file_info(repo, path, rev="main"):
    """(size, sha256) of a Hugging Face file from the repository's file list (at commit `rev`)."""
    folder = path.rsplit("/", 1)[0] if "/" in path else ""
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}" + (f"/{urllib.parse.quote(folder)}" if folder else "")
    with http_open(url, 30) as r:
        items = json.load(r)
    for it in items if isinstance(items, list) else []:
        if it.get("path") == path:
            lfs = it.get("lfs") or {}
            return int(lfs.get("size") or it.get("size") or 0), lfs.get("oid") or lfs.get("sha256")
    raise RuntimeError(f"{path} is not (or no longer) in {repo}")


def starter_size(pick):
    """(bytes still to download, False when a size is only the rough one from the label). The files with a fixed
    version have a known size; the others are looked up, and without a network the label's number is used."""
    total, exact, unknown = 0, True, False
    for repo, path, folder in pick.get("files", []):
        if os.path.isfile(os.path.join(PATHS.models, folder, os.path.basename(path))):
            continue
        size = HF_PINNED.get((repo, path), (None, None, 0))[2]
        if not size and not unknown:            # no second wait when the first look-up fails
            try:
                size = hf_file_info(repo, path)[0]
            except (RuntimeError, ValueError, *NET_ERRORS) as e:
                dbg(f"size of {path}", e)
                size = 0
        unknown |= not size
        total += size
    if unknown:
        m = re.search(r"\(([\d.]+) (GB|MB)", pick.get("label", ""))
        total, exact = max(total, int(float(m.group(1)) * (1e9 if m.group(2) == "GB" else 1e6)) if m else 0), False
    return total, exact


def download_model_file(repo, path, folder, quiet=False, progress=None, unattended=False):
    """quiet: nothing on the screen. unattended: shown as usual, but nothing is asked. A file without a published
    checksum is refused in both."""
    name = os.path.basename(path)
    dest = os.path.join(PATHS.models, folder, name)
    if os.path.isfile(dest):
        if not quiet:
            ok(f"{folder}/{name} is already there.")
        return dest
    pinned = HF_PINNED.get((repo, path))
    if pinned:
        rev, sha, size = pinned
    else:
        rev = hf_revision(repo)
        size, sha = hf_file_info(repo, path, rev)
    if not sha and (quiet or unattended):
        raise RuntimeError(f"{name} has no published checksum; download it from menu 5 to decide")
    if not quiet:
        info(f"Downloading {name} ({human_mb(size / 2**20)}) from Hugging Face ({repo}) ...")
    download(f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(path)}", dest,
             ("sha256:" + sha) if sha else None, limit=MAX_MODEL_DOWNLOAD, quiet=quiet, progress=progress)
    return dest


# LoRA metadata (kohya "ss_base_model_version", "modelspec.architecture") and key patterns -> the model family group
_LORA_GROUPS = {"sd15": "sd1", "sd2": "sd2", "sdxl": "sdxl", "sdxl_refiner": "sdxl", "sd3": "sd3", "flux_dev": "flux1",
                "flux_schnell": "flux1", "chroma": "flux1", "flux2": "flux2", "zimage": "zimage", "lumina2": "lumina2",
                "qwen_image": "qwen_image"}


def lora_group(path):
    """Which model family a LoRA was trained for ('sd1', 'sdxl', 'flux1', ...) or None when it cannot be told."""
    try:
        hdr = read_safetensors_header(path)
    except (OSError, ValueError):
        return None
    meta = hdr.get("__metadata__") if isinstance(hdr.get("__metadata__"), dict) else {}
    text = " ".join(str(meta.get(k, "")) for k in ("ss_base_model_version", "modelspec.architecture",
                                                   "ss_sd_model_name")).lower()
    for words, grp in ((("flux.2", "flux-2", "flux2"), "flux2"), (("flux", "chroma"), "flux1"), (("sdxl", "xl-v1", "xl_v1",
                        "pony", "illustrious"), "sdxl"), (("sd3", "stable-diffusion-3"), "sd3"),
                       (("sd_v2", "v2-", "stable-diffusion-v2"), "sd2"), (("sd_v1", "v1-", "stable-diffusion-v1"), "sd1"),
                       (("z-image", "z_image", "zimage"), "zimage"), (("qwen",), "qwen_image")):
        if any(w in text for w in words):
            return grp
    keys = [k for k in hdr if k != "__metadata__"]
    joined = " ".join(keys[:4000])
    if "lora_te2_" in joined:
        return "sdxl"
    if re.search(r"double_blocks|single_blocks|single_transformer_blocks", joined):
        return "flux"             # FLUX.1 or FLUX.2: the key names alone do not tell them apart
    if "joint_blocks" in joined:
        return "sd3"
    for k in keys:            # SD 1.x / 2.x / XL by the cross-attention width of a key projection's input
        if re.search(r"attn2[._]to_k.*lora[._](down|A)", k):
            shape = (hdr[k] or {}).get("shape") or [0, 0]
            return {768: "sd1", 1024: "sd2", 2048: "sdxl"}.get(shape[-1])
    return None


def lora_mismatches(settings, loras=None, mi=None):
    """A plain warning for each LoRA (the settings' one, or `loras` as for build_graph) made for another kind of
    model than the chosen one."""
    mi = mi or current_model_info(settings)
    if not mi or not mi.get("family"):
        return []
    want = _LORA_GROUPS.get(mi["family"])
    out = []
    for name, _st in lora_list(settings, loras):
        path = os.path.join(PATHS.models, "loras", name)
        grp = lora_group(path) if os.path.isfile(path) else None
        if grp == "flux" and want in ("flux1", "flux2"):
            continue
        if grp and want and grp != want:
            out.append(f"The LoRA {os.path.basename(name)} was made for {grp.upper().replace('SD1', 'SD 1.x')} models, but "
                       f"the model is {family_spec(mi)['label']}: it will do nothing or spoil the picture "
                       "(Manual Settings -> LoRA).")
    return out


def lora_mismatch(settings):
    """A plain warning when the chosen LoRA was made for another kind of model than the chosen model."""
    found = lora_mismatches(settings)
    return found[0] if found else None


def recommended_starter(hw):
    """The starter model that fits this PC best (quality per minute on this card)."""
    g = pick_gpu(hw) or {}
    vram = g.get("vram_mb") or 0
    want = "zimage" if vram >= 11000 else "flux2_klein" if vram >= 7500 else "sd15"
    return next(s for s in STARTER if s["id"] == want)


class BackgroundDownload:
    """A starter model downloading while the engine installs (no progress bar: the install owns the screen)."""
    def __init__(self, pick):
        self.pick, self.files, self.error, self.progress = pick, [], None, {}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            for repo, path, folder in self.pick["files"]:
                self.files.append(download_model_file(repo, path, folder, quiet=True, progress=self.progress))
        except (RuntimeError,) + NET_ERRORS as e:
            self.error = e

    def status(self):
        done = sum(d for d, _ in self.progress.values())
        total = sum(t for _, t in self.progress.values())
        return f"{human_mb(done / 2**20)}" + (f" of at least {human_mb(total / 2**20)}" if total else "")

    def wait(self):
        while self.thread.is_alive():
            print(f"\r  Model download: {self.status()} ...\033[K", end="", flush=True)
            self.thread.join(2)
        print("\r\033[K", end="")
        return self.files if not self.error else None


def download_starter(pick):
    """Download a starter's files into models/ (each checked with SHA256). Returns the paths, or None after a
    failure (said plainly; a second try continues where it stopped)."""
    got = []
    for repo, path, folder in pick["files"]:
        try:
            got.append(download_model_file(repo, path, folder))
        except (RuntimeError,) + NET_ERRORS as e:
            err(f"{os.path.basename(path)}: {e}")
            if getattr(e, "code", None) in (401, 403):
                info("This file needs a Hugging Face account: accept the model's licence on its page, make a "
                     "read token (huggingface.co -> Settings -> Access Tokens) and start Misa with HF_TOKEN=<token>.")
            return None
    return got


def act_models(settings, hw):
    gpu = pick_gpu(hw) or {}
    while True:
        print(c("  Models", "b") + c(f"  (folder: {rel_to_root(PATHS.models)}/)", "dim"))
        m3, miss3 = models_3d(settings)
        eng = engine_3d(settings, m3)
        print("   3D:      " + (f"{'Pixal3D' if eng == 'pixal3d' else 'TRELLIS.2'} ready ({m3[eng]['name']})" if not miss3 else
                                 "missing " + ", ".join(ROLE_LABEL_3D[r] for r in miss3) + " -> Download a starter model"))
        print(f"   picture: {model_display(settings)}")
        i = choose("Choose", ["Pick the model to use", "Check every model file (damaged, incomplete, what is missing)",
                              "Download a starter model", "Open the models folder"])
        if i is None:
            return
        if i == 0:
            select_model(settings, hw)
        elif i == 1:
            check_models(settings, hw)
            pause()
        elif i == 2:
            vram = gpu.get("vram_mb") or 0
            opts = [s for s in STARTER]
            labels = [s["label"] + ("" if vram >= s["min_vram"] or s["min_vram"] == 0 else c("  (likely too big for this card)", "yel"))
                      for s in opts]
            j = choose("Which", labels)
            if j is None:
                continue
            pick = opts[j]
            if not yes(f"Download {pick['label'].split(' (')[0]} from Hugging Face into models/?", True):
                continue
            got = download_starter(pick)
            if got:
                main = got[0]
                if pick["id"] == "birefnet_v2" and background_removal_problem():
                    warn("Downloaded, but " + background_removal_problem())
                if pick["id"] not in STARTER_NOT_A_MODEL and yes(f"Use {os.path.basename(main)} now?", True):
                    switch_model(settings, rel_to_root(main))
                    save_settings(settings)
            pause()
        elif i == 3:
            open_file(PATHS.models)
            print(f"  {PATHS.models}")
            pause()


def select_model(settings, hw):
    models = list_models()
    if not models:
        warn("No image models found. Put a .safetensors model into models/checkpoints/ (a full checkpoint) or "
             "models/diffusion_models/ (diffusion model only), or download one (menu 5).")
        return pause()
    labels = []
    for p in models:
        mi = model_info(p)
        fam = FAMILIES.get(mi.get("family") or "", {}).get("label") or FAMILY_GUI_ONLY.get(mi.get("family") or "", "?")
        why = model_problem(mi)
        labels.append(f"{comfy_folder(p)}/{comfy_name(p)}  " + c(f"{fam}, {human_mb(mi['size_mb'])}", "dim")
                      + (c("  GUI only" if "GUI" in (why or "") else "  problem", "yel") if why else ""))
    i = choose("Model", labels)
    if i is None:
        return
    changed = switch_model(settings, rel_to_root(models[i]))
    save_settings(settings)
    ok(f"Model: {os.path.basename(models[i])}")
    if changed:
        info("Settings of the previous model were kept for it; this model uses its own (" + ", ".join(changed) + ").")
    mi = model_info(models[i])
    why = model_problem(mi)
    if why:
        warn(why)
    else:
        _, missing = companions(mi, settings, hw)
        for r in missing:
            warn("It also needs " + role_help(r))


# The sets Misa's 3D step uses and the role each of their files fills, in the order of the set's "files" in STARTER
SETS_3D = (
    ("trellis2", "TRELLIS.2 3D set", ("trellis2", "shape_vae", "texture_vae", "dino", "bg_removal"), "needed for every 3D model"),
    ("pixal3d_mv", "Pixal3D multi-view", ("pixal3d_mv",), "optional: uses front/left/back/right pictures together"),
    ("pixal3d", "Pixal3D 3D set", ("pixal3d", "moge"), "optional: a single picture's front matches better"),
)


def check_sets_3d():
    """Say for each 3D set whether it is complete, and name every missing, unfinished or damaged file in it. A file
    counts as there when a readable file fills its role (another precision is fine). Returns the .part files named."""
    found, named = scan_3d(), set()
    for sid, label, roles, what in SETS_3D:
        files = next(s for s in STARTER if s["id"] == sid)["files"]
        gone, started = [], False
        for (repo, path, folder), role in zip(files, roles):
            dest = os.path.join(PATHS.models, folder, os.path.basename(path))
            part = dest + ".part"
            if os.path.isfile(part):
                named.add(part)
            if found.get(role):
                started = True
                continue
            size = human_mb(HF_PINNED[(repo, path)][2] / 2**20)
            if os.path.isfile(dest):          # a download never leaves this (it is checked first); a copy can
                started = True
                gone.append(f"damaged: {folder}/{os.path.basename(path)} (delete it, then download the set again)")
            elif os.path.isfile(part):
                started = True
                gone.append(f"unfinished: {folder}/{os.path.basename(path)} "
                            f"({human_mb(os.path.getsize(part) / 2**20)} of {size})")
            else:
                gone.append(f"missing: {folder}/{os.path.basename(path)} ({size})")
        if not gone:
            ok(f"{label}: complete ({len(files)} file{'s' if len(files) > 1 else ''}).")
        elif started or sid == "trellis2":
            warn(f"{label}: not complete ({what})")
            for g in gone:
                print(f"     - {g}")
            print(f"    Download a starter model -> {label} gets the rest: finished files are kept, unfinished ones continue.")
        else:
            info(f"{label}: not installed ({what}).")
    return named


def check_models(settings, hw):
    files = []
    for sub in MODEL_DIRS:
        files += _walk_models(sub)
    if not files:
        info("No finished model files in models/ yet.")
    bad = []
    for p in files:
        mi = model_info(p)
        label = f"{comfy_folder(p)}/{comfy_name(p)}"
        i3 = info_3d(p) if p.lower().endswith(".safetensors") and not mi.get("error") and not mi.get("family") else {}
        if i3.get("role"):
            extra = (", INT8" if i3.get("int8") else "") + (" - shape-only file, Misa needs the full model"
                                                            if i3["role"] in ("trellis2", "pixal3d", "pixal3d_mv") and not i3.get("texture") else "")
            ok(f"{label}: 3D - {ROLE_LABEL_3D[i3['role']]}, {human_mb(i3['mb'])}{extra}")
            continue
        if mi.get("error"):
            err(f"{label}: {mi['error']}")
            bad.append(p)
        elif mi.get("family"):
            why = model_problem(mi)
            fam = FAMILIES.get(mi["family"], {}).get("label") or FAMILY_GUI_ONLY.get(mi["family"], mi["family"])
            line = f"{label}: {fam}, {mi.get('dtype', '?')}, {human_mb(mi['size_mb'])}" + (" (guessed: old .ckpt format)" if mi.get("guessed") else "")
            if why:
                warn(line + f" - {why}")
            else:
                _, missing = companions(mi, settings, hw)
                (warn if missing else ok)(line + (" - needs " + ", ".join(missing) if missing else ""))
        elif mi.get("role"):
            ok(f"{label}: {mi['role']}")
        else:
            warn(f"{label}: unknown file")
    named = check_sets_3d()
    for p in sorted(glob.glob(os.path.join(glob.escape(PATHS.models), "**", "*.part"), recursive=True)):
        if p not in named:
            warn(f"unfinished download: {os.path.relpath(p, PATHS.models)} ({human_mb(os.path.getsize(p) / 2**20)} so far): "
                 "download the same model again to continue it, or Manual Settings -> Free disk space removes it")
    return bad


# --------------------------------------------------------------------------
# Custom nodes
# --------------------------------------------------------------------------
def list_nodes():
    on = sorted(d for d in os.listdir(PATHS.custom_nodes) if os.path.isdir(os.path.join(PATHS.custom_nodes, d))
                and not d.startswith((".", "__"))) if os.path.isdir(PATHS.custom_nodes) else []
    off = sorted(d for d in os.listdir(PATHS.nodes_off)) if os.path.isdir(PATHS.nodes_off) else []
    return on, off


def act_nodes(settings, hw):
    if not engine_installed():
        warn("ComfyUI is not installed yet (menu 7 or menu 1 installs it).")
        return pause()
    while True:
        on, off = list_nodes()
        print(c("  Custom nodes", "b") + c("  (extra node packs; each one is code that runs inside ComfyUI)", "dim"))
        for d in on:
            print("   " + c("on ", "grn") + d)
        for d in off:
            print("   " + c("off", "dim") + " " + d)
        if not settings.get("custom_nodes"):
            warn("Loading custom nodes is switched off in Manual Settings.")
        i = choose("Choose", ["Switch one off / on", "Install one from a git address", "Update all (git pull)",
                              "Install their Python packages again"])
        if i is None:
            return
        if i == 0:
            names = [("on", d) for d in on] + [("off", d) for d in off]
            if not names:
                continue
            j = choose("Which", [f"{s}  {d}" for s, d in names])
            if j is None:
                continue
            s, d = names[j]
            os.makedirs(PATHS.nodes_off, exist_ok=True)
            src, dst = ((os.path.join(PATHS.custom_nodes, d), os.path.join(PATHS.nodes_off, d)) if s == "on" else
                        (os.path.join(PATHS.nodes_off, d), os.path.join(PATHS.custom_nodes, d)))
            shutil.move(src, dst)
            ok(f"{d} is now {'off' if s == 'on' else 'on'} (takes effect when ComfyUI restarts).")
            if own_server_alive():
                stop_server(settings, quiet=True)
        elif i == 1:
            url = ask("git address (https://...)", "")
            if not url:
                continue
            if not re.fullmatch(r"https://[A-Za-z0-9.\-]+/[A-Za-z0-9._\-/]+?(\.git)?/?", url):
                err("Only plain https git addresses are accepted.")
                continue
            warn("A custom node is a program: it can read and change anything your user can. Install only what you trust.")
            if not yes(f"Install {url}?", False):
                continue
            name = url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git") if hasattr(str, "removesuffix") else \
                re.sub(r"\.git$", "", url.rstrip("/").rsplit("/", 1)[-1])
            dest = os.path.join(PATHS.custom_nodes, name)
            if os.path.exists(dest):
                err(f"{name} is already there.")
                continue
            rc, tail_ = run_logged(["git", "clone", "--depth", "1", url, dest], env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
                                   label="node clone")
            if rc != 0:
                err("git clone failed (check the address and the network):\n" + tail_[-400:])
                continue
            node_requirements(engine_python(), settings)
            ok(f"Installed {name}. ComfyUI loads it at its next start.")
            if own_server_alive():
                stop_server(settings, quiet=True)
        elif i == 2:
            update_nodes(settings)
        elif i == 3:
            node_requirements(engine_python(), settings)
        pause()


def update_nodes(settings):
    on, _ = list_nodes()
    for d in on:
        path = os.path.join(PATHS.custom_nodes, d)
        if os.path.isdir(os.path.join(path, ".git")):
            r = git_cmd("pull", "--ff-only", cwd=path, timeout=300)
            (ok if r.returncode == 0 else warn)(f"{d}: " + ((r.stdout.strip().splitlines() or ["?"])[-1] if r.returncode == 0
                                                         else (r.stderr.strip().splitlines() or ["update failed"])[-1])[:160])
    node_requirements(engine_python(), settings)


# --------------------------------------------------------------------------
# Updates: ComfyUI (tested, rolled back on failure) and Misa itself
# --------------------------------------------------------------------------
def current_comfy_tag():
    st = load_state().get("engine") or {}
    if os.path.isdir(os.path.join(PATHS.comfy, ".git")):
        r = git_cmd("describe", "--tags", "--exact-match", cwd=PATHS.comfy, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    return st.get("tag") or ("v" + comfy_version() if comfy_version() else None)


def engine_check(settings, hw, quick=False):
    """Real start test of the installed engine: PyTorch loads, ComfyUI answers, the needed nodes exist and (when
    a usable model is chosen and quick is False) one small picture comes out. Returns (passed, [lines])."""
    lines = []
    py = engine_python()
    probe = probe_torch(py, settings, hw) if py else {"error": "no engine Python"}
    if probe.get("error"):
        return False, [f"PyTorch does not start: {probe['error']}"]
    lines.append(f"PyTorch {probe.get('torch')} loads" + (f", sees {probe['devices'][0]['name']}" if probe.get("devices") else ", CPU only"))
    record_engine(settings, hw, py, probe=probe)
    mi = current_model_info(settings)
    plan = compute_plan(settings, hw, mi)
    port = ensure_server(settings, hw, plan, quiet=True)
    if not port:
        return False, lines + ["ComfyUI does not start: " + " - ".join(classify_failure(log_since_start())[1:])]
    lines.append(f"ComfyUI {comfy_version()} answers on port {port}")
    for node in ("KSampler", "CheckpointLoaderSimple", "UNETLoader", "VAEDecodeTiled", "SaveImage"):
        if not object_info(settings, node, port):
            return False, lines + [f"ComfyUI has no {node} node"]
    lines.append("core nodes present")
    if quick or not mi:
        return True, lines
    mi2, comps = prepare_model(settings, hw, mi, quiet=True)
    if not mi2:
        return True, lines + ["(no usable model chosen: picture test skipped)"]
    p = dict(plan, gen=dict(plan["gen"], steps=min(plan["gen"]["steps"], TUNE_STEPS), batch=1))
    t0 = time.time()
    try:
        pid = queue_prompt(settings, build_graph(mi2, p, "a lighthouse on a cliff at sunset, detailed", "", 42, settings,
                                                 comps, "misa-check/check"), port)
        files = output_files(wait_result(settings, pid, port, show=False, timeout=1800))
    except (ComfyError, RuntimeError) as e:
        return False, lines + [f"the test picture failed: {e}"]
    dt = time.time() - t0
    if not files:
        return False, lines + ["the test picture produced no file"]
    blank = image_is_blank(files[0])
    shutil.rmtree(os.path.join(PATHS.outputs, "misa-check"), ignore_errors=True)
    if blank:
        lines.append("warning: the test picture is blank (black or flat)")
    lines.append(f"test picture made in {dt:.1f} s ({p['gen']['width']}x{p['gen']['height']}, {p['gen']['steps']} steps)")
    return True, lines


def speed_check(settings, hw):
    """Seconds for the Tune benchmark picture now, compared with what Tune measured. Returns (ratio or None, text)."""
    mi = current_model_info(settings)
    base = perf_last(model_key((mi or {}).get("name")), "tune")
    if not mi or not base or not base.get("seconds"):
        return None, ""
    r = tune_measure(settings, hw, {}, label="speed check")
    if not r.get("ok"):
        return 0.0, "the benchmark picture failed: " + r.get("why", "?")
    ratio = base["seconds"] / r["seconds"] if r["seconds"] else 1.0
    return ratio, f"{r['seconds']:.1f} s now vs {base['seconds']:.1f} s when Tune measured ({ratio * 100:.0f}% speed)"


def update_engine(settings, hw, auto=False, torch_too=False):
    """Update ComfyUI to the newest release. Every update is tested for real; a failed test rolls ComfyUI and its
    Python packages back to exactly what ran before. Returns 'updated', 'current', 'rolled-back' or 'failed'."""
    if not engine_installed():
        return "installed" if install_engine(settings, hw) else "failed"
    try:
        new, new_sha = latest_comfy_release()
    except RuntimeError as e:
        err(str(e))
        return "failed"
    cur = current_comfy_tag()
    if cur == new and not torch_too:
        ok(f"ComfyUI {cur} is the newest release.")
        return "current"
    if auto:
        # automatic installs wait until a release is UPDATE_COOL_OFF_H old: broken releases usually get a quick fix
        # the age counts from when Misa first saw the release (a tag can point at an older commit)
        st = load_state()
        seen = st.setdefault("updates", {}).setdefault("seen", {})
        if new not in seen:
            seen[new] = time.time()
            save_state(st)
        age_h = (time.time() - float(seen.get(new) or time.time())) / 3600
        if age_h < UPDATE_COOL_OFF_H:
            info(f"ComfyUI {new} came out {age_h:.0f} h ago (as far as Misa knows); the automatic update waits "
                 f"{UPDATE_COOL_OFF_H} h (menu 7 installs it now).")
            return "waiting"
    py = engine_python()
    info(f"Updating ComfyUI {cur or '?'} -> {new} ...")
    os.makedirs(PATHS.data, exist_ok=True)
    freeze_f = os.path.join(PATHS.data, "pip-freeze-before-update.txt")
    with open(freeze_f, "w", encoding="utf-8") as f:
        f.write(pip_freeze(py, settings))
    was_running = own_server_alive()
    stop_server(settings, quiet=True)
    prev_commit = git_cmd("rev-parse", "HEAD", cwd=PATHS.comfy).stdout.strip() or None
    # written BEFORE anything changes: if the PC loses power halfway, the next start puts the old version back
    st = load_state()
    st.setdefault("updates", {})["pending"] = {"from_commit": prev_commit, "from": cur, "to": new, "freeze": freeze_f,
                                               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_state(st)
    try:
        checkout_comfy(new, new_sha)
        RT.engine_help = None
        if torch_too:
            install_torch(py, effective_backend(settings, hw), settings, hw)
        install_requirements(py, settings)
        node_requirements(py, settings)
        passed, lines = engine_check(settings, hw)
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        passed, lines = False, [str(e)]
    for ln in lines:
        (ok if passed else info)(ln)
    ratio, text = (None, "")
    if passed:
        ratio, text = speed_check(settings, hw)
        if text:
            (warn if ratio is not None and ratio < BUILD_CHECK_MIN_RATIO else ok)("Speed: " + text)
        if ratio is not None and ratio < BUILD_CHECK_MIN_RATIO:
            if auto or not yes("The new ComfyUI is clearly slower here. Keep it anyway?", False):
                passed = False
                lines.append("slower than before")
    st = load_state()
    log = st.setdefault("updates", {}).setdefault("log", [])
    if passed:
        st["updates"].pop("pending", None)
        log.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "from": cur, "to": new, "result": "ok", "speed": text,
                    "commit": new_sha})
        st["updates"]["log"] = log[-20:]
        save_state(st)
        record_engine(settings, hw, py, new)
        ok(f"ComfyUI {new} is installed and tested.")
        if not was_running:
            stop_server(settings, quiet=True)
        return "updated"
    err("The update did not pass its test: " + (lines[-1] if lines else "?"))
    rollback_engine(settings, prev_commit, freeze_f)
    st["updates"].pop("pending", None)
    log.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "from": cur, "to": new, "result": "rolled back",
                "why": (lines[-1] if lines else "?")[:200]})
    st["updates"]["log"] = log[-20:]
    st["updates"]["skip_tag"] = new          # do not offer the same broken release again automatically
    save_state(st)
    return "rolled-back"


UPDATE_COOL_OFF_H = 48


def finish_interrupted_update(settings):
    """A ComfyUI update that never finished (power loss, killed terminal): put back what ran before."""
    st = load_state()
    pend = (st.get("updates") or {}).get("pending")
    if not isinstance(pend, dict) or not engine_installed():
        return False
    warn(f"The ComfyUI update {pend.get('from') or '?'} -> {pend.get('to') or '?'} started {pend.get('time', '?')} "
         "did not finish. Putting the version that ran before back ...")
    # Misa holds the folder's lock, so the run that wrote the journal is gone: any git lock it left is stale
    clear_stale_git_lock(PATHS.comfy, age_s=0)
    if not rollback_engine(settings, pend.get("from_commit"), pend.get("freeze") or ""):
        err("The rollback did not finish; Misa tries again on the next start. If it keeps failing, Manual Settings "
            "-> Repair engine reinstalls ComfyUI (models and pictures are kept).")
        return False                                  # the journal stays, so nothing is forgotten
    st = load_state()
    st["updates"].pop("pending", None)
    st["updates"].setdefault("log", []).append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "from": pend.get("from"),
                                                "to": pend.get("to"), "result": "interrupted, rolled back"})
    save_state(st)
    return True


def rollback_engine(settings, prev_commit, freeze_f):
    """Put ComfyUI and its packages back. Returns False when ComfyUI's own files could not be put back."""
    stop_server(settings, quiet=True)
    done = True
    if prev_commit:
        r = git_cmd("checkout", "-q", "--force", prev_commit, cwd=PATHS.comfy)
        done = r.returncode == 0
        (ok if done else err)("ComfyUI is back to the version that ran before." if done
                              else "Could not go back: " + r.stderr.strip()[-200:])
    RT.engine_help = None
    if os.path.isfile(freeze_f) and os.path.getsize(freeze_f):
        info("Restoring the Python packages that ran before ...")
        rc, _ = pip_install(engine_python(), ["-r", freeze_f], settings, label="restore packages")
        (ok if rc == 0 else warn)("Packages restored." if rc == 0 else "Some packages could not be restored (see logs/install.log).")
    return done


def misa_git_ok():
    return os.path.isdir(os.path.join(PATHS.root, ".git")) and bool(shutil.which("git"))


GIT_CREDENTIALS = "git-credentials"   # in config/: a sign-in for a private origin, kept inside the Misa folder


def misa_git_auth():
    """Point Misa's own git at the sign-in file inside the Misa folder (never the user's ~/.git-credentials)."""
    store = os.path.join(PATHS.conf, GIT_CREDENTIALS)
    git_cmd("config", "credential.helper", "", cwd=PATHS.root)
    git_cmd("config", "--add", "credential.helper", f"store --file={store}", cwd=PATHS.root)


def misa_sign_in(url):
    """Ask once (menu only) for a GitHub user name and a read-only token, saved in config/git-credentials (600)."""
    if RT.noninteractive:
        return False
    host = urllib.parse.urlparse(url).hostname or "github.com"
    info(f"Misa's origin ({url}) needs a sign-in (a private repository). Use a GitHub token that can only READ this "
         "repository (github.com -> Settings -> Developer settings -> Fine-grained tokens -> Contents: read-only). "
         "It is saved in config/git-credentials inside this folder only.")
    user = ask("GitHub user name (Enter = skip)", "").strip()
    token = ask("Token", "").strip()
    if not user or not token:
        return False
    store = os.path.join(PATHS.conf, GIT_CREDENTIALS)
    os.makedirs(PATHS.conf, exist_ok=True)
    fd = os.open(store, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(f"https://{urllib.parse.quote(user, safe='')}:{urllib.parse.quote(token, safe='')}@{host}\n")
    return True


def adopt_misa_git(settings, timeout=60, interactive=True):
    """A Misa folder that came as a ZIP (no .git) becomes an updatable checkout: git init, the origin, a fetch, then
    HEAD is set to the published commit whose misa.py is exactly this misa.py (no file is changed). Anything that
    does not match a published version is left alone, and the new .git is removed again. Raises RuntimeError."""
    if not shutil.which("git"):
        raise RuntimeError("git is not installed, so Misa cannot update itself")
    url = (settings.get("misa_origin") or "").strip()
    if not url:
        raise RuntimeError("no Misa origin is set (Manual Settings -> Misa update source)")
    root, gitdir = PATHS.root, os.path.join(PATHS.root, ".git")
    say = info if interactive else dbg
    say("This Misa came as a ZIP: making it able to update itself (git, from " + url + ") ...")
    try:
        for args in (("init", "-q"), ("symbolic-ref", "HEAD", "refs/heads/main"), ("remote", "add", "origin", url),
                     ("config", "core.fileMode", "false"), ("config", "core.autocrlf", "false")):
            r = git_cmd(*args, cwd=root, timeout=30)
            if r.returncode != 0:
                raise RuntimeError("git " + args[0] + " failed: " + r.stderr.strip()[-160:])
        misa_git_auth()
        r = git_cmd("fetch", "--quiet", "origin", "main", cwd=root, timeout=timeout)
        if r.returncode != 0 and interactive and misa_sign_in(url):
            r = git_cmd("fetch", "--quiet", "origin", "main", cwd=root, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError("cannot reach Misa's origin: " + (r.stderr.strip().splitlines() or ["?"])[-1][:160]
                               + " (a private repository needs a sign-in: menu 7 -> Misa itself asks for one)")
        mine = git_cmd("hash-object", "misa.py", cwd=root, timeout=30).stdout.strip()
        commits = git_cmd("rev-list", "origin/main", cwd=root, timeout=60).stdout.split()
        match = next((cm for cm in commits if git_cmd("rev-parse", f"{cm}:misa.py", cwd=root, timeout=30).stdout.strip() == mine), None)
        if not match:
            raise RuntimeError("this misa.py is not one of the published versions (changed by hand?), so Misa leaves it alone")
        r = git_cmd("reset", "-q", match, cwd=root, timeout=120)        # moves HEAD and the index only, never the files
        if r.returncode != 0:
            raise RuntimeError("git reset failed: " + r.stderr.strip()[-160:])
        git_cmd("branch", "-q", "--set-upstream-to=origin/main", "main", cwd=root, timeout=30)
        (ok if interactive else dbg)(f"This Misa folder now updates itself (it matches version {match[:8]}).")
        return True
    except (RuntimeError, OSError, subprocess.SubprocessError):
        shutil.rmtree(gitdir, ignore_errors=True)
        raise


def misa_update_available(timeout=30, settings=None, interactive=True):
    """(behind_count, branch) when Misa's own git origin has newer commits, else (0, branch). A ZIP copy is made a
    checkout first (adopt_misa_git). Raises RuntimeError."""
    if not misa_git_ok():
        adopt_misa_git(settings or load_settings(), timeout=timeout, interactive=interactive)
    br = git_cmd("rev-parse", "--abbrev-ref", "HEAD", cwd=PATHS.root, timeout=10).stdout.strip() or "main"
    r = git_cmd("fetch", "--quiet", "origin", br, cwd=PATHS.root, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("cannot reach Misa's git origin: " + (r.stderr.strip().splitlines() or ["?"])[-1][:160])
    n = git_cmd("rev-list", "--count", f"HEAD..origin/{br}", cwd=PATHS.root, timeout=10).stdout.strip()
    return (int(n) if is_uint(n) else 0), br


def gate_candidate(path, tests_dir=None):
    """A new misa.py must compile, start (--version) and pass its own test suite before it replaces this one."""
    try:
        with open(path, encoding="utf-8") as f:
            compile(f.read(), path, "exec")
    except (OSError, SyntaxError, ValueError) as e:
        return False, f"does not compile: {e}"
    out = run_quiet([sys.executable, "-I", path, "--version"], timeout=60)
    if not out.startswith("Misa "):
        return False, "does not start: " + out.strip()[-200:]
    runner = os.path.join(tests_dir or "", "run_tests.py")
    if not tests_dir or not os.path.isfile(runner):     # no tests is not a pass: an update is only taken tested
        return False, "it has no test suite (tests/run_tests.py), so it cannot be checked before it replaces this one"
    r = subprocess.run([sys.executable, "-I", runner, path], capture_output=True, text=True, timeout=1800,
                       errors="replace", env=dict(os.environ, MISA_NO_DEBUG_LOG="1"))
    if r.returncode != 0:
        return False, "failed its tests:\n" + (r.stdout + r.stderr)[-800:]
    return True, out.strip()


LAUNCHER = "Misa.desktop"


def update_misa(settings):
    """Misa's own update from its git origin: test the new version first, keep the old one for rollback."""
    try:
        behind, br = misa_update_available(settings=settings)
    except RuntimeError as e:
        warn(str(e))
        return "failed"
    if not behind:
        ok(f"Misa {MISA_VERSION} is up to date.")
        return "current"
    clear_stale_git_lock(PATHS.root)
    dirty = git_cmd("status", "--porcelain", "--untracked-files=no", cwd=PATHS.root).stdout.strip().splitlines()
    # the desktop rewrites its launcher file (icon, "allow launching"): that is no reason to refuse an update
    own_launcher = any(ln.split(None, 1)[-1] == LAUNCHER for ln in dirty)
    dirty = "\n".join(ln for ln in dirty if ln.split(None, 1)[-1] != LAUNCHER)
    rolled_back = dirty.split() == ["M", "misa.py"] and _is_saved_version(os.path.join(PATHS.root, "misa.py"))
    if rolled_back:
        info("Misa runs a version restored with --rollback; it is replaced only by a NEWER version that passes its tests.")
        dirty = ""
    if dirty:
        warn("Misa's own files were changed by hand here, so Misa will not overwrite them:\n    " +
             dirty.replace("\n", "\n    ")[:600])
        return "failed"
    tmp = tempfile.mkdtemp(prefix="misa-cand-")
    try:
        r = subprocess.run(["git", "-c", f"safe.directory={os.path.abspath(PATHS.root)}", "archive", f"origin/{br}"],
                           cwd=PATHS.root, capture_output=True, timeout=120)
        if r.returncode != 0:
            err("could not read the new version")
            return "failed"
        tarp = os.path.join(tmp, "new.tar")
        with open(tarp, "wb") as f:
            f.write(r.stdout)
        safe_extract(tarp, os.path.join(tmp, "new"))
        cand = os.path.join(tmp, "new", "misa.py")
        info(f"Testing the new Misa ({behind} change(s)) before switching ...")
        good, why = gate_candidate(cand, os.path.join(tmp, "new", "tests"))
        if not good:
            err("The new Misa was NOT installed: it " + why)
            return "failed"
        snapshot_self()
        live = os.path.join(PATHS.root, "misa.py")
        keep = None
        if rolled_back:            # only now, with a tested newer version in hand, give up the restored copy
            with open(live, "rb") as f:
                keep = f.read()
            git_cmd("checkout", "--", "misa.py", cwd=PATHS.root)
        launcher, mine = os.path.join(PATHS.root, LAUNCHER), None
        if own_launcher and git_cmd("diff", "--quiet", "HEAD", f"origin/{br}", "--", LAUNCHER, cwd=PATHS.root).returncode:
            if os.path.isfile(launcher):               # the new version brings a new launcher: keep a copy of this one
                mine = os.path.join(PATHS.versions, f"{LAUNCHER}-{_stamp()}")
                shutil.copy2(launcher, mine)
            git_cmd("checkout", "HEAD", "--", LAUNCHER, cwd=PATHS.root)
        r = git_cmd("merge", "--ff-only", f"origin/{br}", cwd=PATHS.root, timeout=120)
        if r.returncode != 0:
            if keep is not None:   # never leave the bad version in place because the merge failed
                with open(live + ".tmp", "wb") as f:
                    f.write(keep)
                os.replace(live + ".tmp", live)
            if mine:
                shutil.copy2(mine, launcher)
            err("git could not update the files: " + r.stderr.strip()[-200:] + " (Misa was not changed).")
            return "failed"
        with contextlib.suppress(OSError):
            os.remove(os.path.join(PATHS.versions, "restored.txt"))
        ok(f"Misa updated to {why.split()[-1]}. It starts with the new version next time "
           "(./misa.sh --rollback brings the old one back).")
        return "updated"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def clear_stale_git_lock(repo, age_s=600):
    """A power cut during a git command leaves .git/index.lock behind and every later git command then fails. A lock
    older than age_s with no git running is a leftover: remove it (git itself says to do this by hand)."""
    lock = os.path.join(repo, ".git", "index.lock")
    try:
        old = time.time() - os.path.getmtime(lock) > age_s
    except OSError:
        return False
    if not old or any(os.path.basename(p_) == "git" for p_ in _running_programs()):
        return False
    with contextlib.suppress(OSError):
        os.remove(lock)
        info("Removed a leftover git lock (from an update that was cut off).")
        return True
    return False


def _running_programs():
    """Names of the programs running now (Linux /proc; empty elsewhere, which only makes the lock check stricter)."""
    out = []
    for d in glob.glob("/proc/[0-9]*/comm"):
        with contextlib.suppress(OSError):
            out.append(read_small(d).strip())
    return out or (["git"] if not os.path.isdir("/proc") else [])


def _is_saved_version(path):
    """True when this file was put back by a rollback: versions/restored.txt names the version that was restored
    (written by --rollback) and the file is byte-for-byte that version. A hand-edited file never matches."""
    name = read_small(os.path.join(PATHS.versions, "restored.txt")).strip()
    saved = os.path.join(PATHS.versions, os.path.basename(name)) if name else ""
    return bool(saved) and os.path.isfile(saved) and filecmp_same(saved, path)


def _stamp():
    return time.strftime("%Y%m%d-%H%M%S")


def _file_version(path):
    m = re.search(r'^MISA_VERSION\s*=\s*"([^"]+)"', read_small(path)[:200000], re.M)
    return m.group(1) if m else "?"


def list_versions():
    def key(p):
        m = re.search(r"(\d{8}-\d{6})\.py$", p)
        return (m.group(1) if m else "", p)
    return sorted(glob.glob(os.path.join(PATHS.versions, "misa-*.py")), key=key, reverse=True)


def snapshot_self():
    os.makedirs(PATHS.versions, exist_ok=True)
    live = os.path.join(PATHS.root, "misa.py")
    dst = os.path.join(PATHS.versions, f"misa-{_file_version(live)}-{_stamp()}.py")
    shutil.copy2(live, dst + ".tmp")
    os.replace(dst + ".tmp", dst)
    for old in list_versions()[KEEP_VERSIONS:]:
        with contextlib.suppress(OSError):
            os.remove(old)
    return dst


def ensure_baseline_snapshot():
    with contextlib.suppress(OSError):
        if not list_versions():
            snapshot_self()


def restore_version(path):
    live = os.path.join(PATHS.root, "misa.py")
    try:
        with open(path, encoding="utf-8") as f:
            compile(f.read(), path, "exec")
    except (OSError, SyntaxError, ValueError):
        raise RuntimeError(f"{os.path.basename(path)} is damaged; not restoring it.") from None
    os.makedirs(PATHS.versions, exist_ok=True)
    shutil.copy2(live, os.path.join(PATHS.versions, f"failed-{_stamp()}.py"))
    shutil.copy2(path, live + ".tmp")
    os.replace(live + ".tmp", live)
    with open(os.path.join(PATHS.versions, "restored.txt"), "w", encoding="utf-8") as f:
        f.write(os.path.basename(path) + "\n")       # misa.sh --rollback writes the same marker


def act_rollback_misa(settings=None, hw=None, pick=None):
    live = os.path.join(PATHS.root, "misa.py")
    vs = [v for v in list_versions() if not filecmp_same(v, live)]
    if not vs:
        info("No earlier version of Misa is saved.")
        return pause()
    if pick is None:
        i = choose("Restore which", [f"{_file_version(v)}  ({os.path.basename(v)})" for v in vs])
        if i is None:
            return
    else:
        i = pick - 1
        if not 0 <= i < len(vs):
            err(f"No saved version number {pick}.")
            return
    try:
        restore_version(vs[i])
        ok(f"Restored Misa {_file_version(vs[i])}. Start Misa again to use it.")
    except (RuntimeError, OSError) as e:
        err(str(e))
    pause()


def filecmp_same(a, b):
    import filecmp
    try:
        return filecmp.cmp(a, b, shallow=False)
    except OSError:
        return False


def act_update(settings, hw):
    i = 0 if RT.noninteractive else choose("Update what", [
        "ComfyUI (newest release, tested, rolled back if it fails)",
        "ComfyUI and PyTorch (bigger download)",
        "Custom nodes (git pull each)",
        "Misa itself (from its git origin)",
        "Everything above"])
    if i is None:
        return
    res = None
    if i in (0, 1, 4):
        res = update_engine(settings, hw, torch_too=i in (1, 4))
    if i in (2, 4):
        update_nodes(settings)
    if i in (3, 4):
        own = update_misa(settings)                # always: Misa's own update may be the fix
        res = res if res in ("failed", "rolled-back") else own
    st = load_state()
    st.setdefault("updates", {})["checked"] = time.time()
    save_state(st)
    RT.update_note = ""
    pause()
    return res


def check_updates_background(settings):
    """At most once a day: look for a new ComfyUI release and a newer Misa (quietly, in the background)."""
    st = load_state()
    upd = st.get("updates") or {}
    if RT.read_only or settings.get("auto_update") == "off" and settings.get("misa_update") == "off":
        return None
    if time.time() - float(upd.get("checked") or 0) < UPDATE_CHECK_EVERY_S:
        if upd.get("note"):
            RT.update_note = upd["note"]
        return None
    result = {}

    def work():
        notes = []
        if settings.get("auto_update") != "off" and engine_installed():
            with contextlib.suppress(RuntimeError, OSError, subprocess.SubprocessError):
                new, cur = latest_comfy_tag(), current_comfy_tag()
                if cur and new != cur and _semver(new) and _semver(cur) and _semver(new) > _semver(cur) \
                        and new != upd.get("skip_tag"):
                    notes.append(f"ComfyUI {new}")
                    result["comfy"] = new
        if settings.get("misa_update") != "off" and shutil.which("git"):
            with contextlib.suppress(RuntimeError, OSError, subprocess.SubprocessError):
                n, _ = misa_update_available(timeout=20, settings=settings, interactive=False)
                if n:
                    notes.append("a new Misa")
        result["note"] = ("Update available: " + " and ".join(notes) + " (menu 7)") if notes else ""
    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(timeout=25)
    if t.is_alive():
        return None
    st = load_state()
    st.setdefault("updates", {}).update({"checked": time.time(), "note": result.get("note", "")})
    save_state(st)
    RT.update_note = result.get("note", "")
    return result


# --------------------------------------------------------------------------
# Tune: measure real layouts on the real server, keep the fastest that still looks the same
# --------------------------------------------------------------------------
TUNE_PROMPT = "a red vintage car parked in a narrow street, golden hour, photo, detailed"


def tune_measure(settings, hw, overrides, label="", ref=None):
    """One Tune measurement: apply overrides, (re)start ComfyUI if its options change, warm up, then time one
    picture at TUNE_STEPS. Returns {'ok', 'seconds', 'peak_mb', 'file', 'why'}."""
    s = Settings(dict(settings))
    for k, v in overrides.items():
        s[k] = v
    mi, comps = prepare_model(s, hw, quiet=True)
    if not mi:
        return {"ok": False, "why": "model not usable"}
    plan = compute_plan(s, hw, mi)
    plan["gen"]["steps"] = TUNE_STEPS
    plan["gen"]["batch"] = 1
    port = ensure_server(s, hw, plan, quiet=True)
    if not port:
        return {"ok": False, "why": "ComfyUI did not start (" + classify_failure(log_since_start())[1] + ")"}
    try:
        warm = dict(plan, gen=dict(plan["gen"], steps=2))
        wait_result(s, queue_prompt(s, build_graph(mi, warm, TUNE_PROMPT, "", 7, s, comps, "misa-tune/warm"), port),
                    port, show=False, timeout=3600)
        with MemSampler(s, port) as ms:
            t0 = time.time()
            entry = wait_result(s, queue_prompt(s, build_graph(mi, plan, TUNE_PROMPT, "", 42, s, comps, "misa-tune/t"), port),
                                port, show=False, timeout=3600)
            dt = time.time() - t0
    except (ComfyError, RuntimeError) as e:
        kind = classify_failure(str(e))[0]
        with contextlib.suppress(ComfyError, *NET_ERRORS):
            api(s, "/free", {"unload_models": True, "free_memory": True}, port=port)
        return {"ok": False, "why": "out of memory" if kind == "memory" else str(e)[:120]}
    files = output_files(entry)
    if not files:
        return {"ok": False, "why": "no picture"}
    res = {"ok": True, "seconds": dt, "peak_mb": ms.peak_used, "file": files[0], "plan": plan}
    if image_is_blank(files[0]):
        res.update(ok=False, why="black picture")
    elif ref:
        res["psnr"] = psnr(ref, files[0])
        if res["psnr"] < TUNE_MIN_PSNR:
            res.update(ok=False, why=f"picture changed too much ({res['psnr']:.1f} dB)")
    return res


def tune_candidates(settings, hw, mi, base_plan):
    """The layouts worth measuring on this card for this model (each is a set of setting overrides)."""
    gpu = pick_gpu(hw) or {}
    cands = [("planned", {})]
    if base_plan["backend"] == "cpu" or not gpu:
        return cands
    g = base_plan["gen"]
    dt = mi.get("dtype")
    if not mi.get("all_in_one") and dt in ("BF16", "F16"):
        alt = "default" if g["weights"] != "default" else ("fp8_e4m3fn_fast" if fp8_compute(gpu) else "fp8_e4m3fn")
        cands.append((f"weights {alt}", {"weights": alt}))
    if base_plan["vram_mode"] == "normal" and base_plan["need_mb"] < base_plan["free_mb"] * 0.8:
        cands.append(("keep models on the card (highvram)", {"vram_mode": "high"}))
    if base_plan["vram_mode"] in ("low", "no"):
        cands.append(("normal memory mode", {"vram_mode": "normal"}))
    extras = (load_state().get("torch") or {}).get("extras") or []
    if gpu.get("vendor") == "amd":
        # ComfyUI already turns PyTorch attention on by itself for these cards (torch >= 2.7 / ROCm 7), so measuring
        # it again would only repeat "planned"
        if gpu.get("gfx") not in AMD_AUTO_PYTORCH_ATTENTION:
            cands.append(("pytorch attention", {"attention": "pytorch"}))
        cands.append(("split attention", {"attention": "split"}))
    if "sageattention" in extras and gpu.get("vendor") == "nvidia":     # AMD's own guide advises against sage on ROCm
        cands.append(("sage attention", {"attention": "sage"}))
    if "flash_attn" in extras:
        cands.append(("flash attention", {"attention": "flash"}))
    if g["vae_tiled"] and max(g["width"], g["height"]) <= 1536:
        cands.append(("whole-picture decode", {"vae_tiled": "off"}))
    return cands


def act_tune(settings, hw, confirmed=False):
    mi, comps = prepare_model(settings, hw)
    if not mi:
        return pause()
    base = compute_plan(settings, hw, mi)
    cands = tune_candidates(settings, hw, mi, base)
    print(c("  Tune", "b") + f"  {mi['name']} on {base.get('gpu') or 'CPU'}")
    print(f"  Measures {len(cands)} layout(s) with real pictures ({TUNE_STEPS} steps each, "
          f"{base['gen']['width']}x{base['gen']['height']}) and keeps the fastest that still gives the same picture.")
    if len(cands) == 1:
        info("Nothing to compare on this machine (CPU only, or nothing worth trying).")
    if not confirmed and not yes("Start Tune now? (a few minutes)", True):
        mark_tune_declined(settings, pick_gpu(hw))
        return
    results = []
    ref = None

    def eff_weights(ov):
        return ov.get("weights") or base["gen"]["weights"]
    # the full-precision layout is the picture reference, so it is measured first; fp8 layouts are compared with it
    for label, ov in sorted(cands, key=lambda x: 0 if eff_weights(x[1]) == "default" else 1):
        info(f"Measuring: {label} ...")
        r = tune_measure(settings, hw, ov, label, ref=ref if eff_weights(ov).startswith("fp8") else None)
        if r.get("ok") and ref is None and r["plan"]["gen"]["weights"] == "default":
            ref = r["file"]
        results.append((label, ov, r))
        if r.get("ok"):
            ok(f"{label}: {r['seconds']:.2f} s" + (f", peak {human_mb(r['peak_mb'])}" if r.get("peak_mb") else "")
               + (f", {r['psnr']:.1f} dB vs reference" if r.get("psnr") is not None else ""))
        else:
            warn(f"{label}: not usable ({r.get('why')})")
    good = [(lb, ov, r) for lb, ov, r in results if r.get("ok")]
    if not good:
        err("No layout worked. Settings were not changed. Menu 11 -> GPU check shows why (and writes a log to send).")
        return pause()
    best_t = min(r["seconds"] for _, _, r in good)
    ties = [x for x in good if x[2]["seconds"] <= best_t * TUNE_TIE]
    winner = min(ties, key=lambda x: (len(x[1]), x[2].get("peak_mb") or 0))
    label, ov, r = winner
    for k, v in ov.items():
        settings[k] = v
    for k in ("weights", "vram_mode", "attention", "vae_tiled"):          # make the measured layout explicit
        if k not in ov and settings.get(k) == "auto":
            val = {"weights": r["plan"]["gen"]["weights"], "vram_mode": r["plan"]["vram_mode"],
                   "vae_tiled": "on" if r["plan"]["gen"]["vae_tiled"] else "off"}.get(k)
            if val:
                settings[k] = val
    save_settings(settings)
    gpu = pick_gpu(hw) or {}
    remember_profile(settings, tuned={k: settings.get(k) for k in PROFILE_KEYS},
                     meta={"gpu": gpu.get("name"), "date": time.strftime("%Y-%m-%d"), "seconds": round(r["seconds"], 2)})
    perf_add({"kind": "tune", "model": model_key(mi["name"]), "gpu": gpu.get("name"), "seconds": round(r["seconds"], 3),
              "steps": TUNE_STEPS, "layout": label, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    ok(f"Kept: {label} ({r['seconds']:.2f} s per {TUNE_STEPS}-step picture). Saved for this model on this card.")
    shutil.rmtree(os.path.join(PATHS.outputs, "misa-tune"), ignore_errors=True)
    pause()


def offer_tune(settings, hw, startup=False):
    gpu = pick_gpu(hw)
    if not gpu or not engine_installed() or not settings.get("model") or RT.noninteractive:
        return
    st = tune_status(settings, gpu)
    if st and st.startswith("other-gpu:") and startup:
        warn(f"This model was tuned on another card ({st.split(':', 1)[1]}).")
        if yes("Tune it again for this card now?", True):
            act_tune(settings, hw, confirmed=True)


# --------------------------------------------------------------------------
# Self-test (menu 11)
# --------------------------------------------------------------------------
def act_selftest(settings, hw, mode=None, confirmed=False):
    if mode is None and not RT.noninteractive:
        i = choose("Test what", ["GPU check: driver, PyTorch, card math and a timed render, in one log file to send",
                                 "Quick: engine, ComfyUI, model files, one picture (a few minutes)",
                                 "Full: Quick plus Misa's own test suite",
                                 "Tune: find the fastest layout for this model on this card"])
        if i is None:
            return
        mode = ("gpu", "quick", "full", "tune")[i]
    mode = mode or "quick"
    if mode == "gpu":
        return act_gpu_check(settings, hw, confirmed=confirmed or RT.noninteractive)
    if mode == "tune":
        return act_tune(settings, hw, confirmed=confirmed or RT.noninteractive)
    rows = []

    def row(name, passed, detail=""):
        rows.append((name, passed, detail))
        (ok if passed else (warn if passed is None else err))(f"{name}: {detail}" if detail else name)
    g = pick_gpu(hw)
    row("hardware", True, f"{hw['cpu']['name']}, {human_mb(hw['ram']['total_mb'])} RAM, "
        + (f"{g['name']} ({human_mb(g.get('vram_mb'))})" if g else "no graphics card"))
    if not engine_installed():
        row("engine", False, "ComfyUI is not installed (menu 7)")
    else:
        passed, lines = engine_check(settings, hw)
        for ln in lines:
            row("engine", passed or not ln.startswith(("ComfyUI does not", "the test picture", "PyTorch does not")), ln)
        if not passed:
            row("engine", False, "see " + rel_to_root(PATHS.server_log))
    bad = []
    for sub in MODEL_DIRS:
        for p in _walk_models(sub):
            if model_info(p).get("error"):
                bad.append(f"{comfy_folder(p)}/{comfy_name(p)}: {model_info(p)['error']}")
    row("model files", not bad, "all readable" if not bad else "; ".join(bad)[:300])
    if mode == "full":
        runner = os.path.join(PATHS.root, "tests", "run_tests.py")
        if os.path.isfile(runner):
            info("Running Misa's own tests ...")
            r = subprocess.run([sys.executable, "-I", runner, os.path.join(PATHS.root, "misa.py")], capture_output=True,
                               text=True, timeout=3600, errors="replace", env=dict(os.environ, MISA_NO_DEBUG_LOG="1"))
            row("Misa tests", r.returncode == 0, (r.stdout.strip().splitlines() or ["?"])[-1])
        else:
            row("Misa tests", None, "tests/ folder not found")
    out = os.path.join(PATHS.logs, f"misa-selftest-{_stamp()}.txt")
    with contextlib.suppress(OSError):
        with open(out, "w", encoding="utf-8") as f:
            f.write(f"Misa {MISA_VERSION} self-test {mode} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            for name, passed, detail in rows:
                f.write(f"{'PASS' if passed else ('NOTE' if passed is None else 'FAIL')}  {name}: {detail}\n")
    shutil.rmtree(os.path.join(PATHS.outputs, "misa-check"), ignore_errors=True)
    fails = sum(1 for r in rows if r[1] is False)
    (ok if not fails else err)(f"{len(rows) - fails}/{len(rows)} checks passed. Results: {rel_to_root(out)}")
    pause()
    return fails == 0


# --------------------------------------------------------------------------
# GPU check: one command the owner runs on the real PC; everything in one shareable log
# --------------------------------------------------------------------------
GPU_BENCH = r"""
import json, sys, time
out = {"python": "%d.%d.%d" % sys.version_info[:3], "tests": {}}
def test(name, fn):
    try:
        out["tests"][name] = fn()
    except Exception as e:
        out["tests"][name] = {"error": ("%s: %s" % (type(e).__name__, e))[:300]}
try:
    import torch
    out.update(torch=torch.__version__, cuda=getattr(torch.version, "cuda", None), hip=getattr(torch.version, "hip", None))
    with_cudnn = getattr(torch.backends, "cudnn", None)
    out["cudnn"] = with_cudnn.version() if with_cudnn and with_cudnn.is_available() else None
    if out["hip"]:
        try:
            out["arch_list"] = list(torch.cuda.get_arch_list())
        except Exception:
            pass
    if torch.cuda.is_available():
        dev = torch.device("cuda", 0)
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        out["device"] = {"type": "cuda", "name": p.name, "vram_total": total, "vram_free": free,
                         "cc": "%d.%d" % (p.major, p.minor), "arch": getattr(p, "gcnArchName", ""),
                         "count": torch.cuda.device_count()}
        sync = torch.cuda.synchronize
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        dev = torch.device("xpu", 0)
        p = torch.xpu.get_device_properties(0)
        out["device"] = {"type": "xpu", "name": p.name, "vram_total": p.total_memory}
        sync = torch.xpu.synchronize
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        dev = torch.device("mps")
        out["device"] = {"type": "mps", "name": "Apple GPU"}
        sync = torch.mps.synchronize
    else:
        dev = None
        out["device"] = {"type": "cpu"}
    if dev is not None:
        def correct():
            torch.manual_seed(0)
            a, b = torch.randn(512, 512), torch.randn(512, 512)
            ref = a @ b
            got = (a.to(dev) @ b.to(dev)).cpu()
            err = float((got - ref).abs().max() / ref.abs().max())
            return {"max_rel_error": err, "ok": bool(torch.isfinite(got).all()) and err < 1e-2}
        test("matmul_correct", correct)
        def speed(dtype, n=4096, reps=10):
            def run():
                a = torch.randn(n, n, device=dev, dtype=dtype)
                b = torch.randn(n, n, device=dev, dtype=dtype)
                for _ in range(2):
                    a @ b
                sync()
                t0 = time.perf_counter()
                for _ in range(reps):
                    c = a @ b
                sync()
                dt = time.perf_counter() - t0
                return {"tflops": round(2 * n ** 3 * reps / dt / 1e12, 2), "finite": bool(torch.isfinite(c).all())}
            return run
        for name, dt_ in (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
            test("matmul_" + name, speed(dt_))
        def attention():
            q = torch.randn(1, 8, 4096, 64, device=dev, dtype=torch.float16)
            torch.nn.functional.scaled_dot_product_attention(q, q, q)
            sync()
            t0 = time.perf_counter()
            for _ in range(5):
                o = torch.nn.functional.scaled_dot_product_attention(q, q, q)
            sync()
            return {"ms": round((time.perf_counter() - t0) / 5 * 1000, 2), "finite": bool(torch.isfinite(o).all())}
        test("attention_fp16", attention)
        def memory():
            if out["device"]["type"] != "cuda":
                return {"skipped": True}
            free, _ = torch.cuda.mem_get_info(0)
            want, got, blocks = int(free * 0.75), 0, []
            try:
                while got < want:
                    blocks.append(torch.empty(256 * 2**20, dtype=torch.uint8, device=dev))
                    got += 256 * 2**20
                if blocks:
                    blocks[-1].fill_(1)
                sync()
            except RuntimeError:            # out of memory part way: report how far it got
                pass
            finally:
                blocks.clear()
                torch.cuda.empty_cache()
            return {"allocated_mb": got // 2**20, "asked_mb": want // 2**20, "ok": got >= want}
        test("vram_allocation", memory)
except Exception as e:
    out["error"] = ("%s: %s" % (type(e).__name__, e))[:300]
print("MISA_BENCH " + json.dumps(out))
"""

# a tiny SD 1.x-shaped checkpoint with random weights, built with ComfyUI's own classes (no download needed): it makes
# flat-noise pictures but runs the whole real pipeline (text encoder, sampler, VAE) on the card
TINY_CKPT = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
import torch
import comfy.cli_args
comfy.cli_args.args.cpu = True              # built on the CPU: no graphics card needed (or touched) for this
import comfy.ops
from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel
from comfy.ldm.models.autoencoder import AutoencoderKL
from transformers import CLIPTextConfig, CLIPTextModel
from safetensors.torch import save_file
torch.manual_seed(0)
unet = UNetModel(image_size=32, in_channels=4, model_channels=320, out_channels=4, num_res_blocks=[1], channel_mult=[1],
                 use_spatial_transformer=True, transformer_depth=[1], transformer_depth_middle=1,
                 transformer_depth_output=[1, 1], context_dim=768, num_heads=8, legacy=False,
                 use_linear_in_transformer=False, operations=comfy.ops.disable_weight_init)
with torch.no_grad():
    for p in unet.parameters():
        p.normal_(std=0.02)
sd = {"model.diffusion_model." + k: v.half() for k, v in unet.state_dict().items()}
cfg = json.load(open(os.path.join(sys.argv[1], "comfy", "sd1_clip_config.json")))
clip = CLIPTextModel(CLIPTextConfig(**{k: v for k, v in cfg.items()
                                       if k not in ("architectures", "model_type", "torch_dtype", "transformers_version")}))
sd.update({"cond_stage_model.transformer." + k: v.half() for k, v in clip.state_dict().items() if "position_ids" not in k})
vae = AutoencoderKL(ddconfig={"double_z": True, "z_channels": 4, "resolution": 256, "in_channels": 3, "out_ch": 3,
                              "ch": 128, "ch_mult": [1, 2, 4, 4], "num_res_blocks": 2, "attn_resolutions": [],
                              "dropout": 0.0}, embed_dim=4)
with torch.no_grad():
    for n, p in vae.named_parameters():      # every weight set explicitly: ComfyUI's ops skip init (garbage = black)
        if "norm" in n:
            p.fill_(1.0 if n.endswith("weight") else 0.0)
        elif n.endswith("bias"):
            p.zero_()
        else:
            p.normal_(std=(1.0 / p[0].numel()) ** 0.5)
    vae.decoder.conv_out.weight.normal_(std=0.01)
sd.update({"first_stage_model." + k: v.half() for k, v in vae.state_dict().items()})
save_file(sd, sys.argv[2] + ".tmp")
os.replace(sys.argv[2] + ".tmp", sys.argv[2])
print("MISA_TINY ok")
"""
TINY_CKPT_REL = os.path.join("checkpoints", ".misa-check", "misa-tiny-sd15.safetensors")   # hidden from Misa's lists
GPU_CHECK_SIZE, GPU_CHECK_STEPS = 512, 20


def driver_info(hw):
    """Graphics driver and toolkit versions, read without PyTorch (nvidia-smi, ROCm files, /dev/kfd access)."""
    out = {}
    g = pick_gpu(hw) or {}
    vendor = g.get("vendor")
    if vendor == "nvidia" or shutil.which("nvidia-smi"):
        txt = run_quiet(["nvidia-smi"], timeout=20)
        m = re.search(r"Driver Version:\s*([\d.]+)", txt)
        n = re.search(r"CUDA Version:\s*([\d.]+)", txt)
        if m:
            out["nvidia_driver"] = m.group(1)
        if n:
            out["driver_cuda"] = n.group(1)          # the newest CUDA this driver can run
        if not txt.strip():
            out["nvidia_smi"] = "not found or not working"
    if vendor == "amd" and not IS_WIN and not IS_MAC:
        for f in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-dev"):
            v = read_small(f, "").strip()
            if v:
                out["rocm_system"] = v
                break
        v = read_small("/sys/module/amdgpu/version", "").strip()
        out["amdgpu"] = v or f"in-kernel ({platform.release()})"
        out["amdgpu_loaded"] = os.path.isdir("/sys/module/amdgpu")
        if os.path.exists("/dev/kfd"):
            out["kfd_access"] = os.access("/dev/kfd", os.R_OK | os.W_OK)
        else:
            out["kfd_access"] = None
        nodes = glob.glob("/dev/dri/renderD*")
        if nodes:                                   # ROCm needs the render node too, not only /dev/kfd
            out["render_access"] = any(os.access(n, os.R_OK | os.W_OK) for n in nodes)
        if os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
            out["hsa_override_env"] = os.environ["HSA_OVERRIDE_GFX_VERSION"]
        if g.get("gfx"):
            out["gfx"] = g["gfx"]
    if IS_MAC:
        out["macos"] = platform.mac_ver()[0]
    return out


def amd_no_device_reason(g, bench, drv):
    """Why ROCm PyTorch sees no AMD card, most likely cause first, with the exact fix."""
    gfx, archs = g.get("gfx"), bench.get("arch_list") or []
    if drv.get("amdgpu_loaded") is False:
        return ("The amdgpu kernel driver is not loaded. Check that the kernel command line has no 'nomodeset' or "
                "'amdgpu' blacklist, update linux-firmware, then reboot.")
    if drv.get("kfd_access") is None and not IS_WIN:
        return "The amdgpu driver's compute part (/dev/kfd) is missing. Update the kernel and linux-firmware, then reboot."
    if drv.get("kfd_access") is False or drv.get("render_access") is False:
        return ("This user may not use the card (" + ("/dev/kfd" if drv.get("kfd_access") is False else "/dev/dri/renderD*")
                + "). Run: sudo usermod -aG render,video $USER  then log out and in again.")
    if drv.get("hsa_override_env") and gfx:
        return (f"HSA_OVERRIDE_GFX_VERSION={drv['hsa_override_env']} is set in your environment and may not fit this card "
                f"({gfx}). Remove it (e.g. from ~/.bashrc or ~/.profile) and start Misa again; Misa sets the right "
                "value itself.")
    if gfx and archs and not any(a.split(":")[0] == gfx for a in archs) and gfx not in HSA_OVERRIDES:
        return (f"This PyTorch (ROCm {bench.get('hip') or '?'}) has no code for this card ({gfx}); it has "
                f"{', '.join(a.split(':')[0] for a in archs[:12])}. Older cards (RDNA1 and earlier) are not supported "
                "by current ROCm builds; ComfyUI would run on the CPU.")
    return (f"PyTorch (ROCm {bench.get('hip') or '?'}) does not see the card"
            + (f" ({gfx})" if gfx else "") + f" although the driver looks fine (kernel {platform.release()}). Most often "
            "the kernel or linux-firmware is too old for this card: update both and reboot, then Manual Settings -> "
            "Repair engine.")


def _ver_tuple(v):
    return tuple(int(x) for x in re.findall(r"\d+", str(v or ""))[:2]) or (0,)


def gpu_diagnosis(hw, backend, bench, drv):
    """What the GPU check found, as (level, text) with what to do. Pure: unit-tested for every vendor."""
    out = []
    g = pick_gpu(hw)
    dev = (bench or {}).get("device") or {}
    if not g:
        if backend == "cpu":
            out.append(("info", "No graphics card found: ComfyUI runs on the CPU (works, but a picture takes minutes)."))
        return out
    vendor = g.get("vendor")
    if bench.get("error") or not bench.get("torch"):
        out.append(("bad", "PyTorch does not start in the engine: " + str(bench.get("error") or "no answer")[:200]
                    + ". Fix: Manual Settings -> Repair engine."))
        return out
    if vendor == "nvidia" and bench.get("hip"):
        out.append(("bad", "The installed PyTorch is the AMD (ROCm) build, but this card is NVIDIA. Fix: Manual Settings "
                           "-> PyTorch backend = auto, then Repair engine."))
    if vendor == "amd" and bench.get("cuda") and not bench.get("hip"):
        out.append(("bad", "The installed PyTorch is the NVIDIA (CUDA) build, but this card is AMD. Fix: Manual Settings "
                           "-> PyTorch backend = auto, then Repair engine."))
    if dev.get("type") in (None, "cpu") and backend != "cpu":
        why = {"nvidia": "", "amd": "", "intel": "", "apple": ""}.get(vendor, "")
        if vendor == "nvidia":
            if drv.get("nvidia_smi") or not drv.get("nvidia_driver"):
                why = "The NVIDIA driver is missing or not loaded (nvidia-smi does not work). Install the driver and reboot."
            elif bench.get("cuda") and _ver_tuple(drv.get("driver_cuda")) < _ver_tuple(bench["cuda"]):
                _, _, plan = torch_choice("cuda", g, drv)
                why = (f"The driver ({drv.get('nvidia_driver')}) runs CUDA up to {drv.get('driver_cuda')}, but this "
                       f"PyTorch needs CUDA {bench['cuda']}. Update the NVIDIA driver (580 or newer), or run Manual "
                       "Settings -> Repair engine" + (f": Misa then picks {plan.split(': ', 1)[-1]}" if "PyTorch 2.14" in plan
                                                      else "") + ".")
            else:
                why = "PyTorch was built with CUDA but cannot use the card. Reboot after driver updates, then Repair engine."
        elif vendor == "amd":
            why = amd_no_device_reason(g, bench, drv)
        elif vendor == "intel":
            why = "Install Intel's GPU driver (compute runtime / Level Zero), then Manual Settings -> Repair engine."
        elif vendor == "apple":
            why = "PyTorch cannot use Metal (MPS): macOS 14 or newer and an Apple Silicon Mac are needed."
        out.append(("bad", "PyTorch does NOT see the graphics card, so pictures would be made on the CPU. " + why))
        return out
    t = bench.get("tests") or {}
    mc = t.get("matmul_correct") or {}
    if mc.get("error") or mc.get("ok") is False:
        out.append(("bad", "The card computes WRONG results (" + str(mc.get("error") or f"error {mc.get('max_rel_error')}")
                    + "). Update the graphics driver; on AMD also check that the HSA override fits the card."))
    for k in ("matmul_fp16", "attention_fp16"):
        r = t.get(k) or {}
        if r.get("error"):
            out.append(("bad", f"{k.replace('_', ' ')} failed on the card: {r['error'][:160]}"))
        elif r.get("finite") is False:
            out.append(("bad", f"{k.replace('_', ' ')} gives NaN/inf (black pictures likely); Misa will use a full-precision VAE."))
    mem = t.get("vram_allocation") or {}
    if mem.get("error"):
        out.append(("warn", "Graphics memory could not be filled as far as expected (" + mem["error"][:120] + "). Close "
                            "other programs that use the card."))
    elif mem.get("ok") is False:
        out.append(("warn", f"Only {human_mb(mem.get('allocated_mb'))} of {human_mb(mem.get('asked_mb'))} free graphics "
                            "memory could be used. Close other programs that use the card."))
    if dev.get("vram_total") and g.get("vram_mb") and abs(dev["vram_total"] / 2**20 - g["vram_mb"]) > max(1024, g["vram_mb"] * 0.2):
        out.append(("info", f"PyTorch sees {human_mb(dev['vram_total'] / 2**20)} on the card; the system reported "
                            f"{human_mb(g['vram_mb'])}. Misa plans with PyTorch's number."))
    if not out:
        out.append(("good", f"PyTorch uses {dev.get('name')} and computes correctly."))
    return out


def run_gpu_bench(settings, hw):
    py = engine_python()
    env = engine_env(settings, hw)
    i, n = best_torch_device(hw)
    if n > 1:
        env.update(CUDA_VISIBLE_DEVICES=str(i), HIP_VISIBLE_DEVICES=str(i))
    txt = run_quiet([py, "-I", "-c", GPU_BENCH], timeout=600, env=env)
    m = re.search(r"^MISA_BENCH (\{.*\})$", txt, re.M)
    if not m:
        return {"error": (txt.strip().splitlines() or ["no answer"])[-1][:300]}
    try:
        return json.loads(m.group(1))
    except ValueError:
        return {"error": "unreadable answer"}


def ensure_tiny_checkpoint(settings, hw):
    path = os.path.join(PATHS.models, TINY_CKPT_REL)
    if os.path.isfile(path) and not model_info(path).get("error"):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    info("Building a small test model (no download; about a minute, once) ...")
    out = run_quiet([engine_python(), "-I", "-c", TINY_CKPT, PATHS.comfy, path], timeout=1800,
                    env=dict(engine_env(settings, hw), CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES=""))
    if "MISA_TINY ok" not in out or not os.path.isfile(path):
        raise RuntimeError("the test model could not be built: " + ((out.strip().splitlines() or ["?"])[-1])[:200])
    RT.model_cache.pop(path, None)
    return path


def timed_render(settings, hw, mi, comps, size, steps, label):
    """Warm-up (loads the model) then one timed picture; returns a result dict. Never changes the user's settings."""
    s = Settings(dict(settings))
    plan = compute_plan(s, hw, mi)
    if size:
        plan["gen"]["width"] = plan["gen"]["height"] = size
    if steps:
        plan["gen"]["steps"] = steps
    plan["gen"]["batch"] = 1
    res = {"label": label, "size": f"{plan['gen']['width']}x{plan['gen']['height']}", "steps": plan["gen"]["steps"],
           "plan": plan_summary(plan, mi)}
    port = ensure_server(s, hw, plan, quiet=True)
    if not port:
        res["error"] = "ComfyUI did not start: " + classify_failure(log_since_start())[1]
        return res
    try:
        stats = api(s, "/system_stats", port=port)
        res["comfy_device"] = ((stats.get("devices") or [{}])[0]).get("type")
        res["comfy_device_name"] = ((stats.get("devices") or [{}])[0]).get("name")
        t0 = time.time()
        wait_result(s, queue_prompt(s, build_graph(mi, dict(plan, gen=dict(plan["gen"], steps=2)), "a red apple", "",
                                                   7, s, comps, "misa-check/warm"), port), port, show=False, timeout=3600)
        res["load_seconds"] = round(time.time() - t0, 2)
        with MemSampler(s, port) as ms:
            t0 = time.time()
            entry = wait_result(s, queue_prompt(s, build_graph(mi, plan, "a red apple on a table", "", 42, s, comps,
                                                               "misa-check/t"), port), port, show=False, timeout=3600)
            dt = time.time() - t0
        res.update(seconds=round(dt, 2), it_s=round(plan["gen"]["steps"] / dt, 2) if dt else None, peak_mb=ms.peak_used)
        files = output_files(entry)
        if not files:
            res["error"] = "no picture came back"
        elif image_is_blank(files[0]):
            res["error"] = "the picture is black (NaN on the card)"
    except (ComfyError, RuntimeError) as e:
        kind, msg, _ = classify_failure(str(e) + "\n" + log_since_start()[-3000:])
        detail = str(e).strip()[:300]                 # the real error always goes into the shareable log
        res["error"] = detail if kind == "unknown" else f"{msg}: {detail}"
    return res


def act_gpu_check(settings, hw, confirmed=False, wait=True):
    """The one command for a new PC: hardware, driver, PyTorch build, card math, a timed render, one log file."""
    lines, rows = [], []

    def row(level, text):
        rows.append((level, text))
        {"good": ok, "info": info, "warn": warn, "bad": err}[level](text)
    stamp = _stamp()
    logf = os.path.join(PATHS.logs, f"misa-gpu-check-{stamp}.txt")
    backend = effective_backend(settings, hw)
    print(c("  GPU check", "b") + "  (a few minutes; writes one log file to send)")
    row("info", f"OS {hw.get('os')} {hw.get('arch')}; CPU {hw['cpu']['name']}; RAM {human_mb(hw['ram']['total_mb'])}")
    for gg in hw.get("gpus") or []:
        row("info", f"Card: {gg.get('name')} ({gg.get('vendor')}), {human_mb(gg.get('vram_mb'))}"
            + (f", {gg['gfx']}" if gg.get("gfx") else "") + (f", compute {gg['compute_cap']}" if gg.get("compute_cap") else ""))
    if not hw.get("gpus"):
        row("warn", "No graphics card found by the system.")
    drv = driver_info(hw)
    if drv:
        row("info", "Driver: " + ", ".join(f"{k}={v}" for k, v in drv.items()))
    lines += ["hardware: " + json.dumps(hw, default=str), "driver: " + json.dumps(drv)]
    if not engine_installed():
        warn("ComfyUI is not installed yet; the check needs it.")
        if not (confirmed or RT.noninteractive) and not yes("Install ComfyUI now (several GB, once)?", True):
            row("bad", "Not tested: ComfyUI is not installed (the check needs it).")
            return _gpu_check_finish(logf, stamp, rows, lines, settings, hw, wait)
        if not install_engine(settings, hw):
            row("bad", "The engine install failed: see logs/install.log (included below).")
            lines += ["", "install.log (last 80 lines):", tail(os.path.join(PATHS.logs, "install.log"), 80)]
            return _gpu_check_finish(logf, stamp, rows, lines, settings, hw, wait)
    if own_server_alive():          # Misa's own ComfyUI may hold graphics memory: let it go before measuring
        with contextlib.suppress(ComfyError, *NET_ERRORS):
            api(settings, "/free", {"unload_models": True, "free_memory": True}, port=(load_state().get("server") or {}).get("port"))
    info("Testing the card with PyTorch ...")
    bench = run_gpu_bench(settings, hw)
    lines.append("pytorch: " + json.dumps(bench))
    if bench.get("torch"):
        row("info", f"PyTorch {bench['torch']} (" + (f"ROCm {bench['hip']}" if bench.get("hip") else
                                                    f"CUDA {bench['cuda']}" if bench.get("cuda") else "no CUDA/ROCm")
            + f"), Python {bench.get('python')}, backend {backend}")
    dev = bench.get("device") or {}
    if dev.get("type") not in (None, "cpu"):
        row("info", f"PyTorch device: {dev.get('name')} ({dev.get('type')})"
            + (f", {human_mb(dev['vram_total'] / 2**20)} total, {human_mb(dev.get('vram_free', 0) / 2**20)} free" if dev.get("vram_total") else ""))
        if bench.get("hip"):
            g_ = pick_gpu(hw) or {}
            ov = os.environ.get("HSA_OVERRIDE_GFX_VERSION") or hsa_override(g_, bench.get("arch_list"))
            row("info", f"AMD target: card {g_.get('gfx') or '?'}, PyTorch runs it as {dev.get('arch') or '?'}"
                + (f" (HSA_OVERRIDE_GFX_VERSION={ov})" if ov else "")
                + (f"; this build has code for {len(bench['arch_list'])} targets" if bench.get("arch_list") else ""))
        t = bench.get("tests") or {}
        speeds = [f"{k[7:]} {t[k]['tflops']} TFLOPS" for k in ("matmul_fp32", "matmul_fp16", "matmul_bf16")
                  if isinstance(t.get(k), dict) and "tflops" in t[k]]
        if speeds:
            row("info", "Card speed: " + ", ".join(speeds))
    for lv, tx in gpu_diagnosis(hw, backend, bench, drv):
        row(lv, tx)
    cpu = backend == "cpu" or dev.get("type") in (None, "cpu")
    size, steps = (256, 4) if cpu else (GPU_CHECK_SIZE, GPU_CHECK_STEPS)      # on the CPU only prove that it works
    if not any(lv == "bad" for lv, _ in rows) or cpu:
        try:
            tiny = ensure_tiny_checkpoint(settings, hw)
            mi = model_info(tiny)
            info(f"Timed test render ({size}x{size}, {steps} steps, built-in test model) ...")
            r = timed_render(settings, hw, mi, {}, size, steps, "built-in test model")
            lines.append("render (test model): " + json.dumps(r))
            _report_render(r, row, backend)
        except (RuntimeError, OSError, subprocess.SubprocessError) as e:
            row("bad", f"Test render: {e}")
        mi, comps = prepare_model(settings, hw, quiet=True) if current_model_info(settings) else (None, None)
        if mi:
            info(f"Timed render with your model {mi['name']} ...")
            r = timed_render(settings, hw, mi, comps, 256 if cpu else None, 4 if cpu else None, mi["name"])
            lines.append("render (your model): " + json.dumps(r))
            _report_render(r, row, backend)
        else:
            row("info", "No picture model chosen, so only the built-in test model was timed (menu 5 adds one).")
    if not any(lv == "bad" for lv, _ in rows):
        lines += gpu_check_3d(settings, hw, row, cpu)
    return _gpu_check_finish(logf, stamp, rows, lines, settings, hw, wait)


def gpu_test_picture(path, size=512):
    """A plain test object for the 3D check: an orange ball with a darker band, on white."""
    px = bytearray()
    r0 = size * 0.36
    for y in range(size):
        for x in range(size):
            dx, dy = x - size / 2, y - size / 2
            d = math.hypot(dx, dy)
            if d <= r0:
                shade = 0.55 + 0.45 * max(0.0, 1 - math.hypot(dx + r0 * 0.35, dy + r0 * 0.35) / (r0 * 1.6))
                band = abs(dy) < r0 * 0.12
                col = (90, 50, 30) if band else (235, 120, 40)
                px += bytes(int(cv * shade) for cv in col)
            else:
                px += b"\xff\xff\xff"
    png_write(path, size, size, px)


def gpu_check_3d(settings, hw, row, cpu):
    """The 3D part of the GPU check: a timed run of the 3D engine in use (Pixal3D or TRELLIS.2; 512, textured) and Blender's render device. Returns
    detail lines for the log. Never changes the user's settings."""
    lines = []
    v = comfy_version_tuple()
    models, missing = models_3d(settings)
    if v and v < MIN_COMFY_3D:
        row("bad", f"ComfyUI {comfy_version()} has no TRELLIS.2 nodes: menu 7 (Update).")
        return lines
    eng = engine_3d(settings, models)
    label = "Pixal3D" if eng == "pixal3d" else "TRELLIS.2"
    if missing:
        row("info", f"3D test skipped: the {label} files are not all there (menu 5 -> {label} 3D set).")
        return lines
    if cpu:
        row("info", f"3D test skipped on the CPU ({label} needs a graphics card to finish in reasonable time).")
        return lines
    s = Settings(dict(settings))
    plan = compute_plan(s, hw, None)
    p3 = dict(compute_plan3d(s, hw, plan), res=512, texture=True, texture_size=1024, bake=False, faces=20000, remesh=512)
    name = "misa-check-3d.png"
    os.makedirs(PATHS.inputs, exist_ok=True)
    gpu_test_picture(os.path.join(PATHS.inputs, name))
    info(f"Timed 3D test ({label} at 512, textured; the first run also loads about 8 GB of models) ...")
    port = ensure_server(s, hw, plan, quiet=True)
    if not port:
        row("bad", "3D test: ComfyUI did not start: " + classify_failure(log_since_start())[1])
        return lines
    glb = None
    try:
        with MemSampler(s, port) as ms:
            t0 = time.time()
            entry = wait_result(s, queue_prompt(s, build_graph3d(models, p3, name, 7, "misa-check/3d"), port), port,
                                show=sys.stdout.isatty(), timeout=3600)
            dt = time.time() - t0
        files = saved_files(entry, "3d")
        glb = files[0] if files else None
        gi = glb_info(glb) if glb else {"ok": False, "problems": ["no GLB saved"]}
        lines.append("3d: " + json.dumps({"seconds": round(dt, 1), "peak_mb": ms.peak_used, "glb": gi}, default=str))
        if gi["ok"]:
            used = models.get(p3.get("engine")) or models.get("trellis2") or {}
            row("good", f"3D test: {label} at 512 with textures in {dt:.0f} s (including model loading), "
                f"{gi['triangles']:,} triangles" + (f", peak {human_mb(ms.peak_used)}" if ms.peak_used else "")
                + f", model {used.get('name', '?')}")
        else:
            row("bad", "3D test: the GLB is broken: " + "; ".join(gi["problems"]))
    except (RuntimeError, ComfyError) as e:
        kind, msg, detail = classify_failure(str(e) + "\n" + log_since_start()[-3000:])
        row("bad", f"3D test failed: {e}" + (f" ({msg})" if kind != "unknown" else ""))
        lines.append("3d error: " + clean_text(detail))
    bexe = tool_exe(settings, "blender")
    if bexe and glb:
        tmp = os.path.join(PATHS.data, "blender-check")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp, exist_ok=True)
        t0 = time.time()
        rep, why = run_blender(bexe, {"input": glb, "output": os.path.join(tmp, "check.glb"), "blend": "",
                                      "previews_dir": tmp, "report": os.path.join(tmp, "report.json"), "name": "check",
                                      "size_m": 1.0, "max_triangles": 20000, "preview_px": 256, "samples": 16,
                                      "views": ["three_quarter"]}, os.path.join(tmp, "blender.log"))
        lines.append("blender: " + json.dumps(rep or {"error": why}, default=str))
        if rep and rep.get("ok"):
            row("good", f"Blender {rep.get('blender')}: clean-up and a preview render in {time.time() - t0:.0f} s on "
                f"{rep.get('render_device', '?')}")
            if str(rep.get("render_device", "")).startswith("CPU") and (pick_gpu(hw) or {}).get("vendor") == "amd":
                row("info", "Blender renders previews on the CPU: its HIP support needs AMD's HIP runtime installed on the "
                            "system (optional; previews are small and fast on the CPU).")
        else:
            row("warn", f"Blender: {why or 'failed'}")
        if rep and os.path.isfile(os.path.join(tmp, "check.glb")):
            shutil.copy2(os.path.join(tmp, "check.glb"), glb)     # Godot checks what Blender made of it
        shutil.rmtree(tmp, ignore_errors=True)
    elif not bexe:
        row("info", "No Blender yet (menu 6 installs Misa's own copy).")
    gexe = tool_exe(settings, "godot")
    if gexe and glb and os.path.isfile(glb):
        g = godot_check(gexe, glb)
        lines.append("godot: " + json.dumps(g, default=str))
        if g.get("ok"):
            row("good", f"Godot {g.get('godot', '')} imports the test model: {g.get('meshes')} mesh, "
                f"{g.get('triangles', 0):,} triangles, maps: {', '.join(g.get('textures') or []) or 'none'}")
        else:
            row("bad", "Godot could not import the test model: " + "; ".join(g.get("errors") or ["no result"]))
    elif not gexe:
        row("info", "No Godot yet (menu 6 installs Misa's own copy).")
    if glb:
        with contextlib.suppress(OSError):
            os.remove(glb)
    return lines


def _report_render(r, row, backend):
    if r.get("error"):
        row("bad", f"Render ({r['label']}): {r['error']}")
        return
    where = r.get("comfy_device") or "?"
    row("good" if where != "cpu" or backend == "cpu" else "bad",
        f"Render ({r['label']}): {r['seconds']} s for {r['steps']} steps at {r['size']} ({r.get('it_s')} it/s), "
        f"model load + warm-up {r.get('load_seconds')} s, on {r.get('comfy_device_name') or where}"
        + (f", peak {human_mb(r['peak_mb'])}" if r.get("peak_mb") else ""))
    if where == "cpu" and backend != "cpu":
        row("bad", "ComfyUI ran on the CPU although a graphics card is expected. Send this log; see the PyTorch lines above.")


def _gpu_check_finish(logf, stamp, rows, lines, settings, hw, wait=True):
    shutil.rmtree(os.path.join(PATHS.outputs, "misa-check"), ignore_errors=True)
    bad = sum(1 for lv, _ in rows if lv == "bad")
    head = [f"Misa {MISA_VERSION} GPU check {time.strftime('%Y-%m-%d %H:%M:%S')}  ComfyUI {comfy_version() or '-'}",
            f"RESULT: {'PASS' if not bad else 'FAIL (' + str(bad) + ' problem(s))'}", ""]
    body = [f"[{lv.upper():4}] {clean_text(tx)}" for lv, tx in rows]
    extra = ["", "Settings: " + json.dumps(dict(settings), sort_keys=True), "", "Details:"] + lines
    log = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", log_since_start() or tail(PATHS.server_log, 200))
    log = [ln for ln in log.replace("\r", "\n").splitlines() if ln.strip() and not re.search(r"\|\s*\d+/\d+ \[|setup plugin alembic", ln)]
    # ComfyUI's start lines name the device, PyTorch, attention and memory mode: the most useful part
    extra += ["", "ComfyUI log (start of this session and the end):"] + log[:60] + (["..."] if len(log) > 100 else []) \
        + log[max(60, len(log) - 40):]
    text = redact_report("\n".join(head + body + extra))
    with contextlib.suppress(OSError):
        os.makedirs(PATHS.logs, exist_ok=True)
        with open(logf, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    st = load_state()
    st["gpu_check"] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "passed": not bad, "log": rel_to_root(logf),
                       "fingerprint": hw.get("fingerprint")}
    save_state(st)
    print()
    (ok if not bad else err)(("GPU check passed." if not bad else f"GPU check found {bad} problem(s).")
                             + f" Everything is in {rel_to_root(logf)} - send that one file if anything looks wrong.")
    if wait:
        pause()
    return not bad


# --------------------------------------------------------------------------
# Status, report, help
# --------------------------------------------------------------------------
def health_findings(settings, hw):
    """(level, text) pairs: what is wrong or worth knowing, each with what to do."""
    out = []
    g = pick_gpu(hw)
    backend = effective_backend(settings, hw)
    if not engine_installed():
        out.append(("bad", "ComfyUI is not installed: menu 1 or menu 7 (Update) installs it."))
    else:
        tst = load_state().get("torch") or {}
        if tst.get("backend") and tst.get("backend") != backend:
            out.append(("warn", f"PyTorch was installed for {tst.get('backend')} but this PC wants {backend}: "
                                "Manual Settings -> Repair engine."))
        devs = (hw.get("engine_devices") or {}).get("devices")
        if backend != "cpu" and devs == []:
            out.append(("warn", "PyTorch did not see the graphics card last time (CPU only, slow): check the driver, "
                                "then Manual Settings -> Repair engine."))
    v3 = comfy_version_tuple() if engine_installed() else None
    if v3 and v3 < MIN_COMFY_3D:
        out.append(("bad", f"ComfyUI {comfy_version()} has no TRELLIS.2 nodes (needs {'.'.join(map(str, MIN_COMFY_3D))}+): menu 7 (Update)."))
    _, miss3 = models_3d(settings)
    if miss3:
        out.append(("bad", "3D models missing: " + ", ".join(ROLE_LABEL_3D[r] for r in miss3)
                    + ". Menu 5 -> Download a starter model -> TRELLIS.2 3D set."))
    for tool, why in (("blender", "clean-up, size and previews"), ("godot", "the Godot import check")):
        if not tool_exe(settings, tool):
            out.append(("warn" if settings.get(tool) not in ("", "auto") else "info",
                        f"No {TOOL_LABEL[tool]} yet ({why}): menu 6 -> Install, or it is offered with the first 3D model."
                        if settings.get(tool) in ("", "auto") else
                        f"Manual Settings -> {TOOL_LABEL[tool]} points to {settings.get(tool)}, which is not a program."))
    gp = settings.get("godot_project")
    if gp and godot_project_problem(gp):
        out.append(("warn", f"The Godot project folder is gone or wrong: {godot_project_problem(gp)} (menu 6)."))
    if settings.get("hipblaslt") == "off":
        out.append(("info", "AMD hipBLASLt is switched off (TORCH_BLAS_PREFER_HIPBLASLT=0) after an error; Manual Settings changes it."))
    mi = current_model_info(settings)
    if not settings.get("model"):
        out.append(("info", "No picture model chosen (only needed for prompt to 3D and making pictures; menu 5)."))
    elif not mi:
        out.append(("bad", f"The chosen model is missing: {settings.get('model')} (menu 5)."))
    else:
        why = model_problem(mi)
        if why:
            out.append(("bad", f"{mi['name']}: {why}."))
        else:
            _, missing = companions(mi, settings, hw)
            for r in missing:
                out.append(("bad", "The model also needs " + role_help(r) + "."))
    st = server_status(settings)
    if st == "foreign":
        out.append(("info", f"Port {settings.get('port')} is used by another program; Misa will use the next free one."))
    if settings.get("host") in ("0.0.0.0", "::"):
        out.append(("warn", "ComfyUI listens on all network addresses without a password (Manual Settings -> Host)."))
    try:
        free = shutil.disk_usage(PATHS.root).free
        if free < 10 * 2**30:
            out.append(("warn", f"Only {human_mb(free / 2**20)} free on Misa's drive; models and updates need room."))
    except OSError:
        pass
    if RT.update_note:
        out.append(("info", RT.update_note))
    lm = lora_mismatch(settings)
    if lm:
        out.append(("warn", lm))
    for k, v, why, when in active_fixes(settings):
        what = f"picture size {settings.get('width')}x{settings.get('height')}" if k == "width" else f"{k} = {v}"
        lossy = k in ("width", "weights", "vae_precision") or (k == "vram_mode" and v in ("low", "no"))
        out.append(("warn" if lossy else "info", f"Misa changed {what} for this model by itself on {when} ({why}). "
                    + ("It can cost quality or speed: " if lossy else "")
                    + "Manual Settings changes it back; Tune (menu 11) re-measures."))
    ts = tune_status(settings, g)
    if mi and not model_problem(mi) and ts == "untuned" and g:
        out.append(("info", "This model is not tuned for this card yet: menu 11 -> Tune (a few minutes)."))
    if g and hsa_override(g):
        out.append(("info", f"This card ({g['gfx']}) runs with HSA_OVERRIDE_GFX_VERSION={hsa_override(g)} (set automatically)."))
    return out


def act_status(settings, hw):
    st = load_state()
    srv = server_status(settings)
    g = pick_gpu(hw)
    print(c("  Status", "b"))
    print(f"   Misa       {MISA_VERSION}")
    eng = st.get("engine") or {}
    tor = st.get("torch") or {}
    print(f"   ComfyUI    {comfy_version() or 'not installed'}" + (f"  (Python {tor.get('python')}, PyTorch {tor.get('torch')})" if tor else ""))
    print("   Card       " + (f"{g['name']}, {human_mb(g.get('vram_mb'))}" if g else "none (CPU)") + f", backend {effective_backend(settings, hw)}")
    print(f"   Server     {srv}" + (f" at {server_url(settings)}" if srv in ('ours', 'starting') else ""))
    m3, miss3 = models_3d(settings)
    print("   3D models  " + (f"ready ({', '.join(m['name'] for m in m3.values())})" if not miss3 else
                            f"missing: {', '.join(ROLE_LABEL_3D[r] for r in miss3)}"))
    for t in ("blender", "godot"):
        print(f"   {TOOL_LABEL[t]:<10} {tool_version(settings, t) or 'not installed'}" + (f"  ({tool_exe(settings, t)})" if settings.get(t) not in ("", "auto") else ""))
    print(f"   Godot proj {settings.get('godot_project') or '(not set)'}" + (f"  -> res://{settings.get('godot_folder')}" if settings.get("godot_project") else ""))
    assets = list_assets()
    if assets:
        verdicts = {}
        for _, q in assets:
            verdicts[q.get("verdict") or "not checked"] = verdicts.get(q.get("verdict") or "not checked", 0) + 1
        print(f"   Assets     {len(assets)} ({', '.join(f'{n} {v}' for v, n in sorted(verdicts.items(), key=lambda x: -x[1]))}); newest {assets[0][0]}")
    last3 = perf_last(kind="3d")
    if last3:
        print(f"   Last 3D    {last3.get('seconds')} s at resolution {last3.get('res')} ({last3.get('time')})")
    for k, f in (st.get("fixes_3d") or {}).items():
        if settings.get(k) == f.get("value"):
            print(c(f"   3D fix     {k} = {_fmt(f.get('value'))}: {f.get('why')} ({f.get('time')})", "dim"))
    print(f"   Pic model  {model_display(settings)}")
    last = perf_last(model_key(settings.get("model")))
    if last:
        print(f"   Last run   {last.get('seconds')} s for {last.get('size', '')} {last.get('steps', '')} steps ({last.get('time')})")
    for lv, tx in health_findings(settings, hw):
        {"bad": err, "warn": warn, "info": info}[lv](tx)
    if not health_findings(settings, hw):
        ok("Everything looks fine.")
    if eng.get("installed"):
        print(c(f"   Engine installed/updated {eng.get('installed')}", "dim"))
    pause()


def redact_report(text):
    text = text.replace(PATHS.root, "<misa>")
    home = os.path.expanduser("~")
    if home and home != "/":
        text = text.replace(home, "~")
    for name in {os.environ.get("USER"), os.environ.get("LOGNAME")} - {None, "", "root"}:
        text = re.sub(r"\b%s\b" % re.escape(name), "<user>", text)
    with contextlib.suppress(OSError):
        host = platform.node()
        if host:
            text = text.replace(host, "<host>")
    return text


def build_report(settings, hw):
    lines = [f"Misa {MISA_VERSION} diagnostic report {time.strftime('%Y-%m-%d %H:%M')}", ""]
    lines.append(f"OS: {hw.get('os')} {hw.get('arch')}; Python {platform.python_version()}")
    lines.append(f"CPU: {hw['cpu']['name']} ({hw['cpu']['physical_cores']} cores); RAM {human_mb(hw['ram']['total_mb'])}")
    for g in hw.get("gpus") or []:
        lines.append(f"GPU: {g.get('name')} {human_mb(g.get('vram_mb'))} vendor={g.get('vendor')} gfx={g.get('gfx', '-')}")
    st = load_state()
    lines.append(f"Engine: {json.dumps(st.get('engine') or {})}")
    lines.append(f"Torch: {json.dumps(st.get('torch') or {})}")
    lines.append(f"Devices seen by PyTorch: {json.dumps((hw.get('engine_devices') or {}).get('devices'))}")
    lines.append("")
    lines.append("Settings: " + json.dumps({k: v for k, v in settings.items()}, sort_keys=True))
    mi = current_model_info(settings)
    if mi:
        lines.append("Model: " + json.dumps({k: mi.get(k) for k in ("name", "family", "dtype", "weights_mb", "all_in_one", "error")}))
        plan = compute_plan(settings, hw, mi)
        lines += ["Plan:"] + ["  " + ln for ln in plan_summary(plan, mi)] + ["  note: " + n for n in plan["notes"]]
    m3, miss3 = models_3d(settings)
    lines.append("3D models: " + json.dumps({r: {"name": m["name"], "mb": round(m["mb"]), "int8": m.get("int8")}
                                             for r, m in m3.items()}) + (f" missing={miss3}" if miss3 else ""))
    lines.append(f"Blender: {tool_version(settings, 'blender')}; Godot: {tool_version(settings, 'godot')}; "
                 f"3D fixes: {json.dumps(st.get('fixes_3d') or {})}")
    for aid, q in list_assets()[:3]:
        lines.append(f"Asset {aid}: {q.get('verdict')} fails={q.get('fails')} warnings={q.get('warnings')} "
                     f"generate={json.dumps(load_json(os.path.join(PATHS.assets, aid, 'spec.json'), {}).get('generate'))}")
    lines += ["", "Findings:"] + [f"  [{lv}] {tx}" for lv, tx in health_findings(settings, hw)]
    lines += ["", "Updates: " + json.dumps((st.get("updates") or {}).get("log", [])[-5:])]
    lines += ["", "Last 60 lines of the ComfyUI log:", tail(PATHS.server_log, 60)]
    return redact_report("\n".join(lines))


def act_report(settings, hw):
    text = build_report(settings, hw)
    p = os.path.join(PATHS.logs, "misa-report.txt")
    if RT.read_only:
        print(text)
        return
    os.makedirs(PATHS.logs, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    ok(f"Saved to {rel_to_root(p)} (paths, user and host names removed).")
    pause()


HELP = """Misa {ver} - local AI 3D game assets (Pixal3D/TRELLIS.2 in ComfyUI, Blender, Godot), offline and self-adjusting

Menu
  1  Create a character  reference pictures -> textured game model (GLB) with previews, a .blend and a QA report
  2  ComfyUI GUI    ComfyUI's own node editor in your browser (Enter in this window closes it)
  3  Server         ComfyUI in the background for other programs (API at http://127.0.0.1:8188)
  4  Pictures       prompt to 3D (reference pictures first, you pick one), make pictures, run saved workflows
  5  Models         the TRELLIS.2 3D set and picture models: pick, check, download (SHA256-checked)
  6  Godot/Blender  send an asset to your Godot project, open it in Godot, check an asset again, install/update,
                    rig a character
  7  Update         ComfyUI (tested, rolled back if it fails), PyTorch, custom nodes, Misa itself
  8  Settings       every option (3D resolution, triangle budget, texture size, size in metres ...), custom nodes
  9  Help           this text
  10 Status         what runs, what is wrong and what to do
  11 Test           GPU check (send its log), quick/full self-test, Tune

Command line
  ./misa.sh <number>                 open that menu item
  ./misa.sh --make3d PICTURE [--name NAME] [--seed N] [--res 512|1024|1536] [--faces N] [--texture-size N]
                     [--no-texture] [--size-m METRES] [--engine3d pixal3d|trellis2]
                     [--kind auto|character|object] [--master] [--precision int8|bf16] [--no-rig] [--send]
                                     picture (or a turnaround sheet) -> assets/<name>_001/exports/<name>_001.glb
  ./misa.sh --prompt3d "a courier with a ponytail" --kind character [--count N] [--seed N] [...]   prompt -> pictures -> 3D (needs a picture model)
  ./misa.sh --make3d NAME.zip | FOLDER | NAME_front.png      views named NAME_front/_left/_back/_right.png together
  ./misa.sh --picture-prompt         the prompt to give an image AI so its pictures suit Misa (also menu 9 -> P)
  ./misa.sh --send ASSET [--godot-project PATH]   copy an asset's GLB into your Godot project (res://assets/misa/)
  ./misa.sh --resume ASSET [--size-m METRES] [--profile FILE|off]   reuse verified character stages and repeat Godot checks
  ./misa.sh --recheck ASSET          run Blender, the Godot import check and QA again on an asset
  ./misa.sh --rig ASSET              a standing character -> exports/ASSET_rigged.glb: quad mesh, skeleton with Godot's
                                     humanoid bones, idle/walk/run (new characters get this by themselves)
  ./misa.sh --cancel                 stop the 3D job that runs in this folder (from another window or program)
  ... --jsonl                        for other programs: any 3D command above with one JSON object per line as its output
                                     (progress, messages, and the result last); docs/ADDON.md
  ./misa.sh --install-tools          download (or update) Misa's own Blender and Godot
  ./misa.sh --generate "prompt" [--seed N] [--count N] [--steps N] [--size WxH] [--neg "..."] [--model FILE]
  ./misa.sh --generate "prompt" --init picture.png [--denoise 0.6]   change a picture (0.1 = a little, 1 = all)
  ./misa.sh --workflow FILE.json ["prompt"]
  ./misa.sh --gpu-check              the first thing on a new PC: card, driver, PyTorch, timed renders, one log file
  ./misa.sh --uninstall              remove ComfyUI, Blender, Godot and caches (models, assets, settings stay)
  ./misa.sh --status [--json] | --report | --scan | --update | --selftest gpu|quick|full|tune
  ./misa.sh --yes <number>           answer every question with its default
  ./misa.sh --rollback [N]           restore an earlier Misa (works even if misa.py is broken)
  ./misa.sh --version | --help

Folders: assets/ (one folder per 3D model), models/ (ComfyUI layout), outputs/, inputs/, workflows/, config/, logs/,
bin/ (ComfyUI + Python, Blender, Godot), versions/. More: README.md and docs/."""


PICTURE_PROMPT = """Create 3D-modeling reference images of: [ASSET NAME] - [DESCRIPTION]
Asset type: [character | monster/creature]

DELIVERY
- 4 separate PNG files, one view each (never several views in one image):
    [asset-name]_front.png
    [asset-name]_left.png
    [asset-name]_back.png
    [asset-name]_right.png
  asset-name: lowercase letters, digits and underscores only (e.g. sana, cave_troll).
- If you can send files as a bundle, put the 4 PNGs in [asset-name].zip with no folders inside.
- If you can only make one image, make [asset-name]_front.png alone.

THE FOUR VIEWS (all four show the same moment, same pose, same scale, same position)
- front: the asset faces the camera.
- left: the asset turned so its OWN LEFT side faces the camera (it looks toward the image's left edge).
- back: the asset seen from directly behind.
- right: its OWN RIGHT side faces the camera (it looks toward the image's right edge).

EVERY IMAGE
- Square, 2048 x 2048 px (at least 1024), PNG.
- Exactly one asset, the whole of it in view, nothing cut off, centred, filling about 85-90% of the
  image in its largest direction, at the same size in every view.
- Camera at the asset's mid-height, perfectly level, straight on, long lens (no perspective distortion,
  no tilt, no three-quarter angle, no close-ups).
- Plain flat light-grey background (or fully transparent). No floor, ground, cast shadow, text,
  labels, arrows, frame, watermark or second object.
- Soft, even studio lighting from the front. No strong highlights, dark shadows, rim light, fog,
  glow, motion blur, particles or depth-of-field blur.
- Crisp detail in the face, eyes, hands, claws, edges, trims and small parts.
- Identical design, colours, materials and proportions in all four views.

BY ASSET TYPE
- Character / humanoid: A-pose, arms 30-45 degrees from the body, hands open with fingers slightly
  apart, legs slightly apart, feet flat and fully visible. Neutral face, mouth closed, eyes open,
  looking straight ahead. Keep a visible gap between arms and torso. Keep the hairline and eyes clear.
  Separate sleeves from capes where possible. Omit removable accessories unless requested.
- Monster / creature: neutral standing pose on all its legs, limbs slightly apart so none overlap
  in the front view, mouth closed, tail, wings and tentacles relaxed and visible (wings half-open),
  feet or paws fully visible. For a four-legged creature the left and right views are the most important.

DO NOT
- Do not put several views, a turnaround sheet, a colour palette or notes in one image.
- Do not add a pedestal, a base, a ground plane or a scene."""
PICTURE_PROMPT_USE = """Give Misa the result: ./misa.sh --make3d NAME.zip (or the folder, or NAME_front.png). The four views
are used together with Pixal3D multi-view (menu 5 downloads it); with TRELLIS.2 only the front is used."""


def act_help(settings, hw):
    print(HELP.format(ver=MISA_VERSION))
    if ask("P + Enter = the prompt for image AIs (3D-ready pictures); Enter = back", "").strip().lower() == "p":
        print_picture_prompt()
        pause()


def print_picture_prompt():
    """The prompt to give an image AI so its pictures suit Misa (also in docs/PICTURE-PROMPT.md)."""
    print(c("  Prompt for image AIs", "b") + c("  (copy everything between the lines; fill in the [ ] parts)", "dim"))
    print("-" * 100 + "\n" + PICTURE_PROMPT + "\n" + "-" * 100)
    print(PICTURE_PROMPT_USE)


# --------------------------------------------------------------------------
# Manual settings
# --------------------------------------------------------------------------
SETTING_ROWS = [  # (label, key, advanced)
    ("3D: resolution (detail vs memory)", "res3d", False), ("3D: triangle budget", "faces_3d", False),
    ("3D: textures", "texture_3d", False), ("3D: texture size", "texture_size_3d", False),
    ("3D: normal + AO maps", "bake_3d", False), ("3D: size in metres", "size_m", False),
    ("3D: size means", "size_axis_3d", False), ("3D: remove the background", "remove_bg_3d", False),
    ("3D: preview pictures", "previews_3d", False), ("Godot project folder", "godot_project", False),
    ("Folder inside the Godot project", "godot_folder", False),
    ("Picture model", "model", False), ("PyTorch backend", "backend", False), ("Memory mode", "vram_mode", False),
    ("Weight precision", "weights", False), ("Picture width", "width", False), ("Picture height", "height", False),
    ("Steps", "steps", False), ("CFG (guidance)", "cfg", False), ("Sampler", "sampler", False),
    ("Scheduler", "scheduler", False), ("Pictures per job (batch)", "batch", False),
    ("Default negative prompt", "negative", False), ("LoRA", "lora", False), ("LoRA strength", "lora_strength", False),
    ("Tiled decode", "vae_tiled", False), ("Open finished pictures", "open_images", False),
    ("Automatic ComfyUI updates", "auto_update", False), ("Misa self-update check", "misa_update", False),
    ("Offline mode", "offline", False), ("Load custom nodes", "custom_nodes", False),
    ("3D: TRELLIS.2 file", "model_3d", True), ("3D: engine", "engine_3d", True), ("Legacy CLI: asset kind", "kind_3d", True),
    ("3D: rig characters", "rig_3d", True), ("3D: colours from the picture", "match_picture_3d", True), ("Blender program", "blender", True), ("Godot program", "godot", True),
    ("AMD hipBLASLt", "hipblaslt", True), ("Misa update source", "misa_origin", True),
    ("Attention", "attention", True), ("VAE precision", "vae_precision", True), ("Reserve graphics memory (GB)", "reserve_vram_gb", True),
    ("Text encoders (override)", "text_encoders", True), ("VAE file (override)", "vae_file", True),
    ("Live preview", "preview", True), ("ComfyUI-Manager", "manager", True), ("Python for ComfyUI", "python", True),
    ("PyTorch channel", "torch_channel", True), ("Host", "host", True), ("Port", "port", True),
    ("GUI close: server", "keep_server", True), ("Extra ComfyUI options", "extra_comfy_args", True),
    ("Pictures in dated folders", "date_folders", True),
]


def _fmt(v):
    return ("on" if v else "off") if isinstance(v, bool) else (str(v) if str(v) != "" else "(none)")


def edit_setting(settings, hw, key):
    cur = settings.get(key)
    if key == "model":
        return select_model(settings, hw)
    if key == "model_3d":
        items = sorted(scan_3d().get("trellis2", []), key=lambda m: m["name"])
        if not items:
            info("No TRELLIS.2 model in models/diffusion_models/ (menu 5 downloads it).")
            return
        i = choose("TRELLIS.2 file", ["(automatic: the INT8 file)"] + [f"{m['name']}  ({human_mb(m['mb'])}"
                                                                         f"{', INT8' if m.get('int8') else ''})" for m in items])
        if i is not None:
            settings["model_3d"] = "" if i == 0 else rel_to_root(items[i - 1]["path"])
        return
    if key == "godot_project":
        v = ask_picture("Godot project folder (the one with project.godot; empty = none)")
        why = godot_project_problem(v) if v else None
        if why:
            err(why)
            return
        settings["godot_project"] = os.path.abspath(v) if v else ""
        return
    if key == "lora":
        loras = [comfy_name(p) for p in _walk_models("loras")]
        if not loras:
            info("No LoRA files in models/loras/.")
            return
        i = choose("LoRA", ["(none)"] + loras)
        if i is not None:
            settings["lora"] = "" if i == 0 else loras[i - 1]
        return
    if isinstance(DEFAULT_SETTINGS[key], bool):
        settings[key] = not cur
        return
    if key in SETTING_CHOICES:
        opts = list(SETTING_CHOICES[key])
        i = choose(key, opts, default=opts.index(cur) + 1 if cur in opts else 1)
        if i is not None:
            settings[key] = opts[i]
        return
    v = ask(f"{key} (current: {_fmt(cur)}; 'auto' or empty = default)", "")
    if v == "":
        settings[key] = DEFAULT_SETTINGS[key]
        return
    val = int(v) if isinstance(DEFAULT_SETTINGS[key], int) and is_uint(v) else v
    why = setting_problem(key, val)
    if why:
        err(f"{key}: {why}")
        return
    settings[key] = val


def act_settings(settings, hw):
    while True:
        clear()
        print(c("  Manual Settings", "b") + c("  (anything not 'auto' wins over Misa's own choice)", "dim"))
        rows = [r for r in SETTING_ROWS if settings.get("show_advanced") or not r[2]]
        mi = current_model_info(settings)
        plan = compute_plan(settings, hw, mi)
        for i, (label, key, _) in enumerate(rows, 1):
            v = settings.get(key)
            shown = model_display(settings) if key == "model" else _fmt(v)
            auto_now = ""
            if v == "auto":
                auto_now = {"width": plan["gen"]["width"], "height": plan["gen"]["height"], "steps": plan["gen"]["steps"],
                            "cfg": plan["gen"]["cfg"], "sampler": plan["gen"]["sampler"], "scheduler": plan["gen"]["scheduler"],
                            "weights": plan["gen"]["weights"], "vram_mode": plan["vram_mode"],
                            "vae_tiled": "on" if plan["gen"]["vae_tiled"] else "off",
                            "backend": plan["backend"]}.get(key, "")
            print(f"   {c(str(i).rjust(2) + '.-', 'cyn')} {label:<30} {shown}" + (c(f"  (now {auto_now})", "dim") if auto_now != "" else ""))
        n = len(rows)
        actions = [("Show the plan and why", lambda: (print("\n".join("  " + x for x in plan_summary(plan, mi) + ["note: " + y for y in plan["notes"]])), pause())),
                   ("Repair engine (reinstall PyTorch + packages)", lambda: repair_engine(settings, hw)),
                   ("Diagnostic report", lambda: act_report(settings, hw)),
                   ("Roll back Misa", lambda: act_rollback_misa(settings, hw)),
                   ("Reset all settings", lambda: reset_settings(settings)),
                   ("Hide advanced" if settings.get("show_advanced") else "Show advanced",
                    lambda: settings.__setitem__("show_advanced", not settings.get("show_advanced"))),
                   ("Free disk space (caches, leftovers)", lambda: act_free_space(settings)),
                   ("Custom nodes (ComfyUI node packs)", lambda: act_nodes(settings, hw))]
        for j, (label, _) in enumerate(actions, n + 1):
            print(f"   {c(str(j).rjust(2) + '.-', 'cyn')} {label}")
        print(f"   {c(' 0.-', 'cyn')} Back")
        v = ask("Change which", "")
        if v in ("", "0", "q"):
            save_settings(settings)
            return
        if not is_uint(v) or not 1 <= int(v) <= n + len(actions):
            continue
        k = int(v)
        if k <= n:
            edit_setting(settings, hw, rows[k - 1][1])
            if rows[k - 1][1] in PROFILE_KEYS:
                remember_profile(settings)
        else:
            actions[k - n - 1][1]()
        save_settings(settings)
        if RT.noninteractive:
            return


def repair_engine(settings, hw):
    py = engine_python()
    if not py or not py_version(py):
        result = install_engine(settings, hw)
        pause()
        return result
    stop_server(settings, quiet=True)
    try:
        install_torch(py, effective_backend(settings, hw), settings, hw)
        install_requirements(py, settings)
        node_requirements(py, settings)
        probe = probe_torch(py, settings, hw)
        record_engine(settings, hw, py, probe=probe)
        _report_devices(probe, effective_backend(settings, hw))
    except RuntimeError as e:
        err(str(e))
        pause()
        return False
    pause()
    return True


def dir_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(root, f)).st_size
    return total


def act_uninstall(settings, confirmed=False):
    """Remove what Misa installed (ComfyUI, its Python, PyTorch, caches, menu entries). Models, pictures, workflows,
    settings and custom nodes stay; after this the folder can simply be deleted, or Misa re-installs on next start."""
    apps = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "applications", "misa.desktop")
    desk = os.path.join(os.path.expanduser("~/Desktop"), "Misa.desktop")
    targets = [(p, label) for p, label in ((PATHS.bin, "ComfyUI, its Python, PyTorch, Blender, Godot and the download cache (bin/)"),
                                           (PATHS.runtime, "Misa's portable Python (runtime/)"),
                                           (PATHS.temp_dir, "ComfyUI's temporary files"),
                                           (PATHS.tool_home, "Blender's and Godot's settings and caches (data/tool-home/)"),
                                           (PATHS.godot_check, "the scratch Godot project of the import check"))
               if os.path.exists(p) and (os.path.islink(p) or os.listdir(p))]   # empty folders Misa re-creates do not count
    entries = [f for f in (apps, desk) if os.path.isfile(f) and PATHS.root in read_small(f)]
    if not targets and not entries:
        ok("Nothing to remove: the engine is not installed.")
        return True
    print(c("  Uninstall", "b") + "  removes:")
    for p, label in targets:
        print(f"   - {label}: {human_mb(dir_size(p) / 2**20)}")
    for f in entries:
        print(f"   - menu/desktop entry {f}")
    print("  Kept: assets/ (your 3D models), models/, outputs/, inputs/, workflows/, config/, logs/, custom nodes (moved to custom_nodes-kept/;\n"
          "  a later install puts them back).")
    if not confirmed and not yes("Remove these now?", False):
        info("Nothing was removed.")
        return False
    stop_server(settings, quiet=True)
    if os.path.isdir(PATHS.custom_nodes):
        keep = [n for n in os.listdir(PATHS.custom_nodes) if n not in ("__pycache__", "example_node.py.example",
                                                                         "websocket_image_save.py")]
        if keep:
            dest = os.path.join(PATHS.root, "custom_nodes-kept")
            os.makedirs(dest, exist_ok=True)
            stuck = []
            for n in keep:
                target = os.path.join(dest, n)
                if os.path.exists(target):
                    target += "-" + _stamp()
                try:
                    shutil.move(os.path.join(PATHS.custom_nodes, n), target)
                except OSError as e:
                    stuck.append(f"{n} ({e})")
            if stuck:
                err("These custom nodes could not be moved out, so nothing was removed: " + "; ".join(stuck))
                return False
            info(f"Custom nodes moved to {rel_to_root(dest)}/.")
    failed = []
    for p, _ in targets:
        shutil.rmtree(p, ignore_errors=True)
        if os.path.exists(p):
            failed.append(p)
    for f in entries:
        with contextlib.suppress(OSError):
            os.remove(f)
    st = load_state()
    for k in ("engine", "torch", "server", "gpu_check"):
        st.pop(k, None)
    save_state(st)
    if failed:
        err("Could not remove: " + ", ".join(rel_to_root(p) for p in failed) + " (in use, or no permission).")
        return False
    ok("Removed. Your models and pictures are untouched; delete the whole Misa folder to remove everything, "
       "or start Misa again to re-install.")
    return True


def rocm_other_card_files():
    """([gfx, ...], [paths], own gfx) of installed rocm-sdk-device-* packages for cards other than this one (an
    older Misa, or PyTorch's own dependency list, installed all ~25 of them), or None. Only offered when this card's
    own package is installed, so removing the others cannot break PyTorch here."""
    g = pick_gpu(load_hw_cache() or {}) or {}
    own = str(g.get("gfx") or "")
    py = engine_python()
    if g.get("vendor") != "amd" or not own or not py:
        return None
    site = run_quiet([py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], timeout=60).strip().splitlines()
    site = site[-1] if site else ""
    if not site or not os.path.isdir(site):
        return None
    infos = {}
    for d in os.listdir(site):
        m = re.fullmatch(r"rocm_sdk_device_(gfx[0-9a-f]+)-[^/]+\.dist-info", d)
        if m:
            infos[m.group(1)] = os.path.join(site, d)
    if own not in infos or len(infos) < 2:
        return None
    real_site = os.path.realpath(site)

    def record(info_dir):
        out = []
        with contextlib.suppress(OSError):
            with open(os.path.join(info_dir, "RECORD"), encoding="utf-8", errors="replace") as f:
                for row in f:
                    rel = row.rsplit(",", 2)[0] if row.count(",") >= 2 else row.strip()
                    out.append((rel, os.path.realpath(os.path.join(site, rel))))
        return out
    keep = {p for _, p in record(infos[own])}
    names, paths = [], []
    for gfx, info_dir in sorted(infos.items()):
        if gfx == own:
            continue
        names.append(gfx)
        paths += [p for rel, p in record(info_dir) if p.startswith(real_site + os.sep) and p not in keep
                  and os.path.isfile(p) and ".dist-info" not in rel]
        paths.append(info_dir)
    return names, paths, own


def space_items():
    """What can be removed safely: (label, paths, bytes). Nothing a person made (models, pictures, workflows) is listed."""
    items = []

    def add(label, paths):
        paths = [p for p in paths if os.path.exists(p)]
        size = sum(dir_size(p) if os.path.isdir(p) else os.path.getsize(p) for p in paths)
        if size:
            items.append((label, paths, size))
    add("download cache for PyTorch and packages (bin/pip-cache; a repair then downloads again)", [PATHS.pip_cache])
    add("ComfyUI's temporary files", [PATHS.temp_dir])
    add("leftover test pictures (Tune, self-test, GPU check)", [os.path.join(PATHS.outputs, d) for d in ("misa-tune", "misa-check")])
    add("unfinished downloads (*.part)", glob.glob(os.path.join(PATHS.models, "**", "*.part"), recursive=True))
    add("broken Python copies set aside", glob.glob(os.path.join(PATHS.runtime, "python.broken-*")))
    add("Misa versions that failed (versions/failed-*)", glob.glob(os.path.join(PATHS.versions, "failed-*.py")))
    add("the GPU check's test model (rebuilt when needed)", [os.path.join(PATHS.models, TINY_CKPT_REL)])
    st = load_state()
    for tool in ("blender", "godot"):
        prev = (st.get(tool + "_prev") or {}).get("version")
        cur = (st.get(tool) or {}).get("version")
        if prev and prev != cur:
            add(f"the previous {TOOL_LABEL[tool]} {prev} (kept to go back to)", [os.path.join(PATHS.bin, tool, prev)])
        add(f"unfinished {TOOL_LABEL[tool]} downloads and unpacking leftovers",
            glob.glob(os.path.join(PATHS.bin, tool, "*.part")) + glob.glob(os.path.join(PATHS.bin, tool, ".extract-*")))
    add("Blender's and Godot's caches and the scratch import-check folders",
        [os.path.join(PATHS.tool_home, "cache"), PATHS.godot_check, os.path.join(PATHS.data, "blender-check")])
    add("3D models ComfyUI saved that never became an asset (outputs/misa-3d)", [os.path.join(PATHS.outputs, "misa-3d")])
    other = rocm_other_card_files()
    if other:
        add(f"PyTorch's GPU libraries for other AMD card generations ({', '.join(other[0])}; this card uses {other[2]})",
            other[1])
    add("old logs (misa-selftest-*, misa-gpu-check-* except the newest)",
        sorted(glob.glob(os.path.join(PATHS.logs, "misa-selftest-*.txt")))[:-1]
        + sorted(glob.glob(os.path.join(PATHS.logs, "misa-gpu-check-*.txt")))[:-1])
    return items


def act_free_space(settings):
    items = space_items()
    if not items:
        ok("Nothing to clean up.")
        return pause()
    print(c("  Free disk space", "b") + "  (3D assets, models, pictures, workflows and settings are never touched)")
    labels = [f"{label}: {human_mb(size / 2**20)}" for label, _, size in items]
    labels.append(f"All of the above: {human_mb(sum(x[2] for x in items) / 2**20)}")
    i = choose("Remove which", labels)
    if i is None:
        return
    chosen = items if i == len(items) else [items[i]]
    if not yes(f"Remove {human_mb(sum(x[2] for x in chosen) / 2**20)}?", True):
        return
    if any(PATHS.temp_dir in x[1] for x in chosen) and own_server_alive():
        stop_server(settings, quiet=True)
    for _, paths, _ in chosen:
        for p in paths:
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
            else:
                with contextlib.suppress(OSError):
                    os.remove(p)
    RT.model_cache.clear()
    ok("Done.")
    pause()


def reset_settings(settings):
    if yes("Reset every setting to its default (models and pictures stay)?", False):
        model = settings.get("model")
        for k in DEFAULT_SETTINGS:
            settings[k] = DEFAULT_SETTINGS[k]
        settings["model"] = model
        ok("Settings reset.")


# --------------------------------------------------------------------------
# Main menu
# --------------------------------------------------------------------------
MENU = [
    ("Create a character from pictures (Godot)", act_make3d),
    ("ComfyUI GUI (node editor in the browser)", act_gui),
    ("ComfyUI server in the background (API)", act_server),
    ("Pictures: prompt to 3D, make pictures, saved workflows", act_pictures),
    ("Models", act_models),
    ("Godot and Blender", act_godot),
    ("Update", act_update),
    ("Manual Settings", act_settings),
    ("Help", act_help),
    ("Status and health", act_status),
    ("Test everything / Tune", act_selftest),
    ("Plan or resume unattended setup", lambda s,h: setup_wizard(s,h)),
]


def header(settings, hw):
    g = pick_gpu(hw)
    print(c(f"  Misa {MISA_VERSION}", "b", "mag") + c("  pictures to game-ready 3D for Godot, on this PC", "dim"))
    print(c(f"  {hw['cpu']['name']}, {human_mb(hw['ram']['total_mb'])} RAM, "
            + (f"{g['name']} {human_mb(g.get('vram_mb'))}" if g else "no graphics card") + " | engine: "
            + (f"ComfyUI {comfy_version()}" if engine_installed() else "not installed"), "dim"))
    srv = server_status(settings)
    m3, miss3 = models_3d(settings)
    print("  3D: " + (c("ready", "grn") + f" ({m3['trellis2']['name']})" if not miss3 else c(f"{len(miss3)} model file(s) missing (menu 5)", "yel"))
          + f"   Blender: {tool_version(settings, 'blender') or c('none', 'dim')}   Godot: {tool_version(settings, 'godot') or c('none', 'dim')}"
          + (f"   project: {os.path.basename(settings['godot_project'].rstrip(os.sep))}" if settings.get("godot_project") else ""))
    print("  Picture model: " + c(model_display(settings), "cyn") + "   Server: " +
          {"ours": c("running", "grn"), "starting": c("starting", "yel"), "foreign": c("port used by another program", "yel"),
           "stopped": c("stopped", "dim")}[srv])
    ts = tune_status(settings, g)
    if RT.update_note:
        print(c("  " + RT.update_note, "yel"))
    if ts == "untuned" and g and settings.get("model") and engine_installed():
        print(c("  Tip: menu 11 -> Tune measures the fastest layout for this model on your card.", "dim"))
    print()


def setup_queue_path():
    return os.path.join(PATHS.conf, "setup-queue.json")


def file_digest(path, like):
    """Checksum of a file, of the same kind as `like` (SHA256, or SHA512 when that is 128 characters long)."""
    h = hashlib.new("sha512" if len(like) == 128 else "sha256")
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_files(settings, tasks):
    """Every file the chosen parts need, for somebody who fetches them by hand: a list of {task, name, url, page, size,
    digest, folder}. digest is None when it cannot be looked up now; collect_downloads tries again."""
    picks, out = {s["id"]: s for s in STARTER}, {}
    for key in tasks:
        for repo, path, folder in picks.get(key, {}).get("files", []):
            name = os.path.basename(path)
            if name in out or os.path.isfile(os.path.join(PATHS.models, folder, name)):
                continue
            rev, sha, size = HF_PINNED.get((repo, path)) or (None, None, 0)
            if not rev:
                try:
                    rev = hf_revision(repo)
                    size, sha = hf_file_info(repo, path, rev)
                except (RuntimeError, *NET_ERRORS) as e:       # busy or offline: the checksum is looked up when the file is there
                    dbg(f"checksum of {path}", e)
                    rev, size, sha = "main", 0, None
            out[name] = dict(task=key, name=name, lookup=[repo, path, rev], url=f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(path)}?download=true",
                             page=f"https://huggingface.co/{repo}/blob/{rev}/{urllib.parse.quote(path)}", size=size, digest=sha,
                             folder="models/" + folder)
        if key in ("blender", "godot"):
            ver, url, sums = latest_blender() if key == "blender" else latest_godot()
            name = url.rsplit("/", 1)[-1]
            out[name] = dict(task=key, name=name, url=url, page=sums, size=0, digest=published_sum(sums, name),
                             folder="bin/" + key, version=ver)
    return list(out.values())


def engine_commands(settings, hw):
    """The commands that put ComfyUI and PyTorch where Misa looks for them. Setup then finds them and adds what is missing."""
    backend = effective_backend(settings, hw)
    chosen, req, _ = torch_choice(backend, pick_gpu(hw), driver_info(hw))
    idx = (chosen or torch_indexes(backend, settings.get("torch_channel")))[0]
    where = f" {'--extra-index-url' if backend == 'cuda' else '--index-url'} {idx}" if idx else ""
    return [f"cd {shlex.quote(PATHS.root)}",
            f"git clone --depth 1 --branch {latest_comfy_tag()} {COMFY_GIT} bin/ComfyUI",
            f"{shlex.quote(system_python() or 'python3')} -m venv bin/venv",
            f"bin/venv/bin/python -m pip install {shlex.quote(req)} torchvision torchaudio{where}",
            "bin/venv/bin/python -m pip install -r bin/ComfyUI/requirements.txt"]


def setup_page(files, commands):
    """downloads/DOWNLOADS.html: what to fetch, from where, how to check it. Plain HTML without scripts or outside parts."""
    from html import escape as e
    rows = "".join(
        f"<tr><td><a href=\"{e(f['url'])}\">{e(f['name'])}</a></td><td>{f['size'] / 1e9:.2f} GB</td>" .replace("0.00 GB", "see site")
        + f"<td>{e(f['url'].split('/')[2])}<br><a href=\"{e(f['page'])}\">{'checksum list' if f['task'] in ('blender', 'godot') else 'page of the file'}</a></td>"
        f"<td><code>{e(f['digest'] or 'looked up by Misa when you continue')}</code></td></tr>\n" for f in files)
    text = ("<!DOCTYPE html><html lang=\"en\"><meta charset=\"utf-8\"><title>Misa: files to download</title><style>"
            "body{font:16px/1.5 sans-serif;max-width:70em;margin:2em auto;padding:0 1em}td,th{border:1px solid #999;padding:.4em;text-align:left;"
            "vertical-align:top}table{border-collapse:collapse}code{font-size:12px;word-break:break-all}pre{background:#8882;padding:1em;overflow:auto}</style>"
            "<h1>Files to download for Misa</h1><ol><li>Download the files below with your browser or any download program. Do not rename or unpack them.</li>"
            f"<li>Put them all into this folder: <code>{e(PATHS.downloads)}</code></li>"
            "<li>Start Misa again (or choose menu 12). It compares every file with the checksum below, puts it in its place and goes on.</li></ol>"
            "<p>Nothing has to be complete at once: Misa says what is still missing.</p>"
            f"<table><tr><th>File</th><th>Size</th><th>From</th><th>SHA256 (Godot: SHA512)</th></tr>\n{rows}</table>")
    if commands:
        text += ("<h2>ComfyUI and PyTorch</h2><p>These are not single files but a program and about a hundred Python packages. Misa can fetch them "
                 "from github.com, download.pytorch.org and pypi.org when you continue, into its own folder only. Or run these commands yourself "
                 "first; Misa finds the result" + (" (on AMD they fetch the libraries of every card generation, several GB more than Misa does)" if "/rocm" in " ".join(commands) else "") + ":</p><pre>" + e("\n".join(commands)) + "</pre>")
    path = os.path.join(PATHS.downloads, "DOWNLOADS.html")
    os.makedirs(PATHS.downloads, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "</html>\n")
    return path


def collect_downloads(plan):
    """Check the files in downloads/ against the list and put the models in their place. Returns (names still missing,
    {tool: (version, archive, digest)}). A wrong or unfinished file is left alone and named."""
    missing, tools = [], {}
    have = {}
    for name in sorted(os.listdir(PATHS.downloads)) if os.path.isdir(PATHS.downloads) else []:
        have.setdefault(re.sub(r" ?\(\d+\)(?=\.)", "", name), []).append(os.path.join(PATHS.downloads, name))    # "file (1).zip"
    for f in plan.get("files") or []:
        name, tool = os.path.basename(f["name"]), f["task"] in ("blender", "godot")
        if plan["results"].get(f["task"]) == "done":
            continue
        dest = os.path.join(PATHS.root, *f["folder"].split("/"), name)
        if not tool and os.path.isfile(dest):
            continue
        for path in have.get(name, []):
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            if not f["digest"]:
                with contextlib.suppress(RuntimeError, *NET_ERRORS):
                    f["size"], f["digest"] = hf_file_info(*f["lookup"])
            if not f["digest"]:
                warn(f"{os.path.basename(path)}: its checksum cannot be looked up now. Try again later. It was not used.")
                continue
            size = os.path.getsize(path)
            if f["size"] and size != f["size"]:
                warn(f"{os.path.basename(path)}: {human_mb(size / 2**20)} of {human_mb(f['size'] / 2**20)}. The download is not finished.")
                continue
            info(f"Checking {os.path.basename(path)} ...")
            if file_digest(path, f["digest"]) != f["digest"]:
                warn(f"{os.path.basename(path)} does not match its checksum. Download it again. It was not used.")
                continue
            if tool:
                tools[f["task"]] = (f["version"], path, f["digest"])
            else:
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                os.replace(path, dest)
            ok(f"{name} is right.")
            break
        else:
            missing.append(name)
    return missing, tools


def setup_by_hand(settings, hw, plan):
    """Go on with files the owner downloaded: check them, then install what is there."""
    missing, tools = collect_downloads(plan)
    waiting = set()
    if missing:
        info("Still missing: " + ", ".join(missing))
        info("The list with the links: " + os.path.join(PATHS.downloads, "DOWNLOADS.html"))
        i = choose("What now", ["Stop here; I get the missing files and come back", "Install what is there now", "Misa downloads the missing files"], default="")
        if i in (None, 0):
            return
        if i == 1:
            waiting = {f["task"] for f in plan["files"] if f["name"] in missing}
    if "engine" in plan["tasks"] and plan["results"].get("engine") != "done" and not engine_installed():
        if not yes("ComfyUI and PyTorch: may Misa get what is missing from github.com, download.pytorch.org and pypi.org?", True):
            waiting |= {"engine", "check"}
    setup_execute(settings, hw, plan, waiting=waiting, tools=tools)


def setup_execute(settings, hw, plan, waiting=(), tools=None):
    """Only run confirmed actions. Checkpoint each result before moving on. waiting: parts whose files the owner still
    has to fetch. tools: Blender and Godot archives the owner fetched."""
    picks = {s["id"]:s for s in STARTER}
    def task(key):
        if key == "engine":
            return install_engine(settings,hw)
        if key == "repair":
            return repair_engine(settings,hw)
        if key in ("blender","godot"):
            local = (tools or {}).get(key)
            return bool(tool_exe(settings,key) or (install_tool(settings,key,local=local) if local else install_tool(settings,key)))
        if key == "check":
            return engine_installed() and act_gpu_check(settings,hw,confirmed=True,wait=False)
        item = picks[key]
        for repo,path,folder in item["files"]:
            dest = os.path.join(PATHS.models,folder,os.path.basename(path))
            pinned = HF_PINNED.get((repo,path))
            if pinned and os.path.exists(dest):
                if os.path.getsize(dest)!=pinned[2] or file_sha256(dest)!=pinned[1]:
                    raise RuntimeError("Existing model failed verification: "+os.path.basename(dest))
            else:
                download_model_file(repo,path,folder,unattended=True)
        if key not in STARTER_NOT_A_MODEL:
            _,path,folder = item["files"][0]                    # the model itself comes first, then its helpers
            switch_model(settings,rel_to_root(os.path.join(PATHS.models,folder,os.path.basename(path))))
            save_settings(settings)
        return True
    old = RT.noninteractive
    RT.noninteractive = True
    RT.setup_running = True
    try:
        for step,key in enumerate(plan["tasks"],1):
            if plan["results"].get(key)=="done":
                continue
            if key in waiting:
                plan["results"][key] = "waiting"
                continue
            name = {"engine":"ComfyUI and PyTorch","repair":"repair of ComfyUI's Python","check":"GPU check"}.get(key) or TOOL_LABEL.get(key) or \
                picks[key]["label"].split(" (")[0].split(": ")[0]
            info(f"Setup {step} of {len(plan['tasks'])}: {name}")
            try:
                outcome = "done" if task(key) else "failed"
            except (RuntimeError, *NET_ERRORS, subprocess.SubprocessError, ComfyError) as exc:
                outcome = "failed"
                warn(f"{key}: {exc}")
            plan["results"][key] = outcome
            if not save_json(setup_queue_path(),plan):
                raise RuntimeError("Could not save setup progress")
    finally:
        RT.noninteractive = old
        RT.setup_running = False
    failed = [k for k in plan["tasks"] if plan["results"].get(k)!="done"]
    save_json(os.path.join(PATHS.logs,"setup-report.json"),plan)
    if failed:
        warn("Setup incomplete: "+", ".join(failed)+". Resume with menu 12. See logs/setup-report.json")
    else:
        ok("Setup complete. See logs/setup-report.json")
    settings["wizard_fp"] = "" if failed else hw["fingerprint"]
    save_settings(settings)
    RT.setup_finished = True


def setup_wizard(settings, hw):
    if RT.noninteractive:
        return
    fp = hw["fingerprint"]
    old = load_json(setup_queue_path(),{})
    if (isinstance(old,dict) and old.get("host")==fp                    # also after an update of Misa
            and isinstance(old.get("tasks"),list) and isinstance(old.get("results"),dict)
            and all(isinstance(k,str) and k in ({"engine","repair","blender","godot","check"} |
                {entry["id"] for entry in STARTER}) for k in old["tasks"])
            and any(old["results"].get(k)!="done" for k in old["tasks"])):
        pending = [k for k in old["tasks"] if old["results"].get(k)!="done"]
        if old.get("files"):
            if yes("Check the files in "+rel_to_root(PATHS.downloads)+"/ and go on with setup?",True):
                return setup_by_hand(settings,hw,old)
            if not yes("Choose everything again from the start?",False):
                return
        elif yes("Resume unfinished setup ("+", ".join(pending)+")?",True):
            return setup_execute(settings,hw,old)
    tasks = []
    backend = effective_backend(settings,hw)
    info("Welcome to Misa")
    info("Choose everything first. Nothing downloads until final confirmation.")
    info(f"Installation folder: {PATHS.root}. Models: {PATHS.models}. Backend: {backend}.")
    installed = engine_installed()
    if not installed and yes("Install ComfyUI and PyTorch (several GB)?",True):
        tasks.append("engine")
    if installed:
        prior = (load_state().get("torch") or {}).get("backend")
        if (not py_version(engine_python()) or (prior and prior!=backend)) and yes("Repair engine for this device?",False):
            tasks.append("repair")
    models,missing = models_3d(settings)
    picks = {s["id"]:s for s in STARTER}
    for key in ("trellis2","pixal3d","pixal3d_mv","trellis2_bf16"):
        if key in models and not (key=="trellis2" and missing):
            continue
        if yes("Download "+picks[key]["label"]+"?",key=="trellis2" and bool(missing)):
            tasks.append(key)
    if "pixal3d" in tasks or "pixal3d_mv" in tasks:
        if missing and "trellis2" not in tasks:
            info("The selected Pixal3D model may still need shared TRELLIS.2 dependencies.")
    if not settings.get("model") and yes("Include an optional prompt-to-picture model?",False):
        choices = [s for s in STARTER if s["id"] not in STARTER_NOT_A_MODEL]
        i = choose("Picture model",[s["label"] for s in choices])
        if i is not None:
            tasks.append(choices[i]["id"])
    for key in ("blender","godot"):
        if not tool_exe(settings,key) and settings.get(key) in ("","auto") and yes("Install portable "+TOOL_LABEL[key]+"?",True):
            tasks.append(key)
    if (installed or "engine" in tasks) and yes("Run GPU check after installation?",True):
        tasks.append("check")
    if tasks:
        info("Looking up the download sizes ...")
    sizes = {key:starter_size(picks[key]) for key in tasks if key in picks}
    total = sum(size for size,_ in sizes.values())
    free = shutil.disk_usage(PATHS.root).free
    info("Queue: "+(", ".join(tasks) or "no downloads"))
    for key,(size,exact) in sizes.items():
        info(f"  {picks[key]['label'].split(' (')[0]}: {'' if exact else 'about '}{size/1e9:.1f} GB")
    info(f"All models together: {'' if all(e for _,e in sizes.values()) else 'about '}{total/1e9:.1f} GB. Free: {free/1e9:.0f} GB. "
         "ComfyUI, PyTorch, Blender and Godot need several GB more.")
    if total>20e9:
        info("This can take hours. Setup shows each file with its progress and the time left.")
    places = [("engine","github.com/Comfy-Org (ComfyUI), download.pytorch.org (PyTorch), pypi.org (Python packages)"),("blender","download.blender.org"),
              ("godot","github.com/godotengine")]
    places = (["huggingface.co (models)"] if sizes else [])+[text for key,text in places if key in tasks]
    if places:
        info("Everything comes from the makers' own pages: "+", ".join(places)+".")
        info("Every model and program file is compared with its published checksum. All of it stays in the installation folder.")
    if total>free:
        warn("Insufficient disk space for the selected models.")
        return
    if not tasks:                 # an unfinished queue stays for menu 12; the questions do not come back at every start
        settings["wizard_fp"] = fp
        save_settings(settings)
        return
    how = choose("How do you want to get these",["Misa downloads, checks and installs everything (unattended)",
                 "I download the files myself; Misa writes a list with links, then checks and installs them"],default="")
    if how is None:
        return
    plan = dict(host=fp,version=MISA_VERSION,tasks=tasks,results={})
    if how == 1:
        try:
            plan["files"] = setup_files(settings,tasks)
            page = setup_page(plan["files"],engine_commands(settings,hw) if "engine" in tasks else [])
        except (RuntimeError,*NET_ERRORS) as e:
            err(f"Cannot make the list: {e}")
            return
        if save_json(setup_queue_path(),plan):
            ok("The list is ready: "+page)
            info("Put the files into "+PATHS.downloads+", then start Misa again or choose menu 12. Nothing was downloaded.")
            open_file(page)
        return
    if not save_json(setup_queue_path(),plan):
        warn("Cannot save setup plan. No downloads started.")
        return
    setup_execute(settings,hw,plan)


def first_run(settings,hw):
    if not RT.noninteractive and settings.get("wizard_fp")!=hw["fingerprint"]:
        setup_wizard(settings,hw)


def acquire_instance_lock():
    os.makedirs(PATHS.conf, exist_ok=True)
    fh = open(os.path.join(PATHS.conf, "misa.lock"), "a+")
    try:
        if IS_WIN:
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return False
    RT.lock = fh
    atexit.register(fh.close)
    return True


def note_job(**facts):
    """Say in the lock file who holds it (pid, whether --cancel may end it, the Blender or Godot that runs now)."""
    if RT.lock is None or IS_WIN:
        return
    RT.job.update(facts)
    with contextlib.suppress(OSError, ValueError):
        RT.lock.seek(0)
        RT.lock.truncate()
        RT.lock.write(json.dumps(RT.job))
        RT.lock.flush()


def read_job():
    try:
        job = json.loads(read_small(os.path.join(PATHS.conf, "misa.lock")) or "{}")
        return job if isinstance(job, dict) else {}
    except ValueError:
        return {}


def cancel_job(pid=None):
    """--cancel [PID]: end the 3D job that runs in this folder and wait until it has cleaned up. Also clears up after a
    job that was killed hard and could not do it itself. Returns the exit code: 0 = nothing runs any more."""
    if not acquire_instance_lock():
        job = {}
        for _ in range(10):                      # a job that starts right now has not said who it is yet
            job = read_job()
            if job.get("pid") and any(os.path.basename(a) == "misa.py" for a in _cmdline(job["pid"]) or []):
                break
            job = {}
            time.sleep(0.2)
        if job and pid and job["pid"] != pid:
            info("That job is over already. Another one is running; it was not touched.")
            return 0
        if job.get("job") != "3d":
            err("Misa is open in another window and is not making a 3D model there; nothing was stopped.", code="busy")
            return 3
        info("Cancelling the running job ...")
        with contextlib.suppress(OSError):
            os.kill(job["pid"], signal.SIGTERM)
        end = time.time() + 45
        while not acquire_instance_lock():
            if time.time() > end:
                err("The job did not stop within 45 s.", code="cancel_failed")
                return 1
            time.sleep(0.2)
        ok("Cancelled.")
    tool = read_job().get("tool")
    if tool and any(a.startswith(PATHS.data) for a in _cmdline(tool) or []):       # Misa's Blender or Godot, still busy
        kill_group(tool)
    drop_unfinished(read_job().get("asset"))
    if own_server_alive() and not (load_state().get("server") or {}).get("keep"):
        stop_server(load_settings(), quiet=True)
        ok("Stopped the ComfyUI an earlier job left behind.")
    return 0


COMMANDS_3D = frozenset({"--resume", "--make3d", "--prompt3d", "--send", "--recheck", "--rig", "--install-tools", "--godot-project"})
FLAGS_WITH_VALUE = ("--generate", "--workflow", "--seed", "--count", "--steps", "--size", "--neg", "--model", "--out",
                    "--selftest", "--rollback", "--init", "--denoise", "--make3d", "--prompt3d", "--name", "--res", "--engine3d", "--kind",
                    "--faces", "--texture-size", "--size-m", "--send", "--godot-project", "--recheck", "--rig", "--resume", "--profile", "--precision", "--cancel")
KNOWN_FLAGS = FLAGS_WITH_VALUE + ("--help", "-h", "--version", "--picture-prompt", "--report", "--status", "--scan", "--yes", "-y", "--json", "--upscale",
                                  "--update", "--gpu-check", "--uninstall", "--master", "--no-texture", "--no-rig", "--install-tools", "--jsonl")


def parse_cli(args):
    """{'flags': set, 'values': {flag: value}, 'positional': [...]}; raises ValueError for unknown options."""
    flags, values, pos = set(), {}, []
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("-") and not re.fullmatch(r"-\d+", a):
            if a not in KNOWN_FLAGS:
                raise ValueError(f"Unknown option: {a}")
            flags.add(a)
            if a in FLAGS_WITH_VALUE:
                if i + 1 < len(args) and args[i + 1] not in KNOWN_FLAGS:
                    values[a] = args[i + 1]
                    i += 1
                elif a not in ("--rollback", "--selftest", "--workflow", "--send", "--cancel"):
                    raise ValueError(f"{a} needs a value")
        else:
            pos.append(a)
        i += 1
    if flags & {"--precision", "--master"} and not flags & {"--make3d", "--prompt3d"}:
        raise ValueError("--precision and --master require a new reconstruction")
    if "--precision" in values and values["--precision"] not in ("int8", "bf16"):
        raise ValueError("--precision requires int8 or bf16")
    if "--profile" in flags and "--resume" not in flags:
        raise ValueError("--profile requires --resume ASSET")
    return {"flags": flags, "values": values, "positional": pos}


def cli_generate(settings, hw, cli):
    """--generate / --workflow from the command line. Exit code 0 when at least one picture was saved."""
    v = cli["values"]
    if "--model" in v:
        cands = [p for p in list_models() if os.path.basename(p) == v["--model"] or rel_to_root(p) == v["--model"]
                 or p == os.path.abspath(v["--model"])]
        if not cands:
            err(f"Model {v['--model']} not found under models/.")
            return 2
        switch_model(settings, rel_to_root(cands[0]))
    RT.overrides = {}
    if "--steps" in v and is_uint(v["--steps"]):
        RT.overrides["steps"] = v["--steps"]
    if "--size" in v:
        m = re.fullmatch(r"(\d+)[xX*](\d+)", v["--size"])
        if not m:
            err("--size must look like 1024x768")
            return 2
        RT.overrides["width"], RT.overrides["height"] = m.group(1), m.group(2)
    seed = int(v["--seed"]) if is_uint(v.get("--seed", "")) else None
    count = max(1, min(64, int(v["--count"]))) if is_uint(v.get("--count", "")) else 1
    graph = None
    prompt = v.get("--generate")
    if "--workflow" in cli["flags"]:
        wf = v.get("--workflow") or ""
        path = wf if os.path.isfile(wf) else os.path.join(PATHS.workflows, wf)
        try:
            graph = load_user_workflow(path)
        except ValueError as e:
            err(f"{wf}: {e}")
            return 2
        prompt = prompt or (" ".join(cli["positional"]) or None)
    if graph is None and not prompt:
        err("--generate needs a prompt")
        return 2
    if graph is None:
        mi, _ = prepare_model(settings, hw, quiet=True)
        if mi:
            say_lossy_choices(compute_plan(settings, hw, mi))
    jobs = [(prompt, {})]
    pf = prompt[1:] if prompt and prompt.startswith("@") else ""
    if pf and (os.path.isfile(pf) or os.sep in pf or "/" in pf or pf.lower().endswith(".txt")):
        # --generate @prompts.txt: one prompt per line (# = comment), each may end with --seed/--count/--neg
        try:
            with open(prompt[1:], encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
        except OSError as e:
            err(f"Cannot read the prompt file {prompt[1:]}: {e.strerror or e}")
            return 2
        jobs = [parse_prompt_options(ln) for ln in lines]
        if not jobs:
            err(f"{prompt[1:]} has no prompts in it.")
            return 2
        info(f"{len(jobs)} prompt(s) from {prompt[1:]}")
    init, denoise = None, 0.6
    if "--init" in v:
        try:
            init = stage_init_image(v["--init"])
            denoise = min(1.0, max(0.05, float(v.get("--denoise", "0.6"))))
        except (ValueError, OSError) as e:
            err(str(e))
            return 2
    files, failed = [], 0
    for i, (p_, o_) in enumerate(jobs):
        if len(jobs) > 1:
            info(f"[{i + 1}/{len(jobs)}] {p_[:80]}")
        init_i, denoise_i = init, denoise          # each line starts from the command line, never from the line before
        if o_.get("init"):
            try:
                init_i, denoise_i = stage_init_image(o_["init"]), o_.get("denoise", denoise)
            except (ValueError, OSError) as e:
                err(f"line {i + 1}: {e}")
                failed += 1
                continue
        got = generate_once(settings, hw, p_, o_.get("neg", v.get("--neg", settings.get("negative"))),
                            seed=o_.get("seed", seed), count=o_.get("count", count), graph=graph,
                            init=init_i, denoise=denoise_i, upscale=o_.get("upscale", "--upscale" in cli["flags"]))
        files += got
        failed += 0 if got else 1
    if len(jobs) > 1:
        (ok if not failed else warn)(f"{len(jobs) - failed} of {len(jobs)} prompts made pictures.")
    RT.overrides = {}
    if files and "--out" in v:
        dst = v["--out"]
        single = len(files) == 1 and not dst.endswith(os.sep) and not os.path.isdir(dst)
        for f in files:
            target = dst if single else os.path.join(dst, os.path.basename(f))
            try:
                os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
                shutil.copy2(f, target)
            except OSError as e:
                with contextlib.suppress(OSError):
                    os.remove(target)                 # no half-written picture left behind
                err(f"Could not copy the picture to {target}: {e.strerror or e}"
                    + (" (the disk is full)" if getattr(e, "errno", None) == errno.ENOSPC else "")
                    + f". It is still saved as {rel_to_root(f)}.")
                return 1
            print(target)
    else:
        for f in files:
            print(f)
    return 0 if files and not failed else 1


def cli_3d(settings, hw, cli):
    """--make3d / --prompt3d / --send / --recheck / --install-tools / --godot-project from the command line.
    Exit code 0 = done, 1 = could not do it, 2 = wrong command line, 4 = a model was made but failed its check."""
    v, fl = cli["values"], cli["flags"]
    if "--resume" in v:
        if fl - {"--resume", "--yes", "-y", "--jsonl", "--size-m", "--profile"}:
            err("--resume takes one asset ID and cannot be combined with other operations.")
            return 2
        aid = v["--resume"]
        if not valid_asset_id(aid):
            return 2
        RT.asset = aid
        try:
            return 0 if resume_character(settings, hw, aid, v.get("--size-m"), v.get("--profile")) else QA_EXIT
        except OSError as e:
            err(f"Could not resume {aid}: {e}")
            return 1
    ov = {}
    if "--godot-project" in v:
        why = godot_project_problem(v["--godot-project"])
        if why:
            err(why, code="no_project")
            return 2
        project = os.path.abspath(os.path.expanduser(v["--godot-project"]))
        if RT.events:                            # another program's project is for this run only, not the owner's choice
            ov["godot_project"] = project
        else:
            settings["godot_project"] = project
            save_settings(settings)
        ok(f"Godot project: {project}")
    if "--install-tools" in fl:
        good = bool(install_tool(settings, "blender")) & bool(install_tool(settings, "godot"))
        if not fl & {"--make3d", "--prompt3d", "--send", "--recheck", "--rig"}:
            return 0 if good else 1
    try:
        if "--engine3d" in v:
            if v["--engine3d"] not in SETTING_CHOICES["engine_3d"][1:]:
                raise ValueError("--engine3d must be pixal3d or trellis2")
            ov["engine_3d"] = v["--engine3d"]
        if "--kind" in v:
            if v["--kind"] not in SETTING_CHOICES["kind_3d"]:
                raise ValueError("--kind must be auto, character or object")
            ov["kind_3d"] = v["--kind"]
        if "--res" in v:
            if v["--res"] not in SETTING_CHOICES["res3d"][1:]:
                raise ValueError("--res must be 512, 1024, 1536 or 2048")
            ov["res3d"] = v["--res"]
        if "--faces" in v:
            if not is_uint(v["--faces"]) or setting_problem("faces_3d", int(v["--faces"])):
                raise ValueError("--faces must be a whole number 500-2000000")
            ov["faces_3d"] = int(v["--faces"])
        if "--texture-size" in v:
            if v["--texture-size"] not in SETTING_CHOICES["texture_size_3d"][1:]:
                raise ValueError("--texture-size must be 512, 1024, 2048 or 4096")
            ov["texture_size_3d"] = v["--texture-size"]
        if "--size-m" in v:
            if setting_problem("size_m", v["--size-m"]):
                raise ValueError("--size-m must be a size in metres, 0.01-1000")
            ov["size_m"] = v["--size-m"]
        seed = int(v["--seed"]) if "--seed" in v else None
        count = int(v.get("--count", "4"))
        if not 1 <= count <= 16:
            raise ValueError("--count must be 1-16")
    except ValueError as e:
        err(str(e).replace("invalid literal for int() with base 10", "not a whole number"))
        return 2
    if "--master" in fl:
        ov["master_3d"] = True
    if "--precision" in v:
        ov["precision_3d"] = v["--precision"]
    if "--no-texture" in fl:
        ov["texture_3d"] = False
    if "--no-rig" in fl:
        ov["rig_3d"] = "off"
    RT.overrides = ov
    aid = None
    try:
        if "--recheck" in v:
            aid = v["--recheck"] if valid_asset_id(v["--recheck"]) else asset_slug(v["--recheck"])
            if not os.path.isfile(os.path.join(PATHS.assets, aid, "raw", f"{aid}_raw.glb")):
                err(f"No asset {v['--recheck']} with a raw model in assets/.")
                return 1
            RT.asset = aid
            if os.environ.get("MISA_BENCH_STAGE") == "import":
                expected = os.environ.get("MISA_BENCH_EXPORT")
                return 0 if expected and retry_benchmark_import(settings, aid, expected) else QA_EXIT
            checked = recheck_asset(settings, hw, aid)
            return 0 if not checked.get("fails") and qa_state(aid)[0] == "ok" else QA_EXIT
        if "--rig" in v:
            aid = v["--rig"] if valid_asset_id(v["--rig"]) else asset_slug(v["--rig"])
            if not os.path.isfile(os.path.join(PATHS.assets, aid, "exports", f"{aid}.glb")):
                err(f"No asset {v['--rig']} with a game file in assets/.")
                return 1
            RT.asset = aid
            rig_asset(settings, hw, aid)
            if rig_state(aid)[0] != "ok":
                return 1
            print(rig_paths(aid)[0])
            return 0 if "--send" not in fl or send_to_godot(settings, aid) else 1
        if fl & {"--make3d", "--prompt3d"}:
            if not engine_installed():
                err("ComfyUI is not installed yet: start ./misa.sh once (or ./misa.sh --yes 7).", code="not_installed")
                return 1
            if "--make3d" in v:
                aid = make_3d(settings, hw, v["--make3d"], name=v.get("--name"), seed=seed)
            elif "--prompt3d" in v:
                aid = prompt_to_3d(settings, hw, v["--prompt3d"], count=count, seed=seed, name=v.get("--name"))
            else:
                err(("--make3d needs a picture" if "--make3d" in fl else "--prompt3d needs a description") + ".")
                return 2
            if not aid:
                return 1
            print(os.path.join(PATHS.assets, aid, "exports", f"{aid}.glb"))
            passed = qa_state(aid)[0] == "ok"
            if "--send" in fl and not send_to_godot(settings, aid) and passed:
                return 1
            return 0 if passed else QA_EXIT
        if "--send" in fl:
            if not v.get("--send"):
                items = list_assets()
                if not items:
                    err("No assets yet.")
                    return 1
                v["--send"] = items[0][0]
            RT.asset = v["--send"] if valid_asset_id(v["--send"]) else None
            return 0 if send_to_godot(settings, v["--send"]) else 1
        return 0
    finally:
        RT.overrides = {}


def menu_loop(settings, hw, direct=None):
    while True:
        if direct:
            ch, direct = direct, None
        elif RT.noninteractive:
            return
        else:
            clear()
            header(settings, hw)
            for i, (label, _) in enumerate(MENU, 1):
                print(f"   {c(str(i).rjust(2) + '.-', 'cyn')} {label}")
            print(f"   {c(' 0.-', 'cyn')} Exit")
            ch = ask("Select an option", "")
        if ch in ("0", "q", "exit"):
            # the server ends with Misa, unless it was started (menu 3) to keep running for other programs
            if own_server_alive() and not (load_state().get("server") or {}).get("keep") and not RT.keep_server_on_exit:
                stop_server(settings)
            print(c("  Bye!", "mag"))
            return
        if is_uint(ch) and 1 <= int(ch) <= len(MENU):
            print()
            try:
                res = MENU[int(ch) - 1][1](settings, hw)
                if RT.noninteractive and (res is False or res in ("failed", "rolled-back")):
                    RT.exit_code = 1
            except KeyboardInterrupt:
                print()
                warn("Cancelled.")
                if own_server_alive():
                    with contextlib.suppress(ComfyError, *NET_ERRORS):
                        api(settings, "/interrupt", {}, timeout=5)
                time.sleep(0.6)


def main():
    args = sys.argv[1:]
    try:
        cli = parse_cli(args)
    except ValueError as e:
        if RT.events:
            RT.events.say("error", str(e), "usage")
        print(f"{e}\nUse --help to see what Misa understands.")
        sys.exit(2)
    fl, vals = cli["flags"], cli["values"]
    if RT.events and not fl & (COMMANDS_3D | {"--cancel"}):
        err("--jsonl works with the 3D commands: " + ", ".join(sorted(COMMANDS_3D | {"--cancel"})) + ".", code="usage")
        sys.exit(2)
    if "--version" in fl:
        print(f"Misa {MISA_VERSION}")
        return
    if "--help" in fl or "-h" in fl:
        print(HELP.format(ver=MISA_VERSION))
        return
    if "--picture-prompt" in fl:
        print_picture_prompt()
        return
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError, OSError):
            stream.reconfigure(errors="replace")
    if "--json" in fl:
        fl.add("--status")
        RT.json_out, sys.stdout = sys.stdout, sys.stderr
    read_only = bool(fl & {"--status", "--report", "--scan"})
    RT.read_only = read_only
    RT.noninteractive = bool(fl & ({"--yes", "-y", "--status", "--report", "--scan", "--json", "--generate", "--workflow",
                                   "--update", "--selftest", "--gpu-check", "--cancel"} | COMMANDS_3D))
    if not read_only:
        ensure_dirs()
    settings = load_settings()
    if "--uninstall" in fl:
        if not acquire_instance_lock():
            print("Misa is open in another window; close it first.")
            sys.exit(3)
        sys.exit(0 if act_uninstall(settings, confirmed=bool(fl & {"--yes", "-y"})) else 1)
    if "--cancel" in fl:
        n = vals.get("--cancel")
        if n is not None and not is_uint(n):
            err("--cancel takes the pid from the job's start event, or nothing.", code="usage")
            sys.exit(2)
        sys.exit(cancel_job(int(n) if n else None))
    if "--rollback" in fl:
        n = vals.get("--rollback", "1")
        act_rollback_misa(pick=int(n) if is_uint(n) else 1)
        return
    if not read_only and not acquire_instance_lock():
        if RT.events:
            RT.events.say("error", "Misa is already open for this folder (another window or a running job).", "busy")
        print("Misa is already open for this folder (another window or a running job).\n"
              "Close it first, or use --status / --report, which can run alongside it.")
        sys.exit(3)
    install_exit_hooks()
    note_job(pid=os.getpid(), job="3d" if fl & COMMANDS_3D else "")
    hw = scan_hardware(quiet=read_only or RT.noninteractive)
    if "--status" in fl:
        if "--json" in fl:
            print(json.dumps({"misa": MISA_VERSION, "comfyui": comfy_version(), "server": server_status(settings),
                              "model": settings.get("model"),
                              "findings": [{"level": lv, "text": clean_text(tx)} for lv, tx in health_findings(settings, hw)]},
                             indent=1), file=RT.json_out or sys.stdout)
        else:
            act_status(settings, hw)
        return
    if "--report" in fl:
        return act_report(settings, hw)
    if "--scan" in fl:
        mi = current_model_info(settings)
        plan = compute_plan(settings, hw, mi)
        g = pick_gpu(hw)
        print(f"CPU: {hw['cpu']['name']} ({hw['cpu']['physical_cores']} cores), RAM {human_mb(hw['ram']['total_mb'])}")
        print("GPU: " + (f"{g['name']} {human_mb(g.get('vram_mb'))} ({g.get('vendor')}{', ' + g['gfx'] if g.get('gfx') else ''})" if g else "none"))
        print("\n".join(plan_summary(plan, mi)))
        for n in plan["notes"]:
            print("note: " + n)
        return
    ensure_baseline_snapshot()
    finish_interrupted_update(settings)
    if "--update" in fl:
        res = update_engine(settings, hw)
        if shutil.which("git") and update_misa(settings) == "failed":
            res = "failed"
        sys.exit(1 if res in ("failed", "rolled-back") else 0)
    if "--gpu-check" in fl:
        sys.exit(0 if act_gpu_check(settings, hw, confirmed=True) else 1)
    if "--selftest" in fl:
        passed = act_selftest(settings, hw, vals.get("--selftest") or "quick", confirmed=True)
        sys.exit(0 if passed in (True, None) else 1)
    if fl & COMMANDS_3D:
        sys.exit(cli_3d(settings, hw, cli))     # the exit hook stops Misa's ComfyUI unless it runs for others (menu 3)
    if fl & {"--generate", "--workflow"}:
        if not engine_installed():
            err("ComfyUI is not installed yet: start ./misa.sh once (or ./misa.sh --yes 7).", code="not_installed")
            sys.exit(1)
        sys.exit(cli_generate(settings, hw, cli))
    direct = next((a for a in cli["positional"] if is_uint(a)), None)
    if not direct and fl & {"--yes", "-y"}:
        print("--yes needs a menu number, for example ./misa.sh --yes 7 (install or update ComfyUI). See --help.")
        sys.exit(2)
    if not direct:
        direct = first_run(settings, hw)
        if getattr(RT,"setup_finished",False):
            return
        check_updates_background(settings)
        if settings.get("auto_update") == "apply" and "ComfyUI" in RT.update_note and not own_server_alive():
            info("Installing the ComfyUI update automatically (Manual Settings -> Automatic ComfyUI updates).")
            update_engine(settings, hw, auto=True)
            RT.update_note = ""
        offer_tune(settings, hw, startup=True)
    RT.keep_server_on_exit = bool(direct == "3" and RT.noninteractive)
    menu_loop(settings, hw, direct)
    if RT.exit_code:
        sys.exit(RT.exit_code)


CRASH_EXIT = 70     # an unexpected error (a bug); misa.sh offers --rollback only for this
QA_EXIT = 4         # a model was made, but it failed its check
CANCELLED = (129, 130, 143)     # ended by a closed terminal, Ctrl+C, or a termination signal (--cancel)


def job_result(code):
    """The facts of the last --jsonl line: what this run made, where it is, and what went wrong."""
    status = {0: "done", 2: "usage", 3: "busy", QA_EXIT: "quality_failed", CRASH_EXIT: "crashed"}.get(
        code, "cancelled" if code in CANCELLED else "failed")
    out = {"ok": code == 0, "status": status, "exit_code": code, "asset": RT.asset, "asset_dir": None, "glb": None,
           "rigged_glb": None, "previews": [], "qa": None, "rig": None, "godot": RT.sent, "error": None}
    # Echo coordinator identity only for supervised benchmark jobs.
    for key in ("job", "attempt", "stage"):
        value = os.environ.get("MISA_BENCH_" + key.upper())
        if value:
            out[key] = value
    if RT.asset:
        adir = os.path.join(PATHS.assets, RT.asset)
        glb = os.path.join(adir, "exports", f"{RT.asset}.glb")
        brief = {n: load_json(os.path.join(adir, n + ".json"), {}) for n in ("qa", "rig")}
        out.update({"asset_dir": adir, "glb": glb if os.path.isfile(glb) else None,
                    "rigged_glb": rig_paths(RT.asset)[0] if rig_state(RT.asset)[0] == "ok" else None,
                    "previews": sorted(glob.glob(os.path.join(glob.escape(adir), "previews", "*.png"))),
                    **{n: {k: q.get(k) for k in ("verdict", "fails", "warnings")} if q else None for n, q in brief.items()}})
    if code:
        e = dict(RT.events.errors[-1]) if RT.events.errors else {"code": "failed", "message": "Misa stopped.", "help": ""}
        if status == "cancelled":
            e = {"code": "cancelled", "message": "Cancelled.",
                 "help": f"The model is there but not checked: --recheck {RT.asset} finishes it." if RT.asset and qa_state(RT.asset)[0] != "ok" else ""}
        elif status == "quality_failed":
            e = {"code": "quality_failed", "message": "The model was made but failed its check: "
                 + "; ".join((out["qa"] or {}).get("fails") or ["see qa.json"]), "help": ""}
        elif status in ("usage", "busy") and e["code"] == "failed":
            e["code"] = status
        e["help"] = "\n".join(ln.strip() for ln in clean_text(e["help"]).splitlines() if ln.strip())
        out["error"] = e
    return out


def end_events(code):
    """The end of a --jsonl run: ComfyUI is stopped first, so that the graphics card is free when the result arrives."""
    if not IS_WIN:
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
    if RT.server_proc is not None:
        stage("finish", "Stopping ComfyUI")
        _stop_own_server_at_exit()
    try:
        result = job_result(code)
    except Exception as e:  # noqa: BLE001 - the last line must come whatever happens
        dbg("job_result", e)
        result = {"ok": False, "status": "crashed", "exit_code": code,
                  "error": {"code": "crash", "message": f"{type(e).__name__}: {e}", "help": ""}}
    RT.events.finish(**result)


def run():
    """main() and its exit code. With --jsonl the last line on standard output is always the result."""
    if "--jsonl" in sys.argv[1:]:
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(AttributeError, ValueError, OSError):
                stream.reconfigure(errors="replace")
        install_signal_handlers()
        RT.events = Events(sys.stdout.fileno(), sys.stderr)
        sys.stdout, sys.stderr = RT.events.out, RT.events.log
        RT.events.emit("start", api=EVENTS_API, misa=MISA_VERSION, pid=os.getpid())
    code = 0
    try:
        main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else int(e.code is not None)
    except KeyboardInterrupt:
        print()
        code = 130
    except Exception as e:   # noqa: BLE001 - last resort: say what happened and where the details are
        import traceback
        code = CRASH_EXIT
        traceback.print_exc()
        dbg("crash", e)
        print(f"\nMisa {MISA_VERSION} hit an unexpected error (a bug). The details are above and in "
              "logs/misa-debug.log; please send them.", file=sys.stderr)
        if RT.events:
            RT.events.say("error", f"Misa hit an unexpected error (a bug): {type(e).__name__}: {e}", "crash")
            RT.events.errors[-1]["help"] = "The details are in logs/misa-debug.log in the Misa folder."
    if RT.events:
        end_events(code)
    sys.exit(code)


if __name__ == "__main__":
    run()
