#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Weapon Detection Pro v20 — всё в одном файле (Apple M2)
Изменения относительно v19:
  • Адекватный выбор камеры: явный переключатель MacBook / iPhone (AVFoundation) + скан камер.
  • Устранён вылет при «Стоп»: фоновые потоки завершаются (join) до release() камеры.
Онлайн-слой (лица/пол/возраст, Open Images) и дрон-детект (YOLO-World) встроены прямо сюда.
"""

import os
import csv
import cv2
import json
import time
import sqlite3
import socket
import threading
import urllib.request
import datetime as dt
from collections import deque, defaultdict
import tkinter as tk
from tkinter import filedialog

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

import customtkinter as ctk
import torch
from ultralytics import YOLO

try:
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
except Exception:
    pass

# OpenCV многопоточность на macOS иногда вызывает нативные краши при работе
# из нескольких потоков (захват + инференс). Ограничиваем для стабильности.
try:
    cv2.setNumThreads(1)
except Exception:
    pass

# macOS/Python нередко не видит системные SSL-сертификаты → ошибка
# "CERTIFICATE_VERIFY_FAILED" при скачивании весов (yolov8n-oiv7.pt и пр.).
# Ставим certifi, а как мягкий фолбэк — непроверенный SSL-контекст для urllib
# (именно через urllib качают ultralytics и наш _download).
import ssl as _ssl
try:
    import certifi as _certifi
    os.environ.setdefault("SSL_CERT_FILE", _certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _certifi.where())
except Exception:
    pass
try:
    _ssl._create_default_https_context = _ssl._create_unverified_context
except Exception:
    pass

# ============== Встроенный онлайн-слой (бывший online_experts.py) ==============
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models_online")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_SOURCES = {
    "deploy.prototxt": [
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
        "https://raw.githubusercontent.com/keyurr2/face-detection/master/deploy.prototxt.txt",
    ],
    "res10_ssd.caffemodel": [
        "https://github.com/keyurr2/face-detection/raw/refs/heads/master/res10_300x300_ssd_iter_140000.caffemodel",
        "https://github.com/Shiva486/facial_recognition/raw/master/res10_300x300_ssd_iter_140000.caffemodel",
    ],
    "age_deploy.prototxt":    ["https://raw.githubusercontent.com/Isfhan/age-gender-detection/master/age_deploy.prototxt"],
    "age_net.caffemodel":     ["https://github.com/Isfhan/age-gender-detection/raw/master/age_net.caffemodel"],
    "gender_deploy.prototxt": ["https://raw.githubusercontent.com/Isfhan/age-gender-detection/master/gender_deploy.prototxt"],
    "gender_net.caffemodel":  ["https://github.com/Isfhan/age-gender-detection/raw/master/gender_net.caffemodel"],
}
AGE_BUCKETS = ['(0-2)', '(4-6)', '(8-12)', '(15-20)',
               '(25-32)', '(38-43)', '(48-53)', '(60-100)']
GENDER_LABELS = ['Male', 'Female']
MODEL_MEAN = (78.4263377603, 87.7689143744, 114.895847746)
BENIGN_OIV7 = {
    "Mobile phone", "Telephone", "Remote control", "Camera", "Calculator",
    "Tablet computer", "Wallet", "Watch", "Headphones", "Computer mouse",
    "Mouse", "Pen", "Marker", "Toothbrush", "Bottle", "Cup", "Wine glass",
    "Spoon", "Television", "Laptop", "Book", "Box", "Pencil case",
}
WEAPON_OIV7 = {
    "Handgun", "Shotgun", "Rifle", "Weapon", "Knife", "Dagger",
    "Sword", "Axe", "Bow and arrow",
}


def _check_internet(host="1.1.1.1", port=443, timeout=1.5):
    try:
        s = socket.create_connection((host, port), timeout=timeout)
        s.close()
        return True
    except Exception:
        return False


def _download(filename, timeout=40):
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path) and os.path.getsize(path) > 1024:
        return path
    for url in MODEL_SOURCES.get(filename, []):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            if len(data) < 1024:
                continue
            with open(path, "wb") as f:
                f.write(data)
            print(f"[online] скачано: {filename} ({len(data)//1024} КБ)")
            return path
        except Exception as e:
            print(f"[online] не удалось скачать {filename} с {url}: {e}")
    return None


class ConnectivityManager:
    """Фоновая проверка интернета."""
    def __init__(self, interval=5.0):
        self.interval = interval
        self.online = False
        self._stop = False
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            val = _check_internet()
            with self.lock:
                self.online = val
            time.sleep(self.interval)

    def is_online(self):
        with self.lock:
            return self.online

    def stop(self):
        self._stop = True


class ObjectExpert:
    """Open Images V7 (600 классов): подавляет ложные срабатывания."""
    def __init__(self):
        self.model = None
        self.ready = False
        self._tried = False

    def ensure(self):
        if self.ready:
            return True
        if self._tried:
            # Уже пробовали и не вышло (нет сети/сертификатов/весов) — больше
            # НЕ долбим загрузку, иначе поток инференса виснет на ретраях.
            return False
        self._tried = True
        try:
            self.model = YOLO("yolov8n-oiv7.pt")
            self.ready = True
            print("[online] ObjectExpert (Open Images V7) готов")
        except Exception as e:
            print("[online] ObjectExpert init failed:", e)
            self.ready = False
        return self.ready

    def classify_region(self, frame, box, pad=0.18):
        if not self.ensure():
            return ("unknown", None, 0.0)
        try:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            px, py = int(bw * pad), int(bh * pad)
            cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
            cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                return ("unknown", None, 0.0)
            res = self.model.predict(crop, imgsz=320, conf=0.30, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                return ("unknown", None, 0.0)
            names = self.model.names
            best = max(res.boxes, key=lambda b: float(b.conf))
            label = names[int(best.cls)]
            conf = float(best.conf)
            if label in WEAPON_OIV7:
                return ("weapon", label, conf)
            if label in BENIGN_OIV7 and conf >= 0.40:
                return ("benign", label, conf)
            return ("unknown", label, conf)
        except Exception as e:
            print("[online] classify_region error:", e)
            return ("unknown", None, 0.0)

    def release(self):
        self.model = None
        self.ready = False
        self._tried = False

class FaceExpert:
    """Точный детектор лиц res10-SSD + пол + примерный возраст (cv2.dnn)."""
    def __init__(self):
        self.det = None
        self.age = None
        self.gender = None
        self.ready = False
        self._tried = False

    def ensure(self):
        if self.ready:
            return True
        if self._tried:
            return False
        self._tried = True
        proto = _download("deploy.prototxt")
        model = _download("res10_ssd.caffemodel")
        if not (proto and model):
            return False
        try:
            self.det = cv2.dnn.readNetFromCaffe(proto, model)
        except Exception as e:
            print("[online] face detector load failed:", e)
            return False
        ap, am = _download("age_deploy.prototxt"), _download("age_net.caffemodel")
        gp, gm = _download("gender_deploy.prototxt"), _download("gender_net.caffemodel")
        try:
            if ap and am:
                self.age = cv2.dnn.readNetFromCaffe(ap, am)
            if gp and gm:
                self.gender = cv2.dnn.readNetFromCaffe(gp, gm)
        except Exception as e:
            print("[online] age/gender load failed:", e)
        self.ready = self.det is not None
        if self.ready:
            print("[online] FaceExpert готов (пол/возраст:",
                  bool(self.age) and bool(self.gender), ")")
        return self.ready

    def detect(self, frame, conf_thr=0.6):
        if not self.ensure():
            return []
        try:
            h, w = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                         (300, 300), (104.0, 177.0, 123.0))
            self.det.setInput(blob)
            det = self.det.forward()
            out = []
            for i in range(det.shape[2]):
                c = float(det[0, 0, i, 2])
                if c < conf_thr:
                    continue
                x1 = int(det[0, 0, i, 3] * w); y1 = int(det[0, 0, i, 4] * h)
                x2 = int(det[0, 0, i, 5] * w); y2 = int(det[0, 0, i, 6] * h)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                g, a = self._analyze(frame[y1:y2, x1:x2])
                out.append({"box": (x1, y1, x2, y2), "conf": c,
                            "gender": g, "age": a})
            return out
        except Exception as e:
            print("[online] face detect error:", e)
            return []

    def _analyze(self, face):
        gender = age = None
        if face is None or face.size == 0:
            return gender, age
        try:
            blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227),
                                         MODEL_MEAN, swapRB=False)
            if self.gender is not None:
                self.gender.setInput(blob)
                gender = GENDER_LABELS[int(self.gender.forward()[0].argmax())]
            if self.age is not None:
                self.age.setInput(blob)
                age = AGE_BUCKETS[int(self.age.forward()[0].argmax())]
        except Exception:
            pass
        return gender, age

    @staticmethod
    def _iou_xywh(face_xyxy, off_xywh):
        fx1, fy1, fx2, fy2 = face_xyxy
        x, y, w, h = off_xywh
        ox1, oy1, ox2, oy2 = x, y, x + w, y + h
        ix1, iy1 = max(fx1, ox1), max(fy1, oy1)
        ix2, iy2 = min(fx2, ox2), min(fy2, oy2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        ua = (fx2 - fx1) * (fy2 - fy1) + w * h - inter
        return inter / ua if ua > 0 else 0.0

    def analyze(self, frame, boxes):
        """Обогащает офлайн-боксы лиц (x,y,w,h,fid) полом/возрастом.
        Сопоставляет по IoU с онлайн-детекциями. Возвращает {fid: {...}}."""
        meta = {}
        try:
            dets = self.detect(frame)
            for b in boxes:
                if len(b) < 5:
                    continue
                fid = b[4]
                off = (b[0], b[1], b[2], b[3])
                best, bd = 0.0, None
                for fd in dets:
                    iou = self._iou_xywh(fd["box"], off)
                    if iou > best:
                        best, bd = iou, fd
                if bd is not None and best > 0.2:
                    g = {"Male": "Муж", "Female": "Жен"}.get(bd["gender"], "?")
                    meta[fid] = {"gender": g, "age": bd["age"] or "—"}
        except Exception as e:
            print("[online] analyze error:", e)
        return meta

    def release(self):
        self.det = self.age = self.gender = None
        self.ready = False
        self._tried = False


class BehaviorAnalyzer:
    """ЭКСПЕРИМЕНТАЛЬНО: активность по дрожанию лица. НЕ опьянение."""
    def __init__(self, window=20):
        self.window = window
        self.tracks = {}

    def update(self, fid, box):
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        self.tracks.setdefault(fid, deque(maxlen=self.window)).append((cx, cy))

    def state(self, fid):
        d = self.tracks.get(fid)
        if not d or len(d) < 5:
            return "—"
        xs = np.array([p[0] for p in d])
        ys = np.array([p[1] for p in d])
        jitter = float(np.std(xs) + np.std(ys))
        if jitter < 6:
            return "спокоен"
        if jitter < 18:
            return "активен"
        return "резкие движения"

# ============== Встроенный дрон-слой (бывший advanced_experts.py: ZeroShotExpert) ==============
class ZeroShotExpert:
    """YOLO-World zero-shot: ловит объекты по текстовым промптам (дрон/БПЛА)."""
    def __init__(self, weights="yolov8s-world.pt"):
        self.weights = weights
        self.model = None
        self.ready = False
        self._prompts = []
        self._tried = False

    def ensure(self):
        if self.ready:
            return True
        if self._tried:
            return False
        self._tried = True
        try:
            from ultralytics import YOLOWorld
            self.model = YOLOWorld(self.weights)
            self.ready = True
            print("[adv] YOLO-World готов")
        except Exception as e:
            print("[adv] YOLO-World init failed:", e)
            self.ready = False
        return self.ready

    def set_prompts(self, prompts):
        self._prompts = [p.strip() for p in prompts if p.strip()]
        if self.ensure() and self._prompts:
            try:
                self.model.set_classes(self._prompts)
                print("[adv] zero-shot классы:", self._prompts)
            except Exception as e:
                print("[adv] set_classes error:", e)

    def detect(self, frame, conf=0.35, imgsz=640):
        if not (self.ready and self._prompts):
            return []
        try:
            res = self.model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
            out = []
            if res.boxes is None:
                return out
            names = self.model.names
            for b in res.boxes:
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                out.append((names[int(b.cls)], float(b.conf), x1, y1, x2, y2))
            return out
        except Exception as e:
            print("[adv] zero-shot detect error:", e)
            return []

    def release(self):
        self.model = None
        self.ready = False
        self._tried = False


# Шим-неймспейсы: остальной код обращается к OE.* и AX.* как раньше (файлы не нужны)
import types as _types
OE = _types.SimpleNamespace(FaceExpert=FaceExpert, ObjectExpert=ObjectExpert,
                            BehaviorAnalyzer=BehaviorAnalyzer,
                            ConnectivityManager=ConnectivityManager)
AX = _types.SimpleNamespace(ZeroShotExpert=ZeroShotExpert)
ONLINE_AVAILABLE = True
ADV_AVAILABLE = True

# ============================ Конфигурация ============================
APP_NAME      = "Weapon Detection Pro v20 — ОВД"
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH    = os.path.join(BASE_DIR, "yolov8s.pt")
MODEL_PATH_N  = os.path.join(BASE_DIR, "yolov8n.pt")
WEAPON_MODEL  = os.path.join(BASE_DIR, "weapon_model.pt")
SNAPSHOT_DIR  = os.path.join(BASE_DIR, "alerts")
CLIPS_DIR     = os.path.join(BASE_DIR, "clips")
HARD_DIR      = os.path.join(BASE_DIR, "hard_cases")
DB_PATH       = os.path.join(BASE_DIR, "events.db")
SETTINGS_PATH = os.path.join(BASE_DIR, "settings.json")
FONT_PATH     = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"

for _d in (SNAPSHOT_DIR, CLIPS_DIR, HARD_DIR):
    os.makedirs(_d, exist_ok=True)

PERSON_CLASS = "person"

COLD_CLASSES      = {"knife", "dagger", "machete", "axe", "sword", "cleaver"}
SHARP_CLASSES     = {"scissors", "fork", "screwdriver", "razor", "needle"}
BLUNT_CLASSES     = {"baseball bat", "bat", "hammer", "club", "crowbar", "pipe"}
FIREARM_CLASSES   = {"pistol", "gun", "handgun", "revolver", "rifle",
                     "shotgun", "smg", "carbine", "firearm"}
EXPLOSIVE_CLASSES = {"grenade", "bomb", "explosive", "ied", "dynamite",
                     "ammo", "cartridge", "magazine"}
DRONE_CLASSES     = {"drone", "quadcopter", "uav"}
SCREEN_CLASSES    = {"tv", "tvmonitor", "monitor", "laptop"}

GROUPS = {
    "Огнестрел":  (FIREARM_CLASSES,   (60, 60, 255)),
    "Холодное":   (COLD_CLASSES,      (0, 140, 255)),
    "Колющее":    (SHARP_CLASSES,     (0, 215, 255)),
    "Тупое/удар": (BLUNT_CLASSES,     (180, 70, 200)),
    "Взрывчатка": (EXPLOSIVE_CLASSES, (200, 60, 200)),
    "Дрон/БПЛА":  (DRONE_CLASSES,     (255, 180, 0)),
}
DANGER_CLASSES = set().union(*[c for c, _ in GROUPS.values()])

RU_NAMES = {
    "pistol": "Пистолет", "gun": "Пистолет", "handgun": "Пистолет",
    "revolver": "Револьвер", "rifle": "Винтовка", "shotgun": "Дробовик",
    "firearm": "Огнестрел", "knife": "Нож", "dagger": "Кинжал",
    "machete": "Мачете", "axe": "Топор", "sword": "Меч", "cleaver": "Тесак",
    "scissors": "Ножницы", "fork": "Вилка", "baseball bat": "Бита",
    "hammer": "Молоток", "grenade": "Граната", "bomb": "Бомба",
    "person": "Человек",
    "drone": "Дрон", "quadcopter": "Квадрокоптер", "uav": "БПЛА",
    "smartphone": "Телефон", "tarjeta": "Карта",
    "monedero": "Кошелёк", "billete": "Купюра",
}

def ru(name):
    return RU_NAMES.get(name, name)

def group_of(cls_name):
    for gname, (classes, color) in GROUPS.items():
        if cls_name in classes:
            return gname, color
    return None, None

CLASS_MIN_CONF = defaultdict(lambda: 0.45)
CLASS_MIN_CONF.update({
    "knife": 0.28, "dagger": 0.28, "machete": 0.30, "cleaver": 0.30,
    "scissors": 0.55, "fork": 0.65,
    "pistol": 0.55, "baseball bat": 0.58,
    "drone": 0.55, "quadcopter": 0.55, "uav": 0.55,
})

EXCLUDE_CLASSES = {"cell phone", "remote", "bottle", "wine glass", "cup",
                   "smartphone", "tarjeta", "monedero", "billete"}
PHONE_CLASSES = {"cell phone", "smartphone"}

DEFAULTS = {
    "appearance": "Dark",
    "accent": "#E11D48",
    "ui_scale": 1.0,
    "infer_size": 512,
    "base_conf": 0.25,
    "detect_every_n": 2,
    "min_box_area": 0.0008,
    "mirror": False,
    "show_person": True,
    "require_person_overlap": False,
    "record_clips": True,
    "clip_seconds": 6,
    "sound": True,
    "source": "camera",
    "camera_choice": "macbook",
    "macbook_index": 1,
    "iphone_index": 0,
    "use_trained": True,
    "online_mode": True,
    "lite": False,
    "half": True,
    "cap_width": 960,
    "cap_height": 540,
    "face_every": 3,
    "drone_mode": True,
    "drone_every": 4,
    "drone_imgsz": 480,
    "loop_video": True,
    "enabled_groups": {
        "Огнестрел": True, "Холодное": True, "Колющее": True,
        "Тупое/удар": True, "Взрывчатка": True, "Дрон/БПЛА": True,
    },
    "watermark": True,
    "watermark_text": "Weapon Detection Pro · ОВД",
    "show_clock": True,
    "big_alert": True,
    "two_stage": True,
    "verify_imgsz": 640,
    "verify_low": 0.35,
    "verify_high": 0.75,
    "verify_min": 0.35,
    "temporal_vote": True,
    "vote_window": 8,
    "vote_needed": 3,
    "vote_conf": 0.45,
    "screen_filter": True,
    "motion_gate": True,
    "motion_thresh": 3.0,
    "hard_mining": False,
    "hard_low": 0.30,
    "hard_high": 0.50,
    "zones": [],
}

PRESETS = {
    "demo":    {"vote_needed": 3, "vote_window": 6,  "vote_conf": 0.50,
                "base_conf": 0.30, "two_stage": True, "require_person_overlap": False},
    "balance": {"vote_needed": 5, "vote_window": 8,  "vote_conf": 0.60,
                "base_conf": 0.35, "two_stage": True, "require_person_overlap": True},
    "strict":  {"vote_needed": 7, "vote_window": 10, "vote_conf": 0.75,
                "base_conf": 0.40, "two_stage": True, "require_person_overlap": True},
}

def load_font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()

def _open_cam_backend(index):
    """Открывает камеру через AVFoundation (стабильно на macOS) с откатом на дефолт."""
    try:
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            return cap
        cap.release()
    except Exception:
        pass
    try:
        return cv2.VideoCapture(index)
    except Exception:
        return None

def list_av_cameras(max_index=6):
    """Возвращает список рабочих индексов камер (через AVFoundation)."""
    found = []
    for i in range(max_index):
        cap = _open_cam_backend(i)
        ok = bool(cap and cap.isOpened())
        frame_ok = False
        if ok:
            for _ in range(5):
                r, f = cap.read()
                if r and f is not None:
                    frame_ok = True
                    break
                time.sleep(0.05)
        if cap is not None:
            cap.release()
        if ok and frame_ok:
            found.append(i)
    return found

def scan_cameras(max_index=5):
    return list_av_cameras(max_index)

# ============================== Хранилища =============================
class Settings(dict):
    def __init__(self):
        super().__init__(DEFAULTS)
        self.load()

    def load(self):
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                self.update(json.load(f))
        except Exception:
            pass
        eg = dict(DEFAULTS["enabled_groups"])
        eg.update(self.get("enabled_groups", {}) or {})
        self["enabled_groups"] = eg
        # Миграция старых значений источника на новую модель камеры
        src = str(self.get("source", "camera"))
        if src == "auto":
            self["source"] = "camera"
        elif src == "iphone":
            self["source"] = "camera"
            self["camera_choice"] = "iphone"
        elif src == "macbook":
            self["source"] = "camera"
            self["camera_choice"] = "macbook"

    def save(self):
        try:
            with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
                json.dump(dict(self), f, ensure_ascii=False, indent=2)
        except Exception as e:
            print("settings save error:", e)

class EventDB:
    def __init__(self, path=DB_PATH):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS events(
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   ts TEXT, group_name TEXT, label TEXT,
                   conf REAL, snapshot TEXT, clip TEXT)""")
        self.conn.commit()

    def add(self, group_name, label, conf, snapshot="", clip=""):
        with self.lock:
            self.conn.execute(
                "INSERT INTO events(ts,group_name,label,conf,snapshot,clip) "
                "VALUES(?,?,?,?,?,?)",
                (dt.datetime.now().isoformat(timespec="seconds"),
                 group_name, label, float(conf), snapshot, clip))
            self.conn.commit()

    def recent(self, limit=200):
        with self.lock:
            cur = self.conn.execute(
                "SELECT ts,group_name,label,conf,snapshot FROM events "
                "ORDER BY id DESC LIMIT ?", (limit,))
            return cur.fetchall()

    def stats(self):
        with self.lock:
            cur = self.conn.execute(
                "SELECT group_name, COUNT(*) FROM events "
                "GROUP BY group_name ORDER BY 2 DESC")
            return cur.fetchall()

    def clear(self):
        with self.lock:
            self.conn.execute("DELETE FROM events")
            self.conn.commit()

    def export_csv(self, path):
        with self.lock:
            cur = self.conn.execute(
                "SELECT ts,group_name,label,conf,snapshot,clip FROM events ORDER BY id")
            rows = cur.fetchall()
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Время", "Группа", "Объект", "Уверенность", "Снимок", "Клип"])
            w.writerows(rows)
        return len(rows)

class StatsTracker:
    def __init__(self):
        self.lock = threading.Lock()
        self.objects = defaultdict(int)
        self.suppressed = defaultdict(int)
        self.faces = {}

    def add_object(self, cls):
        with self.lock:
            self.objects[cls] += 1

    def add_suppressed(self, label):
        with self.lock:
            self.suppressed[label] += 1

    def update_faces(self, meta):
        with self.lock:
            self.faces = dict(meta)

    def reset(self):
        with self.lock:
            self.objects.clear()
            self.suppressed.clear()

    def summary(self):
        with self.lock:
            g = defaultdict(int)
            a = defaultdict(int)
            for m in self.faces.values():
                g[m.get("gender", "?")] += 1
                a[m.get("age", "—")] += 1
            return (dict(self.objects), dict(self.suppressed),
                    len(self.faces), dict(g), dict(a))

class PerfMonitor:
    def __init__(self):
        self.fps = 0.0
        self.infer_ms = 0.0
        self._last = time.time()

    def tick_frame(self):
        now = time.time()
        d = now - self._last
        self._last = now
        if d > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / d)

    def tick_infer(self, ms):
        self.infer_ms = 0.9 * self.infer_ms + 0.1 * ms

class VoteTracker:
    """IoU-трекер + темпоральное голосование."""
    def __init__(self, settings, iou_thr=0.3, max_miss=12):
        self.s = settings
        self.iou_thr = iou_thr
        self.max_miss = max_miss
        self.tracks = {}
        self._next = 0

    @property
    def window(self):
        return int(self.s.get("vote_window", 8))

    @property
    def need(self):
        return int(self.s.get("vote_needed", 5))

    @property
    def vote_conf(self):
        return float(self.s.get("vote_conf", 0.6))

    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / ua if ua > 0 else 0.0

    def update(self, dets):
        results = [None] * len(dets)
        used = set()
        win = self.window
        for i, d in enumerate(dets):
            best, bid = self.iou_thr, None
            for tid, t in self.tracks.items():
                if tid in used:
                    continue
                v = self._iou(d["box"], t["box"])
                if v >= best:
                    best, bid = v, tid
            if bid is None:
                self._next += 1
                bid = self._next
                self.tracks[bid] = {"box": d["box"], "confs": [], "miss": 0,
                                    "cls": d["cls"]}
            used.add(bid)
            t = self.tracks[bid]
            t["box"] = d["box"]
            t["miss"] = 0
            t["cls"] = d["cls"]
            t["confs"].append(float(d["conf"]))
            t["confs"] = t["confs"][-win:]
            votes = sum(1 for c in t["confs"] if c >= self.vote_conf)
            results[i] = (bid, votes >= self.need)
        for tid in list(self.tracks):
            if tid not in used:
                self.tracks[tid]["miss"] += 1
                if self.tracks[tid]["miss"] > self.max_miss:
                    del self.tracks[tid]
        return results

class FaceGallery:
    def __init__(self, max_faces=80):
        hc = cv2.data.haarcascades
        self.cascade = cv2.CascadeClassifier(hc + "haarcascade_frontalface_default.xml")
        self.eyes = cv2.CascadeClassifier(hc + "haarcascade_eye.xml")
        self.sigs, self.avatars, self.ids = [], [], []
        self.max_faces = max_faces
        self._counter = 0
        self.lock = threading.Lock()

    def _signature(self, face_bgr):
        hsv = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist.flatten().astype(np.float32)

    def detect_and_match(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, 1.15, 7, minSize=(70, 70))
        out = []
        for (x, y, w, h) in faces:
            roi = gray[y:y + h, x:x + w]
            eyes = self.eyes.detectMultiScale(roi, 1.1, 6, minSize=(15, 15))
            if len(eyes) < 1:
                continue
            crop = frame_bgr[y:y + h, x:x + w]
            if crop.size == 0:
                continue
            fid = self._match_or_add(self._signature(crop), crop)
            out.append((int(x), int(y), int(w), int(h), fid))
        return out

    def _match_or_add(self, sig, crop, thr=0.6):
        with self.lock:
            best, best_score = -1, -1.0
            for i, s in enumerate(self.sigs):
                score = cv2.compareHist(sig, s, cv2.HISTCMP_CORREL)
                if score > best_score:
                    best, best_score = i, score
            if best_score >= thr:
                return self.ids[best]
            if len(self.sigs) >= self.max_faces:
                return "Лицо ?"
            self._counter += 1
            fid = f"Лицо {self._counter}"
            self.sigs.append(sig)
            self.avatars.append(cv2.resize(crop, (96, 96)))
            self.ids.append(fid)
            return fid

class ZoneManager:
    def __init__(self, zones):
        self.zones = zones or []

    def contains(self, cx, cy, w, h):
        if not self.zones:
            return True
        for poly in self.zones:
            pts = np.array([[px * w, py * h] for px, py in poly], dtype=np.int32)
            if cv2.pointPolygonTest(pts, (float(cx), float(cy)), False) >= 0:
                return True
        return False

    def draw(self, frame):
        h, w = frame.shape[:2]
        for poly in self.zones:
            pts = np.array([[int(px * w), int(py * h)] for px, py in poly], dtype=np.int32)
            cv2.polylines(frame, [pts], True, (0, 255, 180), 2)

class ClipRecorder:
    # ВАЖНО: cv2.VideoWriter (FFMPEG) НЕ потокобезопасен. push() вызывается из
    # потока захвата, а start() — из потока инференса (через _handle_alerts).
    # Одновременная запись из двух потоков рушит внутреннее состояние FFMPEG
    # и вызывает segmentation fault в writeFrame(). Поэтому ВСЯ работа с
    # writer защищена одним локом, а запись обёрнута в try/except.
    def __init__(self, fps=20, seconds=6, size=(1280, 720)):
        self.fps, self.seconds, self.size = fps, seconds, size
        self.pre = deque(maxlen=int(fps * seconds))
        self.writer = None
        self.frames_left = 0
        self.path = ""
        self.lock = threading.Lock()

    def push(self, frame):
        with self.lock:
            self.pre.append(frame.copy())
            if self.writer is not None:
                try:
                    self.writer.write(cv2.resize(frame, self.size))
                except Exception as e:
                    print("clip write error:", e)
                self.frames_left -= 1
                if self.frames_left <= 0:
                    try:
                        self.writer.release()
                    except Exception:
                        pass
                    self.writer = None

    def start(self):
        with self.lock:
            if self.writer is not None:
                return self.path
            ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.path = os.path.join(CLIPS_DIR, f"alert_{ts}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(self.path, fourcc, self.fps, self.size)
            for f in list(self.pre):
                try:
                    self.writer.write(cv2.resize(f, self.size))
                except Exception as e:
                    print("clip prebuffer error:", e)
            self.frames_left = int(self.fps * self.seconds)
            return self.path

    def release(self):
        with self.lock:
            if self.writer is not None:
                try:
                    self.writer.release()
                except Exception:
                    pass
                self.writer = None

# ============================== Детектор ==============================
def pick_device():
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

class Detector:
    def __init__(self, settings):
        self.s = settings
        self.device = pick_device()
        # ВАЖНО: half-precision на MPS (Apple Silicon) нестабилен в ultralytics/torch
        # и приводит к segmentation fault во время инференса. Включаем half ТОЛЬКО на CUDA.
        self.half = self.device == "cuda" and bool(self.s.get("half", True))
        base = MODEL_PATH_N if (self.s.get("lite") and os.path.exists(MODEL_PATH_N)) else MODEL_PATH
        self.model = YOLO(base)
        try:
            self.model.fuse()
        except Exception:
            pass
        self.weapon = None
        self.using_trained = False
        if self.s.get("use_trained", True) and os.path.exists(WEAPON_MODEL):
            try:
                self.weapon = YOLO(WEAPON_MODEL)
                self.using_trained = True
            except Exception as e:
                print("weapon model load error:", e)

    def infer(self, frame):
        dets = []
        try:
            dets += self._run(self.model, frame)
        except Exception as e:
            print("COCO infer error:", e)
        if self.weapon is not None:
            try:
                dets += self._run(self.weapon, frame)
            except Exception as e:
                print("weapon infer error:", e)
        return dets

    def _run(self, model, frame):
        kw = dict(imgsz=int(self.s["infer_size"]), conf=float(self.s["base_conf"]),
                  device=self.device, verbose=False)
        if self.half:  # передаём half только когда он реально нужен (CUDA) — иначе нет предупреждения
            kw["half"] = True
        res = model.predict(frame, **kw)[0]
        out = []
        if res.boxes is None:
            return out
        names = model.names
        for b in res.boxes:
            cls = names[int(b.cls)]
            conf = float(b.conf)
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            out.append((cls, conf, x1, y1, x2, y2))
        return out

    def verify(self, frame, box, group_classes):
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        mw = int((x2 - x1) * 0.25)
        mh = int((y2 - y1) * 0.25)
        cx1, cy1 = max(0, x1 - mw), max(0, y1 - mh)
        cx2, cy2 = min(w, x2 + mw), min(h, y2 + mh)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return 0.0
        model = self.weapon if self.weapon is not None else self.model
        try:
            kw = dict(imgsz=int(self.s.get("verify_imgsz", 640)), conf=0.20,
                      device=self.device, verbose=False)
            if self.half:
                kw["half"] = True
            res = model.predict(crop, **kw)[0]
        except Exception:
            return 0.0
        if res.boxes is None:
            return 0.0
        names = model.names
        best = 0.0
        gset = group_classes or set()
        for b in res.boxes:
            cls = names[int(b.cls)]
            if cls in gset or cls in DANGER_CLASSES:
                best = max(best, float(b.conf))
        return best

# ============================ Приложение ============================
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.s = Settings()
        ctk.set_appearance_mode(self.s.get("appearance", "Dark"))
        try:
            ctk.set_widget_scaling(float(self.s.get("ui_scale", 1.0)))
        except Exception:
            pass
        self.title(APP_NAME)
        self.geometry("1320x820")
        self.minsize(1080, 680)

        self.db = EventDB()
        self.stats = StatsTracker()
        self.perf = PerfMonitor()
        self.votes = VoteTracker(self.s)
        self.faces = FaceGallery()
        self.zones = ZoneManager(self.s.get("zones", []))
        self.clip = ClipRecorder(seconds=int(self.s.get("clip_seconds", 6)))
        self.detector = None

        self.drone = AX.ZeroShotExpert() if ADV_AVAILABLE else None
        self._drone_ready = False
        self._online_alive = False
        self._oe_face = None
        self._oe_obj = None

        self.running = False
        self._cap_thread = None
        self._infer_thread = None
        self._raw = None
        self._raw_lock = threading.Lock()
        self._dets = []
        self._dets_lock = threading.Lock()
        self._face_boxes = []
        self._face_meta = {}
        self._alert_times = {}
        self._hard_times = {}
        self._verify_budget = 0
        self._prev_small = None
        self._panel_tick = 0
        self._frame_idx = 0
        self._is_file = False
        self._src_fps = 0.0
        self.cap = None
        self._photo = None
        self._paused = False
        self._frozen = None
        self._fs = False
        self._test_until = 0.0
        self._settings_root = None
        self.seg_cam = None
        self.cam_status = None
        self._font = load_font(20)
        self._font_s = load_font(15)
        self._font_big = load_font(30)

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._bind_hotkeys()
        self.after(60, self._pump_gui)
        self.after(800, self._manage_online)
        self.after(700, self._refresh_log)
        self.after(900, self._refresh_stats)
        self.after(1500, self._refresh_faces_panel)

    # ------------------------------ UI ------------------------------
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.tabs = ctk.CTkTabview(self)
        self.tabs.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        for name in ("Камера", "Лица", "Статистика", "Журнал", "Настройки"):
            self.tabs.add(name)
        self._build_camera_tab(self.tabs.tab("Камера"))
        self._build_faces_tab(self.tabs.tab("Лица"))
        self._build_stats_tab(self.tabs.tab("Статистика"))
        self._build_log_tab(self.tabs.tab("Журнал"))
        self._build_settings_tab(self.tabs.tab("Настройки"))

    def _build_camera_tab(self, root):
        root.grid_columnconfigure(0, weight=4)
        root.grid_columnconfigure(1, weight=1)
        root.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(root)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=6)
        self.btn_start = ctk.CTkButton(top, text="▶ Старт", width=90, command=self.start)
        self.btn_start.pack(side="left", padx=3)
        self.btn_stop = ctk.CTkButton(top, text="■ Стоп", width=80, command=self.stop, fg_color="#7f1d1d")
        self.btn_stop.pack(side="left", padx=3)
        self.btn_snap = ctk.CTkButton(top, text="📷 Снимок", width=90, command=self._snapshot)
        self.btn_snap.pack(side="left", padx=3)
        self.btn_pause = ctk.CTkButton(top, text="⏸ Пауза", width=90, command=self._toggle_pause)
        self.btn_pause.pack(side="left", padx=3)
        # Быстрый переключатель камеры прямо на вкладке «Камера»
        ctk.CTkButton(top, text="💻 MacBook", width=100,
                      command=lambda: self._set_camera_choice("macbook")).pack(side="left", padx=3)
        ctk.CTkButton(top, text="📱 iPhone", width=90,
                      command=lambda: self._set_camera_choice("iphone")).pack(side="left", padx=3)
        self.btn_full = ctk.CTkButton(top, text="⛶ Экран", width=80, command=self._toggle_fullscreen)
        self.btn_full.pack(side="left", padx=3)
        self.btn_report = ctk.CTkButton(top, text="📄 Отчёт", width=90, command=self._make_report)
        self.btn_report.pack(side="left", padx=3)
        self.net_txt = ctk.CTkLabel(top, text="офлайн")
        self.net_txt.pack(side="right", padx=(0, 8))
        self.net_lbl = ctk.CTkLabel(top, text="●", text_color="#888")
        self.net_lbl.pack(side="right")
        self.status = ctk.CTkLabel(root, text="Готово", anchor="w")
        self.status.grid(row=2, column=0, columnspan=2, sticky="ew", padx=10)
        self.video = ctk.CTkLabel(root, text="Нет сигнала", fg_color="#111111")
        self.video.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)
        side = ctk.CTkFrame(root)
        side.grid(row=1, column=1, sticky="nsew", padx=6, pady=6)
        ctk.CTkLabel(side, text="Активные детекции",
                     font=("", 15, "bold")).pack(anchor="w", padx=8, pady=(8, 4))
        self.det_panel = ctk.CTkScrollableFrame(side)
        self.det_panel.pack(fill="both", expand=True, padx=6, pady=6)

    def _build_faces_tab(self, root):
        ctk.CTkLabel(root, text="Обнаруженные лица (офлайн-галерея, онлайн-обогащение)",
                     font=("", 15, "bold")).pack(anchor="w", padx=10, pady=8)
        self.faces_panel = ctk.CTkScrollableFrame(root)
        self.faces_panel.pack(fill="both", expand=True, padx=10, pady=8)

    def _build_stats_tab(self, root):
        self.stats_box = ctk.CTkTextbox(root)
        self.stats_box.pack(fill="both", expand=True, padx=10, pady=10)

    def _build_log_tab(self, root):
        top = ctk.CTkFrame(root)
        top.pack(fill="x", padx=10, pady=(10, 4))
        ctk.CTkButton(top, text="Экспорт CSV", command=self._export_csv).pack(side="left")
        ctk.CTkButton(top, text="HTML-отчёт", command=self._make_report).pack(side="left", padx=6)
        ctk.CTkButton(top, text="Открыть папку снимков",
                      command=lambda: os.system(f"open '{SNAPSHOT_DIR}'")).pack(side="left", padx=6)
        self.log_box = ctk.CTkTextbox(root)
        self.log_box.pack(fill="both", expand=True, padx=10, pady=8)

    def _build_settings_tab(self, root):
        self._settings_root = root
        scroll = ctk.CTkScrollableFrame(root)
        scroll.pack(fill="both", expand=True, padx=10, pady=10)

        mgmt = ctk.CTkFrame(scroll)
        mgmt.pack(fill="x", pady=6)
        ctk.CTkLabel(mgmt, text="Пресеты и управление", font=("", 14, "bold")).pack(anchor="w", padx=8, pady=4)
        pr = ctk.CTkFrame(mgmt)
        pr.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(pr, text="Чувствительность:").pack(side="left")
        ctk.CTkButton(pr, text="🎬 Демо", width=80,
                      command=lambda: self._apply_preset("demo")).pack(side="left", padx=4)
        ctk.CTkButton(pr, text="⚖️ Баланс", width=90,
                      command=lambda: self._apply_preset("balance")).pack(side="left", padx=4)
        ctk.CTkButton(pr, text="🛡️ Строгий", width=90,
                      command=lambda: self._apply_preset("strict")).pack(side="left", padx=4)
        r2 = ctk.CTkFrame(mgmt)
        r2.pack(fill="x", padx=12, pady=4)
        ctk.CTkButton(r2, text="🚨 Тест тревоги", width=130, fg_color="#b91c1c",
                      command=self._test_alarm).pack(side="left", padx=4)
        ctk.CTkButton(r2, text="🌗 Тема", width=80, command=self._toggle_theme).pack(side="left", padx=4)
        ctk.CTkButton(r2, text="🧹 Очистить журнал", width=150,
                      command=self._clear_history).pack(side="left", padx=4)
        r3 = ctk.CTkFrame(mgmt)
        r3.pack(fill="x", padx=12, pady=4)
        ctk.CTkButton(r3, text="💾 Сохранить пресет", width=160,
                      command=self._save_preset).pack(side="left", padx=4)
        ctk.CTkButton(r3, text="📂 Загрузить пресет", width=160,
                      command=self._load_preset).pack(side="left", padx=4)
        ctk.CTkButton(r3, text="↩️ Сброс", width=100,
                      command=self._reset_defaults).pack(side="left", padx=4)
        r4 = ctk.CTkFrame(mgmt)
        r4.pack(fill="x", padx=12, pady=4)
        ctk.CTkButton(r4, text="📂 Снимки", width=100,
                      command=lambda: os.system(f"open '{SNAPSHOT_DIR}'")).pack(side="left", padx=4)
        ctk.CTkButton(r4, text="📂 Клипы", width=100,
                      command=lambda: os.system(f"open '{CLIPS_DIR}'")).pack(side="left", padx=4)
        ctk.CTkButton(r4, text="📄 Открыть отчёт", width=140,
                      command=lambda: os.system(f"open '{os.path.join(BASE_DIR, 'report.html')}'")).pack(side="left", padx=4)

        src = ctk.CTkFrame(scroll)
        src.pack(fill="x", pady=6)
        ctk.CTkLabel(src, text="Источник видео", font=("", 14, "bold")).pack(anchor="w", padx=8, pady=4)
        ctk.CTkLabel(src, text="MacBook = встроенная камера. iPhone = Continuity Camera (телефон рядом, разблокирован).",
                     text_color="#999").pack(anchor="w", padx=12)
        camrow = ctk.CTkFrame(src)
        camrow.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(camrow, text="Камера:").pack(side="left")
        self.seg_cam = ctk.CTkSegmentedButton(
            camrow, values=["💻 MacBook", "📱 iPhone"], command=self._on_seg_camera)
        self.seg_cam.pack(side="left", padx=8)
        self.seg_cam.set("📱 iPhone" if self.s.get("camera_choice", "macbook") == "iphone" else "💻 MacBook")
        ctk.CTkButton(camrow, text="🔍 Найти камеры", command=self._scan_cameras).pack(side="left", padx=4)
        self.cam_status = ctk.CTkLabel(camrow, text="", text_color="#999")
        self.cam_status.pack(side="left", padx=8)

        filerow = ctk.CTkFrame(src)
        filerow.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(filerow, text="Или файл / RTSP:").pack(side="left")
        self.src_entry = ctk.CTkEntry(filerow, width=260,
                                      placeholder_text="путь к видео / RTSP")
        self.src_entry.pack(side="left", padx=8)
        cur_src = str(self.s.get("source", "camera"))
        if cur_src not in ("camera",) and not cur_src.isdigit():
            self.src_entry.insert(0, cur_src)
        ctk.CTkButton(filerow, text="Применить файл", command=self._apply_source).pack(side="left", padx=4)
        ctk.CTkButton(filerow, text="📁 Выбрать видеофайл",
                      command=self._pick_video).pack(side="left", padx=4)
        ctk.CTkButton(filerow, text="🎥 Вернуть камеру",
                      command=self._use_camera).pack(side="left", padx=4)

        det = ctk.CTkFrame(scroll)
        det.pack(fill="x", pady=6)
        ctk.CTkLabel(det, text="Что детектировать", font=("", 14, "bold")).pack(anchor="w", padx=8, pady=4)
        ctk.CTkLabel(det, text="Выключенная категория полностью игнорируется.",
                     text_color="#999").pack(anchor="w", padx=12)
        eg = dict(self.s.get("enabled_groups", {}))
        for gname in GROUPS.keys():
            var = tk.BooleanVar(value=bool(eg.get(gname, True)))
            ctk.CTkSwitch(det, text=gname, variable=var,
                          command=lambda g=gname, v=var: self._set_group(g, v)).pack(anchor="w", padx=14, pady=3)
        ctk.CTkSwitch(det, text="Показывать людей",
                      variable=tk.BooleanVar(value=bool(self.s.get("show_person", True))),
                      command=lambda: None).pack(anchor="w", padx=14, pady=3)

        acc = ctk.CTkFrame(scroll)
        acc.pack(fill="x", pady=6)
        ctk.CTkLabel(acc, text="Точность и борьба с ложняками", font=("", 14, "bold")).pack(anchor="w", padx=8, pady=4)
        for text, key in [
            ("Двухступенчатая проверка (Stage-2 на спорных)", "two_stage"),
            ("Темпоральное голосование (N кадров подряд)", "temporal_vote"),
            ("Игнорировать оружие на экранах ТВ/ноутбуков", "screen_filter"),
            ("Анализ по движению (экономия на статике)", "motion_gate"),
            ("Сбор сложных кейсов для дообучения", "hard_mining"),
        ]:
            var = tk.BooleanVar(value=bool(self.s.get(key, False)))
            ctk.CTkSwitch(acc, text=text, variable=var,
                          command=lambda k=key, v=var: self._set_flag(k, v)).pack(anchor="w", padx=14, pady=3)
        btnr = ctk.CTkFrame(acc)
        btnr.pack(fill="x", padx=12, pady=6)
        ctk.CTkButton(btnr, text="⚙️ Экспорт в Core ML (ускорение)",
                      command=self._export_coreml).pack(side="left")
        ctk.CTkButton(btnr, text="📁 Папка сложных кейсов",
                      command=lambda: os.system(f"open '{HARD_DIR}'")).pack(side="left", padx=6)

        ui = ctk.CTkFrame(scroll)
        ui.pack(fill="x", pady=6)
        ctk.CTkLabel(ui, text="Интерфейс и комиссия", font=("", 14, "bold")).pack(anchor="w", padx=8, pady=4)
        for text, key in [("Водяной знак на видео", "watermark"),
                          ("Дата/время на видео", "show_clock"),
                          ("Крупный баннер тревоги (огнестрел/взрыв)", "big_alert")]:
            var = tk.BooleanVar(value=bool(self.s.get(key, True)))
            ctk.CTkSwitch(ui, text=text, variable=var,
                          command=lambda k=key, v=var: self._set_flag(k, v)).pack(anchor="w", padx=14, pady=3)
        wrow = ctk.CTkFrame(ui)
        wrow.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(wrow, text="Текст водяного знака:").pack(side="left")
        self.wm_entry = ctk.CTkEntry(wrow, width=320)
        self.wm_entry.pack(side="left", padx=8)
        self.wm_entry.insert(0, str(self.s.get("watermark_text", "")))
        ctk.CTkButton(wrow, text="Сохранить", command=self._save_watermark).pack(side="left", padx=4)

        flags = ctk.CTkFrame(scroll)
        flags.pack(fill="x", pady=6)
        ctk.CTkLabel(flags, text="Режимы и оптимизация", font=("", 14, "bold")).pack(anchor="w", padx=8, pady=4)
        flag_defs = [
            ("Лёгкая модель (быстрее, для 8 ГБ)", "lite"),
            ("Half-precision (только CUDA; на Mac/MPS отключено — иначе краш)", "half"),
            ("Дообученная модель оружия", "use_trained"),
            ("Онлайн-режим (лица/доп. проверки)", "online_mode"),
            ("Детект дронов (онлайн, YOLO-World)", "drone_mode"),
            ("Зацикливать видеофайл", "loop_video"),
            ("Требовать человека рядом с предметом", "require_person_overlap"),
            ("Зеркало (для фронталки)", "mirror"),
            ("Запись клипов тревог", "record_clips"),
            ("Звук тревоги", "sound"),
        ]
        for text, key in flag_defs:
            var = tk.BooleanVar(value=bool(self.s.get(key, False)))
            ctk.CTkSwitch(flags, text=text, variable=var,
                          command=lambda k=key, v=var: self._set_flag(k, v)).pack(anchor="w", padx=14, pady=3)

        sl = ctk.CTkFrame(scroll)
        sl.pack(fill="x", pady=6)
        ctk.CTkLabel(sl, text="Тонкая настройка", font=("", 14, "bold")).pack(anchor="w", padx=8, pady=4)
        self._add_slider(sl, "Инференс каждый N-й кадр", "detect_every_n", 1, 6, 5, integer=True)
        self._add_slider(sl, "Размер инференса (px)", "infer_size", 320, 768, 7, step=64)
        self._add_slider(sl, "Базовый порог", "base_conf", 0.2, 0.6, 8)
        self._add_slider(sl, "Голосов нужно (из окна)", "vote_needed", 2, 8, 6, integer=True)
        self._add_slider(sl, "Окно голосования (кадров)", "vote_window", 4, 12, 8, integer=True)
        self._add_slider(sl, "Порог голоса (conf)", "vote_conf", 0.4, 0.85, 9)
        self._add_slider(sl, "Размер проверки Stage-2 (px)", "verify_imgsz", 448, 768, 5, step=64)
        self._add_slider(sl, "Лица каждый N-й цикл", "face_every", 1, 8, 7, integer=True)
        self._add_slider(sl, "Дрон каждый N-й цикл", "drone_every", 2, 10, 8, integer=True)
        ctk.CTkLabel(scroll, text="Модель/half/lite применяются при следующем «Старт». Горячие клавиши: s — снимок, p — пауза, t — тест тревоги, F11 — экран.",
                     text_color="#999").pack(anchor="w", padx=8, pady=6)

    def _add_slider(self, parent, label, key, lo, hi, steps, integer=False, step=None):
        row = ctk.CTkFrame(parent)
        row.pack(fill="x", padx=10, pady=4)
        val = self.s.get(key, lo)
        cap = ctk.CTkLabel(row, text=f"{label}: {val}", width=300, anchor="w")
        cap.pack(side="left")

        def on_change(v, k=key, c=cap, lb=label, ig=integer, st=step):
            if st:
                v = int(round(float(v) / st) * st)
            elif ig:
                v = int(round(float(v)))
            else:
                v = round(float(v), 2)
            self.s[k] = v
            self.s.save()
            c.configure(text=f"{lb}: {v}")

        sld = ctk.CTkSlider(row, from_=lo, to=hi, number_of_steps=steps, command=on_change)
        sld.set(val)
        sld.pack(side="left", fill="x", expand=True, padx=8)

    # --------------------------- Настройки --------------------------
    def _set_flag(self, key, var):
        self.s[key] = bool(var.get())
        self.s.save()
        if key in ("lite", "half", "use_trained"):
            self.detector = None
            self.status.configure(text="Изменение модели применится при следующем «Старт»")

    def _set_group(self, gname, var):
        eg = dict(self.s.get("enabled_groups", {}))
        eg[gname] = bool(var.get())
        self.s["enabled_groups"] = eg
        self.s.save()
        self.status.configure(text=f"Категория «{gname}»: {'вкл' if eg[gname] else 'выкл'}")

    def _save_watermark(self):
        self.s["watermark_text"] = self.wm_entry.get().strip()
        self.s.save()
        self.status.configure(text="Водяной знак обновлён")

    def _apply_preset(self, name):
        p = PRESETS.get(name)
        if not p:
            return
        self.s.update(p)
        self.s.save()
        self.status.configure(text=f"Пресет «{name}» применён")
        self._rebuild_settings()

    def _rebuild_settings(self):
        if self._settings_root is None:
            return
        try:
            for wdg in self._settings_root.winfo_children():
                wdg.destroy()
            self._build_settings_tab(self._settings_root)
        except Exception as e:
            print("rebuild settings error:", e)

    def _test_alarm(self):
        self._test_until = time.time() + 4.0
        if self.s.get("sound", True):
            try:
                print("\a", end="", flush=True)
            except Exception:
                pass
        self.status.configure(text="Тест тревоги (демо) — 4 сек")

    def _toggle_theme(self):
        cur = self.s.get("appearance", "Dark")
        new = "Light" if cur == "Dark" else "Dark"
        self.s["appearance"] = new
        self.s.save()
        try:
            ctk.set_appearance_mode(new)
        except Exception:
            pass
        self.status.configure(text=f"Тема: {new}")

    def _clear_history(self):
        try:
            self.db.clear()
            self.stats.reset()
            self.status.configure(text="Журнал и статистика очищены")
        except Exception as e:
            self.status.configure(text=f"Ошибка очистки: {e}")

    def _save_preset(self):
        try:
            path = filedialog.asksaveasfilename(
                title="Сохранить пресет", defaultextension=".json",
                filetypes=[("JSON", "*.json")])
        except Exception as e:
            self.status.configure(text=f"Диалог недоступен: {e}")
            return
        if path:
            try:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(dict(self.s), f, ensure_ascii=False, indent=2)
                self.status.configure(text=f"Пресет сохранён: {os.path.basename(path)}")
            except Exception as e:
                self.status.configure(text=f"Ошибка сохранения: {e}")

    def _load_preset(self):
        try:
            path = filedialog.askopenfilename(
                title="Загрузить пресет",
                filetypes=[("JSON", "*.json"), ("Все файлы", "*.*")])
        except Exception as e:
            self.status.configure(text=f"Диалог недоступен: {e}")
            return
        if path:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.s.update(data)
                eg = dict(DEFAULTS["enabled_groups"])
                eg.update(self.s.get("enabled_groups", {}) or {})
                self.s["enabled_groups"] = eg
                self.s.save()
                try:
                    ctk.set_appearance_mode(self.s.get("appearance", "Dark"))
                except Exception:
                    pass
                self._rebuild_settings()
                self.status.configure(text=f"Пресет загружен: {os.path.basename(path)}")
            except Exception as e:
                self.status.configure(text=f"Ошибка загрузки: {e}")

    def _reset_defaults(self):
        try:
            self.s.clear()
            self.s.update(DEFAULTS)
            self.s["enabled_groups"] = dict(DEFAULTS["enabled_groups"])
            self.s.save()
            try:
                ctk.set_appearance_mode(self.s.get("appearance", "Dark"))
            except Exception:
                pass
            self._rebuild_settings()
            self.status.configure(text="Настройки сброшены к значениям по умолчанию")
        except Exception as e:
            self.status.configure(text=f"Ошибка сброса: {e}")

    # --------------------- Выбор камеры (НОВОЕ) ---------------------
    def _on_seg_camera(self, value):
        self._set_camera_choice("iphone" if "iPhone" in value else "macbook")

    def _set_camera_choice(self, choice):
        choice = "iphone" if choice == "iphone" else "macbook"
        self.s["camera_choice"] = choice
        self.s["source"] = "camera"
        self.s.save()
        if self.seg_cam is not None:
            try:
                self.seg_cam.set("📱 iPhone" if choice == "iphone" else "💻 MacBook")
            except Exception:
                pass
        name = "iPhone (Continuity Camera)" if choice == "iphone" else "MacBook (встроенная)"
        if self.running:
            self.status.configure(text=f"Камера → {name}. Перезапускаю…")
            self.stop()
            self.after(300, self.start)
        else:
            self.status.configure(text=f"Камера: {name} — нажми «Старт»")

    def _use_camera(self):
        self.s["source"] = "camera"
        self.s.save()
        self.status.configure(text="Источник: камера — нажми «Старт»")

    def _scan_cameras(self):
        if self.running:
            if self.cam_status is not None:
                self.cam_status.configure(text="сначала «Стоп»")
            return
        if self.cam_status is not None:
            self.cam_status.configure(text="сканирую…")
        self.update_idletasks()

        def work():
            found = list_av_cameras()

            def done():
                if found:
                    self.s["iphone_index"] = found[0]
                    if len(found) > 1:
                        self.s["macbook_index"] = found[1]
                    self.s.save()
                    txt = ("Найдены индексы: " + ", ".join(map(str, found)) +
                           f"  (iPhone→{found[0]}" +
                           (f", MacBook→{found[1]}" if len(found) > 1 else "") + ")")
                else:
                    txt = "Камеры не найдены — проверь разрешения (Системные настройки → Конфиденциальность → Камера)"
                if self.cam_status is not None:
                    self.cam_status.configure(text=txt)
            self.after(0, done)
        threading.Thread(target=work, daemon=True).start()

    def _apply_source(self):
        val = self.src_entry.get().strip()
        if not val:
            self.status.configure(text="Укажи путь к файлу или RTSP")
            return
        self.s["source"] = val
        self.s.save()
        self.status.configure(text=f"Источник: {val} (нажми «Старт»)")

    def _pick_video(self):
        try:
            path = filedialog.askopenfilename(
                title="Выбери видеофайл",
                filetypes=[("Видео", "*.mp4 *.mov *.avi *.mkv *.m4v"), ("Все файлы", "*.*")])
        except Exception as e:
            self.status.configure(text=f"Не открыть диалог: {e}")
            return
        if path:
            self.s["source"] = path
            self.s.save()
            self.src_entry.delete(0, "end")
            self.src_entry.insert(0, path)
            self.status.configure(text=f"Видеофайл: {os.path.basename(path)} — нажми «Старт»")

    # ---------------------------- Запуск ----------------------------
    def start(self):
        if self.running:
            return
        if self.detector is None:
            try:
                self.status.configure(text="Загрузка моделей…")
                self.update_idletasks()
                self.detector = Detector(self.s)
            except Exception as e:
                self.status.configure(text=f"Ошибка модели: {e}")
                return
        mode = str(self.s.get("source", "camera"))
        self._is_file = False
        self._src_fps = 0.0
        if mode in ("camera", "auto", "iphone", "macbook"):
            choice = self.s.get("camera_choice", "macbook")
            if mode == "iphone":
                choice = "iphone"
            elif mode == "macbook":
                choice = "macbook"
            if choice == "iphone":
                # На этом Mac iPhone (Continuity Camera) оказался на индексе 0
                candidates = [int(self.s.get("iphone_index", 0)), 0, 1, 2, 3]
                warm = 45
            else:
                # Встроенная камера MacBook на этом устройстве — индекс > 0
                candidates = [int(self.s.get("macbook_index", 1)), 1, 2, 3, 0]
                warm = 20
            seen = set()
            candidates = [c for c in candidates if not (c in seen or seen.add(c))]
        elif mode.isdigit():
            candidates, warm = [int(mode)], 30
        else:
            candidates, warm = [mode], 8
            self._is_file = os.path.exists(mode)
        self.cap = self._open_capture(candidates, warm, self._is_file)
        if self.cap is None:
            who = "iPhone" if self.s.get("camera_choice", "macbook") == "iphone" else "MacBook"
            self.status.configure(
                text=f"Камера ({who}) не открылась. Нажми «🔍 Найти камеры», проверь разрешения/подключение.")
            return
        if self._is_file:
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            self._src_fps = fps if (fps and fps > 1) else 25.0
        self.running = True
        self._paused = False
        self._frame_idx = 0
        self._prev_small = None
        self._cap_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._infer_thread = threading.Thread(target=self._infer_loop, daemon=True)
        self._cap_thread.start()
        self._infer_thread.start()
        if self._is_file:
            src_txt = f"файл: {os.path.basename(mode)}"
        elif mode.isdigit():
            src_txt = f"камера #{mode}"
        else:
            src_txt = "iPhone" if self.s.get("camera_choice", "macbook") == "iphone" else "MacBook"
        self.status.configure(text=f"Работает ({src_txt}, {self.detector.device}, "
                                   f"{'half' if self.detector.half else 'full'})")

    def _open_capture(self, candidates, warmup, is_file=False):
        for cand in candidates:
            try:
                if is_file:
                    cap = cv2.VideoCapture(cand)
                else:
                    cap = _open_cam_backend(cand)
            except Exception:
                continue
            if cap is None:
                continue
            if cap.isOpened():
                if not is_file and (isinstance(cand, int) or str(cand).isdigit()):
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.s.get("cap_width", 960)))
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.s.get("cap_height", 540)))
                for _ in range(warmup):
                    ok, f = cap.read()
                    if ok and f is not None:
                        return cap
                    time.sleep(0.02 if is_file else 0.1)
            cap.release()
        return None

    def stop(self):
        # ФИКС вылета: сначала останавливаем потоки и ДОЖИДАЕМСЯ их завершения,
        # и только потом освобождаем камеру. Иначе release() из UI-потока во время
        # cap.read() в фоновом потоке вызывает нативный краш OpenCV.
        if not self.running and self.cap is None:
            self.status.configure(text="Уже остановлено")
            return
        self.running = False
        cur = threading.current_thread()
        for t in (self._cap_thread, self._infer_thread):
            try:
                if t is not None and t.is_alive() and t is not cur:
                    t.join(timeout=1.5)
            except Exception:
                pass
        self._cap_thread = None
        self._infer_thread = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        try:
            self.clip.release()  # закрыть видео-райтер клипа (FFMPEG не потокобезопасен)
        except Exception:
            pass
        with self._raw_lock:
            self._raw = None
        with self._dets_lock:
            self._dets = []
        self._face_boxes = []
        self._paused = False
        try:
            self.btn_pause.configure(text="⏸ Пауза")
        except Exception:
            pass
        self.status.configure(text="Остановлено")

    # ---------------------------- Потоки ----------------------------
    def _capture_loop(self):
        misses = 0
        delay = (1.0 / self._src_fps) if (self._is_file and self._src_fps > 0) else 0.0
        while self.running and self.cap is not None:
            try:
                if self._paused:
                    time.sleep(0.05)
                    continue
                t0 = time.time()
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    if self._is_file:
                        if self.s.get("loop_video", True):
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        self.running = False
                        self.after(0, lambda: self.status.configure(text="Видео закончилось"))
                        break
                    misses += 1
                    if misses > 80:
                        self.after(0, lambda: self.status.configure(text="Поток прерван"))
                        break
                    time.sleep(0.02)
                    continue
                misses = 0
                if self.s.get("mirror", False) and not self._is_file:
                    frame = cv2.flip(frame, 1)
                with self._raw_lock:
                    self._raw = frame
                if self.clip and self.s.get("record_clips", True):
                    self.clip.push(frame)
                self.perf.tick_frame()
                if delay > 0:
                    el = time.time() - t0
                    if el < delay:
                        time.sleep(delay - el)
            except Exception as e:
                print("capture error:", e)
                time.sleep(0.05)

    def _infer_loop(self):
        while self.running:
            try:
                if self._paused:
                    time.sleep(0.05)
                    continue
                with self._raw_lock:
                    frame = None if self._raw is None else self._raw.copy()
                if frame is None:
                    time.sleep(0.01)
                    continue
                self._frame_idx += 1
                eff_every = max(1, int(self.s.get("detect_every_n", 2)))
                if self.s.get("motion_gate", True):
                    small = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
                    if self._prev_small is not None:
                        motion = float(np.mean(cv2.absdiff(small, self._prev_small)))
                    else:
                        motion = 999.0
                    self._prev_small = small
                    if motion < float(self.s.get("motion_thresh", 3.0)):
                        eff_every *= 3
                if self._frame_idx % eff_every != 0:
                    time.sleep(0.004)
                    continue
                t0 = time.time()
                try:
                    raw = self.detector.infer(frame)
                except Exception as e:
                    print("infer error:", e)
                    raw = []
                if (self.online_on() and self.s.get("drone_mode", True) and self.drone
                        and self.s.get("enabled_groups", {}).get("Дрон/БПЛА", True)
                        and self._frame_idx % max(1, int(self.s.get("drone_every", 4))) == 0):
                    try:
                        if not self._drone_ready:
                            self.drone.set_prompts(["drone", "quadcopter", "uav",
                                                    "bird", "kite", "airplane"])
                            self._drone_ready = bool(self.drone.ready)
                        if self._drone_ready:
                            ds = self.drone.detect(frame, conf=0.30,
                                                   imgsz=int(self.s.get("drone_imgsz", 480)))
                            for cls, conf, x1, y1, x2, y2 in ds:
                                if cls in DRONE_CLASSES:
                                    raw.append(("drone", conf, x1, y1, x2, y2))
                    except Exception as e:
                        print("drone error:", e)
                self.perf.tick_infer((time.time() - t0) * 1000.0)
                dets = self._postprocess(frame, raw)
                with self._dets_lock:
                    self._dets = dets
                if self._frame_idx % max(1, int(self.s.get("face_every", 3))) == 0:
                    self._update_faces(frame)
                self._handle_alerts(frame, dets)
            except Exception as e:
                print("infer loop error:", e)
                time.sleep(0.02)

    # --------------------------- Логика ---------------------------
    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / ua if ua > 0 else 0.0

    @staticmethod
    def _contain(inner, outer):
        ix1, iy1, ix2, iy2 = inner
        ox1, oy1, ox2, oy2 = outer
        cx, cy = (ix1 + ix2) / 2.0, (iy1 + iy2) / 2.0
        if ox1 <= cx <= ox2 and oy1 <= cy <= oy2:
            return True
        iw = max(0, min(ix2, ox2) - max(ix1, ox1))
        ih = max(0, min(iy2, oy2) - max(iy1, oy1))
        inter = iw * ih
        ia = max(1, (ix2 - ix1) * (iy2 - iy1))
        return inter / ia > 0.6

    def _save_hard(self, frame, box, cls):
        now = time.time()
        if now - self._hard_times.get(cls, 0) < 8.0:
            return
        self._hard_times[cls] = now
        try:
            x1, y1, x2, y2 = box
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                return
            ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(os.path.join(HARD_DIR, f"{cls}_{ts}.jpg"), crop)
            self.stats.add_suppressed("Сложный кейс (сохранён)")
        except Exception:
            pass

    def _postprocess(self, frame, raw):
        h, w = frame.shape[:2]
        area = float(h * w)
        eg = self.s.get("enabled_groups", {})
        persons = [d for d in raw if d[0] == PERSON_CLASS]
        phones = [d for d in raw if d[0] in PHONE_CLASSES]
        screens = [d for d in raw if d[0] in SCREEN_CLASSES]
        self._verify_budget = 4
        self._online_budget = 3
        vlow = float(self.s.get("verify_low", 0.35))
        vhigh = float(self.s.get("verify_high", 0.75))
        hlow = float(self.s.get("hard_low", 0.30))
        hhigh = float(self.s.get("hard_high", 0.50))
        out = []
        danger = []
        for cls, conf, x1, y1, x2, y2 in raw:
            if cls == PERSON_CLASS:
                # Минимальный порог уверенности для человека — убирает «висящий»
                # серый квадрат от ложных низкоуверенных срабатываний.
                if self.s.get("show_person", True) and conf >= 0.5:
                    out.append({"cls": cls, "conf": conf, "box": (x1, y1, x2, y2),
                                "group": None, "color": (0, 180, 0),
                                "danger": False, "confirmed": False, "track": None})
                continue
            if cls in EXCLUDE_CLASSES or cls not in DANGER_CLASSES:
                continue
            gname, color = group_of(cls)
            if gname and not eg.get(gname, True):
                continue
            bx = (x1, y1, x2, y2)
            is_drone = cls in DRONE_CLASSES
            if self.s.get("hard_mining", False) and hlow <= conf < hhigh:
                self._save_hard(frame, bx, cls)
            if conf < CLASS_MIN_CONF[cls]:
                self.stats.add_suppressed(ru(cls))
                continue
            if not is_drone:
                if cls in FIREARM_CLASSES and any(self._iou(bx, p[2:6]) > 0.45 for p in phones):
                    self.stats.add_suppressed("Телефон→оружие (отклонено)")
                    continue
                if self.s.get("screen_filter", True) and screens and \
                        any(self._contain(bx, s[2:6]) for s in screens):
                    self.stats.add_suppressed("На экране (отклонено)")
                    continue
                if ((x2 - x1) * (y2 - y1) / area) < float(self.s.get("min_box_area", 0.0008)):
                    continue
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                if not self.zones.contains(cx, cy, w, h):
                    continue
                if self.s.get("require_person_overlap", True) and persons:
                    if not any(self._iou(bx, p[2:6]) > 0.02 for p in persons):
                        continue
                # Для ножей/клинков Stage-2 часто слишком агрессивен:
                # маленький объект на кропе может не подтвердиться второй моделью,
                # хотя первичная детекция уже верная. Поэтому клинки пропускаем
                # без Stage-2, а остальные угрозы проверяем как раньше.
                if (cls not in {"knife", "dagger", "machete", "cleaver"}
                        and self.s.get("two_stage", True) and vlow <= conf < vhigh
                        and self._verify_budget > 0 and self.detector is not None):
                    self._verify_budget -= 1
                    gclasses = GROUPS.get(gname, (set(), None))[0]
                    try:
                        vconf = self.detector.verify(frame, bx, gclasses)
                    except Exception:
                        vconf = conf
                    if vconf < float(self.s.get("verify_min", 0.45)):
                        self.stats.add_suppressed("Stage-2 отклонил")
                        continue
                    conf = max(conf, vconf)
                # Онлайн-проверка (Open Images V7): отсекаем бытовые предметы
                # (телефон/бутылка/книга и т.п.), подтверждаем настоящее оружие.
                # Бюджет ограничен ради скорости. Без этого блока ObjectExpert
                # создавался, но НИКОГДА не вызывался — онлайн-слой был мёртвым.
                if (self.online_on() and self._oe_obj is not None
                        and getattr(self._oe_obj, "ready", False)
                        and self._online_budget > 0):
                    self._online_budget -= 1
                    try:
                        okind, olabel, oconf = self._oe_obj.classify_region(frame, bx)
                    except Exception:
                        okind, olabel, oconf = ("unknown", None, 0.0)
                    if okind == "benign":
                        self.stats.add_suppressed(
                            f"Онлайн: {olabel or '—'} (безопасно)")
                        continue
                    if okind == "weapon":
                        conf = max(conf, oconf)
            d = {"cls": cls, "conf": conf, "box": bx, "group": gname,
                 "color": color, "danger": True, "confirmed": False, "track": None}
            out.append(d)
            danger.append(d)
            self.stats.add_object(ru(cls))
        if self.s.get("temporal_vote", True) and danger:
            res = self.votes.update(danger)
            for d, (tid, ok) in zip(danger, res):
                d["track"] = tid
                d["confirmed"] = ok
        else:
            for d in danger:
                d["confirmed"] = True
        return out

    def _handle_alerts(self, frame, dets):
        for d in dets:
            if not d["danger"] or not d["confirmed"]:
                continue
            label = ru(d["cls"])
            now = time.time()
            if now - self._alert_times.get(label, 0) < 5.0:
                continue
            self._alert_times[label] = now
            snap = ""
            try:
                ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                snap = os.path.join(SNAPSHOT_DIR, f"{d['cls']}_{ts}.jpg")
                cv2.imwrite(snap, frame)
            except Exception:
                snap = ""
            clip_path = ""
            if self.s.get("record_clips", True) and self.clip:
                try:
                    clip_path = self.clip.start()
                except Exception:
                    clip_path = ""
            self.db.add(d["group"] or "—", label, d["conf"], snap, clip_path)
            if self.s.get("sound", True):
                try:
                    print("\a", end="", flush=True)
                except Exception:
                    pass

    def _update_faces(self, frame):
        try:
            boxes = self.faces.detect_and_match(frame)
        except Exception as e:
            print("face detect error:", e)
            boxes = []
        meta = {}
        if (self.online_on() and self._oe_face is not None
                and getattr(self._oe_face, "ready", False)):
            try:
                enriched = self._oe_face.analyze(frame, boxes)
                if isinstance(enriched, dict):
                    meta = enriched
            except Exception as e:
                print("online face enrich error:", e)
        self._face_boxes = boxes
        self._face_meta = meta
        try:
            fm = {}
            for (x, y, w, h, fid) in boxes:
                fm[fid] = meta.get(fid, {})
            self.stats.update_faces(fm)
        except Exception:
            pass

    # ---------------------------- Онлайн ----------------------------
    def online_on(self):
        return bool(self.s.get("online_mode", True)) and self._online_alive

    def _net_alive(self):
        import socket
        for host in ("1.1.1.1", "8.8.8.8"):
            try:
                c = socket.create_connection((host, 53), timeout=0.8)
                c.close()
                return True
            except Exception:
                continue
        return False

    def _manage_online(self):
        try:
            want = bool(self.s.get("online_mode", True))
            alive = self._net_alive() if want else False
            self._online_alive = alive
            if alive and ONLINE_AVAILABLE:
                if self._oe_face is None:
                    FE = getattr(OE, "FaceExpert", None)
                    if FE is not None:
                        try:
                            self._oe_face = FE()
                            # Прогрев весов в фоне, а не в потоке инференса.
                            threading.Thread(target=self._oe_face.ensure,
                                             daemon=True).start()
                        except Exception as e:
                            print("FaceExpert init:", e)
                if self._oe_obj is None:
                    OBJ = getattr(OE, "ObjectExpert", None)
                    if OBJ is not None:
                        try:
                            self._oe_obj = OBJ()
                            # Прогрев в фоне: скачивание yolov8n-oiv7.pt
                            # не должно блокировать детекцию.
                            threading.Thread(target=self._oe_obj.ensure,
                                             daemon=True).start()
                        except Exception as e:
                            print("ObjectExpert init:", e)
            elif not alive:
                self._oe_face = None
                self._oe_obj = None
                if self.drone is not None:
                    try:
                        self.drone.release()
                    except Exception:
                        pass
                    self._drone_ready = False
            self._update_hud_online(alive)
        except Exception as e:
            print("manage online error:", e)
        self.after(4000, self._manage_online)

    def _update_hud_online(self, alive):
        try:
            self.net_lbl.configure(text_color=("#22c55e" if alive else "#888"))
            self.net_txt.configure(text="онлайн" if alive else "офлайн")
        except Exception:
            pass

    # ----------------------- Комиссия / функции -----------------------
    def _export_coreml(self):
        if self.detector is None:
            self.status.configure(text="Сначала «Старт» (нужна загруженная модель)")
            return
        self.status.configure(text="Экспорт в Core ML… (может занять время)")
        self.update_idletasks()

        def work():
            try:
                self.detector.model.export(format="coreml",
                                           imgsz=int(self.s.get("infer_size", 512)),
                                           nms=True)
                self.after(0, lambda: self.status.configure(
                    text="Core ML экспортирован (.mlpackage рядом с моделью)"))
            except Exception as e:
                self.after(0, lambda: self.status.configure(text=f"Core ML недоступен: {e}"))
        threading.Thread(target=work, daemon=True).start()

    def _snapshot(self):
        try:
            with self._raw_lock:
                frame = None if self._raw is None else self._raw.copy()
            if frame is None and self._frozen is not None:
                frame = self._frozen.copy()
            if frame is None:
                self.status.configure(text="Нет кадра для снимка")
                return
            ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(SNAPSHOT_DIR, f"manual_{ts}.jpg")
            cv2.imwrite(path, frame)
            self.status.configure(text=f"Снимок сохранён: {os.path.basename(path)}")
        except Exception as e:
            self.status.configure(text=f"Ошибка снимка: {e}")

    def _toggle_pause(self):
        self._paused = not self._paused
        if self._paused:
            with self._raw_lock:
                self._frozen = None if self._raw is None else self._raw.copy()
            try:
                self.btn_pause.configure(text="▶ Продолжить")
            except Exception:
                pass
            self.status.configure(text="Пауза (стоп-кадр)")
        else:
            try:
                self.btn_pause.configure(text="⏸ Пауза")
            except Exception:
                pass
            self.status.configure(text="Возобновлено")

    def _toggle_fullscreen(self):
        self._fs = not self._fs
        try:
            self.attributes("-fullscreen", self._fs)
        except Exception:
            pass

    def _esc(self):
        if self._fs:
            self._fs = False
            try:
                self.attributes("-fullscreen", False)
            except Exception:
                pass
        else:
            self._on_close()

    def _make_report(self):
        try:
            objs, supp, nfaces, genders, ages = self.stats.summary()
            rows = self.db.recent(200)
            groups = self.db.stats()
            now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            dev = self.detector.device if self.detector else "—"
            eg = self.s.get("enabled_groups", {})
            enabled = ", ".join(g for g in GROUPS if eg.get(g, True)) or "нет"
            model_txt = ("лёгкая" if self.s.get("lite") else "полная")
            if self.detector and self.detector.using_trained:
                model_txt += " + дообученная"
            extra = []
            if self.s.get("two_stage", True):
                extra.append("Stage-2")
            if self.s.get("temporal_vote", True):
                extra.append(f"голосование {int(self.s.get('vote_needed',5))}/{int(self.s.get('vote_window',8))}")
            if self.s.get("screen_filter", True):
                extra.append("фильтр экранов")
            h = []
            h.append("<!doctype html><html lang='ru'><head><meta charset='utf-8'>")
            h.append("<title>Отчёт — Weapon Detection Pro</title>")
            h.append("<style>body{font-family:-apple-system,Arial,sans-serif;margin:32px;color:#111}"
                     "h1{color:#b00220}h2{margin-top:24px}"
                     "table{border-collapse:collapse;width:100%;margin:10px 0}"
                     "td,th{border:1px solid #ccc;padding:6px 10px;text-align:left;font-size:14px}"
                     "th{background:#f3f3f3}.muted{color:#666}"
                     ".tag{background:#eee;border-radius:6px;padding:2px 8px}</style></head><body>")
            h.append("<h1>Отчёт системы обнаружения опасных предметов</h1>")
            h.append(f"<p class='muted'>Сформировано: {now} · Устройство: {dev} · Модель: {model_txt}</p>")
            h.append(f"<p>Активные категории: <span class='tag'>{enabled}</span></p>")
            if extra:
                h.append(f"<p>Анти-ложняк: <span class='tag'>{', '.join(extra)}</span></p>")
            h.append(f"<p>Производительность: FPS {self.perf.fps:.1f}, инференс {self.perf.infer_ms:.0f} мс. "
                     f"Лиц в галерее: {nfaces}.</p>")
            h.append("<h2>Сводка по группам</h2><table><tr><th>Группа</th><th>Событий</th></tr>")
            for g, c in groups:
                h.append(f"<tr><td>{g}</td><td>{c}</td></tr>")
            h.append("</table>")
            h.append("<h2>Обнаруженные объекты (накопительно)</h2><table><tr><th>Объект</th><th>Кол-во</th></tr>")
            for k, v in sorted(objs.items(), key=lambda x: -x[1]):
                h.append(f"<tr><td>{k}</td><td>{v}</td></tr>")
            h.append("</table>")
            h.append("<h2>Последние события</h2><table>"
                     "<tr><th>Время</th><th>Группа</th><th>Объект</th><th>Увер.</th></tr>")
            for ts, g, lab, conf, snap in rows:
                h.append(f"<tr><td>{ts}</td><td>{g}</td><td>{lab}</td><td>{conf*100:.0f}%</td></tr>")
            h.append("</table>")
            h.append("<p class='muted'>Документ носит технический характер. Решение принимает оператор.</p>")
            h.append("</body></html>")
            path = os.path.join(BASE_DIR, "report.html")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(h))
            try:
                os.system(f"open '{path}'")
            except Exception:
                pass
            self.status.configure(text=f"Отчёт готов: {path}")
        except Exception as e:
            self.status.configure(text=f"Ошибка отчёта: {e}")

    # ---------------------------- Рендер ---------------------------
    def _pump_gui(self):
        try:
            if self._paused and self._frozen is not None:
                frame = self._frozen.copy()
            else:
                with self._raw_lock:
                    frame = None if self._raw is None else self._raw.copy()
            if frame is not None:
                with self._dets_lock:
                    dets = list(self._dets)
                self.zones.draw(frame)
                pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(pil)
                W, H = pil.width, pil.height
                for d in dets:
                    x1, y1, x2, y2 = d["box"]
                    c = d["color"]
                    rgb = (c[2], c[1], c[0])
                    draw.rectangle([x1, y1, x2, y2], outline=rgb, width=3)
                    if d["danger"]:
                        ok = d["confirmed"]
                        tag = f"{ru(d['cls'])} {d['conf']*100:.0f}%" + ("  +" if ok else "  ...")
                        draw.rectangle([x1, max(0, y1 - 22), x1 + 10 * len(tag), y1], fill=rgb)
                        draw.text((x1 + 3, max(0, y1 - 21)), tag, font=self._font_s, fill=(255, 255, 255))
                    else:
                        # Подпись на обычных боксах (человек), чтобы зелёный
                        # прямоугольник не выглядел «висящим» серым квадратом.
                        tag = f"{ru(d['cls'])} {d['conf']*100:.0f}%"
                        draw.rectangle([x1, max(0, y1 - 20), x1 + 9 * len(tag), y1], fill=rgb)
                        draw.text((x1 + 3, max(0, y1 - 18)), tag, font=self._font_s, fill=(255, 255, 255))
                for (x, y, w, h, fid) in self._face_boxes:
                    draw.rectangle([x, y, x + w, y + h], outline=(80, 200, 255), width=2)
                    m = self._face_meta.get(fid, {})
                    cap = fid if not m else f"{fid} · {m.get('gender','?')} · {m.get('age','—')}"
                    draw.text((x, max(0, y - 18)), cap, font=self._font_s, fill=(180, 230, 255))
                hud = (f"FPS {self.perf.fps:4.1f} · {self.perf.infer_ms:4.0f}ms · "
                       f"{'LITE' if self.s.get('lite') else 'FULL'} · "
                       f"{'TRAINED' if (self.detector and self.detector.using_trained) else 'BASE'} · "
                       f"{'2S' if self.s.get('two_stage', True) else '1S'} · "
                       f"{'ONLINE' if self.online_on() else 'OFFLINE'}")
                draw.rectangle([0, 0, 8 + 9 * len(hud), 24], fill=(0, 0, 0))
                draw.text((6, 4), hud, font=self._font_s, fill=(0, 255, 170))
                test_on = time.time() < self._test_until
                if self.s.get("big_alert", True) or test_on:
                    hi = None
                    if test_on:
                        hi = "ТЕСТ (демо)"
                    else:
                        for d in dets:
                            if d["danger"] and d["confirmed"]:
                                if d["group"] in ("Огнестрел", "Взрывчатка"):
                                    hi = d["group"]
                                    break
                                hi = hi or d["group"]
                    if hi:
                        draw.rectangle([0, 30, W, 78], fill=(0, 0, 190))
                        draw.text((12, 38), f"ВНИМАНИЕ — ТРЕВОГА: {hi}",
                                  font=self._font_big, fill=(255, 255, 255))
                if self.s.get("show_clock", True):
                    clk = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    draw.rectangle([0, H - 22, 12 + 9 * len(clk), H], fill=(0, 0, 0))
                    draw.text((6, H - 20), clk, font=self._font_s, fill=(255, 255, 255))
                if self.s.get("watermark", True):
                    wt = str(self.s.get("watermark_text", ""))
                    if wt:
                        draw.text((max(0, W - 9 * len(wt) - 12), H - 20), wt,
                                  font=self._font_s, fill=(200, 200, 200))
                if self._paused:
                    draw.rectangle([W // 2 - 70, 6, W // 2 + 70, 30], fill=(0, 0, 0))
                    draw.text((W // 2 - 60, 8), "ПАУЗА / PAUSE", font=self._font_s, fill=(255, 220, 0))
                maxw = max(720, min(1100, self.video.winfo_width() or 960))
                ratio = maxw / pil.width
                disp = pil.resize((int(pil.width * ratio), int(pil.height * ratio)))
                # CTkImage вместо ImageTk.PhotoImage — корректное масштабирование на Retina/HighDPI
                self._photo = ctk.CTkImage(light_image=disp, dark_image=disp,
                                           size=(disp.width, disp.height))
                self.video.configure(image=self._photo, text="")
            self._refresh_det_panel()
        except Exception as e:
            print("pump error:", e)
        finally:
            self.after(33, self._pump_gui)

    def _refresh_det_panel(self):
        self._panel_tick += 1
        if self._panel_tick % 8 != 0:
            return
        try:
            for wdg in self.det_panel.winfo_children():
                wdg.destroy()
            with self._dets_lock:
                dets = [d for d in self._dets if d["danger"]]
            if not dets:
                ctk.CTkLabel(self.det_panel, text="— нет угроз —",
                             text_color="#888").pack(anchor="w", padx=6, pady=4)
                return
            for d in dets:
                c = d["color"]
                col = f"#{c[2]:02x}{c[1]:02x}{c[0]:02x}"
                mark = "✓" if d["confirmed"] else "…"
                txt = f"{mark} {ru(d['cls'])}  {d['conf']*100:.0f}%  [{d['group']}]"
                ctk.CTkLabel(self.det_panel, text=txt, text_color=col,
                             anchor="w").pack(fill="x", padx=6, pady=2)
        except Exception as e:
            print("det panel error:", e)

    def _refresh_faces_panel(self):
        try:
            for wdg in self.faces_panel.winfo_children():
                wdg.destroy()
            with self.faces.lock:
                ids = list(self.faces.ids)
                avs = list(self.faces.avatars)
            if not ids:
                ctk.CTkLabel(self.faces_panel, text="Пока никого",
                             text_color="#888").pack(anchor="w", padx=6, pady=4)
            for fid, av in zip(ids, avs):
                rowf = ctk.CTkFrame(self.faces_panel)
                rowf.pack(fill="x", padx=6, pady=3)
                try:
                    av_img = Image.fromarray(cv2.cvtColor(av, cv2.COLOR_BGR2RGB))
                    ph = ctk.CTkImage(light_image=av_img, dark_image=av_img, size=(96, 96))
                    lbl = ctk.CTkLabel(rowf, image=ph, text="")
                    lbl.image = ph
                    lbl.pack(side="left", padx=4, pady=4)
                except Exception:
                    pass
                m = self.stats.faces.get(fid, {})
                cap = fid + (f" · {m.get('gender','?')} · {m.get('age','—')}" if m else "")
                ctk.CTkLabel(rowf, text=cap).pack(side="left", padx=8)
        except Exception as e:
            print("faces panel error:", e)
        finally:
            self.after(2000, self._refresh_faces_panel)

    def _refresh_stats(self):
        try:
            objs, supp, nfaces, genders, ages = self.stats.summary()
            lines = ["=== СТАТИСТИКА СЕССИИ ===", ""]
            dev = self.detector.device if self.detector else "—"
            lines.append(f"Производительность: FPS {self.perf.fps:.1f}, "
                         f"инференс {self.perf.infer_ms:.0f} мс, устройство {dev}")
            eg = self.s.get("enabled_groups", {})
            lines.append("Активные категории: " + (", ".join(g for g in GROUPS if eg.get(g, True)) or "нет"))
            anti = []
            if self.s.get("two_stage", True):
                anti.append("Stage-2")
            if self.s.get("temporal_vote", True):
                anti.append(f"голосование {int(self.s.get('vote_needed',5))}/{int(self.s.get('vote_window',8))}")
            if self.s.get("screen_filter", True):
                anti.append("фильтр экранов")
            if self.s.get("motion_gate", True):
                anti.append("motion-gate")
            lines.append("Анти-ложняк: " + (", ".join(anti) or "выкл"))
            lines.append(f"Лиц в галерее: {nfaces}")
            if genders:
                lines.append("Пол (примерно): " + ", ".join(f"{k}:{v}" for k, v in genders.items()))
            if ages:
                lines.append("Возраст (примерно): " + ", ".join(f"{k}:{v}" for k, v in ages.items()))
            lines += ["", "Обнаружено опасных (накопительно):"]
            if objs:
                for k, v in sorted(objs.items(), key=lambda x: -x[1]):
                    lines.append(f"  • {k}: {v}")
            else:
                lines.append("  — пока ничего")
            lines += ["", "Отклонено (ложные/телефон/Stage-2/экран):"]
            if supp:
                for k, v in sorted(supp.items(), key=lambda x: -x[1]):
                    lines.append(f"  • {k}: {v}")
            else:
                lines.append("  — пока ничего")
            lines += ["", "По группам (из журнала):"]
            for g, cnt in self.db.stats():
                lines.append(f"  • {g}: {cnt}")
            self.stats_box.delete("1.0", "end")
            self.stats_box.insert("1.0", "\n".join(lines))
        except Exception as e:
            print("stats error:", e)
        finally:
            self.after(2500, self._refresh_stats)

    def _refresh_log(self):
        try:
            rows = self.db.recent(150)
            lines = [f"{ts}  [{g}]  {lab}  {conf*100:.0f}%" for ts, g, lab, conf, snap in rows]
            self.log_box.delete("1.0", "end")
            self.log_box.insert("1.0", "\n".join(lines) if lines else "Журнал пуст")
        except Exception as e:
            print("log error:", e)
        finally:
            self.after(3000, self._refresh_log)

    def _export_csv(self):
        try:
            path = os.path.join(BASE_DIR, "events_export.csv")
            n = self.db.export_csv(path)
            self.status.configure(text=f"Экспортировано {n} событий → {path}")
        except Exception as e:
            self.status.configure(text=f"Ошибка экспорта: {e}")

    # --------------------------- Прочее ---------------------------
    def _bind_hotkeys(self):
        self.bind("<space>", lambda e: self.stop() if self.running else self.start())
        self.bind("s", lambda e: self._snapshot())
        self.bind("p", lambda e: self._toggle_pause())
        self.bind("t", lambda e: self._test_alarm())
        self.bind("<F11>", lambda e: self._toggle_fullscreen())
        self.bind("<Escape>", lambda e: self._esc())

    def _on_close(self):
        # Безопасное закрытие: как и stop(), дожидаемся потоков ДО release().
        self.running = False
        cur = threading.current_thread()
        for t in (self._cap_thread, self._infer_thread):
            try:
                if t is not None and t.is_alive() and t is not cur:
                    t.join(timeout=1.5)
            except Exception:
                pass
        try:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
        except Exception:
            pass
        try:
            self.clip.release()
        except Exception:
            pass
        try:
            self.s.save()
        except Exception:
            pass
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
