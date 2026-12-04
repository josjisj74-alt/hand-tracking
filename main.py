import math
import random
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WINDOW = "Hand Tracking Efek Visual"
WINDOW_WIDTH = 800   # ubah angka ini untuk besar/kecil jendela
HOLD = 0.25

# kode gestur: (nama gestur, nama efek, warna RGB)
GUIDE = {
    "one":   ("Telunjuk",       "Partikel hati", (255, 105, 180)),
    "love":  ("Dua telunjuk",   "Love besar",    (255, 64, 100)),
    "up":    ("Jempol atas",    "Bintang emas",  (255, 205, 60)),
    "down":  ("Jempol bawah",   "Hujan petir",   (110, 170, 255)),
    "metal": ("Metal",          "Disko laser",   (190, 120, 255)),
    "peace": ("Peace",          "Confetti",      (80, 230, 160)),
    "open":  ("Telapak buka",   "Bola sihir",    (80, 220, 255)),
    "fist":  ("Kepalan",        "Api",           (255, 130, 40)),
    "ok":    ("OK",             "Cincin neon",   (170, 255, 90)),
}


def bgr(rgb):
    return (rgb[2], rgb[1], rgb[0])


# ================= Deteksi gestur =================
def dist(a, b):
    return float(np.linalg.norm(a - b))


def analyze_hand(p):
    def finger_up(tip, pip):
        return dist(p[tip], p[0]) > dist(p[pip], p[0]) * 1.12

    index = finger_up(8, 6)
    middle = finger_up(12, 10)
    ring = finger_up(16, 14)
    pinky = finger_up(20, 18)
    palm = max(dist(p[0], p[9]), 1.0)
    folded = not (index or middle or ring or pinky)
    thumb_out = dist(p[4], p[17]) > dist(p[3], p[17]) * 1.05
    knuckles_y = [p[i][1] for i in (5, 9, 13, 17)]

    gesture = None
    point = p[8]
    if (folded and thumb_out and p[4][1] - p[2][1] > palm * 0.45
            and p[4][1] > max(knuckles_y)):
        gesture, point = "down", p[4]
    elif (folded and thumb_out and p[2][1] - p[4][1] > palm * 0.45
            and p[4][1] < min(knuckles_y)):
        gesture, point = "up", p[4]
    elif dist(p[4], p[8]) < palm * 0.3 and middle and ring and pinky:
        gesture, point = "ok", (p[4] + p[8]) / 2
    elif folded:
        gesture, point = "fist", p[9]
    elif index and pinky and not middle and not ring:
        gesture = "metal"
    elif index and middle and not ring and not pinky:
        gesture, point = "peace", (p[8] + p[12]) / 2
    elif index and not (middle or ring or pinky):
        gesture = "one"
    elif index and middle and ring and pinky and thumb_out:
        gesture, point = "open", (p[0] + p[9]) / 2

    return {"gesture": gesture, "point": point, "tip": p[8], "palm": palm}


# ================= Bentuk =================
def heart_points(cx, cy, size):
    t = np.linspace(0, 2 * np.pi, 60)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return np.stack([cx + x * size / 16, cy - y * size / 16], axis=1).astype(np.int32)


def star_points(cx, cy, size, rot):
    pts = []
    for i in range(10):
        r = size if i % 2 == 0 else size * 0.45
        a = rot + i * math.pi / 5
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.array(pts, dtype=np.int32)


# ================= Partikel =================
class Particles:
    def __init__(self):
        self.items = []

    def emit(self, kind, x, y, w):
        if len(self.items) >= 350:
            return
        q = {"kind": kind, "x": float(x), "y": float(y), "life": 1.0,
             "rot": random.uniform(0, 6.28), "decay": 0.7, "g": 0.0}
        if kind == "heart":
            q.update(vx=random.uniform(-35, 35), vy=random.uniform(-170, -80),
                     size=random.uniform(8, 20),
                     color=random.choice([(180, 105, 255), (147, 20, 255), (60, 20, 240)]))
        elif kind == "star":
            q.update(vx=random.uniform(-90, 90), vy=random.uniform(-220, -90),
                     size=random.uniform(8, 18), g=90.0,
                     color=random.choice([(0, 215, 255), (60, 240, 255), (255, 255, 255)]))
        elif kind == "confetti":
            q.update(x=random.uniform(0, w), y=random.uniform(-20, 0),
                     vx=random.uniform(-50, 50), vy=random.uniform(150, 320),
                     size=random.uniform(6, 12), decay=0.35,
                     color=random.choice([(80, 80, 255), (80, 230, 255), (140, 255, 100),
                                          (255, 180, 60), (220, 100, 255)]))
        else:  # api
            q.update(x=x + random.uniform(-35, 35), y=y + random.uniform(-10, 20),
                     vx=random.uniform(-25, 25), vy=random.uniform(-230, -120),
                     size=random.uniform(9, 22), decay=1.4, color=(0, 140, 255))
        self.items.append(q)

    def update_draw(self, frame, dt):
        if not self.items:
            return
        h = frame.shape[0]
        overlay = frame.copy()
        alive = []
        for q in self.items:
            q["life"] -= dt * q["decay"]
            if q["life"] <= 0 or q["y"] > h + 30:
                continue
            q["vy"] += q["g"] * dt
            q["x"] += q["vx"] * dt
            q["y"] += q["vy"] * dt
            q["rot"] += dt * 5
            x, y, life = q["x"], q["y"], q["life"]
            size = q["size"] * (0.4 + 0.6 * life)
            if q["kind"] == "heart":
                cv2.fillPoly(overlay, [heart_points(x, y, size)], q["color"], cv2.LINE_AA)
            elif q["kind"] == "star":
                cv2.fillPoly(overlay, [star_points(x, y, size, q["rot"])], q["color"], cv2.LINE_AA)
            elif q["kind"] == "confetti":
                box = cv2.boxPoints(((x, y), (size * 1.6, size * abs(math.sin(q["rot"])) + 2),
                                     math.degrees(q["rot"]) % 360))
                cv2.fillPoly(overlay, [box.astype(np.int32)], q["color"], cv2.LINE_AA)
            else:
                color = (0, int(60 + 190 * life), 255)
                cv2.circle(overlay, (int(x), int(y)), int(size), color, -1, cv2.LINE_AA)
            alive.append(q)
        self.items = alive
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, dst=frame)


# ================= Efek di tangan =================
def draw_big_heart(frame, center, now):
    h, w = frame.shape[:2]
    base = min(h, w) * 0.16 * (1 + 0.15 * math.sin(now * 8))
    cx, cy = center
    for scale, alpha, color in [(1.45, 0.20, (180, 105, 255)),
                                (1.22, 0.30, (147, 20, 255)),
                                (1.00, 0.75, (60, 20, 235))]:
        overlay = frame.copy()
        cv2.fillPoly(overlay, [heart_points(cx, cy, base * scale)], color, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)
    cv2.polylines(frame, [heart_points(cx, cy, base)], True, (230, 210, 255), 3, cv2.LINE_AA)


def draw_orb(frame, point, palm, now):
    c = (int(point[0]), int(point[1]))
    glow = np.zeros_like(frame)
    cv2.circle(glow, c, int(palm * 0.5), (255, 190, 60), -1, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), max(palm * 0.2, 1))
    cv2.add(frame, glow, dst=frame)
    for i in range(12):
        a = now * 3 + i * math.pi / 6
        r = palm * (0.9 + 0.25 * math.sin(now * 4 + i))
        dot = (int(c[0] + math.cos(a) * r), int(c[1] + math.sin(a) * r * 0.6))
        cv2.circle(frame, dot, 5, (255, 240, 180), -1, cv2.LINE_AA)
    cv2.circle(frame, c, int(palm * 0.18), (255, 255, 255), -1, cv2.LINE_AA)


def draw_rings(frame, point, palm, now):
    c = (int(point[0]), int(point[1]))
    overlay = frame.copy()
    for i in range(4):
        t = (now * 0.9 + i / 4) % 1.0
        cv2.circle(overlay, c, int(palm * (0.2 + t * 2.2)), (90, 255, 170),
                   max(1, int(7 * (1 - t))), cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, dst=frame)


# ================= Hujan petir =================
class Storm:
    def __init__(self, count=240):
        self.count = count
        self.drops = None
        self.shape = None
        self.bolt = []
        self.bolt_until = 0.0

    def update_draw(self, frame, dt, now):
        h, w = frame.shape[:2]
        if self.shape != (w, h):
            self.shape = (w, h)
            self.drops = np.column_stack([np.random.uniform(0, w * 1.3, self.count),
                                          np.random.uniform(-h, h, self.count),
                                          np.random.uniform(700, 1200, self.count)])
        cv2.convertScaleAbs(frame, dst=frame, alpha=0.5, beta=0)
        d = self.drops
        d[:, 1] += d[:, 2] * dt
        d[:, 0] -= d[:, 2] * dt * 0.25
        out = (d[:, 1] > h) | (d[:, 0] < 0)
        n = int(out.sum())
        d[out, 0] = np.random.uniform(0, w * 1.3, n)
        d[out, 1] = np.random.uniform(-100, 0, n)
        for x, y, _ in d:
            cv2.line(frame, (int(x), int(y)), (int(x - 6), int(y + 24)),
                     (200, 170, 140), 1, cv2.LINE_AA)

        if now > self.bolt_until and random.random() < dt * 1.2:
            x, y = random.randint(int(w * 0.1), int(w * 0.9)), 0
            self.bolt = [(x, y)]
            while y < h * 0.7:
                x += random.randint(-45, 45)
                y += random.randint(25, 60)
                self.bolt.append((x, y))
            self.bolt_until = now + 0.18
        if now < self.bolt_until:
            cv2.convertScaleAbs(frame, dst=frame, alpha=1.0, beta=35)
            for a, b in zip(self.bolt[:-1], self.bolt[1:]):
                cv2.line(frame, a, b, (255, 180, 120), 9, cv2.LINE_AA)
                cv2.line(frame, a, b, (255, 255, 255), 3, cv2.LINE_AA)


# ================= Disko =================
def draw_disco(frame, now):
    h, w = frame.shape[:2]
    colors = [(255, 0, 255), (0, 255, 255), (255, 255, 0),
              (0, 255, 0), (0, 80, 255), (255, 80, 0)]
    cv2.convertScaleAbs(frame, dst=frame, alpha=0.7, beta=0)
    for i in range(5):
        overlay = frame.copy()
        src = int(w * (i + 0.5) / 5)
        target = int(src + math.sin(now * 2 + i * 1.7) * w * 0.35)
        poly = np.array([[src, 0], [target - w // 11, h], [target + w // 11, h]], dtype=np.int32)
        cv2.fillPoly(overlay, [poly], colors[(i + int(now * 3)) % 6], cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, dst=frame)
    center = (w // 2, int(h * 0.12))
    length = int(math.hypot(w, h))
    for i in range(12):
        a = now * 1.5 + i * math.pi / 6
        end = (int(center[0] + math.cos(a) * length), int(center[1] + math.sin(a) * length))
        cv2.line(frame, center, end, colors[i % 6], 2, cv2.LINE_AA)
    cv2.circle(frame, center, 18, (255, 255, 255), -1, cv2.LINE_AA)


# ================= UI modern =================
def load_font(size, bold=False):
    names = (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold
             else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"])
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class UI:
    def __init__(self):
        self.cache = {}

    def glass(self, frame, x, y, card):
        """Tempel kartu RGBA dengan latar blur (efek kaca)."""
        cw, ch = card[0].shape[1], card[0].shape[0]
        fh, fw = frame.shape[:2]
        if x < 0 or y < 0 or x + cw > fw or y + ch > fh:
            return
        color, alpha, mask = card
        roi = frame[y:y + ch, x:x + cw]
        blur = cv2.GaussianBlur(roi, (0, 0), 9)
        base = roi * (1 - mask) + blur * mask
        roi[:] = (base * (1 - alpha) + color * alpha).astype(np.uint8)

    def make_card(self, width, height, radius, painter):
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((0, 0, width - 1, height - 1), radius,
                               fill=(18, 16, 30, 150), outline=(255, 255, 255, 55), width=1)
        mask = np.array(img)[:, :, 3:4].astype(np.float32)
        mask = (mask > 0).astype(np.float32)
        painter(draw)
        arr = np.array(img).astype(np.float32)
        return arr[:, :, 2::-1], arr[:, :, 3:4] / 255.0, mask

    def pill(self, frame, key):
        h, w = frame.shape[:2]
        s = w / 1280
        cache_key = ("pill", key, w)
        if cache_key not in self.cache:
            if key:
                text, color = GUIDE[key][1], GUIDE[key][2]
            else:
                text, color = "Tunjukkan gesturmu", (170, 170, 180)
            font = load_font(max(12, int(26 * s)), True)
            height = max(24, int(52 * s))
            width = int(font.getlength(text)) + int(height * 1.5)

            def paint(draw):
                r = max(3, height // 8)
                cx, cy = int(height * 0.55), height // 2
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color + (255,))
                draw.text((int(height * 0.95), cy), text, font=font,
                          fill=(255, 255, 255, 255), anchor="lm")

            self.cache[cache_key] = self.make_card(width, height, height // 2, paint)
        card = self.cache[cache_key]
        self.glass(frame, (w - card[0].shape[1]) // 2, int(18 * s), card)

    def dock(self, frame, show):
        h, w = frame.shape[:2]
        s = w / 1280
        cache_key = ("dock", show, w)
        if cache_key not in self.cache:
            title = load_font(max(11, int(22 * s)), True)
            small = load_font(max(10, int(18 * s)))
            if show:
                width, height = int(1080 * s), int(238 * s)

                def paint(draw):
                    for i, (name, effect, color) in enumerate(GUIDE.values()):
                        col, row = i % 3, i // 3
                        x = int((34 + col * 350) * s)
                        y = int((40 + row * 58) * s)
                        r = int(7 * s) + 1
                        draw.ellipse((x - r, y - r, x + r, y + r), fill=color + (255,))
                        draw.text((x + int(22 * s), y - int(11 * s)), name, font=title,
                                  fill=(255, 255, 255, 255), anchor="lm")
                        draw.text((x + int(22 * s), y + int(14 * s)), effect, font=small,
                                  fill=(200, 200, 215, 255), anchor="lm")
                    draw.text((width // 2, height - int(20 * s)),
                              "H  sembunyikan   |   Q  keluar", font=small,
                              fill=(170, 170, 190, 255), anchor="mm")
            else:
                text = "H  panduan   |   Q  keluar"
                width = int(small.getlength(text)) + int(40 * s)
                height = max(22, int(40 * s))

                def paint(draw):
                    draw.text((width // 2, height // 2), text, font=small,
                              fill=(230, 230, 240, 255), anchor="mm")

            radius = int(24 * s) if show else height // 2
            self.cache[cache_key] = self.make_card(width, height, radius, paint)
        card = self.cache[cache_key]
        ch, cw = card[0].shape[:2]
        self.glass(frame, (w - cw) // 2, h - ch - int(18 * s), card)


# ================= Program utama =================
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Kamera tidak bisa dibuka. Cek izin kamera atau tutup aplikasi lain.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    mp_hands = mp.solutions.hands
    particles, storm, ui = Particles(), Storm(), UI()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    sized = False
    show_guide = False
    last_down = last_metal = last_love = -10.0
    love_center = (0, 0)
    prev = time.time()
    emit_timer = 0.0

    try:
        with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7,
                            min_tracking_confidence=0.6) as hands:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Gagal membaca frame dari kamera.")
                    break
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                if not sized:
                    cv2.resizeWindow(WINDOW, WINDOW_WIDTH, int(WINDOW_WIDTH * h / w))
                    sized = True
                now = time.time()
                dt = min(now - prev, 0.1)
                prev = now

                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                infos, skeletons = [], []
                for lm in result.multi_hand_landmarks or []:
                    pts = np.array([[p.x * w, p.y * h] for p in lm.landmark])
                    infos.append(analyze_hand(pts))
                    skeletons.append(pts.astype(np.int32))

                love = False
                if len(infos) == 2:
                    a, b = infos[0]["tip"], infos[1]["tip"]
                    palm = (infos[0]["palm"] + infos[1]["palm"]) / 2
                    if dist(a, b) < palm * 0.8:
                        love = True
                        mid = (a + b) / 2
                        love_center = (int(mid[0]), int(mid[1]))
                        last_love = now

                active = [] if love else [i for i in infos if i["gesture"]]
                names = [i["gesture"] for i in active]
                if "down" in names:
                    last_down = now
                if "metal" in names:
                    last_metal = now

                emit_timer += dt
                if emit_timer >= 0.05:
                    emit_timer = 0.0
                    kinds = {"one": "heart", "up": "star", "peace": "confetti", "fist": "fire"}
                    for info in active:
                        kind = kinds.get(info["gesture"])
                        if kind:
                            amount = 3 if kind in ("fire", "confetti") else 1
                            for _ in range(amount):
                                particles.emit(kind, info["point"][0], info["point"][1], w)

                if now - last_down < HOLD:
                    storm.update_draw(frame, dt, now)
                if now - last_metal < HOLD:
                    draw_disco(frame, now)

                # kerangka tangan tipis
                for pts in skeletons:
                    for a, b in mp_hands.HAND_CONNECTIONS:
                        cv2.line(frame, (int(pts[a][0]), int(pts[a][1])),
                                 (int(pts[b][0]), int(pts[b][1])), (255, 240, 230), 1, cv2.LINE_AA)
                    for x, y in pts[[4, 8, 12, 16, 20]]:
                        cv2.circle(frame, (int(x), int(y)), 4, (255, 255, 255), -1, cv2.LINE_AA)

                for info in active:
                    if info["gesture"] == "open":
                        draw_orb(frame, info["point"], info["palm"], now)
                    elif info["gesture"] == "ok":
                        draw_rings(frame, info["point"], info["palm"], now)
                particles.update_draw(frame, dt)
                if now - last_love < HOLD:
                    draw_big_heart(frame, love_center, now)

                if love:
                    current = "love"
                else:
                    current = names[0] if names else None
                ui.pill(frame, current)
                ui.dock(frame, show_guide)
                cv2.imshow(WINDOW, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("h"), ord("H")):
                    show_guide = not show_guide
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
