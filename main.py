"""
main.py - Gari
"""

import argparse
import os
import random
import subprocess
import sys
import threading
import time
import tkinter as tk
import webbrowser
from tkinter import ttk

import cv2
import numpy as np
import pygame
from PIL import Image, ImageTk

from head_pose import HeadPoseEstimator
from hand_gesture import HandGestureDetector

JOB_URL           = "https://www.trabalhabrasil.com.br/vagas-de-emprego-em-goiania-go/gari/6149406"
VIDEO_URL         = "https://www.youtube.com/watch?v=N_fNNf8lt-M"
DEFAULT_THRESHOLD = 35
PITCH_OFFSET      = 25
COOLDOWN_SECONDS  = 30
FRAME_INTERVAL_MS = 30
NERD_IMAGE_PATH      = os.path.join(os.path.dirname(__file__), "nerd.jpg")
ABSOLUTE_IMAGE_PATH  = os.path.join(os.path.dirname(__file__), "absolute.jpg")
L_IMAGE_PATH         = os.path.join(os.path.dirname(__file__), "L.jpg")
FLAMENGO_IMAGE_PATH  = os.path.join(os.path.dirname(__file__), "flamengo4.jpg")
FLAMENGO_AUDIO_PATH  = os.path.join(os.path.dirname(__file__), "1-2-3-4-flamengo.mp3")
NERD_SIZE            = 200
ABSOLUTE_SIZE        = 250
L_SIZE               = 300
FLAMENGO_POPUP_SIZE  = 220   # size of each flamengo popup window
FLAMENGO_SPAWN_MS    = 350   # ms between new popup bursts while gesture held
SEQ_TIMEOUT          = 3.0   # seconds to complete 6→7 sequence


class App:
    def __init__(self, camera_index: int = 0):
        self.cap            = cv2.VideoCapture(camera_index)
        self.estimator      = HeadPoseEstimator()
        self.hand_detector  = HandGestureDetector()
        self.cooldown_until      = 0.0
        self.threshold           = DEFAULT_THRESHOLD
        self._popup_open         = False
        self._saw_six_at         = None   # timestamp when "six" gesture was last seen
        self._flamengo_playing   = False

        # Init pygame mixer for audio
        pygame.mixer.init()
        self._flamengo_audio_ok = False
        if os.path.exists(FLAMENGO_AUDIO_PATH):
            try:
                pygame.mixer.music.load(FLAMENGO_AUDIO_PATH)
                self._flamengo_audio_ok = True
            except Exception as e:
                print(f"[AVISO] Nao foi possivel carregar audio: {e}")
        else:
            print(f"[AVISO] Audio nao encontrado: {FLAMENGO_AUDIO_PATH}")

        # Load nerd image
        self.nerd_img = None
        if os.path.exists(NERD_IMAGE_PATH):
            img = cv2.imread(NERD_IMAGE_PATH, cv2.IMREAD_UNCHANGED)
            if img is not None:
                h, w = img.shape[:2]
                scale = NERD_SIZE / max(h, w)
                self.nerd_img = cv2.resize(img, (int(w * scale), int(h * scale)))

        # Load absolute image
        self.absolute_img = None
        if os.path.exists(ABSOLUTE_IMAGE_PATH):
            img = cv2.imread(ABSOLUTE_IMAGE_PATH, cv2.IMREAD_UNCHANGED)
            if img is not None:
                h, w = img.shape[:2]
                scale = ABSOLUTE_SIZE / max(h, w)
                self.absolute_img = cv2.resize(img, (int(w * scale), int(h * scale)))
        else:
            print(f"[AVISO] absolute.jpg nao encontrado em {ABSOLUTE_IMAGE_PATH}")

        # Load L image
        self.l_img = None
        if os.path.exists(L_IMAGE_PATH):
            img = cv2.imread(L_IMAGE_PATH, cv2.IMREAD_UNCHANGED)
            if img is not None:
                h, w = img.shape[:2]
                scale = L_SIZE / max(h, w)
                self.l_img = cv2.resize(img, (int(w * scale), int(h * scale)))
        else:
            print(f"[AVISO] L.jpg nao encontrado em {L_IMAGE_PATH}")

        if not self.cap.isOpened():
            print(f"[ERRO] Não foi possível abrir a câmera de índice {camera_index}.")
            print("Tente:  python main.py --camera 1")
            sys.exit(1)

        self._build_ui()

        # Prepare flamengo PhotoImage for popups (needs root to exist)
        self._flamengo_photo  = None
        self._flamengo_popups = []
        self._flamengo_spawn_id = None
        if os.path.exists(FLAMENGO_IMAGE_PATH):
            try:
                pil_img = Image.open(FLAMENGO_IMAGE_PATH).convert("RGB")
                pil_img = pil_img.resize((FLAMENGO_POPUP_SIZE, FLAMENGO_POPUP_SIZE), Image.Resampling.LANCZOS)
                self._flamengo_photo = ImageTk.PhotoImage(pil_img)
            except Exception as e:
                print(f"[AVISO] Erro ao preparar imagem flamengo: {e}")

    def _build_ui(self):
        self.root = tk.Tk()
        self.root.title("Gari")
        self.root.resizable(False, False)
        self.root.configure(bg="#1a1a1a")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Escape>", lambda _: self._on_close())

        self.canvas = tk.Canvas(
            self.root,
            width=640, height=480,
            bg="black", highlightthickness=0,
        )
        self.canvas.pack(padx=10, pady=(10, 4))

        self.status_var = tk.StringVar(value="Inicializando...")
        tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Consolas", 11),
            fg="#FFC72C",
            bg="#1a1a1a",
        ).pack(pady=(0, 4))

        self.cooldown_var = tk.StringVar(value="")
        tk.Label(
            self.root,
            textvariable=self.cooldown_var,
            font=("Consolas", 9),
            fg="#888888",
            bg="#1a1a1a",
        ).pack()

        slider_frame = tk.Frame(self.root, bg="#1a1a1a")
        slider_frame.pack(pady=(6, 4))

        tk.Label(
            slider_frame,
            text="Sensibilidade (°):",
            font=("Arial", 10),
            fg="#cccccc",
            bg="#1a1a1a",
        ).pack(side="left", padx=(0, 8))

        self.slider_var = tk.DoubleVar(value=DEFAULT_THRESHOLD)
        ttk.Scale(
            slider_frame,
            from_=5,
            to=50,
            orient="horizontal",
            variable=self.slider_var,
            length=240,
            command=self._on_threshold_change,
        ).pack(side="left")

        self.slider_label = tk.Label(
            slider_frame,
            text=f"{DEFAULT_THRESHOLD}°",
            font=("Arial", 10, "bold"),
            fg="#FFC72C",
            bg="#1a1a1a",
            width=4,
        )
        self.slider_label.pack(side="left", padx=(6, 0))

        tk.Button(
            self.root,
            text="Sair  [Esc]",
            font=("Arial", 10),
            fg="white",
            bg="#333333",
            activeforeground="white",
            activebackground="#555555",
            relief="flat",
            padx=14, pady=6,
            command=self._on_close,
        ).pack(pady=(4, 10))

        self.root.after(FRAME_INTERVAL_MS, self._process_frame)

    def _on_threshold_change(self, val=None):
        self.threshold = int(float(val)) if val is not None else DEFAULT_THRESHOLD
        self.slider_label.config(text=f"{self.threshold}°")

    def _play_video(self):
        threading.Thread(
            target=lambda: webbrowser.open(VIDEO_URL),
            daemon=True,
        ).start()

    def _show_popup(self):
        if self._popup_open:
            return
        self._popup_open = True

        script = os.path.join(os.path.dirname(__file__), "webview_popup.py")

        def _launch():
            subprocess.run([sys.executable, script, JOB_URL])
            self._popup_open = False

        threading.Thread(target=_launch, daemon=True).start()

    def _overlay_image_center(self, frame, overlay):
        """Paste image in the center of the frame."""
        if overlay is None:
            return frame
        ih, iw = overlay.shape[:2]
        fh, fw = frame.shape[:2]
        x = (fw - iw) // 2
        y = (fh - ih) // 2
        roi = frame[y:y + ih, x:x + iw]
        if overlay.shape[2] == 4:
            alpha = overlay[:, :, 3:4] / 255.0
            bgr   = overlay[:, :, :3]
            roi[:] = (bgr * alpha + roi * (1 - alpha)).astype(np.uint8)
        else:
            roi[:] = overlay
        return frame

    def _spawn_one_flamengo_popup(self):
        if self._flamengo_photo is None:
            return
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x  = random.randint(0, max(0, sw - FLAMENGO_POPUP_SIZE))
        y  = random.randint(0, max(0, sh - FLAMENGO_POPUP_SIZE))
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.geometry(f"{FLAMENGO_POPUP_SIZE}x{FLAMENGO_POPUP_SIZE}+{x}+{y}")
        tk.Label(win, image=self._flamengo_photo, bd=0).pack()
        self._flamengo_popups.append(win)

    def _flamengo_recurring_spawn(self):
        if not self._flamengo_playing:
            return
        for _ in range(3):
            self._spawn_one_flamengo_popup()
        self._flamengo_spawn_id = self.root.after(FLAMENGO_SPAWN_MS, self._flamengo_recurring_spawn)

    def _stop_flamengo(self):
        self._flamengo_playing = False
        if self._flamengo_spawn_id is not None:
            self.root.after_cancel(self._flamengo_spawn_id)
            self._flamengo_spawn_id = None
        for win in self._flamengo_popups:
            try:
                win.destroy()
            except Exception:
                pass
        self._flamengo_popups = []
        if self._flamengo_audio_ok:
            pygame.mixer.music.stop()

    def _overlay_nerd(self, frame):
        """Paste nerd image in the top-right corner of the frame."""
        if self.nerd_img is None:
            return frame
        ih, iw = self.nerd_img.shape[:2]
        _, fw = frame.shape[:2]
        x = fw - iw - 10
        y = 10
        roi = frame[y:y + ih, x:x + iw]
        # Blend if image has alpha channel, otherwise direct paste
        if self.nerd_img.shape[2] == 4:
            alpha = self.nerd_img[:, :, 3:4] / 255.0
            bgr   = self.nerd_img[:, :, :3]
            roi[:] = (bgr * alpha + roi * (1 - alpha)).astype(np.uint8)
        else:
            roi[:] = self.nerd_img
        return frame

    def _process_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            self.root.after(FRAME_INTERVAL_MS, self._process_frame)
            return

        frame = cv2.flip(frame, 1)

        # Head pose
        pitch, annotated, _ = self.estimator.process(frame)

        # Hand gesture (chain annotations on top)
        gesture, annotated, _ = self.hand_detector.process(annotated)

        # Nerd overlay when "1" gesture detected
        if gesture == "one":
            annotated = self._overlay_nerd(annotated)

        # Absolute overlay when all 10 fingers up
        if gesture == "ten":
            annotated = self._overlay_image_center(annotated, self.absolute_img)

        # L image overlay when L gesture
        if gesture == "l":
            annotated = self._overlay_image_center(annotated, self.l_img)

        # Flamengo popups + looping audio when "4" gesture held
        if gesture == "four":
            if not self._flamengo_playing:
                self._flamengo_playing = True
                if self._flamengo_audio_ok:
                    pygame.mixer.music.play(loops=-1)
                self._flamengo_recurring_spawn()
        else:
            if self._flamengo_playing:
                self._stop_flamengo()

        # 6→7 sequence detection
        now_seq = time.time()
        if gesture == "six":
            self._saw_six_at = now_seq
        elif gesture == "seven" and self._saw_six_at is not None:
            if now_seq - self._saw_six_at <= SEQ_TIMEOUT:
                self._play_video()
                self._saw_six_at = None

        self._update_canvas(annotated)

        now = time.time()
        if pitch is not None:
            adjusted    = pitch - PITCH_OFFSET
            in_cooldown = now < self.cooldown_until
            remaining   = max(0.0, self.cooldown_until - now)

            if adjusted > self.threshold and not in_cooldown:
                self.status_var.set("Olhando para baixo!")
                self._show_popup()
                self.cooldown_until = now + COOLDOWN_SECONDS
            elif gesture == "one":
                self.status_var.set("Gesto: 1 🤓")
            elif gesture == "l":
                self.status_var.set("Gesto: L")
            elif gesture == "four":
                self.status_var.set("Mengão! 🔴⚫")
            else:
                self.status_var.set("Normal")

            if in_cooldown:
                self.cooldown_var.set(f"Aguardando: {remaining:.0f}s")
            else:
                self.cooldown_var.set("")
        else:
            self.status_var.set("Nenhum rosto detectado")
            self.cooldown_var.set("")

        self.root.after(FRAME_INTERVAL_MS, self._process_frame)

    def _update_canvas(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img       = Image.fromarray(frame_rgb).resize((640, 480), Image.LANCZOS)
        photo     = ImageTk.PhotoImage(image=img)
        self.canvas.create_image(0, 0, anchor="nw", image=photo)
        self.canvas._photo = photo  # noqa: SLF001

    def _on_close(self):
        self._stop_flamengo()
        pygame.mixer.quit()
        self.cap.release()
        self.estimator.close()
        self.hand_detector.close()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Gari")
    parser.add_argument("--camera", "-c", type=int, default=0,
                        help="Índice da webcam (padrão: 0)")
    args = parser.parse_args()

    print("Iniciando Gari...")
    print(f"Câmera: {args.camera}")
    print("Pressione Sair ou [Esc] para encerrar.\n")

    App(camera_index=args.camera).run()


if __name__ == "__main__":
    main()
