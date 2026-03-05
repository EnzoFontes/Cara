"""
overlay.py
Full-screen McDonald's branded overlay.

Shows when the user looks down; slides in from the top.
Auto-dismissed (slides out) when the user looks up.
"""

import tkinter as tk
import webbrowser

MCDONALDS_URL = "https://careers.mcdonalds.com"

# Brand colors
RED    = "#DA291C"
YELLOW = "#FFC72C"
WHITE  = "#FFFFFF"
DARK   = "#1A1A1A"

ANIMATION_STEPS = 20
ANIMATION_MS    = 12   # ~83 fps for the slide animation


class McDonaldsOverlay(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)

        self._visible  = False
        self._animating = False
        self._anim_step = 0

        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        self._sw = sw
        self._sh = sh

        # Window chrome
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.geometry(f"{sw}x{sh}+0+{-sh}")   # start fully off-screen (above)
        self.configure(bg=RED)
        self.withdraw()   # hidden until show() is called

        self._build_ui(sw, sh)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self, sw, sh):
        # Outer centering frame
        outer = tk.Frame(self, bg=RED)
        outer.place(relx=0.5, rely=0.5, anchor="center")

        # Golden "M" arch (drawn with Canvas)
        arch_size = min(sw, sh) // 5
        canvas = tk.Canvas(
            outer, width=arch_size, height=arch_size,
            bg=RED, highlightthickness=0,
        )
        canvas.pack(pady=(0, 20))
        self._draw_arches(canvas, arch_size)

        # Headline
        tk.Label(
            outer,
            text="WE'RE LOVIN' IT",
            font=("Arial Black", max(28, sw // 35), "bold"),
            fg=YELLOW,
            bg=RED,
        ).pack()

        # Subline
        tk.Label(
            outer,
            text="You look like you're applying for a job.",
            font=("Arial", max(14, sw // 70)),
            fg=WHITE,
            bg=RED,
        ).pack(pady=(8, 28))

        # Apply button
        btn_font_size = max(16, sw // 55)
        apply_btn = tk.Button(
            outer,
            text="  APPLY NOW  ",
            font=("Arial Black", btn_font_size, "bold"),
            fg=RED,
            bg=YELLOW,
            activeforeground=RED,
            activebackground="#e6b000",
            relief="flat",
            cursor="hand2",
            padx=28,
            pady=14,
            command=self._apply,
        )
        apply_btn.pack()

        # Hint
        tk.Label(
            outer,
            text="(Look up to dismiss)",
            font=("Arial", max(10, sw // 100)),
            fg="#ffaaaa",
            bg=RED,
        ).pack(pady=(22, 0))

    def _draw_arches(self, canvas, size):
        """Draw the golden M arches on a canvas."""
        pad = size * 0.05
        w, h = size - pad * 2, size - pad * 2
        arc_w = w * 0.42

        # Left arch
        canvas.create_arc(
            pad, pad * 2,
            pad + arc_w, pad * 2 + h * 0.85,
            start=0, extent=180,
            fill=YELLOW, outline="",
            style=tk.CHORD,
        )
        # Right arch
        canvas.create_arc(
            size - pad - arc_w, pad * 2,
            size - pad, pad * 2 + h * 0.85,
            start=0, extent=180,
            fill=YELLOW, outline="",
            style=tk.CHORD,
        )
        # Bottom bar that connects them
        bar_h = h * 0.18
        canvas.create_rectangle(
            pad, pad * 2 + h * 0.85 - bar_h,
            size - pad, pad * 2 + h * 0.85,
            fill=YELLOW, outline="",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def show(self):
        if self._visible or self._animating:
            return
        self._visible   = True
        self._animating = True
        self._anim_step = 0
        self.deiconify()
        self.geometry(f"{self._sw}x{self._sh}+0+{-self._sh}")
        self._slide_in()

    def hide(self):
        if not self._visible or self._animating:
            return
        self._animating = True
        self._anim_step = 0
        self._slide_out()

    # ------------------------------------------------------------------
    # Animation
    # ------------------------------------------------------------------
    def _slide_in(self):
        t = self._anim_step / ANIMATION_STEPS
        t = _ease_out(t)
        y = int(-self._sh + self._sh * t)
        self.geometry(f"{self._sw}x{self._sh}+0+{y}")
        self._anim_step += 1
        if self._anim_step <= ANIMATION_STEPS:
            self.after(ANIMATION_MS, self._slide_in)
        else:
            self.geometry(f"{self._sw}x{self._sh}+0+0")
            self._animating = False

    def _slide_out(self):
        t = self._anim_step / ANIMATION_STEPS
        t = _ease_in(t)
        y = int(-self._sh * t)
        self.geometry(f"{self._sw}x{self._sh}+0+{y}")
        self._anim_step += 1
        if self._anim_step <= ANIMATION_STEPS:
            self.after(ANIMATION_MS, self._slide_out)
        else:
            self.withdraw()
            self._visible   = False
            self._animating = False

    # ------------------------------------------------------------------
    # Button action
    # ------------------------------------------------------------------
    def _apply(self):
        webbrowser.open(MCDONALDS_URL)


# ------------------------------------------------------------------
# Easing helpers
# ------------------------------------------------------------------
def _ease_out(t):
    """Decelerate: fast start, slow end."""
    return 1 - (1 - t) ** 3


def _ease_in(t):
    """Accelerate: slow start, fast end."""
    return t ** 3
