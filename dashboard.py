"""
dashboard.py
------------
Modern dark-themed Tkinter exhibition dashboard for CityFlow AI.

Includes:
  - 2D Top-Down Smart City Canvas with 4 intersections, buildings, crosswalks,
    R/Y/G traffic lights, multi-colored vehicles, flashing ambulances, and
    multi-agent coordination links.
  - Real-time KPI cards, 4 Agent status cards, and live AI Decision Log.
  - Embedded Matplotlib dark-themed live charts + Training Learning Curve +
    Q-Table state/action inspector.
  - Identical-seed Traditional (Mode A) vs AI Control (Mode B) comparison view.
  - Educational "About AI" tab explaining MDPs, Q-Learning, Bellman equation,
    exploration vs exploitation, and reward shaping.
"""

from __future__ import annotations

import math
import time
import tkinter as tk
from tkinter import ttk
from typing import Dict, List, Optional

import numpy as np

try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False

from agent import (
    GRID_NEIGHBORS,
    PHASE_EW_GREEN,
    PHASE_EW_YELLOW,
    PHASE_NS_GREEN,
    PHASE_NS_YELLOW,
)
from metrics import ComparisonReport
from q_learning import ACTION_SHORT_NAMES
from simulation import MODE_AI, MODE_TRADITIONAL, CitySimulation
from traffic import (
    DENSITY_SPAWN_RATES,
    HALF_ROAD,
    INTERSECTION_CENTERS,
    INTERSECTION_NAMES,
    LANE_OFFSET,
    STOP_OFFSET,
    WORLD_H,
    WORLD_W,
    X_COLS,
    Y_ROWS,
    Vehicle,
)


# Dark Theme Color Tokens
BG_DARK = "#0b1120"
BG_CARD = "#111827"
BG_ELEVATED = "#1e293b"
BORDER_SUBTLE = "#334155"
TEXT_PRIMARY = "#f8fafc"
TEXT_SECONDARY = "#94a3b8"
ACCENT_CYAN = "#38bdf8"
ACCENT_EMERALD = "#10b981"
ACCENT_AMBER = "#f59e0b"
ACCENT_ROSE = "#ef4444"
ACCENT_INDIGO = "#818cf8"


class CityFlowDashboard:
    """Main Tkinter GUI controller for CityFlow AI."""

    UI_TICK_MS = 40  # 25 FPS smooth rendering loop via root.after()

    def __init__(self, root: tk.Tk, sim: CitySimulation) -> None:
        self.root = root
        self.sim = sim

        self.running: bool = False
        self.speed_multiplier: float = 1.0
        self.training_active: bool = False
        self.training_remaining: int = 0
        self.training_total: int = 30
        self.comparison_active: bool = False
        self.chart_reward_mode: str = "live"  # "live" or "training"
        self._last_chart_draw_t: float = 0.0
        self._last_log_count: int = 0
        self._flash_phase: bool = False
        self._flash_counter: int = 0
        self._after_id: Optional[str] = None
        self.last_comparison: Optional[ComparisonReport] = None

        self._configure_window()
        self._configure_ttk_style()
        self._build_layout()
        self._render_static_city_backdrop()
        self._refresh_all_ui(force_charts=True)

        # Start non-blocking UI/simulation loop
        self._schedule_tick()

    def _configure_window(self) -> None:
        self.root.title("CITYFLOW AI — Intelligent Multi-Agent Smart Traffic Management System")
        self.root.configure(bg=BG_DARK)
        self.root.geometry("1420x860")
        self.root.minsize(1200, 740)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_ttk_style(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Dark.TNotebook", background=BG_DARK, borderwidth=0)
        style.configure(
            "Dark.TNotebook.Tab",
            background=BG_ELEVATED,
            foreground=TEXT_SECONDARY,
            padding=(14, 7),
            font=("Segoe UI", 9, "bold"),
            borderwidth=0,
        )
        style.map(
            "Dark.TNotebook.Tab",
            background=[("selected", "#0f172a")],
            foreground=[("selected", ACCENT_CYAN)],
        )
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_ELEVATED,
            background=BG_ELEVATED,
            foreground=TEXT_PRIMARY,
            bordercolor=BORDER_SUBTLE,
            arrowcolor=ACCENT_CYAN,
        )

    def _build_layout(self) -> None:
        # 1. Top Header Bar
        self._build_header()

        # 2. Emergency Alert Banner (always visible strip showing ready or active alert)
        self.emerg_banner = tk.Frame(self.root, bg="#172033", height=30, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        self.emerg_banner.pack(fill=tk.X, padx=12, pady=(0, 6))
        self.emerg_banner_lbl = tk.Label(
            self.emerg_banner,
            text="EMERGENCY CORRIDOR: Standby — Click 'Emergency Vehicle' to dispatch an ambulance with multi-agent priority",
            bg="#172033",
            fg=TEXT_SECONDARY,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=12,
            pady=4,
        )
        self.emerg_banner_lbl.pack(fill=tk.X)

        # 3. Main Split Container
        main_body = tk.Frame(self.root, bg=BG_DARK)
        main_body.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 10))
        main_body.grid_columnconfigure(0, weight=0)
        main_body.grid_columnconfigure(1, weight=1)
        main_body.grid_rowconfigure(0, weight=1)

        # Left column: Simulation Canvas + Controls
        left_col = tk.Frame(main_body, bg=BG_DARK)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self._build_simulation_panel(left_col)

        # Right column: Tabbed Telemetry, Charts, Comparison, About AI
        right_col = tk.Frame(main_body, bg=BG_DARK)
        right_col.grid(row=0, column=1, sticky="nsew")
        self._build_right_tabs(right_col)

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        header.pack(fill=tk.X, padx=12, pady=(10, 6))

        title_frame = tk.Frame(header, bg=BG_CARD)
        title_frame.pack(side=tk.LEFT, padx=14, pady=8)

        tk.Label(
            title_frame,
            text="CITYFLOW AI",
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            font=("Segoe UI", 17, "bold"),
        ).pack(side=tk.LEFT)

        tk.Label(
            title_frame,
            text="  |  Intelligent Multi-Agent Smart Traffic Management System",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=("Segoe UI", 10),
        ).pack(side=tk.LEFT, pady=(3, 0))

        right_hdr = tk.Frame(header, bg=BG_CARD)
        right_hdr.pack(side=tk.RIGHT, padx=14, pady=8)

        # Mode switch buttons
        tk.Label(right_hdr, text="Control Mode:", bg=BG_CARD, fg=TEXT_SECONDARY, font=("Segoe UI", 9)).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self.btn_mode_ai = tk.Button(
            right_hdr,
            text="AI Control (Q-Learning)",
            command=lambda: self._switch_mode(MODE_AI),
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.btn_mode_ai.pack(side=tk.LEFT, padx=2)

        self.btn_mode_trad = tk.Button(
            right_hdr,
            text="Traditional (Fixed-Time)",
            command=lambda: self._switch_mode(MODE_TRADITIONAL),
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.btn_mode_trad.pack(side=tk.LEFT, padx=(2, 12))

        self.status_badge = tk.Label(
            right_hdr,
            text="READY",
            bg=BG_ELEVATED,
            fg=ACCENT_EMERALD,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=4,
        )
        self.status_badge.pack(side=tk.LEFT)

    def _build_simulation_panel(self, parent: tk.Frame) -> None:
        canvas_card = tk.Frame(parent, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        canvas_card.pack(fill=tk.BOTH, expand=False)

        self.canvas = tk.Canvas(
            canvas_card,
            width=WORLD_W,
            height=WORLD_H,
            bg="#0d1526",
            highlightthickness=0,
        )
        self.canvas.pack(padx=6, pady=6)

        # Controls Bar beneath canvas
        ctrl_card = tk.Frame(parent, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        ctrl_card.pack(fill=tk.X, pady=(8, 0))

        row1 = tk.Frame(ctrl_card, bg=BG_CARD)
        row1.pack(fill=tk.X, padx=10, pady=(8, 4))

        self.btn_start_pause = self._make_btn(row1, "Start Simulation", ACCENT_EMERALD, "#062e24", self.toggle_start_pause)
        self.btn_start_pause.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_reset = self._make_btn(row1, "Reset", "#cbd5e1", BG_ELEVATED, self.on_reset)
        self.btn_reset.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_train = self._make_btn(row1, "Train AI (30 Ep)", ACCENT_INDIGO, "#1e1b4b", self.on_train_ai)
        self.btn_train.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_emerg = self._make_btn(row1, "Emergency Vehicle", "#ffffff", "#b91c1c", self.on_spawn_emergency)
        self.btn_emerg.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_compare = self._make_btn(row1, "Compare A vs B", ACCENT_AMBER, "#422006", self.on_run_comparison)
        self.btn_compare.pack(side=tk.LEFT)

        row2 = tk.Frame(ctrl_card, bg=BG_CARD)
        row2.pack(fill=tk.X, padx=10, pady=(4, 8))

        tk.Label(row2, text="Sim Speed:", bg=BG_CARD, fg=TEXT_SECONDARY, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.speed_var = tk.DoubleVar(value=1.0)
        self.speed_scale = tk.Scale(
            row2,
            from_=0.5,
            to=4.0,
            resolution=0.5,
            orient=tk.HORIZONTAL,
            variable=self.speed_var,
            command=self._on_speed_change,
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            troughcolor=BG_ELEVATED,
            highlightthickness=0,
            length=140,
            showvalue=False,
        )
        self.speed_scale.pack(side=tk.LEFT, padx=(6, 4))
        self.speed_lbl = tk.Label(row2, text="1.0x", bg=BG_CARD, fg=ACCENT_CYAN, font=("Consolas", 9, "bold"), width=4)
        self.speed_lbl.pack(side=tk.LEFT, padx=(0, 14))

        tk.Label(row2, text="Traffic Density:", bg=BG_CARD, fg=TEXT_SECONDARY, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.density_var = tk.StringVar(value=self.sim.density_label)
        self.density_combo = ttk.Combobox(
            row2,
            textvariable=self.density_var,
            values=list(DENSITY_SPAWN_RATES.keys()),
            state="readonly",
            width=11,
            style="Dark.TCombobox",
        )
        self.density_combo.pack(side=tk.LEFT, padx=(6, 14))
        self.density_combo.bind("<<ComboboxSelected>>", self._on_density_change)

        self.train_progress_lbl = tk.Label(
            row2,
            text="Training: Ready",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=("Segoe UI", 8),
            anchor="e",
        )
        self.train_progress_lbl.pack(side=tk.RIGHT, fill=tk.X, expand=True)

    def _build_right_tabs(self, parent: tk.Frame) -> None:
        self.notebook = ttk.Notebook(parent, style="Dark.TNotebook")
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_live = tk.Frame(self.notebook, bg=BG_DARK)
        self.tab_charts = tk.Frame(self.notebook, bg=BG_DARK)
        self.tab_compare = tk.Frame(self.notebook, bg=BG_DARK)
        self.tab_about = tk.Frame(self.notebook, bg=BG_DARK)

        self.notebook.add(self.tab_live, text="  Live Monitor  ")
        self.notebook.add(self.tab_charts, text="  Charts & Q-Learning  ")
        self.notebook.add(self.tab_compare, text="  Traditional vs AI  ")
        self.notebook.add(self.tab_about, text="  About AI  ")

        self._build_live_tab()
        self._build_charts_tab()
        self._build_compare_tab()
        self._build_about_tab()

    def _build_live_tab(self) -> None:
        # KPI Grid (2x3)
        kpi_grid = tk.Frame(self.tab_live, bg=BG_DARK)
        kpi_grid.pack(fill=tk.X, pady=(6, 8))
        for c in range(3):
            kpi_grid.grid_columnconfigure(c, weight=1)

        self.kpi_labels: Dict[str, tk.Label] = {}
        kpi_defs = [
            ("total_vehicles", "Total Vehicles", ACCENT_CYAN),
            ("waiting_vehicles", "Waiting Vehicles", ACCENT_AMBER),
            ("avg_wait", "Avg Waiting Time", ACCENT_ROSE),
            ("density", "Traffic Density", ACCENT_INDIGO),
            ("passed", "Vehicles Passed", ACCENT_EMERALD),
            ("emerg_status", "Emergency Status", "#f43f5e"),
        ]
        for idx, (key, title, color) in enumerate(kpi_defs):
            r, c = divmod(idx, 3)
            card = tk.Frame(kpi_grid, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
            card.grid(row=r, column=c, sticky="nsew", padx=3, pady=3)
            tk.Label(card, text=title, bg=BG_CARD, fg=TEXT_SECONDARY, font=("Segoe UI", 8)).pack(
                anchor="w", padx=10, pady=(6, 0)
            )
            val_lbl = tk.Label(card, text="--", bg=BG_CARD, fg=color, font=("Consolas", 14, "bold"))
            val_lbl.pack(anchor="w", padx=10, pady=(0, 6))
            self.kpi_labels[key] = val_lbl

        # 4 Agent Status Cards (2x2)
        tk.Label(
            self.tab_live,
            text="AUTONOMOUS INTERSECTION AGENTS",
            bg=BG_DARK,
            fg=TEXT_SECONDARY,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=3, pady=(2, 4))

        agents_grid = tk.Frame(self.tab_live, bg=BG_DARK)
        agents_grid.pack(fill=tk.X, pady=(0, 8))
        for c in range(2):
            agents_grid.grid_columnconfigure(c, weight=1)

        self.agent_cards: List[Dict[str, tk.Label]] = []
        for i in range(4):
            r, c = divmod(i, 2)
            card = tk.Frame(agents_grid, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
            card.grid(row=r, column=c, sticky="nsew", padx=3, pady=3)

            top_row = tk.Frame(card, bg=BG_CARD)
            top_row.pack(fill=tk.X, padx=8, pady=(6, 2))
            name_lbl = tk.Label(
                top_row,
                text=f"Agent {i + 1} — {INTERSECTION_NAMES[i]}",
                bg=BG_CARD,
                fg=TEXT_PRIMARY,
                font=("Segoe UI", 9, "bold"),
            )
            name_lbl.pack(side=tk.LEFT)
            phase_lbl = tk.Label(
                top_row,
                text="NS GREEN",
                bg="#064e3b",
                fg=ACCENT_EMERALD,
                font=("Consolas", 8, "bold"),
                padx=6,
                pady=1,
            )
            phase_lbl.pack(side=tk.RIGHT)

            roads_lbl = tk.Label(
                card,
                text="N:0  S:0  E:0  W:0",
                bg=BG_CARD,
                fg=ACCENT_CYAN,
                font=("Consolas", 8),
                anchor="w",
            )
            roads_lbl.pack(fill=tk.X, padx=8)

            decision_lbl = tk.Label(
                card,
                text="Action: -- | Neighbor: Balanced",
                bg=BG_CARD,
                fg=TEXT_SECONDARY,
                font=("Segoe UI", 8),
                anchor="w",
            )
            decision_lbl.pack(fill=tk.X, padx=8)

            q_lbl = tk.Label(
                card,
                text="Q-States: 0 | eps: 0.25 | r: 0.0",
                bg=BG_CARD,
                fg="#94a3b8",
                font=("Consolas", 8),
                anchor="w",
            )
            q_lbl.pack(fill=tk.X, padx=8, pady=(0, 6))

            self.agent_cards.append(
                {
                    "phase": phase_lbl,
                    "roads": roads_lbl,
                    "decision": decision_lbl,
                    "q": q_lbl,
                }
            )

        # AI Decision Log
        log_hdr = tk.Frame(self.tab_live, bg=BG_DARK)
        log_hdr.pack(fill=tk.X, padx=3, pady=(2, 3))
        tk.Label(
            log_hdr,
            text="LIVE AI DECISION & COORDINATION LOG",
            bg=BG_DARK,
            fg=TEXT_SECONDARY,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)

        log_frame = tk.Frame(self.tab_live, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=3, pady=(0, 3))

        self.log_text = tk.Text(
            log_frame,
            bg="#090f1d",
            fg=TEXT_PRIMARY,
            font=("Consolas", 8),
            wrap=tk.WORD,
            borderwidth=0,
            highlightthickness=0,
            state=tk.DISABLED,
            height=10,
        )
        scroll = tk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=6)

        self.log_text.tag_configure("emergency", foreground="#fb7185")
        self.log_text.tag_configure("coord", foreground=ACCENT_CYAN)
        self.log_text.tag_configure("action", foreground=ACCENT_EMERALD)
        self.log_text.tag_configure("trad", foreground=ACCENT_AMBER)
        self.log_text.tag_configure("info", foreground=TEXT_SECONDARY)

    def _build_charts_tab(self) -> None:
        top_bar = tk.Frame(self.tab_charts, bg=BG_DARK)
        top_bar.pack(fill=tk.X, padx=4, pady=(6, 4))

        tk.Label(
            top_bar,
            text="REAL-TIME TELEMETRY & Q-LEARNING PROGRESS",
            bg=BG_DARK,
            fg=TEXT_SECONDARY,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)

        self.btn_toggle_reward_plot = self._make_btn(
            top_bar,
            "Reward View: Live Step",
            ACCENT_CYAN,
            BG_ELEVATED,
            self._toggle_reward_chart_mode,
        )
        self.btn_toggle_reward_plot.pack(side=tk.RIGHT)

        chart_card = tk.Frame(self.tab_charts, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        chart_card.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 6))

        if HAS_MATPLOTLIB:
            self.fig = Figure(figsize=(5.6, 4.4), dpi=95, facecolor=BG_CARD)
            self.fig.subplots_adjust(left=0.11, right=0.96, top=0.92, bottom=0.10, hspace=0.42, wspace=0.30)
            self.ax_wait = self.fig.add_subplot(2, 2, 1)
            self.ax_density = self.fig.add_subplot(2, 2, 2)
            self.ax_reward = self.fig.add_subplot(2, 2, 3)
            self.ax_passed = self.fig.add_subplot(2, 2, 4)

            self.chart_canvas = FigureCanvasTkAgg(self.fig, master=chart_card)
            self.chart_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        else:
            tk.Label(
                chart_card,
                text="Matplotlib not installed — install matplotlib for live graphs.",
                bg=BG_CARD,
                fg=ACCENT_AMBER,
                font=("Segoe UI", 10),
            ).pack(expand=True)

        # Live Q-Table State/Action Inspector
        q_insp = tk.Frame(self.tab_charts, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        q_insp.pack(fill=tk.X, padx=4, pady=(0, 4))

        tk.Label(
            q_insp,
            text="LIVE Q-TABLE INSPECTOR (AGENT 1 — I1 NW)",
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=10, pady=(6, 2))

        self.q_inspector_lbl = tk.Label(
            q_insp,
            text="State: (N=0, S=0, E=0, W=0, Phase=NS, Emerg=0, Neighbor=0) | Q=[0.00, 0.00, 0.00]",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Consolas", 9),
            anchor="w",
        )
        self.q_inspector_lbl.pack(fill=tk.X, padx=10, pady=(0, 2))

        self.q_summary_lbl = tk.Label(
            q_insp,
            text="Total States Explored (4 Agents): 0 | Total Q-Updates: 0 | Training Episodes: 0",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=("Consolas", 8),
            anchor="w",
        )
        self.q_summary_lbl.pack(fill=tk.X, padx=10, pady=(0, 6))

    def _build_compare_tab(self) -> None:
        hdr = tk.Frame(self.tab_compare, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        hdr.pack(fill=tk.X, padx=4, pady=(6, 6))

        tk.Label(
            hdr,
            text="MODE A (Traditional Fixed-Time) vs MODE B (Multi-Agent Q-Learning AI)",
            bg=BG_CARD,
            fg=ACCENT_AMBER,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", padx=10, pady=(8, 2))

        sub = tk.Frame(hdr, bg=BG_CARD)
        sub.pack(fill=tk.X, padx=10, pady=(0, 8))
        self.compare_meta_lbl = tk.Label(
            sub,
            text="Click 'Compare A vs B' to run a 65s identical-seed controlled benchmark.",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=("Segoe UI", 8),
        )
        self.compare_meta_lbl.pack(side=tk.LEFT)
        self._make_btn(sub, "Run Benchmark Now", ACCENT_AMBER, "#422006", self.on_run_comparison).pack(side=tk.RIGHT)

        # Comparison Table Card
        tbl_card = tk.Frame(self.tab_compare, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        tbl_card.pack(fill=tk.X, padx=4, pady=(0, 6))

        headers = ["Metric", "Traditional (Mode A)", "AI Control (Mode B)", "AI Delta"]
        for c, h in enumerate(headers):
            tbl_card.grid_columnconfigure(c, weight=1)
            tk.Label(
                tbl_card,
                text=h,
                bg=BG_ELEVATED,
                fg=TEXT_PRIMARY,
                font=("Segoe UI", 9, "bold"),
                pady=6,
                padx=8,
                anchor="w" if c == 0 else "center",
            ).grid(row=0, column=c, sticky="nsew", padx=1, pady=1)

        self.compare_rows: Dict[str, tuple[tk.Label, tk.Label, tk.Label]] = {}
        metrics_list = [
            ("avg_wait", "Avg Vehicle Waiting Time (s)"),
            ("passed", "Total Vehicles Passed"),
            ("avg_queue", "Average Queue Length (veh)"),
            ("emerg_resp", "Emergency Response Time (s)"),
            ("congestion", "Total Congestion (% / veh·s)"),
        ]
        for r_idx, (key, title) in enumerate(metrics_list, start=1):
            tk.Label(
                tbl_card,
                text=title,
                bg=BG_CARD,
                fg=TEXT_PRIMARY,
                font=("Segoe UI", 9),
                anchor="w",
                padx=8,
                pady=5,
            ).grid(row=r_idx, column=0, sticky="nsew")
            lbl_a = tk.Label(tbl_card, text="--", bg=BG_CARD, fg=ACCENT_AMBER, font=("Consolas", 9, "bold"))
            lbl_b = tk.Label(tbl_card, text="--", bg=BG_CARD, fg=ACCENT_EMERALD, font=("Consolas", 9, "bold"))
            lbl_d = tk.Label(tbl_card, text="--", bg=BG_CARD, fg=ACCENT_CYAN, font=("Consolas", 9, "bold"))
            lbl_a.grid(row=r_idx, column=1, sticky="nsew")
            lbl_b.grid(row=r_idx, column=2, sticky="nsew")
            lbl_d.grid(row=r_idx, column=3, sticky="nsew")
            self.compare_rows[key] = (lbl_a, lbl_b, lbl_d)

        # Comparison Bar Chart
        cmp_chart_card = tk.Frame(self.tab_compare, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        cmp_chart_card.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 4))

        if HAS_MATPLOTLIB:
            self.cmp_fig = Figure(figsize=(5.5, 2.7), dpi=95, facecolor=BG_CARD)
            self.cmp_fig.subplots_adjust(left=0.10, right=0.97, top=0.84, bottom=0.18)
            self.cmp_ax = self.cmp_fig.add_subplot(1, 1, 1)
            self.cmp_canvas = FigureCanvasTkAgg(self.cmp_fig, master=cmp_chart_card)
            self.cmp_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
            self._draw_comparison_chart(None)

    def _build_about_tab(self) -> None:
        container = tk.Frame(self.tab_about, bg=BG_DARK)
        container.pack(fill=tk.BOTH, expand=True, padx=4, pady=6)

        canvas = tk.Canvas(container, bg=BG_DARK, highlightthickness=0)
        scrollbar = tk.Scrollbar(container, orient=tk.VERTICAL, command=canvas.yview)
        inner = tk.Frame(canvas, bg=BG_DARK)

        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win_id, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Bellman Equation Banner
        eq_card = tk.Frame(inner, bg="#0f1f38", highlightbackground=ACCENT_CYAN, highlightthickness=1)
        eq_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            eq_card,
            text="Q-LEARNING UPDATE EQUATION (BELLMAN OPTIMALITY)",
            bg="#0f1f38",
            fg=ACCENT_CYAN,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=12, pady=(8, 4))
        tk.Label(
            eq_card,
            text="Q(s, a)  =  Q(s, a)  +  alpha * [ r  +  gamma * max Q(s', a')  -  Q(s, a) ]",
            bg="#091324",
            fg="#f8fafc",
            font=("Consolas", 11, "bold"),
            padx=12,
            pady=10,
        ).pack(fill=tk.X, padx=12, pady=(0, 6))
        tk.Label(
            eq_card,
            text=(
                "• Q(s, a) — Expected long-term score of taking action 'a' in traffic state 's'.\n"
                "• alpha (Learning Rate, 0.18) — How fast new traffic experience updates old knowledge.\n"
                "• r (Reward) — Immediate feedback (+ for clearing cars/ambulances, - for waiting/congestion).\n"
                "• gamma (Discount Factor, 0.90) — How much the agent cares about future traffic relief.\n"
                "• max Q(s', a') — Best expected score from the next traffic state s' after acting."
            ),
            bg="#0f1f38",
            fg="#cbd5e1",
            font=("Segoe UI", 8),
            justify=tk.LEFT,
            anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(0, 10))

        sections = [
            (
                "1. What is an Intelligent Agent?",
                "An intelligent agent perceives its environment through sensors and acts upon it to maximize a goal. "
                "In CityFlow AI, each traffic signal watches incoming car queues on its North, South, East, and West "
                "roads and autonomously decides which direction receives a green light.",
            ),
            (
                "2. What is a Multi-Agent System (MAS)?",
                "Instead of one rigid central timer, four autonomous agents (Agent 1–4) control the four intersections "
                "simultaneously. They share downstream congestion telemetry with neighboring intersections so one signal "
                "avoids dumping cars into an already jammed neighbor, and coordinate green corridors for ambulances.",
            ),
            (
                "3. What is Q-Learning?",
                "Q-Learning is a model-free Reinforcement Learning (RL) algorithm. Each agent keeps a Q-table mapping "
                "(state, action) pairs to numerical quality values. By trying actions and observing real traffic rewards, "
                "the Q-table converges toward optimal signal timing without hand-coded fixed timers.",
            ),
            (
                "4. What is a Markov Decision Process (MDP)?",
                "An MDP models sequential decision-making with States (S), Actions (A), Transition dynamics, and Rewards (R). "
                "The next traffic state depends on the current queues and signal choice, making traffic signal control a "
                "classic real-world MDP.",
            ),
            (
                "5. States, Actions, and Rewards in CityFlow AI",
                "• State (1,458 discrete states per agent): binned N/S/E/W vehicle densities (Low/Med/High), current phase "
                "(NS or EW), emergency vehicle presence, and neighbor downstream congestion.\n"
                "• Actions (3): [0] Set North-South GREEN, [1] Set East-West GREEN, [2] Extend Current GREEN.\n"
                "• Rewards: +throughput, +queue reduction, +25 emergency clearance, -waiting delay, -unnecessary switches, "
                "and -downstream spillback.",
            ),
            (
                "6. Exploration vs Exploitation (Epsilon-Greedy & Decay)",
                "Early in training, agents explore random signal actions (high epsilon) to discover better strategies. "
                "Over training episodes, epsilon decays (epsilon = max(0.04, epsilon * 0.94)), shifting the agents toward "
                "exploiting their highest-scoring Q-table actions.",
            ),
            (
                "7. Reward Shaping",
                "Raw delay alone learns slowly, so CityFlow AI uses reward shaping: intermediate bonuses for reducing queue "
                "lengths and clearing ambulances immediately guide Q-learning toward smooth, congestion-free traffic flow.",
            ),
        ]

        for title, body in sections:
            card = tk.Frame(inner, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
            card.pack(fill=tk.X, pady=3)
            tk.Label(card, text=title, bg=BG_CARD, fg=ACCENT_EMERALD, font=("Segoe UI", 9, "bold"), anchor="w").pack(
                fill=tk.X, padx=10, pady=(7, 2)
            )
            tk.Label(
                card,
                text=body,
                bg=BG_CARD,
                fg="#cbd5e1",
                font=("Segoe UI", 8),
                wraplength=520,
                justify=tk.LEFT,
                anchor="w",
            ).pack(fill=tk.X, padx=10, pady=(0, 8))

    # ------------------------------------------------------------------
    # Static & Dynamic 2D Smart City Canvas Rendering
    # ------------------------------------------------------------------
    def _render_static_city_backdrop(self) -> None:
        c = self.canvas
        c.delete("static")

        # City quadrant blocks (parks + smart-city buildings)
        block_rects = [
            (18, 18, X_COLS[0] - HALF_ROAD - 18, Y_ROWS[0] - HALF_ROAD - 18),
            (X_COLS[0] + HALF_ROAD + 18, 18, X_COLS[1] - HALF_ROAD - 18, Y_ROWS[0] - HALF_ROAD - 18),
            (X_COLS[1] + HALF_ROAD + 18, 18, WORLD_W - 18, Y_ROWS[0] - HALF_ROAD - 18),
            (18, Y_ROWS[0] + HALF_ROAD + 18, X_COLS[0] - HALF_ROAD - 18, Y_ROWS[1] - HALF_ROAD - 18),
            (X_COLS[0] + HALF_ROAD + 18, Y_ROWS[0] + HALF_ROAD + 18, X_COLS[1] - HALF_ROAD - 18, Y_ROWS[1] - HALF_ROAD - 18),
            (X_COLS[1] + HALF_ROAD + 18, Y_ROWS[0] + HALF_ROAD + 18, WORLD_W - 18, Y_ROWS[1] - HALF_ROAD - 18),
            (18, Y_ROWS[1] + HALF_ROAD + 18, X_COLS[0] - HALF_ROAD - 18, WORLD_H - 18),
            (X_COLS[0] + HALF_ROAD + 18, Y_ROWS[1] + HALF_ROAD + 18, X_COLS[1] - HALF_ROAD - 18, WORLD_H - 18),
            (X_COLS[1] + HALF_ROAD + 18, Y_ROWS[1] + HALF_ROAD + 18, WORLD_W - 18, WORLD_H - 18),
        ]
        for idx, (x1, y1, x2, y2) in enumerate(block_rects):
            c.create_rectangle(x1, y1, x2, y2, fill="#111c30", outline="#1e2d48", width=1, tags="static")
            # Stylized buildings or green park pad inside each block
            if idx in (1, 4, 7):
                # Smart city eco-park
                c.create_rectangle(x1 + 14, y1 + 14, x2 - 14, y2 - 14, fill="#0f2924", outline="#134e4a", tags="static")
                for tx in range(int(x1 + 30), int(x2 - 20), 42):
                    for ty in range(int(y1 + 30), int(y2 - 20), 42):
                        c.create_oval(tx - 8, ty - 8, tx + 8, ty + 8, fill="#065f46", outline="#10b981", width=1, tags="static")
            else:
                # Rooftop buildings
                c.create_rectangle(x1 + 14, y1 + 14, (x1 + x2) / 2 - 6, y2 - 14, fill="#17253d", outline="#273a5e", tags="static")
                c.create_rectangle((x1 + x2) / 2 + 6, y1 + 14, x2 - 14, y2 - 14, fill="#1a2a44", outline="#2d436b", tags="static")

        # Asphalt Roads
        for cx in X_COLS:
            c.create_rectangle(cx - HALF_ROAD, 0, cx + HALF_ROAD, WORLD_H, fill="#1f2937", outline="#475569", width=2, tags="static")
        for cy in Y_ROWS:
            c.create_rectangle(0, cy - HALF_ROAD, WORLD_W, cy + HALF_ROAD, fill="#1f2937", outline="#475569", width=2, tags="static")

        # Intersection asphalt junctions (clean overlap over road borders)
        for cx, cy in INTERSECTION_CENTERS:
            c.create_rectangle(
                cx - HALF_ROAD,
                cy - HALF_ROAD,
                cx + HALF_ROAD,
                cy + HALF_ROAD,
                fill="#243042",
                outline="",
                tags="static",
            )

        # Dashed yellow centerlines outside intersection boxes
        for cx in X_COLS:
            y_segs = [(0, Y_ROWS[0] - STOP_OFFSET), (Y_ROWS[0] + STOP_OFFSET, Y_ROWS[1] - STOP_OFFSET), (Y_ROWS[1] + STOP_OFFSET, WORLD_H)]
            for y1, y2 in y_segs:
                c.create_line(cx, y1, cx, y2, fill="#eab308", width=2, dash=(10, 8), tags="static")
        for cy in Y_ROWS:
            x_segs = [(0, X_COLS[0] - STOP_OFFSET), (X_COLS[0] + STOP_OFFSET, X_COLS[1] - STOP_OFFSET), (X_COLS[1] + STOP_OFFSET, WORLD_W)]
            for x1, x2 in x_segs:
                c.create_line(x1, cy, x2, cy, fill="#eab308", width=2, dash=(10, 8), tags="static")

        # Crosswalks & Stop lines at each of the 4 intersections
        for cx, cy in INTERSECTION_CENTERS:
            # Stop lines
            c.create_line(cx - HALF_ROAD + 2, cy - STOP_OFFSET, cx - 2, cy - STOP_OFFSET, fill="#f8fafc", width=3, tags="static")
            c.create_line(cx + 2, cy + STOP_OFFSET, cx + HALF_ROAD - 2, cy + STOP_OFFSET, fill="#f8fafc", width=3, tags="static")
            c.create_line(cx - STOP_OFFSET, cy + 2, cx - STOP_OFFSET, cy + HALF_ROAD - 2, fill="#f8fafc", width=3, tags="static")
            c.create_line(cx + STOP_OFFSET, cy - HALF_ROAD + 2, cx + STOP_OFFSET, cy - 2, fill="#f8fafc", width=3, tags="static")

            # Crosswalk stripes
            for off in range(-22, 24, 9):
                c.create_rectangle(cx + off, cy - STOP_OFFSET + 3, cx + off + 4, cy - HALF_ROAD - 2, fill="#94a3b8", outline="", tags="static")
                c.create_rectangle(cx + off, cy + HALF_ROAD + 2, cx + off + 4, cy + STOP_OFFSET - 3, fill="#94a3b8", outline="", tags="static")
                c.create_rectangle(cx - STOP_OFFSET + 3, cy + off, cx - HALF_ROAD - 2, cy + off + 4, fill="#94a3b8", outline="", tags="static")
                c.create_rectangle(cx + HALF_ROAD + 2, cy + off, cx + STOP_OFFSET - 3, cy + off + 4, fill="#94a3b8", outline="", tags="static")

    def _render_dynamic_city(self) -> None:
        c = self.canvas
        c.delete("dynamic")

        # 1. Multi-Agent Communication Links between adjacent intersections
        routed_emerg = self.sim._compute_routed_emergency_axes()
        if self.sim.mode == MODE_AI:
            drawn_pairs = set()
            for aid, neighs in GRID_NEIGHBORS.items():
                x1, y1 = INTERSECTION_CENTERS[aid]
                for _, nid in neighs.items():
                    pair = tuple(sorted((aid, nid)))
                    if pair in drawn_pairs:
                        continue
                    drawn_pairs.add(pair)
                    x2, y2 = INTERSECTION_CENTERS[nid]
                    is_emerg_link = aid in routed_emerg and nid in routed_emerg
                    link_col = "#ef4444" if (is_emerg_link and self._flash_phase) else ("#f59e0b" if is_emerg_link else "#0ea5e9")
                    link_w = 2 if is_emerg_link else 1
                    c.create_line(x1, y1, x2, y2, fill=link_col, width=link_w, dash=(4, 6), tags="dynamic")

        # 2. Traffic Lights (3-aspect R/Y/G) & Intersection Agent Badges
        for idx, agent in enumerate(self.sim.agents):
            cx, cy = INTERSECTION_CENTERS[idx]
            ns_sig = agent.is_green_for_axis("NS")
            ew_sig = agent.is_green_for_axis("EW")

            # Highlight intersection box during emergency priority
            if agent.emergency_override_axis is not None and self.sim.mode == MODE_AI:
                ring_col = "#ef4444" if self._flash_phase else "#fbbf24"
                c.create_rectangle(
                    cx - HALF_ROAD - 3,
                    cy - HALF_ROAD - 3,
                    cx + HALF_ROAD + 3,
                    cy + HALF_ROAD + 3,
                    outline=ring_col,
                    width=2,
                    tags="dynamic",
                )

            # Draw 3-aspect traffic signal pods for NS (top-left & bottom-right corners) and EW (top-right & bottom-left)
            self._draw_signal_pod(cx - HALF_ROAD - 13, cy - STOP_OFFSET - 14, ns_sig, vertical=True)
            self._draw_signal_pod(cx + HALF_ROAD + 13, cy + STOP_OFFSET + 14, ns_sig, vertical=True)
            self._draw_signal_pod(cx - STOP_OFFSET - 14, cy + HALF_ROAD + 13, ew_sig, vertical=False)
            self._draw_signal_pod(cx + STOP_OFFSET + 14, cy - HALF_ROAD - 13, ew_sig, vertical=False)

            # Agent overlay tag at upper-right of intersection
            badge_x = cx + HALF_ROAD + 42
            badge_y = cy - HALF_ROAD - 22
            q_total = agent.last_obs.total_waiting
            axis_txt = "NS" if agent.current_axis() == "NS" else "EW"
            badge_col = ACCENT_EMERALD if self.sim.mode == MODE_AI else ACCENT_AMBER
            c.create_rectangle(
                badge_x - 38,
                badge_y - 13,
                badge_x + 42,
                badge_y + 13,
                fill="#0b1324",
                outline=badge_col,
                width=1,
                tags="dynamic",
            )
            c.create_text(
                badge_x + 2,
                badge_y,
                text=f"A{idx + 1} {axis_txt} Q:{q_total}",
                fill=TEXT_PRIMARY,
                font=("Consolas", 8, "bold"),
                tags="dynamic",
            )

        # 3. Vehicles
        for v in self.sim.vehicles:
            self._draw_vehicle(v)

    def _draw_signal_pod(self, x: float, y: float, active_color: str, vertical: bool) -> None:
        c = self.canvas
        if vertical:
            c.create_rectangle(x - 6, y - 16, x + 6, y + 16, fill="#090d16", outline="#475569", width=1, tags="dynamic")
            bulbs = [("RED", y - 10, "#ef4444", "#3b0d0d"), ("YELLOW", y, "#facc15", "#3b2f06"), ("GREEN", y + 10, "#22c55e", "#073317")]
            for state, by, on_col, off_col in bulbs:
                col = on_col if active_color == state else off_col
                c.create_oval(x - 4, by - 4, x + 4, by + 4, fill=col, outline="", tags="dynamic")
        else:
            c.create_rectangle(x - 16, y - 6, x + 16, y + 6, fill="#090d16", outline="#475569", width=1, tags="dynamic")
            bulbs = [("RED", x - 10, "#ef4444", "#3b0d0d"), ("YELLOW", x, "#facc15", "#3b2f06"), ("GREEN", x + 10, "#22c55e", "#073317")]
            for state, bx, on_col, off_col in bulbs:
                col = on_col if active_color == state else off_col
                c.create_oval(bx - 4, y - 4, bx + 4, y + 4, fill=col, outline="", tags="dynamic")

    def _draw_vehicle(self, v: Vehicle) -> None:
        c = self.canvas
        half_l = v.length * 0.5
        half_w = v.width * 0.5

        if v.direction in ("E", "W"):
            x1, y1, x2, y2 = v.x - half_l, v.y - half_w, v.x + half_l, v.y + half_w
        else:
            x1, y1, x2, y2 = v.x - half_w, v.y - half_l, v.x + half_w, v.y + half_l

        if v.is_emergency:
            halo_col = "#ef4444" if self._flash_phase else "#38bdf8"
            c.create_oval(x1 - 6, y1 - 6, x2 + 6, y2 + 6, outline=halo_col, width=2, tags="dynamic")
            c.create_rectangle(x1, y1, x2, y2, fill="#f8fafc", outline="#dc2626", width=2, tags="dynamic")
            # Red cross
            c.create_line(v.x - 4, v.y, v.x + 4, v.y, fill="#dc2626", width=2, tags="dynamic")
            c.create_line(v.x, v.y - 4, v.x, v.y + 4, fill="#dc2626", width=2, tags="dynamic")
            # Flashing light bar
            bar_col = "#ef4444" if self._flash_phase else "#3b82f6"
            if v.direction in ("E", "W"):
                c.create_rectangle(v.x - 2, y1 + 1, v.x + 2, y2 - 1, fill=bar_col, outline="", tags="dynamic")
            else:
                c.create_rectangle(x1 + 1, v.y - 2, x2 - 1, v.y + 2, fill=bar_col, outline="", tags="dynamic")
            return

        # Standard vehicle body
        outline_col = "#f87171" if v.braking else "#0f172a"
        c.create_rectangle(x1, y1, x2, y2, fill=v.color, outline=outline_col, width=1, tags="dynamic")

        # Windshield & brake lights oriented to travel direction
        if v.direction == "E":
            c.create_rectangle(x2 - 7, y1 + 2, x2 - 3, y2 - 2, fill="#0f172a", outline="", tags="dynamic")
            if v.braking:
                c.create_rectangle(x1, y1 + 1, x1 + 2, y2 - 1, fill="#ef4444", outline="", tags="dynamic")
        elif v.direction == "W":
            c.create_rectangle(x1 + 3, y1 + 2, x1 + 7, y2 - 2, fill="#0f172a", outline="", tags="dynamic")
            if v.braking:
                c.create_rectangle(x2 - 2, y1 + 1, x2, y2 - 1, fill="#ef4444", outline="", tags="dynamic")
        elif v.direction == "S":
            c.create_rectangle(x1 + 2, y2 - 7, x2 - 2, y2 - 3, fill="#0f172a", outline="", tags="dynamic")
            if v.braking:
                c.create_rectangle(x1 + 1, y1, x2 - 1, y1 + 2, fill="#ef4444", outline="", tags="dynamic")
        else:  # "N"
            c.create_rectangle(x1 + 2, y1 + 3, x2 - 2, y1 + 7, fill="#0f172a", outline="", tags="dynamic")
            if v.braking:
                c.create_rectangle(x1 + 1, y2 - 2, x2 - 1, y2, fill="#ef4444", outline="", tags="dynamic")

    # ------------------------------------------------------------------
    # Simulation Tick & Non-Blocking Training Loop
    # ------------------------------------------------------------------
    def _schedule_tick(self) -> None:
        self._after_id = self.root.after(self.UI_TICK_MS, self._on_tick)

    def _on_tick(self) -> None:
        self._flash_counter += 1
        if self._flash_counter >= 6:
            self._flash_counter = 0
            self._flash_phase = not self._flash_phase

        # Incremental non-blocking training step if Train AI was clicked
        if self.training_active and self.training_remaining > 0:
            episodes_this_tick = min(2, self.training_remaining)
            last_r = 0.0
            for _ in range(episodes_this_tick):
                last_r = self.sim.run_training_episode(episode_duration_s=30.0)
                self.training_remaining -= 1

            done = self.training_total - self.training_remaining
            eps = self.sim.agents[0].q_controller.epsilon
            self.train_progress_lbl.configure(
                text=f"Training Ep {done}/{self.training_total} | Reward: {last_r:+.1f} | eps: {eps:.2f}",
                fg=ACCENT_INDIGO,
            )
            if self.training_remaining == 0:
                self.training_active = False
                self.sim.reset_simulation(reset_q_tables=False)
                self.sim._push_log(
                    self.sim.sim_time,
                    -1,
                    "action",
                    f"AI Training completed ({self.training_total} episodes). Final episode mean reward: {last_r:+.1f}.",
                )
                self.train_progress_lbl.configure(
                    text=f"Trained {len(self.sim.training_episode_rewards)} Ep (Last R={last_r:+.1f})",
                    fg=ACCENT_EMERALD,
                )
                self._refresh_all_ui(force_charts=True)
            else:
                self._refresh_charts(force=True)
        elif self.running:
            # Fixed-dt substepping ensures zero red-light tunneling at 2x-4x speed
            substeps = max(1, int(round(self.speed_multiplier * (self.UI_TICK_MS / 1000.0) / self.sim.PHYSICS_DT)))
            for _ in range(substeps):
                self.sim.step(self.sim.PHYSICS_DT)

        self._render_dynamic_city()
        self._refresh_all_ui(force_charts=False)
        self._schedule_tick()

    # ------------------------------------------------------------------
    # UI Refresh & Charts
    # ------------------------------------------------------------------
    def _refresh_all_ui(self, force_charts: bool = False) -> None:
        # Mode buttons styling
        if self.sim.mode == MODE_AI:
            self.btn_mode_ai.configure(bg=ACCENT_EMERALD, fg="#052e16")
            self.btn_mode_trad.configure(bg=BG_ELEVATED, fg=TEXT_SECONDARY)
        else:
            self.btn_mode_ai.configure(bg=BG_ELEVATED, fg=TEXT_SECONDARY)
            self.btn_mode_trad.configure(bg=ACCENT_AMBER, fg="#422006")

        # Status badge
        if self.training_active:
            self.status_badge.configure(text="TRAINING AI", bg="#312e81", fg="#c7d2fe")
        elif self.sim.active_emergency_alert and self.sim.mode == MODE_AI:
            self.status_badge.configure(text="EMERGENCY PRIORITY", bg="#7f1d1d", fg="#fecaca")
        elif not self.running:
            self.status_badge.configure(text="PAUSED", bg=BG_ELEVATED, fg=TEXT_SECONDARY)
        elif self.sim.mode == MODE_AI:
            self.status_badge.configure(text="AI ACTIVE (Q-LEARNING)", bg="#064e3b", fg=ACCENT_EMERALD)
        else:
            self.status_badge.configure(text="TRADITIONAL FIXED", bg="#451a03", fg=ACCENT_AMBER)

        # Emergency banner
        if self.sim.active_emergency_alert:
            bg_c = "#7f1d1d" if self._flash_phase else "#991b1b"
            self.emerg_banner.configure(bg=bg_c)
            self.emerg_banner_lbl.configure(
                bg=bg_c,
                fg="#ffffff",
                text=f"EMERGENCY ALERT: {self.sim.active_emergency_alert}  — Multi-Agent Corridor Active",
            )
        else:
            self.emerg_banner.configure(bg="#172033")
            msg = (
                f"EMERGENCY CORRIDOR: Standby  |  Last Clearance: {self.sim.last_emergency_clear_msg}"
                if self.sim.last_emergency_clear_msg
                else "EMERGENCY CORRIDOR: Standby — Click 'Emergency Vehicle' to dispatch an ambulance"
            )
            self.emerg_banner_lbl.configure(bg="#172033", fg=TEXT_SECONDARY, text=msg)

        # KPI Cards
        vehicles = self.sim.vehicles
        waiting = sum(1 for v in vehicles if v.is_waiting())
        active_wait_sum = sum(v.wait_time for v in vehicles)
        avg_wait = self.sim.metrics.compute_average_waiting_time(len(vehicles), active_wait_sum)
        density_pct = min(100.0, (len(vehicles) / 36.0) * 100.0)

        self.kpi_labels["total_vehicles"].configure(text=f"{len(vehicles)} ({self.sim.metrics.total_spawned})")
        self.kpi_labels["waiting_vehicles"].configure(text=str(waiting))
        self.kpi_labels["avg_wait"].configure(text=f"{avg_wait:.2f}s")
        self.kpi_labels["density"].configure(text=f"{density_pct:.0f}%")
        self.kpi_labels["passed"].configure(text=str(self.sim.metrics.total_passed))
        if self.sim.active_emergency_alert:
            self.kpi_labels["emerg_status"].configure(text="ACTIVE", fg="#fb7185")
        elif self.sim.metrics.average_emergency_response() is not None:
            self.kpi_labels["emerg_status"].configure(
                text=f"{self.sim.metrics.average_emergency_response():.1f}s avg", fg=ACCENT_EMERALD
            )
        else:
            self.kpi_labels["emerg_status"].configure(text="Standby", fg=TEXT_SECONDARY)

        # 4 Agent Cards
        for i, agent in enumerate(self.sim.agents):
            card = self.agent_cards[i]
            phase = agent.phase
            if phase in (PHASE_NS_GREEN, PHASE_EW_GREEN):
                p_bg, p_fg = "#064e3b", ACCENT_EMERALD
            else:
                p_bg, p_fg = "#451a03", "#facc15"
            card["phase"].configure(text=phase.replace("_", " "), bg=p_bg, fg=p_fg)

            obs = agent.last_obs
            card["roads"].configure(
                text=f"N:{obs.approach_counts['N']}  S:{obs.approach_counts['S']}  E:{obs.approach_counts['E']}  W:{obs.approach_counts['W']}  (Wait:{obs.total_waiting})"
            )
            card["decision"].configure(
                text=f"Action: {agent.last_action_name} | {agent.last_neighbor_note}"
            )
            q = agent.q_controller
            card["q"].configure(
                text=f"States:{len(q.visited_states)} | eps:{q.epsilon:.2f} | r:{q.last_reward:+.1f}"
            )

        # Live Q-Table Inspector (Agent 1)
        a0 = self.sim.agents[0]
        state0 = a0.last_state or a0.build_state(0, None)
        q_vals = a0.q_controller.get_q_values(state0)
        self.q_inspector_lbl.configure(
            text=(
                f"State (N={state0[0]}, S={state0[1]}, E={state0[2]}, W={state0[3]}, "
                f"Ph={'NS' if state0[4]==0 else 'EW'}, Em={state0[5]}, Nb={state0[6]})  |  "
                f"Q=[NS:{q_vals[0]:+.2f}, EW:{q_vals[1]:+.2f}, Ext:{q_vals[2]:+.2f}]"
            )
        )
        total_visited = sum(len(a.q_controller.visited_states) for a in self.sim.agents)
        total_updates = sum(a.q_controller.total_updates for a in self.sim.agents)
        self.q_summary_lbl.configure(
            text=(
                f"Visited States (4 Agents): {total_visited}  |  "
                f"Q-Updates: {total_updates}  |  Training Episodes: {len(self.sim.training_episode_rewards)}"
            )
        )

        # Incremental Log Update
        self._refresh_decision_log()

        # Throttled Chart Redraw (~every 0.5s)
        now = time.monotonic()
        if force_charts or (now - self._last_chart_draw_t >= 0.5 and self.running):
            self._last_chart_draw_t = now
            self._refresh_charts(force=force_charts)

    def _refresh_decision_log(self) -> None:
        logs = self.sim.decision_logs
        if len(logs) == self._last_log_count and logs:
            return
        self._last_log_count = len(logs)

        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        for ev in logs[-45:]:
            line = f"[{ev.sim_time:5.1f}s] {ev.message}\n"
            tag = ev.category if ev.category in ("emergency", "coord", "action", "trad", "info") else "info"
            self.log_text.insert(tk.END, line, tag)
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _refresh_charts(self, force: bool = False) -> None:
        if not HAS_MATPLOTLIB:
            return

        m = self.sim.metrics
        xs = list(m.time_series)

        def _style_ax(ax, title: str, ylabel: str) -> None:
            ax.clear()
            ax.set_facecolor("#0b1120")
            ax.set_title(title, color=TEXT_PRIMARY, fontsize=8.5, fontweight="bold", pad=5)
            ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=7.5)
            ax.tick_params(colors=TEXT_SECONDARY, labelsize=7)
            for sp in ax.spines.values():
                sp.set_color(BORDER_SUBTLE)
            ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.6)

        _style_ax(self.ax_wait, "Avg Waiting Time", "sec")
        if xs:
            self.ax_wait.plot(xs, list(m.wait_series), color=ACCENT_ROSE, linewidth=1.6)

        _style_ax(self.ax_density, "Traffic Density", "%")
        if xs:
            self.ax_density.plot(xs, list(m.density_series), color=ACCENT_INDIGO, linewidth=1.6)
            self.ax_density.set_ylim(0, 105)

        if self.chart_reward_mode == "training" and self.sim.training_episode_rewards:
            _style_ax(self.ax_reward, "Q-Learning Training Curve", "ep reward")
            ep_x = list(range(1, len(self.sim.training_episode_rewards) + 1))
            self.ax_reward.plot(ep_x, self.sim.training_episode_rewards, color=ACCENT_CYAN, marker="o", markersize=2.5, linewidth=1.5)
        else:
            _style_ax(self.ax_reward, "Q-Learning Live Reward", "reward")
            if xs:
                self.ax_reward.plot(xs, list(m.reward_series), color=ACCENT_CYAN, linewidth=1.6)

        _style_ax(self.ax_passed, "Total Vehicles Passed", "count")
        if xs:
            self.ax_passed.plot(xs, list(m.passed_series), color=ACCENT_EMERALD, linewidth=1.6)

        self.chart_canvas.draw_idle()

    def _draw_comparison_chart(self, report: Optional[ComparisonReport]) -> None:
        if not HAS_MATPLOTLIB:
            return
        ax = self.cmp_ax
        ax.clear()
        ax.set_facecolor("#0b1120")
        for sp in ax.spines.values():
            sp.set_color(BORDER_SUBTLE)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
        ax.grid(True, axis="y", color="#1e293b", linestyle="--", linewidth=0.6)

        if report is None:
            ax.set_title("Run A vs B Comparison to Populate Chart", color=TEXT_SECONDARY, fontsize=9)
            self.cmp_canvas.draw_idle()
            return

        labels = ["Avg Wait (s)", "Avg Queue", "Emerg Resp (s)", "Congestion %/10", "Passed / 10"]
        t = report.traditional
        a = report.ai_control
        trad_vals = [
            t.avg_waiting_time_s,
            t.avg_queue_length,
            t.avg_emergency_response_s or 0.0,
            t.avg_congestion_pct / 10.0,
            t.total_vehicles_passed / 10.0,
        ]
        ai_vals = [
            a.avg_waiting_time_s,
            a.avg_queue_length,
            a.avg_emergency_response_s or 0.0,
            a.avg_congestion_pct / 10.0,
            a.total_vehicles_passed / 10.0,
        ]

        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w / 2, trad_vals, width=w, label="Traditional (Mode A)", color=ACCENT_AMBER)
        ax.bar(x + w / 2, ai_vals, width=w, label="AI Q-Learning (Mode B)", color=ACCENT_EMERALD)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, color=TEXT_PRIMARY, fontsize=7.5)
        ax.set_title(
            f"Identical-Seed Comparison (Seed {report.seed}, {report.density_label}, {report.duration_s:.0f}s)",
            color=TEXT_PRIMARY,
            fontsize=9,
            fontweight="bold",
        )
        ax.legend(facecolor=BG_ELEVATED, edgecolor=BORDER_SUBTLE, labelcolor=TEXT_PRIMARY, fontsize=8)
        self.cmp_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Button & Control Handlers
    # ------------------------------------------------------------------
    def toggle_start_pause(self) -> None:
        self.running = not self.running
        if self.running:
            self.btn_start_pause.configure(text="Pause Simulation", bg="#92400e", fg="#fef3c7")
        else:
            self.btn_start_pause.configure(text="Start Simulation", bg="#062e24", fg=ACCENT_EMERALD)
        self._refresh_all_ui(force_charts=False)

    def on_reset(self) -> None:
        self.running = False
        self.btn_start_pause.configure(text="Start Simulation", bg="#062e24", fg=ACCENT_EMERALD)
        self.sim.reset_simulation(reset_q_tables=False)
        self._last_log_count = 0
        self._render_dynamic_city()
        self._refresh_all_ui(force_charts=True)

    def on_train_ai(self) -> None:
        if self.training_active:
            return
        # Reset epsilon to allow rich exploration->exploitation learning curve,
        # while preserving or resetting cleanly for demonstration
        self.running = False
        self.btn_start_pause.configure(text="Start Simulation", bg="#062e24", fg=ACCENT_EMERALD)
        self.training_total = 30
        self.training_remaining = 30
        self.training_active = True
        self.sim.training_episode_rewards.clear()
        for agent in self.sim.agents:
            agent.q_controller.reset_learning(initial_epsilon=0.80)

        self.chart_reward_mode = "training"
        self.btn_toggle_reward_plot.configure(text="Reward View: Training Ep")
        self.notebook.select(self.tab_charts)
        self._refresh_all_ui(force_charts=True)

    def on_spawn_emergency(self) -> None:
        if not self.running:
            self.toggle_start_pause()
        v = self.sim.spawn_emergency_vehicle()
        if v is None:
            self.sim._push_log(self.sim.sim_time, -1, "info", "All entry lanes busy; retry Emergency dispatch in 1s.")
        self._render_dynamic_city()
        self._refresh_all_ui(force_charts=False)

    def on_run_comparison(self) -> None:
        if self.comparison_active:
            return
        self.comparison_active = True
        self.compare_meta_lbl.configure(text="Running identical-seed Mode A vs Mode B benchmark...", fg=ACCENT_CYAN)
        self.notebook.select(self.tab_compare)
        self.root.update_idletasks()

        def _exec_compare() -> None:
            try:
                report = self.sim.run_controlled_comparison(
                    duration_s=65.0,
                    seed=2026,
                    density_label=self.sim.density_label,
                )
                self.last_comparison = report
                self._populate_comparison_results(report)
            finally:
                self.comparison_active = False

        self.root.after(20, _exec_compare)

    def _populate_comparison_results(self, report: ComparisonReport) -> None:
        t = report.traditional
        a = report.ai_control
        self.compare_meta_lbl.configure(
            text=(
                f"Benchmark Complete | Seed: {report.seed} | Density: {report.density_label} | "
                f"Duration: {report.duration_s:.0f}s | Spawned: {t.total_vehicles_spawned} cars each"
            ),
            fg=ACCENT_EMERALD,
        )

        def _fmt_delta(pct: Optional[float], better_word: str) -> str:
            if pct is None:
                return "N/A"
            sign = "+" if pct > 0 else ""
            return f"{sign}{pct:.1f}% {better_word}"

        wait_imp = report.improvement_pct(t.avg_waiting_time_s, a.avg_waiting_time_s, lower_is_better=True)
        pass_imp = report.improvement_pct(float(t.total_vehicles_passed), float(a.total_vehicles_passed), lower_is_better=False)
        queue_imp = report.improvement_pct(t.avg_queue_length, a.avg_queue_length, lower_is_better=True)
        emerg_imp = report.improvement_pct(t.avg_emergency_response_s, a.avg_emergency_response_s, lower_is_better=True)
        cong_imp = report.improvement_pct(t.total_congestion_veh_s, a.total_congestion_veh_s, lower_is_better=True)

        self.compare_rows["avg_wait"][0].configure(text=f"{t.avg_waiting_time_s:.2f} s")
        self.compare_rows["avg_wait"][1].configure(text=f"{a.avg_waiting_time_s:.2f} s")
        self.compare_rows["avg_wait"][2].configure(text=_fmt_delta(wait_imp, "less wait"))

        self.compare_rows["passed"][0].configure(text=str(t.total_vehicles_passed))
        self.compare_rows["passed"][1].configure(text=str(a.total_vehicles_passed))
        self.compare_rows["passed"][2].configure(text=_fmt_delta(pass_imp, "throughput"))

        self.compare_rows["avg_queue"][0].configure(text=f"{t.avg_queue_length:.2f}")
        self.compare_rows["avg_queue"][1].configure(text=f"{a.avg_queue_length:.2f}")
        self.compare_rows["avg_queue"][2].configure(text=_fmt_delta(queue_imp, "shorter"))

        t_em = f"{t.avg_emergency_response_s:.2f} s" if t.avg_emergency_response_s is not None else "N/A"
        a_em = f"{a.avg_emergency_response_s:.2f} s" if a.avg_emergency_response_s is not None else "N/A"
        self.compare_rows["emerg_resp"][0].configure(text=t_em)
        self.compare_rows["emerg_resp"][1].configure(text=a_em)
        self.compare_rows["emerg_resp"][2].configure(text=_fmt_delta(emerg_imp, "faster"))

        self.compare_rows["congestion"][0].configure(text=f"{t.avg_congestion_pct:.1f}% ({t.total_congestion_veh_s:.0f}v·s)")
        self.compare_rows["congestion"][1].configure(text=f"{a.avg_congestion_pct:.1f}% ({a.total_congestion_veh_s:.0f}v·s)")
        self.compare_rows["congestion"][2].configure(text=_fmt_delta(cong_imp, "less"))

        self._draw_comparison_chart(report)

    def _switch_mode(self, mode: str) -> None:
        self.sim.set_mode(mode)
        self._refresh_all_ui(force_charts=False)

    def _on_speed_change(self, val: str) -> None:
        self.speed_multiplier = float(val)
        self.speed_lbl.configure(text=f"{self.speed_multiplier:.1f}x")

    def _on_density_change(self, _event=None) -> None:
        self.sim.set_density(self.density_var.get())

    def _toggle_reward_chart_mode(self) -> None:
        if self.chart_reward_mode == "live":
            self.chart_reward_mode = "training"
            self.btn_toggle_reward_plot.configure(text="Reward View: Training Ep")
        else:
            self.chart_reward_mode = "live"
            self.btn_toggle_reward_plot.configure(text="Reward View: Live Step")
        self._refresh_charts(force=True)

    @staticmethod
    def _make_btn(parent: tk.Widget, text: str, fg: str, bg: str, cmd) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            fg=fg,
            bg=bg,
            activebackground=bg,
            activeforeground=fg,
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=5,
            cursor="hand2",
        )

    def _on_close(self) -> None:
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
        self.root.destroy()
