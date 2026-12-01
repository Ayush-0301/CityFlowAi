"""
main.py
-------
Application entry point for CITYFLOW AI – Intelligent Multi-Agent Smart
Traffic Management System.

Run locally on Windows with:
    python main.py
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox

from dashboard import CityFlowDashboard
from simulation import CitySimulation


def build_application(pretrain_episodes: int = 15) -> tuple[tk.Tk, CityFlowDashboard]:
    """Initialize simulation, pre-warm Q-tables briefly, and construct the GUI."""
    sim = CitySimulation(seed=42)

    # Brief baseline training (~0.3s) so agents demonstrate intelligent decisions
    # immediately upon opening, while still allowing full interactive retraining.
    for _ in range(pretrain_episodes):
        sim.run_training_episode(episode_duration_s=28.0)

    sim.reset_simulation(reset_q_tables=False, seed=42)
    sim._push_log(
        0.0,
        -1,
        "info",
        f"CityFlow AI initialized ({pretrain_episodes} warm-up Q-Learning episodes ready). Press 'Start Simulation'.",
    )

    root = tk.Tk()
    app = CityFlowDashboard(root, sim)
    return root, app


def main() -> None:
    try:
        root, _app = build_application(pretrain_episodes=15)
        root.mainloop()
    except Exception as exc:
        try:
            messagebox.showerror("CityFlow AI Startup Error", str(exc))
        except Exception:
            print(f"CityFlow AI Error: {exc}")
        raise


if __name__ == "__main__":
    main()
