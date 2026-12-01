# CITYFLOW AI — Intelligent Multi-Agent Smart Traffic Management System

A real-time, offline-capable, multi-agent Reinforcement Learning (Tabular Q-Learning) smart city traffic simulation and exhibition dashboard built in Python 3, Tkinter, NumPy, and Matplotlib.

---

## Project Structure

```
CityFlowAI/
├── main.py            # Application entry point & warm-up initialization
├── simulation.py      # 4-intersection city engine, vehicle movement, training & A/B benchmark
├── agent.py           # Autonomous TrafficSignalAgent with neighbor coordination & emergency preemption
├── q_learning.py      # Genuine Tabular Q-Learning controller & shaped reward function
├── traffic.py         # 2D smart city geometry, safe gap physics, red-light compliance & routing
├── dashboard.py       # Modern dark-themed Tkinter GUI, live Matplotlib charts & About AI tab
├── metrics.py         # Real-time telemetry & identical-seed Mode A vs Mode B comparison metrics
├── requirements.txt   # Python dependencies
└── README.md          # Setup, architecture, and exhibition defense guide
```

---

## How It Works

### 1. Multi-Agent Smart City (4 Connected Intersections)
- Four autonomous `TrafficSignalAgent` instances (`Agent 1`–`Agent 4`) control a 2×2 city road grid (`I1 NW`, `I2 NE`, `I3 SW`, `I4 SE`).
- Each agent observes incoming vehicle counts, waiting queues, and emergency vehicles on its North, South, East, and West approaches.
- Agents exchange downstream congestion pressure with neighboring intersections to prevent gridlock spillback, and broadcast **emergency corridor alerts** along an ambulance's route.

### 2. Genuine Tabular Q-Learning (`q_learning.py`)
Each agent maintains its own `1,458 × 3` NumPy Q-table:
- **State (`7-tuple`, 1,458 discrete states):**
  - Binned vehicle density on North, South, East, West roads (`0=Low`, `1=Med`, `2=High`)
  - Current green signal axis (`0=NS`, `1=EW`)
  - Emergency presence (`0=None`, `1=NS`, `2=EW`)
  - Neighbor downstream congestion (`0=Balanced`, `1=NS congested`, `2=EW congested`)
- **Actions (`3`):**
  - `0`: Set North–South **GREEN**
  - `1`: Set East–West **GREEN**
  - `2`: **Extend** current GREEN phase
- **Bellman Q-Learning Update:**
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
  with $\alpha = 0.18$, $\gamma = 0.90$, $\epsilon$-greedy exploration, and per-episode $\epsilon$ decay ($\epsilon \leftarrow \max(0.04, 0.94 \cdot \epsilon)$).

### 3. Controlled Comparison Mode (Mode A vs Mode B)
- **Mode A (Traditional):** Fixed 9s Green / 2s Yellow timer regardless of queue lengths or ambulances.
- **Mode B (AI Control):** Multi-agent Q-Learning + neighbor congestion awareness + emergency route pre-emption.
- Clicking **Compare A vs B** executes both controllers on the **exact same random seed, traffic density, and ambulance spawn timestamps** and reports genuine simulation-measured results.

---

## Running on Windows

1. Open **Command Prompt** or **PowerShell** inside the `CityFlowAI` directory:
   ```powershell
   cd C:\Users\ayush\OneDrive\Desktop\CityFlowAI
   ```
2. Install dependencies (if not already installed):
   ```powershell
   python -m pip install -r requirements.txt
   ```
   *(If `python` points to a disabled Windows Store alias, use `py -m pip install -r requirements.txt` or your Python 3 executable path.)*
3. Launch the application:
   ```powershell
   python main.py
   ```
   *(Or `py main.py`.)*

---

## Exhibition Presentation Guide (For 1st-Year B.Tech Defense)

- **30-Second Pitch:**
  "Traditional traffic lights run on blind fixed timers—even when one road is empty and the other is jammed, or when an ambulance is stuck. **CityFlow AI** replaces fixed timers with four autonomous Q-Learning agents that sense live traffic, talk to neighboring intersections to avoid gridlock, and clear green corridors for ambulances."
- **Live Demo Flow:**
  1. Press **Start Simulation** and show the 4 intersections running under **AI Control**.
  2. Click **Emergency Vehicle** — point out the flashing red/blue ambulance, the red multi-agent corridor links, and the live clearance timer.
  3. Open **Charts & Q-Learning** and click **Train AI (30 Ep)** to show the Q-table updating and the reward learning curve rising.
  4. Click **Compare A vs B** to show Mode A (Traditional) vs Mode B (AI) side-by-side using identical traffic conditions.
  5. Open **About AI** if a judge asks about the Bellman equation, states, actions, or rewards.
