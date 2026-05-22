"""
Bayesian Optimization Explorer
================================
Interactive tool for observing and comparing Bayesian optimization strategies.

Requirements:
    pip install PySide6 pyqtgraph numpy scipy scikit-learn

Run:
    python bayesian_optimizer_explorer.py
"""

import sys
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, ConstantKernel as C

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QPushButton, QComboBox, QDoubleSpinBox,
    QSpinBox, QGroupBox, QSplitter, QTextEdit, QFrame, QSlider,
    QSizePolicy, QStatusBar
)
from PySide6.QtCore import Qt, QTimer, QThread, Signal, QObject
from PySide6.QtGui import QFont, QColor, QPalette

import pyqtgraph as pg

# ─────────────────────────── Color palette ────────────────────────────────
DARK_BG    = "#0f1117"
PANEL_BG   = "#161b27"
BORDER     = "#252d3d"
TEXT_PRI   = "#e8eaf0"
TEXT_SEC   = "#6b7a9a"
ACCENT_BLU = "#4a9eff"
ACCENT_ORA = "#ff8c42"
ACCENT_GRN = "#4ade80"
ACCENT_RED = "#f87171"
ACCENT_PUR = "#a78bfa"
ACCENT_TEA = "#2dd4bf"

pg.setConfigOption("background", DARK_BG)
pg.setConfigOption("foreground", TEXT_PRI)


# ══════════════════════════ Benchmark Functions ════════════════════════════

def branin_1d(x):
    """Branin sliced along a 1D diagonal"""
    x1 = x * 15 - 5
    x2 = x * 15
    return (x2 - (5.1 / (4 * np.pi**2)) * x1**2 + (5 / np.pi) * x1 - 6)**2 \
           + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10

def ackley_1d(x):
    x_scaled = x * 10 - 5
    return (-20 * np.exp(-0.2 * np.abs(x_scaled))
            - np.exp(np.cos(2 * np.pi * x_scaled))
            + 20 + np.e)

def rastrigin_1d(x):
    x_scaled = x * 10 - 5
    return 10 + x_scaled**2 - 10 * np.cos(2 * np.pi * x_scaled)

def levy_1d(x):
    w = 1 + (x * 10 - 5 - 1) / 4
    return np.sin(np.pi * w)**2 + (w - 1)**2 * (1 + 10 * np.sin(np.pi * w + 1)**2)

def himmelblau_1d(x):
    x_s = x * 12 - 6
    return (x_s**2 + 2 - 11)**2 + (2*x_s + x_s - 7)**2

def sincos_mix(x):
    x_s = x * 10 - 5
    return -(np.sin(x_s) + 0.5*np.sin(2*x_s) + 0.3*np.cos(3*x_s)) + 0.1*x_s

def schwefel_1d(x):
    x_s = x * 1000 - 500
    return 418.9829 - x_s * np.sin(np.sqrt(np.abs(x_s)))

BENCHMARK_FUNCTIONS = {
    "Branin (1D slice)":   branin_1d,
    "Ackley (1D)":         ackley_1d,
    "Rastrigin (1D)":      rastrigin_1d,
    "Levy (1D)":           levy_1d,
    "Himmelblau (1D)":     himmelblau_1d,
    "Sin+Cos mixture":     sincos_mix,
    "Schwefel (1D)":       schwefel_1d,
}


# ══════════════════════════ Acquisition Functions ══════════════════════════

def acq_ei(mu, sigma, f_best, xi=0.01):
    """Expected Improvement"""
    improve = f_best - mu - xi
    Z = improve / (sigma + 1e-9)
    ei = improve * norm.cdf(Z) + sigma * norm.pdf(Z)
    ei[sigma < 1e-9] = 0.0
    return ei

def acq_lcb(mu, sigma, kappa=2.0):
    """Lower Confidence Bound (for minimisation → we minimise f)"""
    return -(mu - kappa * sigma)

def acq_pi(mu, sigma, f_best, xi=0.01):
    """Probability of Improvement"""
    Z = (f_best - mu - xi) / (sigma + 1e-9)
    pi = norm.cdf(Z)
    pi[sigma < 1e-9] = 0.0
    return pi

def acq_thompson(gp, X_grid):
    """Thompson Sampling – draw a posterior sample"""
    sample = gp.sample_y(X_grid.reshape(-1, 1), n_samples=1, random_state=None).ravel()
    return -sample   # negate so argmax finds minimum of sample


ACQ_FUNCTIONS = {
    "EI  – Expected Improvement":       "ei",
    "LCB – Lower Confidence Bound":     "lcb",
    "PI  – Probability of Improvement": "pi",
    "Thompson Sampling":                "thompson",
}

MINIMIZERS = {
    "Grid search (dense)":     "grid",
    "Random search":           "random",
    "L-BFGS-B (gradient)":    "lbfgsb",
    "Nelder-Mead (simplex)":   "nelder",
    "Differential Evolution":  "de",
}

KERNELS = {
    "Matern 5/2":   Matern(nu=2.5),
    "Matern 3/2":   Matern(nu=1.5),
    "RBF":          RBF(),
}


# ══════════════════════════ Bayesian Optimiser ═════════════════════════════

class BayesianOptimizer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.X_obs = np.array([]).reshape(-1, 1)
        self.Y_obs = np.array([])
        self.gp = None
        self.best_y = np.inf
        self.best_x = None
        self.history_best = []
        self.history_regret = []
        self.history_x = []
        self.iteration = 0

    def fit_gp(self, kernel_name, noise):
        kernel = C(1.0) * KERNELS[kernel_name]
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=noise**2 + 1e-6,
            n_restarts_optimizer=3,
            normalize_y=True,
        )
        self.gp.fit(self.X_obs, self.Y_obs)

    def predict(self, X_grid):
        if self.gp is None:
            mu = np.zeros(len(X_grid))
            sigma = np.ones(len(X_grid))
        else:
            mu, sigma = self.gp.predict(X_grid.reshape(-1, 1), return_std=True)
        return mu, sigma

    def compute_acq(self, X_grid, acq_name, kappa=2.0, xi=0.01):
        mu, sigma = self.predict(X_grid)
        f_best = self.best_y if self.best_y < np.inf else np.max(self.Y_obs) if len(self.Y_obs) else 0.0

        if acq_name == "ei":
            return acq_ei(mu, sigma, f_best, xi)
        elif acq_name == "lcb":
            return acq_lcb(mu, sigma, kappa)
        elif acq_name == "pi":
            return acq_pi(mu, sigma, f_best, xi)
        elif acq_name == "thompson":
            return acq_thompson(self.gp, X_grid)
        return np.zeros_like(X_grid)

    def next_query(self, X_grid, acq_name, minimizer_name, kappa=2.0, xi=0.01):
        """Find the next point to evaluate using chosen minimizer."""

        def neg_acq(x_arr):
            x = np.clip(x_arr[0], 0.0, 1.0)
            mu, sigma = self.predict(np.array([[x]]))
            mu, sigma = mu[0], sigma[0]
            f_best = self.best_y if self.best_y < np.inf else 0.0
            if acq_name == "ei":
                val = acq_ei(np.array([mu]), np.array([sigma]), f_best, xi)[0]
            elif acq_name == "lcb":
                val = acq_lcb(np.array([mu]), np.array([sigma]), kappa)[0]
            elif acq_name == "pi":
                val = acq_pi(np.array([mu]), np.array([sigma]), f_best, xi)[0]
            else:
                val = 0.0
            return -val

        if minimizer_name == "grid":
            acq_vals = self.compute_acq(X_grid, acq_name, kappa, xi)
            return X_grid[np.argmax(acq_vals)]

        elif minimizer_name == "random":
            X_rand = np.random.uniform(0, 1, 200)
            acq_vals = self.compute_acq(X_rand, acq_name, kappa, xi)
            return X_rand[np.argmax(acq_vals)]

        elif minimizer_name == "thompson":
            acq_vals = self.compute_acq(X_grid, acq_name, kappa, xi)
            return X_grid[np.argmax(acq_vals)]

        elif minimizer_name == "lbfgsb":
            best_val, best_x = np.inf, 0.5
            for x0 in np.linspace(0.05, 0.95, 8):
                res = minimize(neg_acq, [x0], method="L-BFGS-B",
                               bounds=[(0.0, 1.0)],
                               options={"maxiter": 100})
                if res.fun < best_val:
                    best_val, best_x = res.fun, np.clip(res.x[0], 0.0, 1.0)
            return best_x

        elif minimizer_name == "nelder":
            best_val, best_x = np.inf, 0.5
            for x0 in np.linspace(0.1, 0.9, 6):
                res = minimize(neg_acq, [x0], method="Nelder-Mead",
                               options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 200})
                x_clamp = np.clip(res.x[0], 0.0, 1.0)
                v = neg_acq([x_clamp])
                if v < best_val:
                    best_val, best_x = v, x_clamp
            return best_x

        elif minimizer_name == "de":
            from scipy.optimize import differential_evolution
            res = differential_evolution(neg_acq, bounds=[(0.0, 1.0)],
                                         maxiter=50, tol=1e-4,
                                         seed=None, popsize=10)
            return np.clip(res.x[0], 0.0, 1.0)

        # fallback
        acq_vals = self.compute_acq(X_grid, acq_name, kappa, xi)
        return X_grid[np.argmax(acq_vals)]

    def step(self, obj_fn, acq_name, minimizer_name, kernel_name, noise,
             X_grid, kappa=2.0, xi=0.01):
        """Run one BO iteration. Returns (x_next, y_next)."""
        # Fit GP if we have enough points
        if len(self.X_obs) >= 2:
            try:
                self.fit_gp(kernel_name, noise)
            except Exception:
                pass

        # Choose next point
        if len(self.X_obs) < 2:
            x_next = np.random.uniform(0.05, 0.95)
        else:
            x_next = self.next_query(X_grid, acq_name, minimizer_name, kappa, xi)

        # Evaluate
        y_next = obj_fn(x_next) + noise * np.random.randn()

        # Update observations
        self.X_obs = np.vstack([self.X_obs, [[x_next]]]) if len(self.X_obs) else np.array([[x_next]])
        self.Y_obs = np.append(self.Y_obs, y_next)

        if y_next < self.best_y:
            self.best_y = y_next
            self.best_x = x_next

        self.history_best.append(self.best_y)
        self.history_x.append(x_next)
        self.iteration += 1

        return x_next, y_next


# ══════════════════════════ Main Window ════════════════════════════════════

STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {DARK_BG};
    color: {TEXT_PRI};
    font-family: "Consolas", "SF Mono", "Fira Code", monospace;
    font-size: 12px;
}}
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 6px;
    margin-top: 8px;
    padding-top: 6px;
    font-size: 11px;
    color: {TEXT_SEC};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    color: {TEXT_SEC};
    font-size: 10px;
    letter-spacing: 1px;
    text-transform: uppercase;
}}
QLabel {{ color: {TEXT_PRI}; }}
QComboBox, QDoubleSpinBox, QSpinBox {{
    background: {PANEL_BG};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 4px 8px;
    color: {TEXT_PRI};
    selection-background-color: {ACCENT_BLU};
}}
QComboBox::drop-down {{ border: none; }}
QComboBox QAbstractItemView {{
    background: {PANEL_BG};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT_BLU};
    color: {TEXT_PRI};
}}
QPushButton {{
    background: {PANEL_BG};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 6px 16px;
    color: {TEXT_PRI};
    font-size: 12px;
}}
QPushButton:hover {{ border-color: {ACCENT_BLU}; color: {ACCENT_BLU}; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton#btn_step {{
    background: {ACCENT_BLU};
    border-color: {ACCENT_BLU};
    color: #000;
    font-weight: bold;
}}
QPushButton#btn_step:hover {{ background: #6ab8ff; }}
QPushButton#btn_run {{
    background: {ACCENT_GRN};
    border-color: {ACCENT_GRN};
    color: #000;
    font-weight: bold;
}}
QPushButton#btn_run:hover {{ background: #6ee7a0; }}
QPushButton#btn_reset {{
    border-color: {ACCENT_RED};
    color: {ACCENT_RED};
}}
QPushButton#btn_reset:hover {{ background: rgba(248,113,113,0.1); }}
QSlider::groove:horizontal {{
    background: {BORDER};
    height: 4px;
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {ACCENT_BLU};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QTextEdit {{
    background: {PANEL_BG};
    border: 1px solid {BORDER};
    border-radius: 4px;
    color: {TEXT_SEC};
    font-family: "Consolas", "SF Mono", monospace;
    font-size: 11px;
    padding: 4px;
}}
QSplitter::handle {{ background: {BORDER}; }}
QStatusBar {{ color: {TEXT_SEC}; font-size: 11px; border-top: 1px solid {BORDER}; }}
"""


class MetricCard(QFrame):
    def __init__(self, label, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QFrame {{ background: {PANEL_BG}; border: 1px solid {BORDER};
                      border-radius: 6px; padding: 4px; }}
        """)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(2)
        self._lbl = QLabel(label.upper())
        self._lbl.setStyleSheet(f"color: {TEXT_SEC}; font-size: 10px; letter-spacing: 1px;")
        self._val = QLabel("—")
        self._val.setStyleSheet(f"color: {TEXT_PRI}; font-size: 18px; font-weight: bold;")
        lay.addWidget(self._lbl)
        lay.addWidget(self._val)

    def set_value(self, v):
        self._val.setText(str(v))

    def set_color(self, hex_color):
        self._val.setStyleSheet(f"color: {hex_color}; font-size: 18px; font-weight: bold;")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bayesian Optimization Explorer")
        self.resize(1400, 880)
        self.setStyleSheet(STYLESHEET)

        self.optimizer = BayesianOptimizer()
        self.X_grid = np.linspace(0, 1, 400)
        self._running = False
        self._run_timer = QTimer(self)
        self._run_timer.timeout.connect(self._auto_step)

        self._build_ui()
        self._reset()

    # ──────────────────────────── UI layout ──────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ── Left sidebar ──
        sidebar = QWidget()
        sidebar.setFixedWidth(260)
        slayout = QVBoxLayout(sidebar)
        slayout.setContentsMargins(0, 0, 0, 0)
        slayout.setSpacing(8)

        # Function
        fg = QGroupBox("OBJECTIVE FUNCTION")
        fl = QVBoxLayout(fg)
        self.cb_fn = QComboBox()
        self.cb_fn.addItems(list(BENCHMARK_FUNCTIONS.keys()))
        self.cb_fn.currentTextChanged.connect(self._reset)
        fl.addWidget(self.cb_fn)
        slayout.addWidget(fg)

        # Kernel
        kg = QGroupBox("GP KERNEL")
        kl = QVBoxLayout(kg)
        self.cb_kernel = QComboBox()
        self.cb_kernel.addItems(list(KERNELS.keys()))
        kl.addWidget(self.cb_kernel)
        slayout.addWidget(kg)

        # Acquisition
        ag = QGroupBox("ACQUISITION FUNCTION")
        al = QVBoxLayout(ag)
        self.cb_acq = QComboBox()
        self.cb_acq.addItems(list(ACQ_FUNCTIONS.keys()))
        al.addWidget(self.cb_acq)

        al.addWidget(QLabel("κ (kappa) for LCB:"))
        self.spin_kappa = QDoubleSpinBox()
        self.spin_kappa.setRange(0.1, 10.0)
        self.spin_kappa.setValue(2.0)
        self.spin_kappa.setSingleStep(0.1)
        al.addWidget(self.spin_kappa)

        al.addWidget(QLabel("ξ (xi) for EI / PI:"))
        self.spin_xi = QDoubleSpinBox()
        self.spin_xi.setRange(0.0, 1.0)
        self.spin_xi.setValue(0.01)
        self.spin_xi.setSingleStep(0.01)
        al.addWidget(self.spin_xi)
        slayout.addWidget(ag)

        # Minimizer
        mg = QGroupBox("ACQ MINIMIZER")
        ml = QVBoxLayout(mg)
        self.cb_min = QComboBox()
        self.cb_min.addItems(list(MINIMIZERS.keys()))
        ml.addWidget(self.cb_min)
        slayout.addWidget(mg)

        # Noise
        ng = QGroupBox("OBSERVATION NOISE  σ")
        nl = QVBoxLayout(ng)
        self.spin_noise = QDoubleSpinBox()
        self.spin_noise.setRange(0.0, 2.0)
        self.spin_noise.setValue(0.05)
        self.spin_noise.setSingleStep(0.01)
        nl.addWidget(self.spin_noise)
        slayout.addWidget(ng)

        # Run controls
        cg = QGroupBox("CONTROL")
        cl = QVBoxLayout(cg)

        self.btn_step = QPushButton("▶  Step  (1 iter)")
        self.btn_step.setObjectName("btn_step")
        self.btn_step.clicked.connect(self._step)
        cl.addWidget(self.btn_step)

        rl = QHBoxLayout()
        self.btn_run = QPushButton("⏩  Run")
        self.btn_run.setObjectName("btn_run")
        self.btn_run.setCheckable(True)
        self.btn_run.clicked.connect(self._toggle_run)
        rl.addWidget(self.btn_run)

        self.spin_speed = QSpinBox()
        self.spin_speed.setRange(50, 2000)
        self.spin_speed.setValue(400)
        self.spin_speed.setSuffix(" ms")
        self.spin_speed.setToolTip("Delay between auto-steps")
        rl.addWidget(self.spin_speed)
        cl.addLayout(rl)

        self.btn_reset = QPushButton("↺  Reset")
        self.btn_reset.setObjectName("btn_reset")
        self.btn_reset.clicked.connect(self._reset)
        cl.addWidget(self.btn_reset)
        slayout.addWidget(cg)

        # Info / log
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(180)
        slayout.addWidget(self.log)
        slayout.addStretch()
        root.addWidget(sidebar)

        # ── Right content ──
        right = QWidget()
        rlayout = QVBoxLayout(right)
        rlayout.setContentsMargins(0, 0, 0, 0)
        rlayout.setSpacing(8)

        # Metric cards
        mrow = QHBoxLayout()
        self.mc_iter    = MetricCard("Iteration")
        self.mc_best    = MetricCard("Best f(x)")
        self.mc_at_x    = MetricCard("At x =")
        self.mc_truemin = MetricCard("True min")
        self.mc_regret  = MetricCard("Simple regret")
        for c in [self.mc_iter, self.mc_best, self.mc_at_x, self.mc_truemin, self.mc_regret]:
            mrow.addWidget(c)
        self.mc_best.set_color(ACCENT_GRN)
        self.mc_regret.set_color(ACCENT_ORA)
        rlayout.addLayout(mrow)

        # Plots
        splitter_v = QSplitter(Qt.Vertical)

        # Top row: surrogate + acquisition
        top_widget = QWidget()
        top_layout = QHBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(6)

        self.plot_surr = pg.PlotWidget(title="Surrogate Model (GP)")
        self.plot_acq  = pg.PlotWidget(title="Acquisition Function")
        for p in [self.plot_surr, self.plot_acq]:
            p.showGrid(x=True, y=True, alpha=0.15)
            p.getPlotItem().getAxis("bottom").setStyle(tickFont=QFont("Consolas", 9))
            p.getPlotItem().getAxis("left").setStyle(tickFont=QFont("Consolas", 9))
        top_layout.addWidget(self.plot_surr, 3)
        top_layout.addWidget(self.plot_acq, 2)
        splitter_v.addWidget(top_widget)

        # Bottom row: convergence + regret
        bot_widget = QWidget()
        bot_layout = QHBoxLayout(bot_widget)
        bot_layout.setContentsMargins(0, 0, 0, 0)
        bot_layout.setSpacing(6)

        self.plot_conv   = pg.PlotWidget(title="Convergence — Best f(x) vs Iteration")
        self.plot_regret = pg.PlotWidget(title="Sampled x positions over iterations")
        for p in [self.plot_conv, self.plot_regret]:
            p.showGrid(x=True, y=True, alpha=0.15)
        bot_layout.addWidget(self.plot_conv)
        bot_layout.addWidget(self.plot_regret)
        splitter_v.addWidget(bot_widget)

        splitter_v.setSizes([500, 280])
        rlayout.addWidget(splitter_v)
        root.addWidget(right)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready — press Step or Run to begin.")

        # ── Plot items ──
        self._build_plot_items()

    def _build_plot_items(self):
        # Surrogate
        self.curve_true  = self.plot_surr.plot(pen=pg.mkPen(ACCENT_BLU, width=1.5), name="True f(x)")
        self.curve_gp    = self.plot_surr.plot(pen=pg.mkPen(ACCENT_ORA, width=2, style=Qt.DashLine), name="GP mean")
        fill_brush = pg.mkBrush(color=QColor(ACCENT_ORA).darker(400))
        fill_brush.setColor(QColor(255, 140, 66, 35))
        self.curve_gp_hi = self.plot_surr.plot(pen=pg.mkPen(None))
        self.curve_gp_lo = self.plot_surr.plot(pen=pg.mkPen(None))
        self.fill_gp     = pg.FillBetweenItem(self.curve_gp_hi, self.curve_gp_lo,
                                               brush=pg.mkBrush(255, 140, 66, 30))
        self.plot_surr.addItem(self.fill_gp)

        self.scatter_obs  = pg.ScatterPlotItem(size=9, pen=pg.mkPen(None),
                                                brush=pg.mkBrush(TEXT_PRI))
        self.scatter_next = pg.ScatterPlotItem(size=13, pen=pg.mkPen(ACCENT_RED, width=2),
                                                brush=pg.mkBrush(ACCENT_RED), symbol='x')
        self.scatter_best = pg.ScatterPlotItem(size=11, pen=pg.mkPen(ACCENT_GRN, width=2),
                                                brush=pg.mkBrush(ACCENT_GRN), symbol='star')
        self.plot_surr.addItem(self.scatter_obs)
        self.plot_surr.addItem(self.scatter_next)
        self.plot_surr.addItem(self.scatter_best)

        legend_s = pg.LegendItem(offset=(10, 10))
        legend_s.setParentItem(self.plot_surr.getPlotItem())
        legend_s.addItem(self.curve_true, "True f(x)")
        legend_s.addItem(self.curve_gp, "GP mean ± 2σ")
        legend_s.addItem(self.scatter_obs, "Observations")
        legend_s.addItem(self.scatter_next, "Next query")
        legend_s.addItem(self.scatter_best, "Best found")

        # Acquisition
        self.curve_acq      = self.plot_acq.plot(pen=pg.mkPen(ACCENT_PUR, width=2))
        fill_acq = pg.FillBetweenItem(
            self.curve_acq,
            self.plot_acq.plot(pen=pg.mkPen(None)),
            brush=pg.mkBrush(167, 139, 250, 25)
        )
        self.plot_acq.addItem(fill_acq)
        self.scatter_acq_max = pg.ScatterPlotItem(size=13, pen=pg.mkPen(ACCENT_RED, width=2),
                                                   brush=pg.mkBrush(ACCENT_RED), symbol='x')
        self.plot_acq.addItem(self.scatter_acq_max)

        # Convergence
        self.curve_conv = self.plot_conv.plot(pen=pg.mkPen(ACCENT_GRN, width=2),
                                               symbol='o', symbolSize=5,
                                               symbolBrush=pg.mkBrush(ACCENT_GRN),
                                               symbolPen=pg.mkPen(None))
        self.plot_conv.getPlotItem().getAxis("bottom").setLabel("Iteration")
        self.plot_conv.getPlotItem().getAxis("left").setLabel("Best f(x)")

        # Sampled x scatter
        self.scatter_xhist = pg.ScatterPlotItem(size=7, pen=pg.mkPen(None),
                                                  brush=pg.mkBrush(ACCENT_TEA + "aa"))
        self.plot_regret.addItem(self.scatter_xhist)
        self.plot_regret.getPlotItem().getAxis("bottom").setLabel("Iteration")
        self.plot_regret.getPlotItem().getAxis("left").setLabel("x queried")
        self.plot_regret.setYRange(0, 1)

    # ──────────────────────────── State ──────────────────────────────────

    def _reset(self):
        self._running = False
        self._run_timer.stop()
        self.btn_run.setChecked(False)
        self.btn_run.setText("⏩  Run")

        self.optimizer.reset()
        fn_name  = self.cb_fn.currentText()
        obj_fn   = BENCHMARK_FUNCTIONS[fn_name]
        self._obj_fn = obj_fn
        self._true_vals = obj_fn(self.X_grid)
        self._true_min  = float(np.min(self._true_vals))
        self._true_min_x = float(self.X_grid[np.argmin(self._true_vals)])

        # Seed two initial observations
        for x0 in [0.15, 0.85]:
            noise = self.spin_noise.value()
            y0 = obj_fn(x0) + noise * np.random.randn()
            self.optimizer.X_obs = np.vstack([self.optimizer.X_obs, [[x0]]]) if len(self.optimizer.X_obs) else np.array([[x0]])
            self.optimizer.Y_obs = np.append(self.optimizer.Y_obs, y0)
            if y0 < self.optimizer.best_y:
                self.optimizer.best_y = y0
                self.optimizer.best_x = x0

        self.log.clear()
        self._log(f"Reset — {fn_name}")
        self._log(f"True minimum: {self._true_min:.4f} at x={self._true_min_x:.4f}")
        self._log("Seeded 2 initial observations.")
        self._update_plots()
        self._update_metrics()
        self.statusBar().showMessage("Ready. Press Step or Run.")

    def _step(self):
        acq_key = self.cb_acq.currentText()
        acq_name = ACQ_FUNCTIONS[acq_key]
        min_key  = self.cb_min.currentText()
        min_name = MINIMIZERS[min_key]
        kernel   = self.cb_kernel.currentText()
        noise    = self.spin_noise.value()
        kappa    = self.spin_kappa.value()
        xi       = self.spin_xi.value()

        try:
            x_next, y_next = self.optimizer.step(
                self._obj_fn, acq_name, min_name, kernel, noise,
                self.X_grid, kappa, xi
            )
        except Exception as e:
            self._log(f"[ERROR] {e}")
            return

        regret = max(0.0, self.optimizer.best_y - self._true_min)
        self._log(
            f"[{self.optimizer.iteration:03d}]  x={x_next:.4f}  "
            f"f={y_next:.4f}  best={self.optimizer.best_y:.4f}  "
            f"regret={regret:.4f}"
        )
        self._update_plots(x_next)
        self._update_metrics()
        self.statusBar().showMessage(
            f"Iter {self.optimizer.iteration} — "
            f"acq: {acq_key.split('–')[0].strip()}  "
            f"minimizer: {min_key.split('(')[0].strip()}  "
            f"kernel: {kernel}"
        )

    def _toggle_run(self, checked):
        if checked:
            self.btn_run.setText("⏸  Pause")
            self._run_timer.setInterval(self.spin_speed.value())
            self._run_timer.start()
        else:
            self.btn_run.setText("⏩  Run")
            self._run_timer.stop()

    def _auto_step(self):
        self._run_timer.setInterval(self.spin_speed.value())
        self._step()

    # ──────────────────────────── Plots ──────────────────────────────────

    def _update_plots(self, x_next=None):
        X = self.X_grid

        # True function
        self.curve_true.setData(X, self._true_vals)

        # GP prediction
        if len(self.optimizer.X_obs) >= 2 and self.optimizer.gp is not None:
            mu, sigma = self.optimizer.predict(X)
            self.curve_gp.setData(X, mu)
            self.curve_gp_hi.setData(X, mu + 2*sigma)
            self.curve_gp_lo.setData(X, mu - 2*sigma)
            self.fill_gp.setCurves(self.curve_gp_hi, self.curve_gp_lo)

            # Acquisition
            acq_key  = self.cb_acq.currentText()
            acq_name = ACQ_FUNCTIONS[acq_key]
            kappa    = self.spin_kappa.value()
            xi       = self.spin_xi.value()
            acq_vals = self.optimizer.compute_acq(X, acq_name, kappa, xi)
            self.curve_acq.setData(X, acq_vals)
            if x_next is not None:
                acq_at_x = float(self.optimizer.compute_acq(np.array([x_next]), acq_name, kappa, xi)[0])
                self.scatter_acq_max.setData([x_next], [acq_at_x])
        else:
            self.curve_gp.setData([], [])
            self.curve_gp_hi.setData([], [])
            self.curve_gp_lo.setData([], [])
            self.curve_acq.setData([], [])
            self.scatter_acq_max.setData([], [])

        # Observations
        Xo = self.optimizer.X_obs.ravel()
        Yo = self.optimizer.Y_obs
        self.scatter_obs.setData(Xo.tolist(), Yo.tolist())

        # Next query marker
        if x_next is not None:
            y_pred, _ = self.optimizer.predict(np.array([[x_next]]))
            self.scatter_next.setData([x_next], [float(y_pred[0])])
        else:
            self.scatter_next.setData([], [])

        # Best found
        if self.optimizer.best_x is not None:
            bx = self.optimizer.best_x
            by_pred, _ = self.optimizer.predict(np.array([[bx]]))
            self.scatter_best.setData([bx], [float(by_pred[0])])

        # Convergence
        iters = list(range(1, len(self.optimizer.history_best)+1))
        self.curve_conv.setData(iters, self.optimizer.history_best)

        # x-history scatter
        hx = self.optimizer.history_x
        if hx:
            self.scatter_xhist.setData(
                list(range(1, len(hx)+1)),
                hx
            )

    def _update_metrics(self):
        self.mc_iter.set_value(self.optimizer.iteration)
        if self.optimizer.best_y < np.inf:
            self.mc_best.set_value(f"{self.optimizer.best_y:.4f}")
            self.mc_at_x.set_value(f"{self.optimizer.best_x:.4f}" if self.optimizer.best_x is not None else "—")
            regret = max(0.0, self.optimizer.best_y - self._true_min)
            self.mc_regret.set_value(f"{regret:.4f}")
        else:
            self.mc_best.set_value("—")
            self.mc_at_x.set_value("—")
            self.mc_regret.set_value("—")
        self.mc_truemin.set_value(f"{self._true_min:.4f}")

    def _log(self, msg):
        self.log.append(msg)
        sb = self.log.verticalScrollBar()
        sb.setValue(sb.maximum())


# ══════════════════════════════ Entry Point ════════════════════════════════

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
