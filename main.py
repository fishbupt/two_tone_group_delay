"""PyQt6 desktop application for the two-tone simulator."""

import sys
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QFontDatabase
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter, QTabWidget,
    QTableView, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from simulator import (
    Config, GHZ, MHZ, MIN_WAVE, NS, SweepCancelled, WAVES, export_csv,
    load_config, run_calibration, run_sweep, save_config,
)


BLUE, ORANGE, GREEN, PURPLE = "#2563eb", "#d97706", "#0f766e", "#7c3aed"
STYLE = """
QWidget { color: #24344a; }
QMainWindow, QScrollArea, QWidget#formContent { background: #f3f6fa; }
QTabWidget::pane { background: #f3f6fa; border: 1px solid #dce3ec; }
QTabBar::tab { background: #eaf0f7; color: #475569; padding: 9px 23px; min-height: 19px; }
QTabBar::tab:selected { background: #ffffff; color: #1d4ed8; border-bottom: 2px solid #2563eb; }
QGroupBox { background: white; border: 1px solid #dce3ec; border-radius: 6px; margin-top: 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {
    background: white; border: 1px solid #cbd5e1; border-radius: 4px; padding: 3px 7px; min-height: 22px;
}
QPushButton:hover { border-color: #2563eb; background: #eff6ff; }
QPushButton#primary { color: white; background: #2563eb; border-color: #2563eb; font-weight: 600; }
QPushButton#primary:hover { background: #1d4ed8; }
QPushButton:disabled, QPushButton#primary:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    color: #94a3b8; background: #f3f6fa; border-color: #dce3ec;
}
QLabel#secondary { color: #526783; }
QLabel#stale { color: #92400e; background: #fff7e6; border-radius: 4px; padding: 5px; }
QLabel#title { font-size: 19px; font-weight: 700; }
QTableView { background: #ffffff; alternate-background-color: #f6f8fc; gridline-color: #e7ecf3; }
QHeaderView::section { background: #eaf0f7; border: 0; border-right: 1px solid #dce3ec; padding: 5px; }
QStatusBar { background: #eef3f9; }
"""


def number(key, label, low, high, decimals=3, tooltip=""):
    return key, label, (low, high, decimals), tooltip


def toggle(key, label, tooltip=""):
    return key, label, None, tooltip


def choices(key, label, items):
    return key, label, items, ""


CONFIG_GROUPS = [
    ("激励与采集", [
        number("rf_start_ghz", "RF 中心起始频率 (GHz)", 0.001, 300, 6),
        number("rf_stop_ghz", "RF 中心终止频率 (GHz)", 0.001, 300, 6),
        number("points", "扫频点数", 2, 2001, 0),
        number("lo_ghz", "标称 LO (GHz)", 0.001, 300, 6),
        number("aperture_mhz", "双音间隔 (MHz)", 0.001, 100, 4),
        number("lower_db", "Lower 电平 (dB re 1)", -100, 40),
        number("upper_relative_db", "Upper 相对 Lower (dB)", -80, 80),
        choices("acquisition", "采集方式", {
            "sync": "RF / IF 同步采集",
            "sequential": "顺序采集 · 连续发射",
            "retrigger": "顺序采集 · 重触发",
        }),
        number("repeat_gap_us", "RF / IF 窗口中心间隔 (µs)", 0, 100_000),
    ]),
    ("双音源相位误差", [
        number("source_drift_hz", "Upper 相对相位漂移速率 (Hz)", -5e6, 5e6, 4,
               "漂移速率为 1 Hz 时，相对相位每秒变化 360°。"),
        number("common_step_deg", "重触发共同相位跳变 (°)", -360, 360, 5),
        number("upper_step_deg", "重触发 Upper 附加相位跳变 (°)", -360, 360, 5),
        number("upper_step_rms_deg", "重触发随机相位误差 RMS (°)", 0, 360, 5),
        number("trigger_shift_ps", "共同发射时间偏移 (ps)", -1e6, 1e6),
        number("trigger_jitter_ps", "共同发射时间抖动 RMS (ps)", 0, 1e6),
    ]),
    ("MUT 与内嵌 LO", [
        number("pre_delay_ns", "混频前时延 (ns)", 0, 500_000),
        number("post_delay_ns", "混频后时延 (ns)", 0, 500_000),
        toggle("if_filter_on", "混频后 IF 滤波器"),
        number("if_filter_center_mhz", "IF 滤波器／纹波参考频率 (MHz)", 0.001, 300_000, 5),
        number("if_filter_bw_mhz", "IF 滤波器双边 3 dB 带宽 (MHz)", 0.001, 100_000, 5),
        number("if_filter_order", "IF 滤波器阶数", 1, 8, 0),
        number("ripple_ns", "附加 IF 群时延纹波幅度 (ns)", 0, 1_000, 5),
        number("ripple_period_mhz", "时延纹波周期 (MHz)", 0.001, 100_000, 5),
        number("lo_error_hz", "LO 固定频偏 (Hz)", -5e6, 5e6, 3),
        number("lo_drift_hz_per_s", "LO 线性漂移速率 (Hz/s)", -1e7, 1e7, 3),
        number("lo_jitter_deg", "LO 相位抖动 RMS (°)", 0, 180, 5),
        number("lo_noise_low_hz", "相噪频偏下限 (Hz)", 0, 5e6, 3),
        number("lo_noise_high_hz", "相噪频偏上限 (Hz)", 0.001, 10e6, 3),
    ]),
    ("接收机", [
        number("ifbw_hz", "接收双边 3 dB 带宽 IFBW (Hz)", 10, 5e6, 2),
        number("if_upper_bw_percent", "IF Upper 带宽 (% × IFBW)", 1, 1000, 2),
        number("if_upper_skew_ns", "IF Upper 采集窗口偏移 (ns)", -500_000, 500_000),
        toggle("noise_on", "RF / IF 接收白噪声"),
        number("noise_density_db_hz", "复基带噪声密度 (dB re 1/Hz)", -220, -20, 2),
        toggle("track_lo", "Track LO"),
        number("track_interval_us", "LO 跟踪更新周期 (µs)", 0, 100_000, 3, "0 表示每个测量点即时跟踪。"),
        number("track_bias_hz", "LO 跟踪估计偏差 (Hz)", -5e6, 5e6, 3),
        number("seed", "随机种子", 0, 2**31 - 1, 0),
    ]),
    ("Mixer Delay 与测试链路", [
        toggle("apply_calibration", "扫频应用 Mixer Delay 校准", "配置不匹配时，运行扫频会先执行校准。"),
        choices("calibration_mode", "校准参考", {"absolute": "绝对时延", "relative": "相对时延 · 标准件定义为 0 ns"}),
        number("cal_mixer_true_ns", "校准混频器真实时延 (ns)", 0, 500_000),
        number("cal_mixer_entered_ns", "录入的校准混频器时延 (ns)", -500_000, 500_000),
        toggle("cal_replay_source", "校准时复现源相位扰动"),
        toggle("cal_include_noise", "校准时加入接收噪声"),
        number("rf_chain_ns", "RF 测试链路时延 (ns)", 0, 500_000),
        number("if_chain_ns", "IF 测试链路时延 (ns)", 0, 500_000),
        number("chain_change_ps", "MUT 测量时的 IF 链路时延变化 (ps)", -1e7, 1e7),
    ]),
    ("端口反射", [
        toggle("reflections_on", "启用简化端口反射"),
        number("vna_source_rl_db", "VNA 源端回波损耗 (dB)", 1, 150, 2),
        number("vna_load_rl_db", "VNA 负载端回波损耗 (dB)", 1, 150, 2),
        number("dut_input_rl_db", "MUT RF 端回波损耗 (dB)", 1, 150, 2),
        number("dut_output_rl_db", "MUT IF 端回波损耗 (dB)", 1, 150, 2),
        number("cal_input_rl_db", "校准混频器 RF 端回波损耗 (dB)", 1, 150, 2),
        number("cal_output_rl_db", "校准混频器 IF 端回波损耗 (dB)", 1, 150, 2),
        number("rf_echo_ns", "RF 反射往返时延 (ns)", 0, 500_000),
        number("if_echo_ns", "IF 反射往返时延 (ns)", 0, 500_000),
    ]),
]


def button(text, callback, primary=False):
    widget = QPushButton(text)
    if primary:
        widget.setObjectName("primary")
    widget.clicked.connect(callback)
    return widget


def text_label(text, style=""):
    label = QLabel(text)
    label.setObjectName(style)
    return label


class SweepThread(QThread):
    update = pyqtSignal(str, int, int)
    completed = pyqtSignal(object, object)
    failure = pyqtSignal(str, str)
    cancelled = pyqtSignal()

    def __init__(self, config, calibration, calibration_only, parent):
        super().__init__(parent)
        self.config = config
        self.calibration = calibration
        self.calibration_only = calibration_only

    def run(self):
        cfg = self.config
        try:
            calibration = self.calibration
            if self.calibration_only or (cfg.apply_calibration and
                                         (calibration is None or not calibration.matches(cfg))):
                calibration = run_calibration(cfg, lambda n, total: self.update.emit("Mixer Delay 校准", n, total),
                                              self.isInterruptionRequested)
            if self.calibration_only:
                self.completed.emit(calibration, None)
                return
            result = run_sweep(cfg, calibration, lambda n, total: self.update.emit("单次扫频", n, total),
                               self.isInterruptionRequested)
            self.completed.emit(calibration, result)
        except SweepCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failure.emit(str(exc), traceback.format_exc())


class ResultTable(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.headers = ()
        self.rows = np.empty((0, 0))

    def set_result(self, result):
        self.beginResetModel()
        self.headers = ("RF 中心 GHz", "实际 IF GHz", "Group Delay ns", "Conversion Phase °",
                        "Delay Derivation ns/GHz",
                        *(f"{name} {component}" for name in WAVES for component in ("I", "Q")))
        waves = result.capture.waves
        raw = [component for wave in waves.T for component in (wave.real, wave.imag)]
        self.rows = np.column_stack((result.capture.rf_hz / GHZ, result.capture.actual_if_hz / GHZ,
                                     result.delay_s / NS, result.phase_deg,
                                     result.delay_derivative * GHZ / NS, *raw))
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self.rows.shape[0]

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self.rows.shape[1]

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role == Qt.ItemDataRole.DisplayRole:
            value = self.rows[index.row(), index.column()]
            return f"{value:.9g}" if np.isfinite(value) else "—"
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            return self.headers[section] if orientation == Qt.Orientation.Horizontal else section + 1
        return None


class ResultView(QWidget):
    def __init__(self, export_callback, parent=None):
        super().__init__(parent)
        self.result = None
        self.axis_limits = {}
        self.axes_key = None
        self.axes = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(9)

        controls = QHBoxLayout()
        self.view = QComboBox()
        self.view.addItems(["测量曲线总览", "Group Delay", "Conversion Phase", "Conversion Delay Derivation",
                            "四路接收波量", "双音相位差"])
        self.wave_format = QComboBox()
        self.wave_format.addItems(["幅度 (dB re 1)", "幅度 (线性)", "相位 (°)", "I 分量", "Q 分量"])
        self.wave_format.setEnabled(False)
        self.raw = QCheckBox("原始时延")
        self.truth = QCheckBox("时延真值")
        self.truth.setChecked(True)
        for widget in (self.view, self.wave_format, self.raw, self.truth):
            controls.addWidget(widget)
        controls.addStretch(1)
        self.auto = button("自动量程", self.autoscale)
        self.export = button("导出结果 CSV", export_callback)
        self.export.setEnabled(False)
        controls.addWidget(self.auto)
        controls.addWidget(self.export)
        layout.addLayout(controls)

        self.summary = text_label("运行一次扫频后查看曲线和逐点数据。", "secondary")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        split = QSplitter(Qt.Orientation.Vertical)
        split.setChildrenCollapsible(False)
        plot = QWidget()
        plot_layout = QVBoxLayout(plot)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(0)
        self.figure = Figure(figsize=(9, 5), facecolor="white", layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, plot, coordinates=True)
        plot_layout.addWidget(self.toolbar)
        plot_layout.addWidget(self.canvas, 1)
        split.addWidget(plot)
        self.table_model = ResultTable(self)
        self.table = QTableView()
        self.table.setModel(self.table_model)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(118)
        self.table.horizontalHeader().setDefaultSectionSize(148)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        split.addWidget(self.table)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        split.setSizes([530, 155])
        layout.addWidget(split, 1)
        self.view.currentIndexChanged.connect(self.redraw)
        self.wave_format.currentIndexChanged.connect(self.redraw)
        self.raw.toggled.connect(self.redraw)
        self.truth.toggled.connect(self.redraw)
        self.redraw()

    def set_result(self, result):
        self.result = result
        self.axis_limits.clear()
        self.axes_key = None
        self.table_model.set_result(result)
        self.table.setColumnWidth(4, 205)
        self.export.setEnabled(True)
        self.set_stale(False)
        self.redraw()

    def set_stale(self, stale):
        if self.result is None:
            return
        r = self.result
        info = (f"{r.capture.rf_hz.size} 点 · Δf {r.config.aperture_mhz:g} MHz · "
                + ("已应用 Mixer Delay" if r.applied_calibration else "原始测量"))
        outside = int(r.if_outside_band.sum())
        if outside:
            info += f" · {outside} 点超出接收标称 3 dB 带宽"
        alias = int(np.count_nonzero(np.abs(r.aperture_truth_s) * r.config.aperture_mhz * MHZ >= 0.5))
        if alias:
            info += f" · {alias} 点的参考时延达到相位包裹边界"
        self.summary.setText(("配置已更改 · 当前显示上一次扫频 · " if stale else "") + info)
        self.summary.setObjectName("stale" if stale else "secondary")
        self.summary.style().unpolish(self.summary)
        self.summary.style().polish(self.summary)

    def autoscale(self):
        self.axis_limits.pop(self.axes_key, None)
        self.axes_key = None
        self.redraw()

    def redraw(self, *_):
        mode = self.view.currentIndex()
        self.wave_format.setEnabled(mode == 4)
        self.raw.setEnabled(mode in (0, 1))
        self.truth.setEnabled(mode in (0, 1))
        if self.axes_key is not None:
            self.axis_limits[self.axes_key] = [(ax.get_xlim(), ax.get_ylim()) for ax in self.axes]
        key = (mode, self.wave_format.currentIndex() if mode == 4 else 0)
        self.figure.clear()
        self.axes_key = key
        self.axes = []
        if self.result is None:
            self.canvas.draw_idle()
            return

        result = self.result
        nrows = 3 if mode == 0 else 1
        ncols = 2 if mode == 4 else 1
        axes = self.figure.subplots(nrows if mode != 4 else 2, ncols, squeeze=False,
                                    sharex=(mode == 0)).ravel().tolist()
        self.axes = axes
        minimum_spans = []
        frequency = result.capture.rf_hz / GHZ
        if mode in (0, 1, 2, 3):
            quantities = (
                ("Group Delay", "ns", result.delay_s / NS),
                ("Conversion Phase", "deg", result.phase_deg),
                ("Conversion Delay Derivation", "ns/GHz", result.delay_derivative * GHZ / NS),
            )
            indices = range(3) if mode == 0 else [mode - 1]
            for axis, index in zip(axes, indices):
                name, unit, values = quantities[index]
                minimum_spans.append((0.02, 1.0, 0.002)[index])
                axis.plot(frequency, values, color=BLUE, linewidth=1.5, label="Measured", zorder=3)
                axis.set_ylabel(unit)
                axis.set_title(name, loc="left", fontsize=10)
                if index == 0:
                    if self.raw.isChecked() and result.applied_calibration:
                        axis.plot(frequency, result.raw_delay_s / NS, ":", color=PURPLE, label="Raw")
                    if self.truth.isChecked():
                        axis.plot(frequency, result.aperture_truth_s / NS, "--", color=ORANGE,
                                  linewidth=1.1, label="Aperture truth")
                        axis.plot(frequency, result.center_truth_s / NS, ":", color=GREEN,
                                  linewidth=1.05, label="Point truth")
                    axis.legend(loc="best", fontsize=8, ncols=2)
            axes[-1].set_xlabel("RF center (GHz)")
        elif mode == 4:
            fmt = self.wave_format.currentIndex()
            half = result.config.aperture_mhz * MHZ / 2
            extra = result.config.source_drift_hz
            actual_if = result.capture.actual_if_hz
            axes_hz = (result.capture.rf_hz - half, result.capture.rf_hz + half + extra,
                       actual_if - half, actual_if + half + extra)
            for index, (axis, wave, name, tone_frequency) in enumerate(zip(
                    axes, result.capture.waves.T, WAVES, axes_hz)):
                magnitude = np.abs(wave)
                if fmt == 0:
                    values, units = 20 * np.log10(np.maximum(magnitude, MIN_WAVE)), "dB re 1"
                elif fmt == 1:
                    values, units = magnitude, "Relative amplitude"
                elif fmt == 2:
                    values, units = np.where(magnitude > MIN_WAVE, np.angle(wave, deg=True), np.nan), "deg"
                else:
                    values, units = (wave.real, "I") if fmt == 3 else (wave.imag, "Q")
                minimum_spans.append((0.1, 0.01, 1.0, 0.01, 0.01)[fmt])
                axis.plot(tone_frequency / GHZ, values, color=BLUE, linewidth=1.3)
                axis.set_title(name, loc="left", fontsize=10)
                axis.set_xlabel("RF tone (GHz)" if index < 2 else "Actual IF tone (GHz)")
                axis.set_ylabel(units)
        else:
            axis = axes[0]
            minimum_spans.append(1.0)
            axis.plot(frequency, result.rf_phase_deg, color=BLUE, label="RF Upper - Lower")
            axis.plot(frequency, result.if_phase_deg, color=ORANGE, label="IF Upper - Lower")
            axis.plot(frequency, result.differential_deg, color=GREEN,
                      label="Conversion phase increment")
            axis.set_title("Two-tone phase increments", loc="left", fontsize=10)
            axis.set_ylabel("deg")
            axis.set_xlabel("RF center (GHz)")
            axis.legend(loc="best", fontsize=8)
        for axis, span in zip(axes, minimum_spans):
            axis.grid(True, color="#e7ecf3", linewidth=0.8)
            axis.tick_params(labelsize=8, colors="#475569")
            axis.ticklabel_format(useOffset=False, axis="both")
            low, high = axis.get_ylim()
            if high - low < span:
                center = (high + low) / 2
                axis.set_ylim(center - span / 2, center + span / 2)
            for spine in axis.spines.values():
                spine.set_color("#dce3ec")
        for axis, limits in zip(axes, self.axis_limits.get(key, ())):
            axis.set_xlim(*limits[0])
            axis.set_ylim(*limits[1])
        self.toolbar.update()
        self.canvas.draw_idle()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("双音群时延仿真")
        self.resize(1340, 865)
        self.setMinimumSize(890, 650)
        self.controls = {}
        self.thread = None
        self.calibration = None
        self.last_dir = Path.cwd()
        self.close_pending = False
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.tabs.addTab(self.configuration_page(), "仿真配置")
        self.results = ResultView(self.export_result, self)
        self.tabs.addTab(self.results, "测量结果")
        self.progress = QProgressBar()
        self.progress.hide()
        self.progress.setFixedWidth(170)
        self.statusBar().addPermanentWidget(self.progress)
        self.refresh_config()
        self.statusBar().showMessage("配置就绪")

    def configuration_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        actions = QHBoxLayout()
        title = text_label("固定 LO 下变频", "title")
        actions.addWidget(title)
        actions.addStretch(1)
        self.load_button = button("读取配置 JSON", self.read_config)
        self.save_button = button("保存配置 JSON", self.write_config)
        self.cal_button = button("执行 Mixer Delay 校准", lambda: self.start(calibration_only=True))
        self.run_button = button("运行单次扫频", lambda: self.start(calibration_only=False), primary=True)
        self.stop_button = button("停止", self.stop)
        for widget in (self.load_button, self.save_button, self.cal_button, self.run_button, self.stop_button):
            actions.addWidget(widget)
        self.stop_button.setEnabled(False)
        layout.addLayout(actions)
        self.calibration_status = text_label("", "secondary")
        self.calibration_status.setWordWrap(True)
        layout.addWidget(self.calibration_status)

        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setWidgetResizable(True)
        surface = QWidget()
        surface.setObjectName("formContent")
        columns = QGridLayout(surface)
        columns.setContentsMargins(0, 0, 4, 4)
        columns.setSpacing(13)
        defaults = Config()
        for group_indices, column in (([0, 1, 3], 0), ([2, 4, 5], 1)):
            stack = QVBoxLayout()
            stack.setSpacing(9)
            for index in group_indices:
                name, fields = CONFIG_GROUPS[index]
                group = QGroupBox(name)
                form = QFormLayout(group)
                form.setContentsMargins(11, 13, 11, 10)
                form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
                form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
                form.setHorizontalSpacing(12)
                form.setVerticalSpacing(5)
                for key, label, spec, tooltip in fields:
                    editor = self.make_editor(key, getattr(defaults, key), spec, tooltip)
                    form.addRow(label, editor)
                stack.addWidget(group)
            stack.addStretch(1)
            columns.addLayout(stack, 0, column)
            columns.setColumnStretch(column, 1)
        self.scroll.setWidget(surface)
        layout.addWidget(self.scroll, 1)
        return page

    def make_editor(self, key, default, spec, tooltip):
        if spec is None:
            widget = QCheckBox()
            widget.setChecked(default)
            widget.toggled.connect(self.refresh_config)
        elif isinstance(spec, dict):
            widget = QComboBox()
            for option, label in spec.items():
                widget.addItem(label, option)
            widget.setCurrentIndex(widget.findData(default))
            widget.currentIndexChanged.connect(self.refresh_config)
        else:
            lo, hi, decimals = spec
            widget = QSpinBox() if type(default) is int else QDoubleSpinBox()
            if isinstance(widget, QDoubleSpinBox):
                widget.setDecimals(decimals)
            widget.setRange(lo, hi)
            widget.setKeyboardTracking(False)
            widget.setValue(default)
            widget.valueChanged.connect(self.refresh_config)
        widget.setObjectName(key)
        if tooltip:
            widget.setToolTip(tooltip)
        self.controls[key] = widget
        return widget

    def current_config(self):
        values = {}
        for key, editor in self.controls.items():
            if isinstance(editor, QCheckBox):
                values[key] = editor.isChecked()
            elif isinstance(editor, QComboBox):
                values[key] = editor.currentData()
            else:
                values[key] = editor.value()
        return Config(**values)

    def refresh_config(self, *_):
        cfg = self.current_config()
        retrigger = cfg.acquisition == "retrigger"
        conditions = {
            "repeat_gap_us": cfg.acquisition != "sync",
            **{key: retrigger for key in ("common_step_deg", "upper_step_deg", "upper_step_rms_deg",
                                          "trigger_shift_ps", "trigger_jitter_ps")},
            "if_filter_center_mhz": cfg.if_filter_on or cfg.ripple_ns != 0,
            **{key: cfg.if_filter_on for key in ("if_filter_bw_mhz", "if_filter_order")},
            "ripple_period_mhz": cfg.ripple_ns != 0,
            "lo_noise_low_hz": cfg.lo_jitter_deg != 0,
            "lo_noise_high_hz": cfg.lo_jitter_deg != 0,
            "noise_density_db_hz": cfg.noise_on,
            "track_interval_us": cfg.track_lo,
            "track_bias_hz": cfg.track_lo,
            "cal_mixer_entered_ns": cfg.calibration_mode == "absolute",
            **{key: cfg.reflections_on for key in ("vna_source_rl_db", "vna_load_rl_db", "dut_input_rl_db",
              "dut_output_rl_db", "cal_input_rl_db", "cal_output_rl_db", "rf_echo_ns", "if_echo_ns")},
        }
        for key, enabled in conditions.items():
            self.controls[key].setEnabled(enabled)
        matches = self.calibration is not None and self.calibration.matches(cfg)
        if not cfg.apply_calibration:
            message = "当前扫频输出未经 Mixer Delay 校正的结果。"
        elif matches:
            message = "当前设置的 Mixer Delay 校准可用。"
        else:
            message = "运行时先执行 Mixer Delay 校准，也可手动执行校准。"
        self.calibration_status.setText(message)
        if self.results.result is not None:
            self.results.set_stale(cfg != self.results.result.config)

    def apply_config(self, config):
        values = asdict(config)
        for key, editor in self.controls.items():
            value = values[key]
            if isinstance(editor, (QSpinBox, QDoubleSpinBox)) and not editor.minimum() <= value <= editor.maximum():
                raise ValueError(f"参数 {key} 超出此版本界面可配置范围。")
        for key, editor in self.controls.items():
            value = values[key]
            blocked = editor.blockSignals(True)
            if isinstance(editor, QCheckBox):
                editor.setChecked(value)
            elif isinstance(editor, QComboBox):
                editor.setCurrentIndex(editor.findData(value))
            else:
                editor.setValue(value)
            editor.blockSignals(blocked)
        self.refresh_config()

    def select_file(self, title, name, kind, save):
        if save:
            path, _ = QFileDialog.getSaveFileName(self, title, str(self.last_dir / name), kind)
            if path and not Path(path).suffix:
                path += Path(name).suffix
        else:
            path, _ = QFileDialog.getOpenFileName(self, title, str(self.last_dir), kind)
        if path:
            self.last_dir = Path(path).parent
            return Path(path)
        return None

    def read_config(self):
        path = self.select_file("读取仿真配置", "", "JSON (*.json)", False)
        if path:
            try:
                self.apply_config(load_config(path))
                self.statusBar().showMessage(f"已读取 {path.name}")
            except (OSError, ValueError, TypeError) as exc:
                QMessageBox.warning(self, "无法读取配置", str(exc))

    def write_config(self):
        path = self.select_file("保存仿真配置", "two_tone_config.json", "JSON (*.json)", True)
        if path:
            try:
                save_config(path, self.current_config())
                self.statusBar().showMessage(f"已保存 {path.name}")
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "无法保存配置", str(exc))

    def export_result(self):
        path = self.select_file("导出逐点扫频结果", "two_tone_sweep.csv", "CSV (*.csv)", True)
        if path and self.results.result is not None:
            try:
                export_csv(path, self.results.result)
                self.statusBar().showMessage(f"已导出 {path.name}")
            except OSError as exc:
                QMessageBox.warning(self, "无法导出结果", str(exc))

    def set_busy(self, busy):
        for widget in (self.scroll, self.load_button, self.save_button, self.cal_button, self.run_button):
            widget.setEnabled(not busy)
        self.results.export.setEnabled(not busy and self.results.result is not None)
        self.stop_button.setEnabled(busy)
        self.progress.setVisible(busy)

    def start(self, calibration_only):
        if self.thread:
            return
        try:
            cfg = self.current_config()
            cfg.validate()
        except ValueError as exc:
            QMessageBox.warning(self, "配置有误", str(exc))
            return
        self.thread = SweepThread(cfg, self.calibration, calibration_only, self)
        self.thread.update.connect(self.show_progress)
        self.thread.completed.connect(self.sweep_complete)
        self.thread.failure.connect(self.sweep_failed)
        self.thread.cancelled.connect(lambda: self.statusBar().showMessage("运行已停止"))
        self.thread.finished.connect(self.thread_complete)
        self.set_busy(True)
        self.show_progress("准备仿真", 0, cfg.points)
        self.thread.start()

    def stop(self):
        if self.thread:
            self.thread.requestInterruption()
            self.statusBar().showMessage("正在停止")
            self.stop_button.setEnabled(False)

    def show_progress(self, message, done, total):
        if self.thread is not None and self.thread.isInterruptionRequested():
            return
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self.statusBar().showMessage(f"{message} · {done}/{total}")

    def sweep_complete(self, calibration, result):
        self.calibration = calibration
        if result is None:
            self.statusBar().showMessage("Mixer Delay 校准完成")
        else:
            self.results.set_result(result)
            self.tabs.setCurrentWidget(self.results)
            self.statusBar().showMessage(f"单次扫频完成 · {result.capture.rf_hz.size} 点")
        self.refresh_config()

    def sweep_failed(self, message, details):
        print(details, file=sys.stderr)
        self.statusBar().showMessage("运行未完成")
        if not self.close_pending:
            QMessageBox.warning(self, "仿真未完成", message)

    def thread_complete(self):
        thread = self.thread
        self.thread = None
        thread.deleteLater()
        self.set_busy(False)
        if self.close_pending:
            self.close()

    def closeEvent(self, event):
        if self.thread is not None:
            self.close_pending = True
            self.stop()
            event.ignore()
        else:
            super().closeEvent(event)


def create_app():
    app = QApplication(sys.argv)
    app.setApplicationName("Two-Tone Group Delay")
    app.setStyle("Fusion")
    families = set(QFontDatabase.families())
    font_name = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI")
                      if name in families), app.font().family())
    app.setFont(QFont(font_name, 10))
    app.setStyleSheet(STYLE)
    return app


def main():
    app = create_app()
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
