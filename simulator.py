"""Complex-baseband, two-tone group-delay simulation with fixed nominal LO."""

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.fft import fft, fftfreq, ifft, next_fast_len
from scipy.interpolate import CubicSpline


WAVES = ("RF Lower", "RF Upper", "IF Lower", "IF Upper")
NS = 1e-9
MHZ = 1e6
GHZ = 1e9
MIN_WAVE = 1e-12
MAX_RECORD_SAMPLES = 1_000_000


@dataclass(frozen=True)
class Config:
    rf_start_ghz: float = 1.500
    rf_stop_ghz: float = 1.800
    points: int = 101
    lo_ghz: float = 1.000
    aperture_mhz: float = 1.000
    lower_db: float = 0.0
    upper_relative_db: float = 0.0
    acquisition: str = "sync"
    repeat_gap_us: float = 700.0

    source_drift_hz: float = 0.0
    common_step_deg: float = 0.0
    upper_step_deg: float = 0.0
    upper_step_rms_deg: float = 0.0
    trigger_shift_ps: float = 0.0
    trigger_jitter_ps: float = 0.0

    pre_delay_ns: float = 8.0
    post_delay_ns: float = 12.0
    if_filter_on: bool = False
    if_filter_center_mhz: float = 650.0
    if_filter_bw_mhz: float = 180.0
    if_filter_order: int = 3
    ripple_ns: float = 0.0
    ripple_period_mhz: float = 25.0
    lo_error_hz: float = 0.0
    lo_drift_hz_per_s: float = 0.0
    lo_jitter_deg: float = 0.0
    lo_noise_low_hz: float = 100.0
    lo_noise_high_hz: float = 20_000.0

    ifbw_hz: float = 10_000.0
    if_upper_bw_percent: float = 100.0
    if_upper_skew_ns: float = 0.0
    noise_on: bool = False
    noise_density_db_hz: float = -105.0
    track_lo: bool = False
    track_interval_us: float = 0.0
    track_bias_hz: float = 0.0
    seed: int = 22

    apply_calibration: bool = True
    calibration_mode: str = "absolute"
    cal_mixer_true_ns: float = 2.0
    cal_mixer_entered_ns: float = 2.0
    cal_replay_source: bool = False
    cal_include_noise: bool = False
    rf_chain_ns: float = 3.0
    if_chain_ns: float = 3.0
    chain_change_ps: float = 0.0
    reflections_on: bool = False
    vna_source_rl_db: float = 20.0
    vna_load_rl_db: float = 20.0
    dut_input_rl_db: float = 10.0
    dut_output_rl_db: float = 10.0
    cal_input_rl_db: float = 20.0
    cal_output_rl_db: float = 20.0
    rf_echo_ns: float = 12.0
    if_echo_ns: float = 18.0

    def validate(self):
        for key, default in vars(Config()).items():
            value = getattr(self, key)
            if isinstance(default, float):
                if type(value) not in (int, float) or not np.isfinite(value):
                    raise ValueError(f"{key} 必须是有限数值。")
            elif type(value) is not type(default):
                raise ValueError(f"{key} 的类型无效。")
        if not 2 <= self.points <= 2001:
            raise ValueError("扫频点数须在 2 到 2001 之间。")
        if not 0 < self.rf_start_ghz < self.rf_stop_ghz or self.lo_ghz <= 0:
            raise ValueError("RF 起止频率和标称 LO 频率无效。")
        if self.aperture_mhz <= 0 or self.ifbw_hz <= 0 or self.if_upper_bw_percent <= 0:
            raise ValueError("双音间隔及接收带宽必须大于零。")
        if self.acquisition not in ("sync", "sequential", "retrigger"):
            raise ValueError("采集模式无效。")
        if self.calibration_mode not in ("absolute", "relative"):
            raise ValueError("校准参考模式无效。")
        if self.rf_start_ghz * GHZ - self.lo_ghz * GHZ <= self.aperture_mhz * MHZ / 2:
            raise ValueError("标称 IF Lower 须大于零。请调整 RF 起始频率、LO 或双音间隔。")
        if not 1 <= self.if_filter_order <= 8 or self.if_filter_bw_mhz <= 0:
            raise ValueError("IF 滤波器须有正带宽，阶数须在 1 到 8 之间。")
        if self.if_filter_center_mhz <= 0 or self.ripple_period_mhz <= 0:
            raise ValueError("IF 滤波器中心频率和时延纹波周期必须为正。")
        if self.lo_jitter_deg and not 0 <= self.lo_noise_low_hz < self.lo_noise_high_hz:
            raise ValueError("LO 相噪频偏范围须满足 0 ≤ 下限 < 上限。")
        nonnegative = (self.lo_jitter_deg, self.upper_step_rms_deg, self.trigger_jitter_ps,
                       self.pre_delay_ns, self.post_delay_ns, self.cal_mixer_true_ns,
                       self.rf_chain_ns, self.if_chain_ns, self.repeat_gap_us,
                       self.track_interval_us, self.rf_echo_ns, self.if_echo_ns, self.ripple_ns)
        if min(nonnegative) < 0 or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("RMS、物理时延、纹波幅度、时间间隔和随机种子的取值无效。")
        losses = (self.vna_source_rl_db, self.vna_load_rl_db, self.dut_input_rl_db,
                  self.dut_output_rl_db, self.cal_input_rl_db, self.cal_output_rl_db)
        if self.reflections_on and min(losses) < 1:
            raise ValueError("反射模型中各端的回波损耗须至少为 1 dB。")
        if self.if_chain_ns + self.chain_change_ps / 1000 < 0:
            raise ValueError("漂移后的 IF 链路时延必须非负。")


def save_config(path: Path, config: Config):
    config.validate()
    contents = {"version": 1, "config": asdict(config)}
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_config(path: Path) -> Config:
    contents = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(contents, dict) or contents.get("version") != 1
            or not isinstance(contents.get("config"), dict)):
        raise ValueError("请选择本程序生成的版本 1 JSON 配置。")
    config = Config(**contents["config"])
    config.validate()
    return config


@dataclass(frozen=True)
class BandLimitedPhase:
    """One realization shared by both tones and by the sweep's capture records."""

    frequencies: np.ndarray
    cosine_weights: np.ndarray
    sine_weights: np.ndarray

    @classmethod
    def create(cls, cfg: Config, rng: np.random.Generator):
        if not cfg.lo_jitter_deg:
            return cls(np.empty(0), np.empty(0), np.empty(0))
        components = 96
        width = (cfg.lo_noise_high_hz - cfg.lo_noise_low_hz) / components
        frequencies = cfg.lo_noise_low_hz + (np.arange(components) + rng.random(components)) * width
        scale = np.deg2rad(cfg.lo_jitter_deg) / np.sqrt(components)
        weights = rng.normal(0, scale, size=(2, components))
        return cls(frequencies, weights[0], weights[1])

    def evaluate(self, times: np.ndarray) -> np.ndarray:
        if not self.frequencies.size:
            return np.zeros_like(times)
        interval = 1 / (20 * self.frequencies.max())
        coarse_count = int(np.ceil((times[-1] - times[0]) / interval)) + 1
        timeline = np.linspace(times[0], times[-1], coarse_count) if coarse_count < times.size else times
        phase = np.empty_like(timeline)
        for start in range(0, timeline.size, 4096):
            part = slice(start, start + 4096)
            angle = 2 * np.pi * timeline[part, None] * self.frequencies
            phase[part] = np.sum(np.cos(angle) * self.cosine_weights
                                 + np.sin(angle) * self.sine_weights, axis=1)
        if timeline is times:
            return phase
        return CubicSpline(timeline, phase)(times)


def flight_response(frequency, delay_ns):
    return np.exp(-2j * np.pi * frequency * (delay_ns * NS))


def echo_response(frequency, vna_rl_db, device_rl_db, round_trip_ns):
    loop_reflection = 10 ** (-(vna_rl_db + device_rl_db) / 20)
    return 1 / (1 - loop_reflection * flight_response(frequency, round_trip_ns))


def filter_pole_hz(cfg: Config):
    return cfg.if_filter_bw_mhz * MHZ / (2 * np.sqrt(2 ** (1 / cfg.if_filter_order) - 1))


def if_device_response(frequency, cfg: Config):
    relative = frequency - cfg.if_filter_center_mhz * MHZ
    response = flight_response(frequency, cfg.post_delay_ns)
    if cfg.if_filter_on:
        response *= (1 + 1j * relative / filter_pole_hz(cfg)) ** -cfg.if_filter_order
    if cfg.ripple_ns:
        period = cfg.ripple_period_mhz * MHZ
        response *= np.exp(-1j * cfg.ripple_ns * NS * period * np.sin(2 * np.pi * relative / period))
    return response


def device_truth(cfg: Config, if_center_hz):
    """Intrinsic DUT delay for the actual slow IF offset, excluding external mismatch."""
    spacing = cfg.aperture_mhz * MHZ
    x = if_center_hz - cfg.if_filter_center_mhz * MHZ
    average = point = (cfg.pre_delay_ns + cfg.post_delay_ns) * NS
    if cfg.if_filter_on:
        pole = filter_pole_hz(cfg)
        average += cfg.if_filter_order * (np.arctan((x + spacing / 2) / pole)
                                         - np.arctan((x - spacing / 2) / pole)) / (2 * np.pi * spacing)
        point += cfg.if_filter_order / (2 * np.pi * pole * (1 + (x / pole) ** 2))
    if cfg.ripple_ns:
        period = cfg.ripple_period_mhz * MHZ
        ripple = cfg.ripple_ns * NS * np.cos(2 * np.pi * x / period)
        point += ripple
        average += ripple * np.sinc(spacing / period)
    return average, point


def calibration_setup(cfg: Config) -> Config:
    """Settings that physically participate in the standard acquisition."""
    replay_trigger = cfg.cal_replay_source and cfg.acquisition == "retrigger"
    noise_active = cfg.cal_include_noise and cfg.noise_on
    return replace(cfg, pre_delay_ns=0.0, post_delay_ns=cfg.cal_mixer_true_ns,
                   if_filter_on=False, if_filter_center_mhz=650.0, if_filter_bw_mhz=180.0,
                   if_filter_order=3, ripple_ns=0.0, ripple_period_mhz=25.0,
                   lo_error_hz=0.0, lo_drift_hz_per_s=0.0, lo_jitter_deg=0.0,
                   lo_noise_low_hz=100.0, lo_noise_high_hz=20_000.0,
                   dut_input_rl_db=cfg.cal_input_rl_db, dut_output_rl_db=cfg.cal_output_rl_db,
                   chain_change_ps=0.0, apply_calibration=True, calibration_mode="absolute",
                   cal_mixer_entered_ns=0.0,
                   source_drift_hz=cfg.source_drift_hz if cfg.cal_replay_source else 0.0,
                   common_step_deg=cfg.common_step_deg if replay_trigger else 0.0,
                   upper_step_deg=cfg.upper_step_deg if replay_trigger else 0.0,
                   upper_step_rms_deg=cfg.upper_step_rms_deg if replay_trigger else 0.0,
                   trigger_shift_ps=cfg.trigger_shift_ps if replay_trigger else 0.0,
                   trigger_jitter_ps=cfg.trigger_jitter_ps if replay_trigger else 0.0,
                   noise_on=noise_active, noise_density_db_hz=cfg.noise_density_db_hz if noise_active else -105.0,
                   seed=cfg.seed if replay_trigger or noise_active else 0)


def gaussian_sigma(bandwidth_hz):
    # Full, two-sided bandwidth measured at the magnitude response's -3 dB points.
    return np.sqrt(np.log(2)) / (np.pi * bandwidth_hz)


@dataclass
class CapturePlan:
    time: np.ndarray
    baseband_hz: np.ndarray
    taper: np.ndarray
    detector_indices: tuple
    detector_weights: tuple
    sample_rate: float
    if_time: float
    restart_time: float
    point_interval: float


def capture_plan(cfg: Config) -> CapturePlan:
    spacing = cfg.aperture_mhz * MHZ
    if_bw_upper = cfg.ifbw_hz * cfg.if_upper_bw_percent / 100
    sigmas = np.array([gaussian_sigma(cfg.ifbw_hz)] * 3 + [gaussian_sigma(if_bw_upper)])
    if_time = cfg.repeat_gap_us * 1e-6 if cfg.acquisition != "sync" else 0.0
    centers = np.array([0.0, 0.0, if_time, if_time + cfg.if_upper_skew_ns * NS])
    half_widths = 6 * sigmas
    delay_guard = (cfg.pre_delay_ns + cfg.post_delay_ns + cfg.rf_chain_ns + cfg.if_chain_ns
                   + abs(cfg.chain_change_ps) / 1000) * NS
    filter_guard = 0.0
    if cfg.if_filter_on:
        filter_guard = (20 + 3 * cfg.if_filter_order) / (2 * np.pi * filter_pole_hz(cfg))
    if cfg.reflections_on:
        loss = min(cfg.vna_source_rl_db + cfg.dut_input_rl_db, cfg.vna_load_rl_db + cfg.dut_output_rl_db)
        echoes = max(1, int(np.ceil(150 / loss)))
        delay_guard += echoes * max(cfg.rf_echo_ns, cfg.if_echo_ns) * NS
    if cfg.ripple_ns:
        delay_guard += (12 + 2 * np.ceil(cfg.ripple_ns * NS * cfg.ripple_period_mhz * MHZ)) / (cfg.ripple_period_mhz * MHZ)
    last_rf = float(np.max((centers + half_widths)[:2]))
    first_if = float(np.min((centers - half_widths)[2:]))
    if cfg.acquisition != "sync" and first_if <= last_rf:
        raise ValueError("顺序采集的 RF 与 IF 窗口重叠。请增加采集间隔或增大 IFBW。")
    if cfg.acquisition == "retrigger" and first_if <= last_rf + delay_guard + filter_guard:
        raise ValueError("两次采集之间没有足够的重触发稳定时间。请增加采集间隔。")
    restart_time = (last_rf + first_if - delay_guard - filter_guard) / 2

    guard = max(16e-6, delay_guard + filter_guard + 8e-6)
    start = float(np.min(centers - half_widths) - guard)
    stop = float(np.max(centers + half_widths) + guard)
    point_interval = stop - start
    duration = point_interval * cfg.points
    max_lo = abs(cfg.lo_error_hz) + abs(cfg.lo_drift_hz_per_s) * duration
    max_tracking = max_lo + abs(cfg.track_bias_hz) if cfg.track_lo else 0.0
    noise_edge = 2 * cfg.lo_noise_high_hz if cfg.lo_jitter_deg else 0.0
    occupied = (spacing / 2 + max(max_lo, max_tracking) + noise_edge + abs(cfg.source_drift_hz)
                + max(cfg.ifbw_hz, if_bw_upper))
    sample_rate = max(4 * occupied, 1e6)
    count = next_fast_len(int(np.ceil(point_interval * sample_rate)) + 1)
    if count > MAX_RECORD_SAMPLES:
        raise ValueError("单点采样记录过长。请减小双音间隔或采集间隔，或增大 IFBW。")
    if cfg.rf_start_ghz * GHZ - cfg.lo_ghz * GHZ <= spacing / 2 + max_lo:
        raise ValueError("加入 LO 偏移后，IF Lower 可能越过零频。请调整频率配置。")
    time = start + np.arange(count) / sample_rate
    edge_count = min(int(np.ceil(guard * sample_rate / 3)), count // 6)
    taper = np.ones_like(time)
    ramp = np.sin(np.linspace(0, np.pi / 2, edge_count)) ** 2
    taper[:edge_count] = ramp
    taper[-edge_count:] = ramp[::-1]
    detector_indices = []
    detector_weights = []
    for center, sigma, half_width in zip(centers, sigmas, half_widths):
        lo, hi = np.searchsorted(time, [center - half_width, center + half_width])
        indices = slice(lo, hi)
        weights = np.exp(-0.5 * ((time[indices] - center) / sigma) ** 2)
        detector_indices.append(indices)
        detector_weights.append(weights / weights.sum())
    return CapturePlan(time, fftfreq(count, 1 / sample_rate), taper, tuple(detector_indices),
                       tuple(detector_weights), sample_rate, if_time, restart_time, point_interval)


def source_wave(cfg: Config, rf_hz: float, sweep_time: float, plan: CapturePlan, rng):
    half_spacing = cfg.aperture_mhz * MHZ / 2
    time = plan.time
    phase_low = -2 * np.pi * half_spacing * time
    phase_high = 2 * np.pi * (half_spacing * time + cfg.source_drift_hz * (sweep_time + time))
    if cfg.acquisition == "retrigger":
        # Timing shifts act on the physical RF carriers, not just their baseband offsets.
        after_restart = time >= plan.restart_time
        shift = (cfg.trigger_shift_ps + rng.normal(0, cfg.trigger_jitter_ps)) * 1e-12
        upper_step = np.deg2rad(cfg.upper_step_deg + rng.normal(0, cfg.upper_step_rms_deg))
        common_step = np.deg2rad(cfg.common_step_deg)
        phase_low = phase_low + after_restart * (common_step - 2 * np.pi * (rf_hz - half_spacing) * shift)
        phase_high = phase_high + after_restart * (common_step + upper_step - 2 * np.pi * (rf_hz + half_spacing) * shift)
    low = 10 ** (cfg.lower_db / 20) * np.exp(1j * phase_low)
    high = 10 ** ((cfg.lower_db + cfg.upper_relative_db) / 20) * np.exp(1j * phase_high)
    return (low + high) * plan.taper


def add_receiver_noise(signal, cfg: Config, rate: float, rng):
    if not cfg.noise_on:
        return signal
    scale = np.sqrt(rate * 10 ** (cfg.noise_density_db_hz / 10) / 2)
    return signal + scale * (rng.standard_normal(signal.size) + 1j * rng.standard_normal(signal.size))


def tone_readout(signal, offset_hz, channel, plan: CapturePlan):
    section = plan.detector_indices[channel]
    oscillator = np.exp(-2j * np.pi * offset_hz * plan.time[section])
    return np.sum(signal[section] * oscillator * plan.detector_weights[channel])


@dataclass
class Capture:
    rf_hz: np.ndarray
    waves: np.ndarray
    actual_if_hz: np.ndarray
    lo_offset_hz: np.ndarray
    tracked_hz: np.ndarray
    sample_rate: float
    capture_gap: float


class SweepCancelled(Exception):
    pass


def acquire(cfg, progress: Callable[[int, int], None] | None = None,
            cancelled: Callable[[], bool] | None = None, *, calibration=False):
    cfg.validate()
    plan = capture_plan(cfg)
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, int(calibration)]))
    phase_noise = BandLimitedPhase.create(cfg, rng)
    rf = np.linspace(cfg.rf_start_ghz * GHZ, cfg.rf_stop_ghz * GHZ, cfg.points)
    if_nominal = rf - cfg.lo_ghz * GHZ
    offsets = np.array([-0.5, 0.5]) * cfg.aperture_mhz * MHZ
    waves = np.empty((rf.size, 4), dtype=complex)
    actual_lo = np.empty(rf.size)
    tracked_lo = np.zeros(rf.size)

    for index, rf_hz in enumerate(rf):
        if cancelled and cancelled():
            raise SweepCancelled
        sweep_time = plan.point_interval * (index + 0.5)
        rf_grid = rf_hz + plan.baseband_hz
        if_grid = if_nominal[index] + plan.baseband_hz
        source = source_wave(cfg, rf_hz, sweep_time, plan, rng)
        pre = flight_response(rf_grid, cfg.rf_chain_ns + cfg.pre_delay_ns)
        post = if_device_response(if_grid, cfg) * flight_response(if_grid, cfg.if_chain_ns + cfg.chain_change_ps / 1000)
        if cfg.reflections_on:
            pre *= echo_response(rf_grid, cfg.vna_source_rl_db, cfg.dut_input_rl_db, cfg.rf_echo_ns)
            post *= echo_response(if_grid, cfg.vna_load_rl_db, cfg.dut_output_rl_db, cfg.if_echo_ns)
        mixer_input = ifft(fft(source) * pre)

        time = plan.time
        offset_at_start = cfg.lo_error_hz + cfg.lo_drift_hz_per_s * sweep_time
        actual_lo[index] = offset_at_start + cfg.lo_drift_hz_per_s * plan.if_time
        lo_phase = 2 * np.pi * (offset_at_start * time + cfg.lo_drift_hz_per_s * time**2 / 2)
        lo_phase += phase_noise.evaluate(sweep_time + time)
        if_signal = ifft(fft(mixer_input * np.exp(-1j * lo_phase)) * post)
        if cfg.track_lo:
            tracker_time = sweep_time + plan.if_time
            if cfg.track_interval_us:
                interval = cfg.track_interval_us * 1e-6
                tracker_time = np.floor(tracker_time / interval) * interval
            tracked_lo[index] = cfg.lo_error_hz + cfg.lo_drift_hz_per_s * tracker_time + cfg.track_bias_hz
        rf_signal = add_receiver_noise(source, cfg, plan.sample_rate, rng)
        if_signal = add_receiver_noise(if_signal, cfg, plan.sample_rate, rng)
        for tone_index, tone in enumerate(offsets):
            waves[index, tone_index] = tone_readout(rf_signal, tone, tone_index, plan)
            waves[index, tone_index + 2] = tone_readout(if_signal, tone - tracked_lo[index], tone_index + 2, plan)
        if progress:
            progress(index + 1, rf.size)

    return Capture(rf, waves, if_nominal - actual_lo, actual_lo, tracked_lo, plan.sample_rate, plan.if_time)


def differential_phase(waves: np.ndarray):
    magnitude = np.abs(waves)
    valid = (magnitude > MIN_WAVE).all(axis=1) & np.isfinite(waves).all(axis=1)
    unit = waves[valid] / magnitude[valid]
    q = np.full(waves.shape[0], complex(np.nan, np.nan))
    q[valid] = unit[:, 3] * unit[:, 2].conj() * unit[:, 1].conj() * unit[:, 0]
    return q


@dataclass
class Calibration:
    setup: Config
    capture: Capture
    differential: np.ndarray

    def matches(self, cfg):
        return self.setup == calibration_setup(cfg)


def run_calibration(cfg, progress=None, cancelled=None):
    cfg.validate()
    setup = calibration_setup(cfg)
    capture = acquire(setup, progress, cancelled, calibration=True)
    phase = differential_phase(capture.waves)
    if not np.isfinite(phase).all():
        raise ValueError("校准混频器的有效波量不足。请检查接收设置和双音电平。")
    return Calibration(setup, capture, phase)


def phase_and_derivative(frequency, delay):
    phase = np.full(frequency.size, np.nan)
    derivative = np.full_like(phase, np.nan)
    valid = np.flatnonzero(np.isfinite(delay))
    for indices in np.split(valid, np.where(np.diff(valid) != 1)[0] + 1):
        if indices.size == 0:
            continue
        f = frequency[indices]
        t = delay[indices]
        phase[indices] = np.r_[0.0, np.cumsum(-360 * (t[1:] + t[:-1]) / 2 * np.diff(f))]
        if indices.size >= 2:
            derivative[indices] = np.gradient(t, f, edge_order=2 if indices.size >= 3 else 1)
    return phase, derivative


@dataclass
class Result:
    config: Config
    capture: Capture
    raw_delay_s: np.ndarray
    delay_s: np.ndarray
    dut_truth_s: np.ndarray
    aperture_truth_s: np.ndarray
    center_truth_s: np.ndarray
    nominal_aperture_truth_s: np.ndarray
    phase_deg: np.ndarray
    delay_derivative: np.ndarray
    rf_phase_deg: np.ndarray
    if_phase_deg: np.ndarray
    differential_deg: np.ndarray
    applied_calibration: bool
    if_outside_band: np.ndarray

    @property
    def error_s(self):
        return self.delay_s - self.aperture_truth_s


def run_sweep(cfg, calibration=None, progress=None, cancelled=None):
    cfg.validate()
    if cfg.apply_calibration and (calibration is None or not calibration.matches(cfg)):
        raise ValueError("当前设置没有可用的 Mixer Delay 校准。")
    capture = acquire(cfg, progress, cancelled)
    q = differential_phase(capture.waves)
    spacing = cfg.aperture_mhz * MHZ
    raw_delay = -np.angle(q) / (2 * np.pi * spacing)
    dut_truth, center_truth = device_truth(cfg, capture.actual_if_hz)
    nominal_truth, _ = device_truth(cfg, capture.rf_hz - cfg.lo_ghz * GHZ)
    relative_reference = 0.0
    if cfg.apply_calibration:
        reference_ns = cfg.cal_mixer_entered_ns if cfg.calibration_mode == "absolute" else 0.0
        q = q * calibration.differential.conj() * np.exp(-2j * np.pi * spacing * reference_ns * NS)
        if cfg.calibration_mode == "relative":
            relative_reference = cfg.cal_mixer_true_ns * NS
    delay = -np.angle(q) / (2 * np.pi * spacing)
    phase, derivative = phase_and_derivative(capture.rf_hz, delay)
    measured_waves = capture.waves
    rf_phase = np.angle(measured_waves[:, 1] * measured_waves[:, 0].conj(), deg=True)
    if_phase = np.angle(measured_waves[:, 3] * measured_waves[:, 2].conj(), deg=True)
    for indices, diagnostic in ((slice(0, 2), rf_phase), (slice(2, 4), if_phase)):
        diagnostic[~(np.abs(measured_waves[:, indices]) > MIN_WAVE).all(axis=1)] = np.nan
    low_offset = capture.tracked_hz - capture.lo_offset_hz
    high_offset = low_offset + cfg.source_drift_hz
    upper_bw = cfg.ifbw_hz * cfg.if_upper_bw_percent / 100
    outside = (np.abs(low_offset) > cfg.ifbw_hz / 2) | (np.abs(high_offset) > upper_bw / 2)
    return Result(cfg, capture, raw_delay, delay, np.broadcast_to(dut_truth, delay.shape),
                  np.broadcast_to(dut_truth - relative_reference, delay.shape),
                  np.broadcast_to(center_truth - relative_reference, delay.shape),
                  np.broadcast_to(nominal_truth - relative_reference, delay.shape),
                  phase, derivative, rf_phase, if_phase, np.angle(q, deg=True), cfg.apply_calibration, outside)


def export_csv(path: Path, result: Result):
    cfg, capture = result.config, result.capture
    rf, actual_if = capture.rf_hz, capture.actual_if_hz
    half = cfg.aperture_mhz * MHZ / 2
    upper_drift = cfg.source_drift_hz
    nominal_if = rf - cfg.lo_ghz * GHZ
    columns = {
        "rf_center_nominal_hz": rf, "if_center_nominal_hz": nominal_if, "if_center_actual_hz": actual_if,
        "rf_lower_hz": rf - half, "rf_upper_hz": rf + half + upper_drift,
        "if_lower_hz": actual_if - half, "if_upper_hz": actual_if + half + upper_drift,
        "lo_slow_offset_hz": capture.lo_offset_hz, "lo_tracked_offset_hz": capture.tracked_hz,
        "if_offset_outside_3db": result.if_outside_band.astype(int),
        "mixer_delay_cal_applied": np.full(rf.shape, int(result.applied_calibration)),
        "group_delay_ns": result.delay_s / NS, "raw_group_delay_ns": result.raw_delay_s / NS,
        "dut_intrinsic_group_delay_ns": result.dut_truth_s / NS,
        "aperture_truth_ns": result.aperture_truth_s / NS, "center_truth_ns": result.center_truth_s / NS,
        "nominal_if_aperture_truth_ns": result.nominal_aperture_truth_s / NS,
        "group_delay_error_ps": result.error_s * 1e12, "conversion_phase_deg": result.phase_deg,
        "conversion_delay_derivation_ns_per_ghz": result.delay_derivative * GHZ / NS,
        "rf_upper_minus_lower_phase_deg": result.rf_phase_deg, "if_upper_minus_lower_phase_deg": result.if_phase_deg,
        "conversion_phase_increment_deg": result.differential_deg,
    }
    for name, wave in zip(WAVES, capture.waves.T):
        key = name.lower().replace(" ", "_")
        magnitude = np.abs(wave)
        phase = np.where(magnitude > MIN_WAVE, np.angle(wave, deg=True), np.nan)
        columns.update({f"{key}_real": wave.real, f"{key}_imag": wave.imag,
                        f"{key}_magnitude": magnitude, f"{key}_phase_deg": phase})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))
