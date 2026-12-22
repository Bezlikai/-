"""Симулятор 9-канального вибростенда СЭУ / ABB Azipod и загрузчик Parquet и .x5 ProCheck."""

from dataclasses import dataclass
from datetime import datetime, timedelta
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import pandas as pd

from config import (
    G_TO_MS2,
    SENSOR_KEYS,
    SYSTEM_PROFILES,
    HardwareConfig,
    VESSEL_MODE_AZIPOD,
    VESSEL_MODE_CLASSIC,
)


@dataclass
class SimulationSettings:
    rpm: float = 750.0
    power_kw: float = 4200.0
    running_hours: float = 12450.0
    engine_room_temp: float = 38.5
    duration_sec: float = 4.0       # Длительность одного кадра для быстрого живого анализа
    fault_modes: Dict[str, str] = None
    severities: Dict[str, float] = None  # 0.0 .. 1.0
    channel_rpms: Optional[Dict[str, float]] = None

    def __post_init__(self):
        default_modes = {
            "sensor_1": "normal",
            "sensor_2": "misalignment",
            "sensor_3": "bearing",
            "sensor_4": "cavitation",
            "sensor_5": "normal",
            "sensor_6": "gear_wear",
            "sensor_7": "normal",
            "sensor_8": "hydraulic_pulsation",
            "sensor_9": "normal",
        }
        default_sevs = {
            "sensor_1": 0.10,
            "sensor_2": 0.45,
            "sensor_3": 0.55,
            "sensor_4": 0.40,
            "sensor_5": 0.12,
            "sensor_6": 0.32,
            "sensor_7": 0.14,
            "sensor_8": 0.28,
            "sensor_9": 0.12,
        }
        if self.fault_modes is None:
            self.fault_modes = dict(default_modes)
        else:
            for k in SENSOR_KEYS:
                self.fault_modes.setdefault(k, "normal")
        if self.severities is None:
            self.severities = dict(default_sevs)
        else:
            for k in SENSOR_KEYS:
                self.severities.setdefault(k, 0.10)

    @classmethod
    def for_vessel_mode(cls, mode: str) -> "SimulationSettings":
        if mode == VESSEL_MODE_AZIPOD:
            return cls(
                rpm=190.0,
                power_kw=18000.0,
                running_hours=18420.0,
                engine_room_temp=29.5,
                duration_sec=3.2,
                fault_modes={
                    "sensor_1": "normal",
                    "sensor_2": "bearing",
                    "sensor_3": "misalignment",
                    "sensor_4": "normal",
                    "sensor_5": "normal",
                    "sensor_6": "cavitation",
                    "sensor_7": "normal",
                    "sensor_8": "normal",
                    "sensor_9": "normal",
                },
                severities={
                    "sensor_1": 0.12,
                    "sensor_2": 0.56,
                    "sensor_3": 0.44,
                    "sensor_4": 0.14,
                    "sensor_5": 0.11,
                    "sensor_6": 0.42,
                    "sensor_7": 0.12,
                    "sensor_8": 0.10,
                    "sensor_9": 0.12,
                },
            )
        return cls()


def generate_sensor_signal(
    t: np.ndarray,
    fs: float,
    rpm: float,
    mode: str,
    severity: float,
    sensor_key: str,
    cfg: HardwareConfig,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Генерирует физически правдоподобный вибросигнал (м/с^2) для одного канала СЭУ."""
    if rng is None:
        rng = np.random.default_rng()

    n = len(t)
    sev = float(np.clip(severity, 0.0, 1.0))
    rot_hz = max(rpm / 60.0, 0.5)
    profile = cfg.get_profile(sensor_key)
    system_type = profile.system_type

    # Опорные характерные частоты канала
    blades = max(cfg.thruster_blades if system_type == "thruster" else cfg.propeller_blades, 1)
    bff_hz = rot_hz * blades
    gmf_hz = rot_hz * max(
        cfg.thruster_bevel_teeth if system_type == "thruster" else cfg.gearbox_pinion_teeth,
        1,
    )
    if system_type == "diesel_gen":
        firing_hz = rot_hz * (max(cfg.dg_cylinders, 1) / (2.0 if cfg.dg_strokes == 4 else 1.0))
    else:
        firing_hz = rot_hz * (max(cfg.engine_cylinders, 1) / (2.0 if cfg.engine_strokes == 4 else 1.0))
    vp_hz = rot_hz * max(cfg.pump_vanes if system_type == "pumps_compressors" else cfg.steering_pistons, 1)

    # Базовый фон машинного отделения + слабая роторная/системная составляющая (строго Зона A при normal)
    base_noise = rng.normal(0.0, 0.05 + 0.03 * sev, n)
    v_to_a = 2.0 * np.pi * rot_hz / 1000.0  # 1 мм/с -> м/с^2 на роторной частоте 1X
    sig = base_noise + (0.55 * v_to_a) * np.sin(2.0 * np.pi * rot_hz * t + rng.uniform(0, 2 * np.pi))

    if system_type in ("main_engine", "diesel_gen") and firing_hz < 0.45 * fs:
        sig += 0.12 * np.sin(2.0 * np.pi * firing_hz * t)
    elif (system_type in ("shaft_line", "propeller") or system_type.startswith("azipod_")) and bff_hz < 0.45 * fs:
        sig += (0.40 * (2.0 * np.pi * bff_hz / 1000.0)) * np.sin(2.0 * np.pi * bff_hz * t) if system_type.startswith("azipod_") else 0.10 * np.sin(2.0 * np.pi * bff_hz * t)
    elif system_type == "gearbox" and gmf_hz < 0.45 * fs:
        sig += 0.18 * np.sin(2.0 * np.pi * gmf_hz * t)
    elif system_type == "thruster":
        if bff_hz < 0.45 * fs:
            sig += 0.10 * np.sin(2.0 * np.pi * bff_hz * t)
        if gmf_hz < 0.45 * fs:
            sig += 0.12 * np.sin(2.0 * np.pi * gmf_hz * t)
    elif system_type in ("pumps_compressors", "steering_gear") and vp_hz < 0.45 * fs:
        vp_to_a = 2.0 * np.pi * vp_hz / 1000.0
        sig += (0.35 * vp_to_a) * np.sin(2.0 * np.pi * vp_hz * t)

    if mode == "normal":
        return sig

    if mode == "imbalance":
        target_vel_mms = 1.5 + 14.5 * sev
        amp_acc = target_vel_mms * v_to_a * np.sqrt(2.0)
        sig += amp_acc * np.sin(2.0 * np.pi * rot_hz * t)
        if 2.0 * rot_hz < 0.45 * fs:
            sig += (0.18 * amp_acc) * np.sin(2.0 * np.pi * 2.0 * rot_hz * t)

    elif mode == "misalignment":
        target_vel_2x = 1.4 + 13.0 * sev
        amp_2x = target_vel_2x * (2.0 * v_to_a) * np.sqrt(2.0)
        amp_1x = 0.55 * target_vel_2x * v_to_a * np.sqrt(2.0)
        sig += amp_1x * np.sin(2.0 * np.pi * rot_hz * t)
        if 2.0 * rot_hz < 0.45 * fs:
            sig += amp_2x * np.sin(2.0 * np.pi * 2.0 * rot_hz * t + 0.4)
        if 3.0 * rot_hz < 0.45 * fs:
            sig += (0.35 * amp_2x) * np.sin(2.0 * np.pi * 3.0 * rot_hz * t)

    elif mode == "bearing":
        bpfo_factor = profile.bearing_factors["BPFO"] if profile is not None else 8.98
        bpfo_hz = min(rot_hz * bpfo_factor, 0.38 * fs)
        carrier_hz = min(620.0, 0.38 * fs)

        period_samples = max(int(round(fs / max(bpfo_hz, 2.0))), 6)
        impulses = np.zeros(n)
        for idx in range(0, n, period_samples):
            jitter = int(rng.integers(-1, 2))
            pos = min(max(idx + jitter, 0), n - 1)
            impulses[pos] = 1.0 + 0.25 * rng.normal()

        decay_len = max(int(fs * 0.004), 8)
        dt_decay = np.linspace(0.0, 0.004, decay_len)
        kernel = np.exp(-dt_decay * 1350.0) * np.sin(2.0 * np.pi * carrier_hz * dt_decay)
        impact_train = np.convolve(impulses, kernel, mode="same")

        impact_gain = 1.8 + 16.0 * (sev ** 1.25)
        sig += impact_gain * impact_train
        late_vel = 0.5 + 11.0 * (sev ** 1.6)
        sig += (late_vel * v_to_a * np.sqrt(2.0)) * np.sin(2.0 * np.pi * rot_hz * t)
        if 2.0 * rot_hz < 0.45 * fs:
            sig += (0.45 * late_vel * v_to_a) * np.sin(2.0 * np.pi * 2.0 * rot_hz * t)

    elif mode == "cavitation":
        mod_hz = vp_hz if system_type in ("pumps_compressors", "steering_gear") else bff_hz
        hf_band = rng.normal(0.0, 1.0, n)
        mod = 0.65 + 0.35 * np.sin(2.0 * np.pi * mod_hz * t)
        carrier = np.sin(2.0 * np.pi * min(520.0, 0.36 * fs) * t)
        cav_amp = 0.7 + 7.0 * sev
        sig += cav_amp * mod * (0.45 * carrier + 0.55 * hf_band)

    elif mode == "looseness":
        base_v = 1.2 + 11.0 * sev
        for mult, weight in [(0.5, 0.35), (1.0, 0.8), (2.0, 0.75), (3.0, 0.65), (4.0, 0.5)]:
            freq_m = mult * rot_hz
            if freq_m < 0.45 * fs:
                sig += (base_v * weight * mult * v_to_a) * np.sin(2.0 * np.pi * freq_m * t + mult)

    elif mode == "cylinder_misfire":
        # Выраженная полупорядковая субгармоника 0.5X + 1.5X + усиление частоты вспышек FIRING
        v_05x = 1.2 + 8.5 * sev
        v_15x = 0.7 + 4.8 * sev
        v_25x = 0.4 + 2.6 * sev
        v_fire = 1.0 + 7.5 * sev
        v_1x = 0.45 + 2.2 * sev

        sig += (v_1x * v_to_a * np.sqrt(2.0)) * np.sin(2.0 * np.pi * rot_hz * t + 0.2)
        if 0.5 * rot_hz < 0.45 * fs:
            sig += (v_05x * (0.5 * v_to_a) * np.sqrt(2.0)) * np.sin(2.0 * np.pi * 0.5 * rot_hz * t + 0.7)
        if 1.5 * rot_hz < 0.45 * fs:
            sig += (v_15x * (1.5 * v_to_a) * np.sqrt(2.0)) * np.sin(2.0 * np.pi * 1.5 * rot_hz * t + 1.1)
        if 2.5 * rot_hz < 0.45 * fs:
            sig += (v_25x * (2.5 * v_to_a) * np.sqrt(2.0)) * np.sin(2.0 * np.pi * 2.5 * rot_hz * t + 0.3)
        if firing_hz < 0.45 * fs:
            fire_to_a = 2.0 * np.pi * firing_hz / 1000.0
            sig += (v_fire * fire_to_a * np.sqrt(2.0)) * np.sin(2.0 * np.pi * firing_hz * t)

    elif mode == "gear_wear":
        # Сильные гармоники GMF и 2*GMF + боковые полосы GMF ± 1X и GMF ± 2X
        gmf_use = min(gmf_hz, 0.40 * fs)
        amp_gmf_acc = 1.8 + 16.0 * sev
        if gmf_use > 0:
            sig += amp_gmf_acc * np.sin(2.0 * np.pi * gmf_use * t)
            for sb_mult, sb_w in [(1.0, 0.38), (2.0, 0.16)]:
                f_lo = gmf_use - sb_mult * rot_hz
                f_hi = gmf_use + sb_mult * rot_hz
                if f_lo > 2.0:
                    sig += (sb_w * amp_gmf_acc) * np.sin(2.0 * np.pi * f_lo * t + 0.5)
                if f_hi < 0.46 * fs:
                    sig += (sb_w * amp_gmf_acc) * np.sin(2.0 * np.pi * f_hi * t + 1.0)
            if 2.0 * gmf_use < 0.46 * fs:
                sig += (0.45 * amp_gmf_acc) * np.sin(2.0 * np.pi * 2.0 * gmf_use * t + 0.3)
        # Сопутствующий рост низкочастотной компоненты 1X / выходного вала при износе зацепления
        wear_1x_vel = 0.8 + 7.5 * sev
        sig += (wear_1x_vel * v_to_a * np.sqrt(2.0)) * np.sin(2.0 * np.pi * rot_hz * t + 0.2)

    elif mode == "gear_tooth_crack":
        # Периодические ударные импульсы с частотой вращения шестерни 1X на резонансной несущей + модуляция GMF
        carrier_hz = min(680.0, 0.38 * fs)
        period_samples = max(int(round(fs / max(rot_hz, 1.0))), 8)
        impulses = np.zeros(n)
        for idx in range(0, n, period_samples):
            pos = min(idx, n - 1)
            impulses[pos] = 1.0 + 0.12 * rng.normal()

        decay_len = max(int(fs * 0.0045), 8)
        dt_decay = np.linspace(0.0, 0.0045, decay_len)
        kernel = np.exp(-dt_decay * 900.0) * np.cos(2.0 * np.pi * carrier_hz * dt_decay)
        impact_train = np.convolve(impulses, kernel, mode="same")

        impact_gain = 4.5 + 20.0 * (sev ** 1.15)
        sig += impact_gain * impact_train

        gmf_use = min(gmf_hz, 0.40 * fs)
        if gmf_use > 0:
            mod_1x = 1.0 + 0.75 * np.sin(2.0 * np.pi * rot_hz * t)
            sig += (0.5 + 1.8 * sev) * mod_1x * np.sin(2.0 * np.pi * gmf_use * t)
        crack_1x_vel = 0.8 + 8.5 * (sev ** 1.3)
        sig += (crack_1x_vel * v_to_a * np.sqrt(2.0)) * np.sin(2.0 * np.pi * rot_hz * t + 0.4)

    elif mode == "hydraulic_pulsation":
        # Доминирующая лопастная / плунжерная частота VPF/PPF и её 2-я гармоника
        vp_use = min(vp_hz, 0.42 * fs)
        vp_to_a = 2.0 * np.pi * vp_use / 1000.0
        target_vel_vp = 1.8 + 10.5 * sev
        amp_vp = target_vel_vp * vp_to_a * np.sqrt(2.0)
        sig += amp_vp * np.sin(2.0 * np.pi * vp_use * t + 0.3)
        if 2.0 * vp_use < 0.46 * fs:
            sig += (0.42 * (2.0 * vp_to_a) * target_vel_vp * np.sqrt(2.0)) * np.sin(2.0 * np.pi * 2.0 * vp_use * t + 0.8)
        # Небольшая модуляция роторной частотой
        sig += (0.4 * v_to_a * (1.0 + 2.0 * sev)) * np.sin(2.0 * np.pi * rot_hz * t)

    elif mode == "electromagnetic_2f":
        # Электромагнитная вибрация статора (удвоенная частота сети 2f = 100 Гц + боковые ±2*1X)
        emf_hz = 100.0 if 100.0 < 0.45 * fs else 0.35 * fs
        emf_to_a = 2.0 * np.pi * emf_hz / 1000.0
        target_vel_emf = 1.6 + 8.5 * sev
        amp_emf = target_vel_emf * emf_to_a * np.sqrt(2.0)
        sig += amp_emf * np.sin(2.0 * np.pi * emf_hz * t + 0.2)
        for sb in (-2.0 * rot_hz, 2.0 * rot_hz):
            if 5.0 < emf_hz + sb < 0.46 * fs:
                sig += (0.28 * amp_emf) * np.sin(2.0 * np.pi * (emf_hz + sb) * t + 0.5)
        sig += (0.5 * v_to_a * (1.0 + 2.5 * sev)) * np.sin(2.0 * np.pi * rot_hz * t)

    return sig


def generate_frame_dataframe(
    settings: SimulationSettings,
    cfg: HardwareConfig,
    timestamp_str: Optional[str] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Формирует 9-канальный DataFrame вибросигналов, совместимый с форматом Parquet."""
    fs = float(cfg.sample_rate_hz)
    n = max(int(round(fs * settings.duration_sec)), 256)
    t = np.linspace(0.0, settings.duration_sec, n, endpoint=False)
    rng = np.random.default_rng(seed)

    if timestamp_str is None:
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    data = {"time_sec": t}
    for key in SENSOR_KEYS:
        mode = settings.fault_modes.get(key, "normal")
        sev = settings.severities.get(key, 0.1)
        if settings.channel_rpms and key in settings.channel_rpms:
            ch_rpm = float(settings.channel_rpms[key])
        else:
            ch_rpm = cfg.get_channel_rpm(key, settings.rpm)
        data[key] = generate_sensor_signal(t, fs, ch_rpm, mode, sev, key, cfg, rng=rng)
        data[f"{key}_mode"] = mode
        data[f"{key}_rpm"] = ch_rpm

    data["rpm"] = float(settings.rpm)
    data["power_kw"] = float(settings.power_kw)
    data["running_hours"] = float(settings.running_hours)
    data["engine_room_temp"] = float(settings.engine_room_temp)
    data["sample_rate_hz"] = fs
    data["timestamp"] = timestamp_str
    return pd.DataFrame(data)


def simulate_voyage_progression(
    base_settings: SimulationSettings,
    cfg: HardwareConfig,
    steps: int = 24,
    hours_per_step: float = 12.0,
    degrading_sensor: str = "sensor_3",
    target_fault: str = "bearing",
    start_severity: float = 0.08,
    end_severity: float = 0.88,
) -> List[Tuple[pd.DataFrame, SimulationSettings]]:
    """Генерирует серию последовательных замеров (симуляция рейса с развитием дефекта)."""
    frames: List[Tuple[pd.DataFrame, SimulationSettings]] = []
    start_dt = datetime.now() - timedelta(hours=steps * hours_per_step)
    rng = np.random.default_rng(42)

    for idx in range(steps):
        frac = idx / max(steps - 1, 1)
        prog = start_severity + (end_severity - start_severity) * (frac ** 1.65)

        step_modes = dict(base_settings.fault_modes)
        step_sevs = dict(base_settings.severities)
        step_modes[degrading_sensor] = target_fault
        step_sevs[degrading_sensor] = float(np.clip(prog + rng.normal(0.0, 0.02), 0.02, 1.0))

        for k in SENSOR_KEYS:
            if k != degrading_sensor:
                step_sevs[k] = float(np.clip(step_sevs[k] + rng.normal(0.0, 0.015), 0.02, 0.95))

        rpm_jitter = max(2.0, min(8.0, 0.015 * float(base_settings.rpm)))
        step_rpm = float(np.clip(base_settings.rpm + rng.normal(0.0, rpm_jitter), 60.0, 3000.0))
        step_hours = base_settings.running_hours + idx * hours_per_step
        ts = (start_dt + timedelta(hours=idx * hours_per_step)).strftime("%Y-%m-%d %H:%M:%S")

        s = SimulationSettings(
            rpm=step_rpm,
            power_kw=base_settings.power_kw,
            running_hours=step_hours,
            engine_room_temp=base_settings.engine_room_temp + 0.05 * idx,
            duration_sec=base_settings.duration_sec,
            fault_modes=step_modes,
            severities=step_sevs,
            channel_rpms=dict(base_settings.channel_rpms) if base_settings.channel_rpms else None,
        )
        df = generate_frame_dataframe(s, cfg, timestamp_str=ts, seed=1000 + idx)
        frames.append((df, s))

    return frames


def _excel_date_to_str(excel_date_str: str) -> str:
    try:
        dt = datetime(1899, 12, 30) + timedelta(days=float(excel_date_str))
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(excel_date_str)


def load_parquet_measurement(
    path: str,
    default_fs: float = 2000.0,
    default_rpm: float = 750.0,
    cfg: Optional[HardwareConfig] = None,
    auto_pair_azipod: bool = True,
) -> Tuple[pd.DataFrame, float]:
    """Загружает 9-канальный, 4-канальный Parquet либо реальный сигнал Azipod из signals/PORT|STBD."""
    df = pd.read_parquet(path, engine="pyarrow")

    # Вариант 1: 9-канальный или legacy 4-канальный формат
    if "sensor_1" in df.columns:
        fs = float(df["sample_rate_hz"].iloc[0]) if "sample_rate_hz" in df.columns else float(default_fs)
        if "time_sec" in df.columns and len(df) > 2:
            dt = float(df["time_sec"].iloc[1] - df["time_sec"].iloc[0])
            if dt > 0:
                fs = round(1.0 / dt, 2)

        base_rpm = float(df["rpm"].iloc[0]) if "rpm" in df.columns else float(default_rpm)
        n = len(df)
        for k in SENSOR_KEYS:
            had_channel = k in df.columns
            if not had_channel:
                df[k] = np.zeros(n, dtype=np.float64)
            if f"{k}_mode" not in df.columns:
                df[f"{k}_mode"] = "normal" if had_channel else "empty"
            if f"{k}_rpm" not in df.columns:
                if cfg is not None:
                    ch_rpm = cfg.get_channel_rpm(k, base_rpm)
                else:
                    prof = SYSTEM_PROFILES.get(k)
                    ch_rpm = base_rpm if (prof is None or prof.uses_main_rpm) else prof.nominal_rpm
                df[f"{k}_rpm"] = float(ch_rpm)
        return df, fs

    # Вариант 2: реальный одноканальный файл из D:\AI\01_Учёба_и_Морское_дело\Материалы_судно_Гирасиди\signals\...
    if "signal" in df.columns:
        sig = df["signal"].to_numpy(dtype=np.float64) * G_TO_MS2  # В реальных сигналах единицы g -> м/с^2
        fs_real = 2560.0
        n = len(sig)
        t = np.linspace(0.0, n / fs_real, n, endpoint=False)
        out = pd.DataFrame({"time_sec": t})

        norm_path = path.replace("\\", "/")
        side_match = re.search(r"/(PORT|STBD)/sensor_([1-4])/(.*)$", norm_path, re.I)

        if auto_pair_azipod and side_match:
            side = side_match.group(1).upper()
            rel_sub = side_match.group(3)
            signals_root = norm_path[:side_match.start()]
            bname = os.path.basename(path)
            base_rpm = float(default_rpm if 80.0 <= default_rpm <= 300.0 else 190.0)

            loaded_signals: Dict[str, np.ndarray] = {}
            for target_side, key_offset in (("PORT", 0), ("STBD", 4)):
                for s_num in range(1, 5):
                    target_key = f"sensor_{s_num + key_offset}"
                    cand_same_rel = os.path.join(signals_root, target_side, f"sensor_{s_num}", rel_sub)
                    chosen_path = cand_same_rel if os.path.isfile(cand_same_rel) else ""
                    if not chosen_path:
                        # Ищем тот же файл или месяц в парном борту
                        side_sensor_dir = os.path.join(signals_root, target_side, f"sensor_{s_num}")
                        if os.path.isdir(side_sensor_dir):
                            for r_dir, _, f_list in os.walk(side_sensor_dir):
                                if bname in f_list:
                                    chosen_path = os.path.join(r_dir, bname)
                                    break
                    if chosen_path:
                        try:
                            s_df = pd.read_parquet(chosen_path, engine="pyarrow")
                            if "signal" in s_df.columns and len(s_df) == n:
                                loaded_signals[target_key] = s_df["signal"].to_numpy(dtype=np.float64) * G_TO_MS2
                        except Exception:
                            pass

            detected_ch = f"sensor_{int(side_match.group(2)) + (4 if side == 'STBD' else 0)}"
            loaded_signals.setdefault(detected_ch, sig)

            for k in SENSOR_KEYS:
                if k in loaded_signals:
                    out[k] = loaded_signals[k]
                    out[f"{k}_mode"] = "real_signal"
                else:
                    out[k] = np.zeros(n, dtype=np.float64)
                    out[f"{k}_mode"] = "empty"
                out[f"{k}_rpm"] = 750.0 if k == "sensor_9" else base_rpm

            out["rpm"] = base_rpm
            out["power_kw"] = 18000.0
            out["running_hours"] = 0.0
            out["engine_room_temp"] = 29.5
            out["sample_rate_hz"] = fs_real
            out["vessel_mode"] = VESSEL_MODE_AZIPOD
            out["timestamp"] = f"{side} | {bname}"
            return out, fs_real

        detected_ch = "sensor_1"
        for k in SENSOR_KEYS:
            if f"/{k}/" in norm_path:
                detected_ch = k
                break

        base_rpm = float(default_rpm)
        for k in SENSOR_KEYS:
            out[k] = sig if k == detected_ch else np.zeros(n, dtype=np.float64)
            out[f"{k}_mode"] = "real_signal" if k == detected_ch else "empty"
            if cfg is not None:
                ch_rpm = cfg.get_channel_rpm(k, base_rpm)
            else:
                prof = cfg.get_profile(k) if cfg is not None else SYSTEM_PROFILES.get(k)
                ch_rpm = base_rpm if (prof is None or prof.uses_main_rpm) else prof.nominal_rpm
            out[f"{k}_rpm"] = float(ch_rpm)

        out["rpm"] = base_rpm
        out["power_kw"] = 0.0
        out["running_hours"] = 0.0
        out["engine_room_temp"] = 35.0
        out["sample_rate_hz"] = fs_real
        out["timestamp"] = os.path.basename(path)
        return out, fs_real

    raise ValueError(f"Неизвестная структура Parquet-файла: {list(df.columns)}")


def load_x5_measurement(
    archive_path: str,
    default_rpm: float = 190.0,
) -> Tuple[pd.DataFrame, float, Dict[str, Any]]:
    """Загружает последний синхронный замер 4 датчиков из архива FAG ProCheck (.x5)."""
    upper_name = os.path.basename(archive_path).upper()
    if "STBD" in upper_name or "_STB" in upper_name or "STB " in upper_name:
        side = "STBD"
    else:
        side = "PORT"

    entries_by_ts: Dict[str, Dict[int, Tuple[np.ndarray, float, float, str]]] = {}
    with zipfile.ZipFile(archive_path, "r") as z:
        names_set = set(z.namelist())
        xml_names = [n for n in names_set if n.endswith("procheck_data_signal.xml")]
        for xname in xml_names:
            try:
                root_elem = ET.fromstring(z.read(xname))
            except Exception:
                continue
            base_bin = xname[:-4]
            bin_name = base_bin + ".bin"
            if bin_name not in names_set:
                bin_name = base_bin + "_timestamp.bin"
            if bin_name not in names_set:
                continue
            try:
                raw_bytes = z.read(bin_name)
                arr_g = np.frombuffer(raw_bytes, dtype="<f8").copy()
            except Exception:
                continue
            if len(arr_g) < 512:
                continue

            for elem in root_elem.iter("tbl_signal_data_element"):
                attrib = elem.attrib
                sid_str = attrib.get("sensor_id")
                m_time = attrib.get("measure_time")
                if not sid_str or not m_time:
                    continue
                try:
                    sid = int(sid_str)
                except ValueError:
                    continue
                if sid not in (1, 2, 3, 4):
                    continue
                try:
                    fs_val = float(attrib.get("sample_rate", "2560.0"))
                except ValueError:
                    fs_val = 2560.0

                rpm_val = 0.0
                for addch in elem.findall(".//tbl_signal_data_addch_element"):
                    if addch.get("add_channel_id") == "1" and addch.get("avg_value"):
                        try:
                            rpm_val = float(addch.get("avg_value"))
                        except ValueError:
                            pass
                if rpm_val <= 0.0 and attrib.get("drehzahl"):
                    try:
                        rpm_val = float(attrib.get("drehzahl")) * 60.0
                    except ValueError:
                        rpm_val = float(default_rpm)
                if rpm_val <= 0.0:
                    rpm_val = float(default_rpm)

                # Ключ группировки по минуте измерения
                ts_key = f"{float(m_time):.4f}" if m_time.replace(".", "", 1).isdigit() else m_time
                entries_by_ts.setdefault(ts_key, {})[sid] = (
                    arr_g * G_TO_MS2,
                    fs_val,
                    rpm_val,
                    _excel_date_to_str(m_time),
                )

    if not entries_by_ts:
        raise ValueError(f"В архиве .x5 не найдено подходящих сигналов вибрации: {archive_path}")

    # Предпочитаем самую свежую группу с максимальным числом датчиков и >= 100 RPM
    def _group_score(item: Tuple[str, Dict[int, Tuple[np.ndarray, float, float, str]]]):
        ts_k, sensors_dict = item
        avg_r = float(np.mean([v[2] for v in sensors_dict.values()]))
        valid_r = 1 if 80.0 <= avg_r <= 300.0 else 0
        return (len(sensors_dict), valid_r, ts_k)

    best_ts_key, best_group = max(entries_by_ts.items(), key=_group_score)
    n_samples = max(len(v[0]) for v in best_group.values())
    fs_real = float(next(iter(best_group.values()))[1])
    if fs_real <= 0:
        fs_real = 2560.0
    measured_rpm = float(np.mean([v[2] for v in best_group.values()]))
    ts_str = next(iter(best_group.values()))[3]

    t = np.linspace(0.0, n_samples / fs_real, n_samples, endpoint=False)
    out = pd.DataFrame({"time_sec": t})
    key_offset = 4 if side == "STBD" else 0
    loaded_keys: List[str] = []

    for k in SENSOR_KEYS:
        out[k] = np.zeros(n_samples, dtype=np.float64)
        out[f"{k}_mode"] = "empty"
        out[f"{k}_rpm"] = 750.0 if k == "sensor_9" else measured_rpm

    for sid, (sig_arr, _, r_val, _) in best_group.items():
        target_key = f"sensor_{sid + key_offset}"
        if len(sig_arr) == n_samples:
            out[target_key] = sig_arr
        else:
            padded = np.zeros(n_samples, dtype=np.float64)
            copy_len = min(len(sig_arr), n_samples)
            padded[:copy_len] = sig_arr[:copy_len]
            out[target_key] = padded
        out[f"{target_key}_mode"] = "real_signal"
        out[f"{target_key}_rpm"] = float(r_val)
        loaded_keys.append(target_key)

    out["rpm"] = measured_rpm
    out["power_kw"] = 18000.0
    out["running_hours"] = 0.0
    out["engine_room_temp"] = 29.5
    out["sample_rate_hz"] = fs_real
    out["vessel_mode"] = VESSEL_MODE_AZIPOD
    out["timestamp"] = f"{side} | {ts_str}"

    meta = {
        "side": side,
        "timestamp": ts_str,
        "rpm": measured_rpm,
        "fs": fs_real,
        "n_samples": n_samples,
        "loaded_keys": sorted(loaded_keys),
    }
    return out, fs_real, meta
