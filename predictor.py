"""Модуль предиктивной аналитики: оценка аномалий, индекса здоровья и остаточного ресурса (RUL)."""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

from config import HardwareConfig
from dsp_diagnostics import DiagnosticResult


@dataclass
class HistoryPoint:
    step_idx: int
    running_hours: float
    timestamp: str
    rms_vel_mms: float
    kurtosis_val: float
    env_peak: float
    crest_factor: float
    health_index: float
    anomaly_score: float


@dataclass
class PredictionResult:
    sensor_key: str
    health_index: float          # 100% = идеально, 0% = критический отказ
    anomaly_score: float         # 0% = норма, 100% = сильная аномалия
    degradation_stage: str       # "Штатно", "Ранняя стадия", "Прогрессирует", "Критическая стадия"
    rul_hours: Optional[float]   # Прогноз остаточного ресурса до порога Зоны D (ч)
    rul_warning_hours: Optional[float]  # Прогноз до порога Зоны C (ч)
    trend_slope_mms_per_100h: float
    forecast_hours: np.ndarray
    forecast_vel_mms: np.ndarray
    summary_text: str


def compute_health_and_anomaly(diag: DiagnosticResult, cfg: HardwareConfig) -> Tuple[float, float]:
    """Вычисляет композитный индекс здоровья (0..100%) и индекс аномалии (0..100%).

    Учитывает системные пороги ISO 20816 / ГОСТ ИСО 10816 / РМРС для конкретного узла СЭУ,
    а также ранние ударные признаки (эксцесс, пик-фактор, спектр огибающей).
    """
    _, _, zone_c_max = cfg.get_iso_thresholds(diag.sensor_key)
    vel_ratio = diag.rms_vel_mms / max(zone_c_max, 1.0)
    kurt_excess = max(diag.kurtosis_val - 3.0, 0.0) / 5.0
    env_max = max(diag.env_bpfo, diag.env_bpfi, diag.env_1x)
    env_score = min(env_max / 1.5, 1.2)
    crest_excess = max(diag.crest_factor - 3.2, 0.0) / 4.5

    raw_risk = 0.55 * vel_ratio + 0.22 * kurt_excess + 0.15 * env_score + 0.08 * crest_excess
    anomaly_score = float(np.clip(raw_risk * 85.0, 0.0, 100.0))
    health_index = float(np.clip(100.0 - anomaly_score, 0.0, 100.0))
    return health_index, anomaly_score


def predict_sensor_failure(
    sensor_key: str,
    latest_diag: DiagnosticResult,
    history: List[HistoryPoint],
    cfg: HardwareConfig,
) -> PredictionResult:
    """Строит тренд деградации и оценивает остаточный ресурс (RUL) до порога Зоны C и Зоны D."""
    health, anomaly = compute_health_and_anomaly(latest_diag, cfg)
    _, zone_b_max, zone_c_max = cfg.get_iso_thresholds(sensor_key)

    if health >= 82.0 and latest_diag.iso_zone in ("A", "B"):
        stage = "Штатно"
    elif health >= 60.0 and latest_diag.iso_zone in ("A", "B"):
        stage = "Ранняя стадия (зарождение дефекта)"
    elif latest_diag.iso_zone == "C" or health >= 30.0:
        stage = "Прогрессирует (планировать ТО)"
    else:
        stage = "Критическая стадия (высокий риск отказа)"

    if len(history) < 3:
        cur_h = history[-1].running_hours if history else 0.0
        return PredictionResult(
            sensor_key=sensor_key,
            health_index=health,
            anomaly_score=anomaly,
            degradation_stage=stage,
            rul_hours=None,
            rul_warning_hours=None,
            trend_slope_mms_per_100h=0.0,
            forecast_hours=np.array([cur_h]),
            forecast_vel_mms=np.array([latest_diag.rms_vel_mms]),
            summary_text="Недостаточно точек истории (<3) для расчёта тренда RUL. Накопите замеры или запустите симуляцию рейса.",
        )

    hours = np.array([p.running_hours for p in history], dtype=np.float64)
    vels = np.array([p.rms_vel_mms for p in history], dtype=np.float64)
    kurts = np.array([p.kurtosis_val for p in history], dtype=np.float64)

    if np.ptp(hours) < 1e-6:
        hours = np.arange(len(history), dtype=np.float64)

    h_rel = hours - hours[0]
    weights = np.linspace(0.4, 1.5, len(hours))
    w_sum = np.sum(weights)
    h_mean = np.sum(weights * h_rel) / w_sum
    v_mean = np.sum(weights * vels) / w_sum

    denom = np.sum(weights * ((h_rel - h_mean) ** 2))
    slope = float(np.sum(weights * (h_rel - h_mean) * (vels - v_mean)) / denom) if denom > 1e-9 else 0.0
    intercept = float(v_mean - slope * h_mean)

    cur_h = hours[-1]
    cur_v = vels[-1]
    slope_per_100h = slope * 100.0

    span = max(float(hours[-1] - hours[0]), 24.0)
    horizon = max(span * 0.65, 120.0)
    f_hours_rel = np.linspace(h_rel[-1], h_rel[-1] + horizon, 30)
    f_hours = hours[0] + f_hours_rel

    accel = 0.0
    if len(vels) >= 6 and slope > 0:
        recent_slope = (vels[-1] - vels[-4]) / max(hours[-1] - hours[-4], 1e-6)
        if recent_slope > slope * 1.15:
            accel = 0.35 * (recent_slope - slope) / max(horizon, 1.0)

    dt_f = f_hours_rel - h_rel[-1]
    base_start = max(cur_v, intercept + slope * h_rel[-1])
    f_vels = np.maximum(0.0, base_start + max(slope, 0.0) * dt_f + accel * (dt_f ** 2))

    def time_to_threshold(threshold: float) -> Optional[float]:
        if cur_v >= threshold:
            return 0.0
        if slope <= 1e-5:
            return None
        idx_cross = np.where(f_vels >= threshold)[0]
        if len(idx_cross) > 0:
            i = int(idx_cross[0])
            return float(max(f_hours[i] - cur_h, 0.0))
        est = (threshold - cur_v) / slope
        return float(min(est, 5000.0))

    rul_warn = time_to_threshold(zone_b_max)
    rul_crit = time_to_threshold(zone_c_max)

    kurt_rising = (len(kurts) >= 4) and (kurts[-1] > 4.2) and (kurts[-1] > np.mean(kurts[:3]) + 0.8)
    if rul_crit == 0.0:
        summary = "КРИТИЧНО: порог Зоны D уже превышен! Требуется немедленное снижение нагрузки / останов и ревизия."
    elif rul_crit is not None and rul_crit <= 48.0:
        summary = f"ОПАСНО: прогнозируемое достижение аварийного порога через ~{rul_crit:.1f} ч. Планируйте ТО в ближайшем порту."
    elif rul_crit is not None and rul_crit <= 200.0:
        summary = f"ВНИМАНИЕ: устойчивый рост вибрации (+{slope_per_100h:.2f} мм/с за 100 ч). Ресурс до Зоны D ~{rul_crit:.0f} ч."
    elif kurt_rising:
        summary = "РАННИЙ ПРОГНОЗ: общий СКЗ ещё в норме, но зафиксирован рост ударного эксцесса (зарождение дефекта)."
    elif slope > 1e-4:
        summary = f"Лёгкий дрейф тренда (+{slope_per_100h:.2f} мм/с за 100 ч). Прогноз ресурса > {rul_crit:.0f} ч." if rul_crit else "Состояние стабильное, тренд роста минимальный."
    else:
        summary = "Деградация не выявлена. Параметры стабильны."

    return PredictionResult(
        sensor_key=sensor_key,
        health_index=health,
        anomaly_score=anomaly,
        degradation_stage=stage,
        rul_hours=rul_crit,
        rul_warning_hours=rul_warn,
        trend_slope_mms_per_100h=slope_per_100h,
        forecast_hours=f_hours,
        forecast_vel_mms=f_vels,
        summary_text=summary,
    )
