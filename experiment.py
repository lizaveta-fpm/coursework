import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from my_knn_library import KNNAnomalyDetector

PROFILE = np.array([0.25, 0.55, 0.80, 1.0, 1.0, 1.0, 0.65, 0.30])
SEED = 42
QUANTILE = 0.99
EPISODES = 6
GAP = 12  # минимальный зазор между эпизодами при случайной расстановке

FOREST, TEMP, HUMIDITY, KNN = (
    "Isolation Forest", "Температурный порог", "Порог по влажности", "kNN")
METHODS = (FOREST, TEMP, HUMIDITY, KNN)


@dataclass(frozen=True)
class Scenario:
    """Тип внесённого отклонения: в какой канал и с какими амплитудами."""
    key: str
    title: str
    channel: str
    unit: str
    amplitudes: tuple


SCENARIOS = {
    "heating": Scenario("heating", "Нагрев воздуха", "temp", "°C",
                        (4.0, 2.5, 1.2, 3.5, 1.5, 2.2)),
    "drift": Scenario("drift", "Дрейф датчика влажности", "humidity", "%",
                      (9.0, 6.0, 4.0, 8.0, 5.0, 7.0)),
}


# ---------- данные ----------

def read_data(path):
    columns = ["ts", "device", "temp", "humidity"]
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive, archive.open("iot_telemetry_data.csv") as stream:
            return pd.read_csv(stream, usecols=columns)
    return pd.read_csv(path, usecols=columns)


def aggregate(raw):
    """Медианы по пятиминутным интервалам для самого частого устройства."""
    device = raw["device"].value_counts().index[0]
    data = raw.loc[raw["device"].eq(device), ["ts", "temp", "humidity"]].dropna()
    data["time"] = pd.to_datetime(data.pop("ts"), unit="s", utc=True)
    bins = data.set_index("time").sort_index().resample("5min", closed="left", label="right").median()
    return bins, device, len(data)


def load_bins(path):
    """Пятиминутный ряд и сведения об источнике (для готового CSV их нет)."""
    with open(path, "rb") as stream:
        is_bins = path.suffix.lower() == ".csv" and stream.readline().startswith(b"time,")
    if is_bins:
        bins = pd.read_csv(path, index_col="time", parse_dates=["time"], float_precision="round_trip")
        return bins, {}
    raw = read_data(path)
    bins, device, rows = aggregate(raw)
    return bins, {"input_rows": len(raw), "device": device, "device_rows": rows}


def features(series):
    values = series.copy()
    values["delta"] = values["temp"].diff()
    return values


def split_points(size):
    return int(size * 0.60), int(size * 0.80)


# ---------- детекторы ----------

class Detectors:
    """Четыре детектора, обученные на первых 60 % ряда.

    Пороги берутся по калибровочным оценкам (следующие 20 %) до внесения
    эпизодов, поэтому не зависят от сценария и расстановки.
    """

    def __init__(self, bins, neighbors=5):
        first, second = split_points(len(bins))
        clean = features(bins)
        self.train = clean.iloc[:first].dropna()
        self.calibration = clean.iloc[first:second].dropna()
        self.forest = IsolationForest(n_estimators=150, max_samples=256,
                                      random_state=SEED, n_jobs=1).fit(self.train)
        self.scaler = StandardScaler().fit(self.train)
        self.knn = KNNAnomalyDetector(n_neighbors=neighbors).fit(self.scaler.transform(self.train))
        self.calibration_scores = self.score(self.calibration)

    def score(self, frame):
        """Оценки аномальности: чем больше, тем подозрительнее. Строки без признаков дают NaN."""
        valid = frame.dropna()
        scores = pd.DataFrame(np.nan, index=frame.index, columns=list(METHODS))
        scores.loc[valid.index, FOREST] = -self.forest.score_samples(valid)
        scores.loc[valid.index, TEMP] = valid["temp"]
        scores.loc[valid.index, HUMIDITY] = valid["humidity"]
        scores.loc[valid.index, KNN] = self.knn.score_samples(self.scaler.transform(valid))
        return scores

    def thresholds(self, quantile=QUANTILE):
        return self.calibration_scores.quantile(quantile)


# ---------- внесение эпизодов ----------

def default_starts(bins, second):
    """Шесть эпизодов через примерно равные промежутки тестового отрезка."""
    starts = []
    for fraction in np.arange(1, EPISODES + 1) / (EPISODES + 1):
        start = second + int((len(bins) - second) * fraction)
        for candidate in range(start, min(start + 12, len(bins) - len(PROFILE))):
            if _complete(bins, candidate):
                starts.append(candidate)
                break
        else:
            raise ValueError("No complete interval for the injected event")
    return starts


def random_starts(bins, second, rng):
    """Случайная расстановка без пересечений: между эпизодами не меньше GAP интервалов."""
    span = len(PROFILE) + GAP
    room = len(bins) - 2 - len(PROFILE) - (second + 2) - (EPISODES - 1) * span
    while True:
        base = np.sort(rng.choice(room, size=EPISODES, replace=False))
        starts = [int(b) + second + 2 + i * span for i, b in enumerate(base)]
        if all(_complete(bins, s) for s in starts):
            return starts


def _complete(bins, start):
    return bool(bins.iloc[start - 2:start + len(PROFILE) + 2].notna().all().all())


@dataclass
class Trial:
    """Тестовый отрезок с внесёнными эпизодами."""
    test: pd.DataFrame      # признаки после внесения эпизодов
    original: pd.Series     # исходный ряд канала, в который вносились эпизоды
    truth: pd.Series        # метки внесённых интервалов
    masks: list             # индексы времени каждого эпизода
    amplitudes: tuple
    scenario: Scenario
    scale: float


def make_trial(bins, scenario, scale=1.0, starts=None, amplitudes=None):
    _, second = split_points(len(bins))
    starts = default_starts(bins, second) if starts is None else starts
    amplitudes = scenario.amplitudes if amplitudes is None else tuple(amplitudes)
    modified = bins.copy()
    truth = pd.Series(False, index=bins.index)
    masks = []
    for start, amplitude in zip(starts, amplitudes):
        mask = bins.index[start:start + len(PROFILE)]
        modified.loc[mask, scenario.channel] += scale * amplitude * PROFILE
        truth.loc[mask] = True
        masks.append(mask)
    return Trial(features(modified).iloc[second:], bins[scenario.channel].iloc[second:],
                 truth.iloc[second:], masks, amplitudes, scenario, scale)


# ---------- показатели ----------

def events(flagged):
    """Тревога открывается после двух превышений подряд и закрывается после двух подряд ниже порога."""
    opened = []
    positives = 0
    negatives = 0
    active = False
    for time, value in flagged.items():
        if pd.isna(value):
            positives = 0
            negatives = 0
            continue
        if value:
            positives += 1
            negatives = 0
            if not active and positives == 2:
                active = True
                opened.append(time)
        else:
            positives = 0
            negatives += 1
            if active and negatives == 2:
                active = False
    return opened


def evaluate(score, threshold, truth, masks):
    flag = score.gt(threshold)
    valid = score.notna()
    true = truth.loc[valid]
    predicted = flag.loc[valid]
    precision, recall, f1, _ = precision_recall_fscore_support(
        true, predicted, average="binary", zero_division=0
    )
    times = events(flag.astype("boolean").where(valid))
    starts = []
    for mask in masks:
        inside = [t for t in times if mask[0] <= t <= mask[-1]]
        starts.append(inside[0].isoformat() if inside else None)
    return {
        "threshold": float(threshold), "tp": int((true & predicted).sum()),
        "fp": int((~true & predicted).sum()), "fn": int((true & ~predicted).sum()),
        "tn": int((~true & ~predicted).sum()), "precision": float(precision),
        "recall": float(recall), "f1": float(f1),
        "average_precision": float(average_precision_score(true, score.loc[valid])),
        "event_starts": starts,
        "opens_outside_events": sum(not any(m[0] <= t <= m[-1] for m in masks) for t in times),
    }


def evaluate_all(detectors, trial, quantile=QUANTILE):
    """Оценки и показатели всех методов на одном испытании."""
    scores = detectors.score(trial.test)
    thresholds = detectors.thresholds(quantile)
    results = {name: evaluate(scores[name], thresholds[name], trial.truth, trial.masks)
               for name in METHODS}
    return scores, thresholds, results


def robustness(bins, detectors, scenario, scale=1.0, draws=200, seed=SEED, quantile=QUANTILE):
    """Повтор опыта со случайной расстановкой и случайным порядком амплитуд."""
    _, second = split_points(len(bins))
    rng = np.random.default_rng(seed)
    rows = []
    for draw in range(draws):
        starts = random_starts(bins, second, rng)
        trial = make_trial(bins, scenario, scale, starts, rng.permutation(scenario.amplitudes))
        _, _, results = evaluate_all(detectors, trial, quantile)
        for name, r in results.items():
            rows.append({"draw": draw, "method": name, "f1": r["f1"],
                         "episodes": sum(t is not None for t in r["event_starts"]),
                         "outside": r["opens_outside_events"]})
    return pd.DataFrame(rows)


def summarize(table):
    """Среднее и разброс показателей по повторам для каждого метода."""
    grouped = table.groupby("method")
    summary = pd.DataFrame({
        "f1_mean": grouped["f1"].mean(), "f1_std": grouped["f1"].std(ddof=1),
        "f1_min": grouped["f1"].min(), "f1_max": grouped["f1"].max(),
        "episodes_mean": grouped["episodes"].mean(), "outside_mean": grouped["outside"].mean(),
    })
    return summary.loc[list(METHODS)]


# ---------- запуск из командной строки ----------

def run(path, output, draws):
    bins, source = load_bins(path)
    detectors = Detectors(bins)
    first, second = split_points(len(bins))
    metrics = {
        "python_packages": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **source,
        "bins": len(bins), "empty_bins": int(bins["temp"].isna().sum()),
        "splits": [len(detectors.train), len(detectors.calibration), len(features(bins).iloc[second:].dropna())],
        "range": [bins.index[0].isoformat(), bins.index[-1].isoformat()],
        "split_at": [bins.index[first].isoformat(), bins.index[second].isoformat()],
        "quantile": QUANTILE,
    }
    output.mkdir(parents=True, exist_ok=True)
    for scenario in SCENARIOS.values():
        trial = make_trial(bins, scenario)
        scores, _, results = evaluate_all(detectors, trial)
        metrics[scenario.key] = {
            "events": [{"start": m[0].isoformat(), "end": m[-1].isoformat(), "amplitude": a}
                       for m, a in zip(trial.masks, trial.amplitudes)],
            "methods": results,
        }
        series = trial.test.assign(**{f"original_{scenario.channel}": trial.original, "injected": trial.truth})
        series.join(scores.add_prefix("score_")).to_csv(
            output / f"test_series_{scenario.key}.csv", index_label="timestamp")
        repeated = robustness(bins, detectors, scenario, draws=draws)
        metrics[scenario.key]["robustness"] = {
            "draws": draws, "summary": summarize(repeated).round(4).to_dict("index")}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="Kaggle ZIP, iot_telemetry_data.csv или data/telemetry_5min.csv")
    parser.add_argument("--output", type=Path, default=Path("experiment_results"))
    parser.add_argument("--draws", type=int, default=200, help="число повторов со случайной расстановкой")
    args = parser.parse_args()
    run(args.dataset, args.output, args.draws)
