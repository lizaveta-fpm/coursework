from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import experiment as ex
from experiment import FOREST, HUMIDITY, KNN, METHODS, SCENARIOS, TEMP

DATA = Path(__file__).parent / "data" / "telemetry_5min.csv"
SOURCE = "https://www.kaggle.com/datasets/garystafford/environmental-sensor-data-132k"
STEP = pd.Timedelta("5min")

# Цвет закреплён за методом и не зависит от того, какие методы показаны.
COLORS = {FOREST: "#257de0", TEMP: "#f47230", HUMIDITY: "#00b894", KNN: "#f2a600"}
INK, MUTED, ALARM, BAND = "#1f2d3d", "#8593a1", "#ec4647", "#e8a14b"
CHANNELS = {"temp": ("Температура", "°C"), "humidity": ("Влажность", "%")}
RULE_CHANNEL = {TEMP: "temp", HUMIDITY: "humidity"}  # пороговые правила смотрят в один канал

RAW_ROWS, DEVICE_ROWS = 405_184, 187_451  # из описания набора и отбора устройства (глава 3)


def number(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def minutes(opened, mask):
    return int((pd.Timestamp(opened) - mask[0]).total_seconds() / 60)


# ---------- расчёты с кэшем ----------

@st.cache_resource(show_spinner=False)
def series():
    return pd.read_csv(DATA, index_col="time", parse_dates=["time"], float_precision="round_trip")


@st.cache_resource(max_entries=5, show_spinner=False)
def detectors(neighbors):
    return ex.Detectors(series(), neighbors)


@st.cache_data(max_entries=12, show_spinner=False)
def analyse(scenario, scale, neighbors):
    fitted = detectors(neighbors)
    trial = ex.make_trial(series(), SCENARIOS[scenario], scale)
    return trial, fitted.score(trial.test), fitted.calibration_scores


@st.cache_data(max_entries=6, show_spinner=False)
def repeated(scenario, scale, neighbors, draws, quantile):
    table = ex.robustness(series(), detectors(neighbors), SCENARIOS[scenario], scale, draws, quantile=quantile)
    return ex.summarize(table)


# ---------- графики ----------

def telemetry_plot(trial, frame, score, threshold, starts, method):
    scenario = trial.scenario
    primary = scenario.channel
    secondary = "humidity" if primary == "temp" else "temp"
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        row_heights=[0.40, 0.22, 0.38])

    def line(row, y, name, color, dash="solid", width=2):
        fig.add_trace(go.Scatter(x=y.index, y=y, mode="lines", name=name,
                                 line=dict(color=color, width=width, dash=dash)), row=row, col=1)

    name, unit = CHANNELS[primary]
    line(1, trial.original.loc[frame.index], "Исходный ряд", MUTED, "dot", 1.5)
    line(1, frame[primary], f"{name} с отклонением", INK)
    line(2, frame[secondary], CHANNELS[secondary][0], "#5b7083")
    line(3, score, method, COLORS[method])
    fig.add_hline(y=threshold, line_color=ALARM, line_dash="dash", line_width=1.5, row=3, col=1)
    if method in RULE_CHANNEL:
        fig.add_hline(y=threshold, line_color=ALARM, line_dash="dash", line_width=1.5,
                      row=1 if RULE_CHANNEL[method] == primary else 2, col=1)
    opened = score.loc[score.index.isin(starts)]
    fig.add_trace(go.Scatter(x=opened.index, y=opened, mode="markers", name="Открытие тревоги",
                             marker=dict(color=ALARM, size=10, symbol="diamond",
                                         line=dict(color="white", width=2))), row=3, col=1)
    for mask in trial.masks:
        if mask[0] <= frame.index[-1] and mask[-1] >= frame.index[0]:
            fig.add_vrect(x0=mask[0] - STEP / 2, x1=mask[-1] + STEP / 2,
                          line_width=0, fillcolor=BAND, opacity=0.16, layer="below")
    score_unit = CHANNELS[RULE_CHANNEL[method]][1] if method in RULE_CHANNEL else "Оценка"
    for row, label in enumerate([unit, CHANNELS[secondary][1], score_unit], 1):
        fig.update_yaxes(title_text=label, row=row, col=1, gridcolor="#e6eaee", zeroline=False)
    fig.update_xaxes(title_text="Время, UTC", row=3, col=1, gridcolor="#e6eaee", tickformat="%d.%m<br>%H:%M")
    fig.update_layout(height=580, hovermode="x unified", margin=dict(l=8, r=12, t=36, b=8),
                      plot_bgcolor="white", legend=dict(orientation="h", y=1.07, x=0))
    return fig


def robustness_plot(summary):
    fig = go.Figure()
    for name, row in summary.iterrows():
        fig.add_trace(go.Scatter(
            x=[row.f1_mean], y=[name], mode="markers", name=name,
            marker=dict(color=COLORS[name], size=13, line=dict(color="white", width=2)),
            error_x=dict(type="data", symmetric=False, array=[row.f1_max - row.f1_mean],
                         arrayminus=[row.f1_mean - row.f1_min], color=COLORS[name], thickness=2.5, width=0),
            hovertemplate=f"{name}<br>среднее F1 {number(row.f1_mean)}<br>"
                          f"от {number(row.f1_min)} до {number(row.f1_max)}<extra></extra>"))
    fig.update_xaxes(title_text="F1 по интервалам: среднее и размах по повторам", range=[-0.04, 1],
                     gridcolor="#e6eaee", zeroline=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=290, margin=dict(l=8, r=12, t=8, b=8), plot_bgcolor="white",
                      showlegend=False)
    return fig


# ---------- страница ----------

st.set_page_config(page_title="Мониторинг микроклимата", layout="wide")
st.markdown("<style>.block-container{padding-top:2.2rem;max-width:1280px}"
            "[data-testid=stMetricValue]{font-size:1.7rem}</style>", unsafe_allow_html=True)

with st.sidebar:
    st.header("Параметры опыта")
    scenario_key = st.radio("Тип отклонения", list(SCENARIOS), format_func=lambda k: SCENARIOS[k].title)
    scenario = SCENARIOS[scenario_key]
    method = st.selectbox("Детектор на графике", METHODS)
    scale = st.slider("Сила отклонения", 0.25, 2.0, 1.0, 0.25,
                      help="Множитель к амплитудам эпизодов. Значение 1,00 соответствует таблицам курсовой.")
    percentile = st.slider("Процентиль калибровки", 90, 100, 99,
                           help="Порог каждого метода — этот процентиль оценок на калибровочной части ряда.")
    neighbors = st.select_slider("Число соседей kNN", options=[3, 5, 7, 11, 15], value=5)
    st.divider()
    st.caption("Датчик b8:27:eb:bf:9d:51 · шаг 5 минут")
    st.link_button("Источник данных на Kaggle", SOURCE)

st.title("Мониторинг микроклимата")
st.write("Температура и влажность записаны физическим IoT-датчиком. В тестовый отрезок внесены шесть эпизодов: "
         f"{scenario.title.lower()}, амплитуда от {number(min(scenario.amplitudes) * scale, 2)} "
         f"до {number(max(scenario.amplitudes) * scale, 2)} {scenario.unit}.")

with st.spinner("Расчёт оценок аномальности…"):
    trial, scores, calibration = analyse(scenario_key, scale, neighbors)
thresholds = calibration.quantile(percentile / 100)
results = {name: ex.evaluate(scores[name], thresholds[name], trial.truth, trial.masks) for name in METHODS}
result = results[method]
flag = scores[method].gt(thresholds[method]).astype("boolean").where(scores[method].notna())
starts = ex.events(flag)
found = sum(t is not None for t in result["event_starts"])
count = len(trial.masks)

overview, comparison, stability, journal = st.tabs(
    ["Телеметрия", "Сравнение методов", "Устойчивость", "Журнал тревог"])

with overview:
    cards = st.columns(4)
    values = [("Обнаружено эпизодов", f"{found} из {count}"),
              ("Тревог вне эпизодов", result["opens_outside_events"]),
              ("F1 по интервалам", number(result["f1"])),
              ("Порог", number(thresholds[method]))]
    for column, (label, value) in zip(cards, values):
        column.container(border=True).metric(label, value)
    window = st.selectbox("Участок графика", range(count + 1), format_func=lambda i:
                          "Весь тестовый период" if i == 0 else
                          f"Эпизод {i} · {trial.masks[i-1][0]:%d.%m %H:%M} UTC · "
                          f"+{number(trial.amplitudes[i-1] * scale, 2)} {scenario.unit}")
    shown = trial.test
    if window:
        mask = trial.masks[window - 1]
        shown = trial.test.loc[mask[0] - 6 * STEP: mask[-1] + 6 * STEP]
        opened = result["event_starts"][window - 1]
        if opened:
            st.write(f"{method} открыл тревогу через {minutes(opened, mask)} мин после начала эпизода.")
        else:
            st.write(f"{method} пропустил этот эпизод при выбранном пороге.")
    st.plotly_chart(telemetry_plot(trial, shown, scores.loc[shown.index, method], thresholds[method],
                                   starts, method), width="stretch")
    st.caption("Цветные полосы — заданные эпизоды. Красный пунктир — порог. Ромбы — моменты открытия тревоги. "
               "Показатели над графиком рассчитаны по всему тестовому отрезку.")

with comparison:
    st.subheader("Качество обнаружения на тестовом отрезке")
    table = [{"Метод": name, "Порог": number(r["threshold"]), "Точность¹": number(r["precision"]),
              "Полнота": number(r["recall"]), "F1": number(r["f1"]),
              f"Эпизодов из {count}": sum(t is not None for t in r["event_starts"]),
              "Тревог вне эпизодов": r["opens_outside_events"]} for name, r in results.items()]
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption("¹ Доля верно отмеченных интервалов среди всех отмеченных. Эпизод засчитан, если тревога "
               "открылась внутри размеченной последовательности.")
    st.subheader("Задержка открытия тревоги по эпизодам")
    rows = []
    for i, mask in enumerate(trial.masks):
        row = {"Эпизод": i + 1, "Начало, UTC": mask[0].strftime("%d.%m %H:%M"),
               f"Амплитуда, {scenario.unit}": number(trial.amplitudes[i] * scale, 2)}
        for name, r in results.items():
            opened = r["event_starts"][i]
            row[name] = f"{minutes(opened, mask)} мин" if opened else "Пропуск"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Задержка отсчитывается от первой изменённой точки.")
    with st.expander("Данные и условия эксперимента"):
        fitted = detectors(neighbors)
        st.write(f"Из {RAW_ROWS:,} записей набора Environmental Sensor Telemetry Data выбраны {DEVICE_ROWS:,} "
                 f"измерений одного датчика, после агрегации получено {len(series()):,} пятиминутных интервалов."
                 .replace(",", " "))
        st.write(f"Первые 60 % ряда отведены под обучение, следующие 20 % под калибровку порогов, последние 20 % "
                 f"под проверку. После расчёта разности температур доступны {len(fitted.train)} обучающих, "
                 f"{len(fitted.calibration)} калибровочных и {len(trial.test.dropna())} тестовых интервалов.")
        st.write("Isolation Forest и kNN используют температуру, влажность и разность двух соседних значений "
                 "температуры (для kNN признаки стандартизованы по обучающей части). Пороговые правила смотрят "
                 "в один канал. Пороги получены до внесения эпизодов.")

with stability:
    st.subheader("Устойчивость к расстановке эпизодов")
    st.write("Опыт повторяется со случайным расположением шести эпизодов и случайным порядком амплитуд. "
             "Пороги и модели остаются теми же, меняется только то, где и в каком порядке вносится отклонение.")
    draws = st.select_slider("Число повторов", options=[50, 100, 200], value=100)
    with st.spinner("Повторные прогоны…"):
        summary = repeated(scenario_key, scale, neighbors, draws, percentile / 100)
    st.plotly_chart(robustness_plot(summary), width="stretch")
    st.dataframe(pd.DataFrame({
        "Метод": summary.index,
        "F1, среднее": [number(v) for v in summary.f1_mean],
        "Стандартное отклонение": [number(v) for v in summary.f1_std],
        "Наименьшее": [number(v) for v in summary.f1_min],
        "Наибольшее": [number(v) for v in summary.f1_max],
        f"Эпизодов из {count}": [number(v, 2) for v in summary.episodes_mean],
        "Тревог вне эпизодов": [number(v, 2) for v in summary.outside_mean]}),
        hide_index=True, width="stretch")
    st.caption("Точка — среднее F1, линия — от наименьшего до наибольшего значения среди повторов.")

with journal:
    st.subheader(f"Открытия тревог · {method}")
    st.write("Два последовательных превышения порога открывают тревогу, два последовательных интервала "
             "на уровне порога или ниже её закрывают.")
    channel_name, channel_unit = CHANNELS[scenario.channel]
    log = []
    for time in starts:
        event = next((i for i, m in enumerate(trial.masks, 1) if m[0] <= time <= m[-1]), None)
        log.append({"Открыта, UTC": time.strftime("%Y-%m-%d %H:%M"),
                    f"{channel_name}, {channel_unit}": round(trial.test.at[time, scenario.channel], 2),
                    "Оценка": round(scores.at[time, method], 4), "Эпизод": str(event) if event else "Вне эпизода"})
    if log:
        st.dataframe(pd.DataFrame(log), hide_index=True, width="stretch")
    else:
        st.info("При этих параметрах тревог за тестовый период нет.")
    export = trial.test.assign(score=scores[method], threshold=thresholds[method], flagged=flag,
                               alarm_opened=trial.test.index.isin(starts), detector=method)
    st.download_button("Скачать тестовый ряд с решениями (CSV)", export.to_csv(index_label="time_utc").encode("utf-8-sig"),
                       file_name="telemetry_results.csv", mime="text/csv")
