"""저장된 W26·P3 결과로 보고서 부록 B·D의 Markdown을 출력한다."""

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUBTYPE_RESULTS = ROOT / "results/stat_compare/breakdown/subtypes.json"
GAIN_RESULTS = ROOT / "results/p3/learning_gain.csv"

REPORT_NAMES = {
    "persistence": "지속성",
    "moving_average": "이동평균",
    "calendar_median": "달력 중앙값",
    "segment_statistics": "구간 통계",
    "segstat_calres": "달력 잔차 구간 통계",
    "mlp": "MLP 예측",
    "rnn": "RNN 예측",
    "lstm": "예측 LSTM",
    "mlp_ae": "MLP 오토인코더",
    "lstm_ae": "LSTM 오토인코더",
    "context_lstm": "맥락 LSTM",
    "context_lstm_calendar": "달력 LSTM",
    "context_lstm_lags": "과거 값 LSTM",
    "ae_timecond": "시각 조건부 AE",
    "ae_calres": "달력 잔차 AE",
    "ctx_lstm_ens": "맥락 LSTM 앙상블",
    "ctx_calres_mse": "달력 잔차 예측 LSTM",
    "rolling_z": "Rolling Z-score",
    "stl_resid": "STL 잔차",
    "rolling_stats": "Rolling Statistics",
    "stat_hybrid_fisher": "통계 Hybrid",
    "mixed__fuse_fisher": "Hybrid",
}

SUBTYPE_MODELS = ("rolling_z", "stl_resid", "rolling_stats", "stat_hybrid_fisher",
                  "lstm", "lstm_ae", "mixed__fuse_fisher")
SUBTYPE_NAMES = {
    "level_shift": "수준 이동",
    "amplitude_reduction": "진폭 축소",
    "variance_increase": "분산 증가",
    "seasonal_removal": "일주기 제거",
    "day_profile_swap": "하루 모양 교체",
    "peak_missing": "피크 실종",
    "offpeak_peak": "비피크 시간 피크",
}
QUESTIONS = ("1", "2", "3", "4")


def report_name(code):
    if code.endswith("_untrained"):
        return f"{REPORT_NAMES[code.removesuffix('_untrained')]} (미학습)"
    return REPORT_NAMES[code]


def subtype_name(key):
    kind, _, size = key.partition(":")
    if kind == "global_spike":
        return f"전역 스파이크 {size}σ"
    if kind == "local_spike":
        return f"국소 스파이크 (크기 {size})"
    return SUBTYPE_NAMES[kind]


def markdown_row(values):
    return "| " + " | ".join(map(str, values)) + " |"


def subtype_rows():
    groups = {}
    for row in json.loads(SUBTYPE_RESULTS.read_text(encoding="utf-8")):
        if row["model"] not in SUBTYPE_MODELS:
            continue
        models = groups.setdefault(row["key"], {})
        if row["model"] in models:
            raise ValueError(f"중복 세부 유형 결과: {row['key']}, {row['model']}")
        models[row["model"]] = row
    if len(groups) != 15 or any(models.keys() != set(SUBTYPE_MODELS) for models in groups.values()):
        raise ValueError("세부 유형 결과가 15개 유형 × 7개 방식과 일치하지 않습니다")
    return groups


def subtype_table(groups, metric, source_field, heading):
    yield f"**{heading}**\n"
    yield markdown_row(("유형", "세부 유형", "원천 수", *(report_name(model) for model in SUBTYPE_MODELS)))
    yield markdown_row(("---", "---", *("---:" for _ in range(1 + len(SUBTYPE_MODELS)))))
    for key, models in groups.items():
        rows = [models[model] for model in SUBTYPE_MODELS]
        kinds = {row["kind"] for row in rows}
        sources = {row[source_field] for row in rows}
        if len(kinds) != 1 or len(sources) != 1:
            raise ValueError(f"방식별 유형 또는 원천 수 불일치: {key}, {metric}")
        best = max(row[metric] for row in rows)
        cells = [f"**{row[metric]:.3f}**" if row[metric] == best else f"{row[metric]:.3f}" for row in rows]
        yield markdown_row((kinds.pop(), subtype_name(key), sources.pop(), *cells))


def gain_table():
    groups = {}
    with GAIN_RESULTS.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            results = groups.setdefault(row["candidate"], {})
            if row["rq"] in results:
                raise ValueError(f"중복 학습 이득 결과: {row['candidate']}, RQ{row['rq']}")
            results[row["rq"]] = row
    if len(groups) != 29 or any(results.keys() != set(QUESTIONS) for results in groups.values()):
        raise ValueError("학습 이득 결과가 29개 탐지기 × 4개 연구 질문과 일치하지 않습니다")

    yield markdown_row(("탐지기", "코드 이름", *(f"RQ{rq}" for rq in QUESTIONS)))
    yield markdown_row(("---", "---", *("---:" for _ in QUESTIONS)))
    positive_lower_bounds = 0
    for model, results in groups.items():
        cells = []
        for rq in QUESTIONS:
            row = results[rq]
            low, high = json.loads(row["ci95"])
            positive_lower_bounds += low is not None and low > 0
            interval = f"[{low:+.3f}, {high:+.3f}]" if low is not None else "[—, —]"
            cells.append(f"{float(row['difference']):+.3f} {interval}")
        yield markdown_row((report_name(model), f"`{model}`", *cells))

    total = sum(map(len, groups.values()))
    yield f"\n반올림 전 값으로 95% 신뢰구간 하한이 0을 넘는 칸은 **{total}개 중 {positive_lower_bounds}개**였다."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("B", "D"), help="지정한 부록의 표만 출력")
    section = parser.parse_args().section
    if section in (None, "B"):
        groups = subtype_rows()
        print("\n".join(subtype_table(groups, "pr_auc", "sources", "시점 PR-AUC")))
        print()
        print("\n".join(subtype_table(groups, "event_recall", "recall_sources", "사건 재현율")))
    if section is None:
        print()
    if section in (None, "D"):
        print("\n".join(gain_table()))


if __name__ == "__main__":
    main()
