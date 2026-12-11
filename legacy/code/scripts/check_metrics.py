"""채점 지표 검증. 지표 코드를 바꾸면 다시 실행한다.

    docker compose run --rm secant python scripts/check_metrics.py

1. 이상 구간 단위 채점 (Hundman et al. 2018 규칙 + 판정 구간 확장)
2. VUS: src/vus.py(저자 구현 RangeAUC_volume_opt 이식)가 저자 저장소의 단순 반복문 버전
   RangeAUC_volume_opt_mem 을 그대로 옮긴 아래 _reference_volume_mem 과 같은 값을 내는지
3. find_length의 FFT 자기상관이 직접 계산한 자기상관과 같은지
4. 손으로 알 수 있는 경우 (완벽한 점수, 상수 점수)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import event_metrics, expand_predictions  # noqa: E402
from src import vus  # noqa: E402


def _reference_volume_mem(labels_original, score, windowSize, thre=250):
    """저자 저장소 vus/utils/metrics.py 의 metricor.RangeAUC_volume_opt_mem 을 그대로 옮김 (검증용)."""
    window_3d = np.arange(0, windowSize + 1, 1)
    P = np.sum(labels_original)
    seq = vus.range_convers_new(labels_original)
    l = vus.new_sequence(labels_original, seq, windowSize)
    score_sorted = -np.sort(-score)
    auc_3d = np.zeros(windowSize + 1)
    ap_3d = np.zeros(windowSize + 1)
    tp = np.zeros(thre)
    N_pred = np.zeros(thre)
    p = np.zeros((thre, len(score)))
    for k, i in enumerate(np.linspace(0, len(score) - 1, thre).astype(int)):
        threshold = score_sorted[i]
        pred = score >= threshold
        p[k] = pred
        N_pred[k] = np.sum(pred)
    for window in window_3d:
        labels_extended = vus.sequencing(labels_original, seq, window)
        L = vus.new_sequence(labels_extended, seq, window)
        TF_list = np.zeros((thre + 2, 2))
        Precision_list = np.ones(thre + 1)
        j = 0
        for i in np.linspace(0, len(score) - 1, thre).astype(int):
            labels = labels_extended.copy()
            existence = 0
            for seg in L:
                labels[seg[0]:seg[1] + 1] = labels_extended[seg[0]:seg[1] + 1] * p[j][seg[0]:seg[1] + 1]
                if (p[j][seg[0]:(seg[1] + 1)] > 0).any():
                    existence += 1
            for seg in seq:
                labels[seg[0]:seg[1] + 1] = 1
            N_labels = 0
            TP = 0
            for seg in l:
                TP += np.dot(labels[seg[0]:seg[1] + 1], p[j][seg[0]:seg[1] + 1])
                N_labels += np.sum(labels[seg[0]:seg[1] + 1])
            TP += tp[j]
            FP = N_pred[j] - TP
            existence_ratio = existence / len(L)
            P_new = (P + N_labels) / 2
            recall = min(TP / P_new, 1)
            TPR = recall * existence_ratio
            N_new = len(labels) - P_new
            FPR = FP / N_new
            Precision = TP / N_pred[j]
            j += 1
            TF_list[j] = [TPR, FPR]
            Precision_list[j] = Precision
        TF_list[j + 1] = [1, 1]
        width = TF_list[1:, 1] - TF_list[:-1, 1]
        height = (TF_list[1:, 0] + TF_list[:-1, 0]) / 2
        auc_3d[window] = np.dot(width, height)
        width_PR = TF_list[1:-1, 0] - TF_list[:-2, 0]
        height_PR = Precision_list[1:]
        ap_3d[window] = np.dot(width_PR, height_PR)
    return sum(auc_3d) / len(window_3d), sum(ap_3d) / len(window_3d)


def check_event_metrics():
    L = lambda s: np.array([c == "1" for c in s])  # noqa: E731
    label = L("0011100000111000000")
    pred = L("1001111000000001101")
    m = event_metrics(pred, label)                      # 확장 없음
    assert (m["tp"], m["fn"], m["fp"]) == (1, 1, 3), m
    # 확장 buffer=1: [0]→[0,1], [3..6]→[2..7], [15,16]→[14..17], [18]→[17..18] → [14..18]로 합쳐짐
    assert expand_predictions(pred, 1).astype(int).tolist() == [int(c) for c in "1111111100000011111"]
    m = event_metrics(pred, label, buffer=1)
    assert (m["tp"], m["fn"], m["fp"]) == (1, 1, 1), m   # [0..7]은 구간1과 겹침 → FP 아님, [14..18]이 FP 1개
    assert event_metrics(L("0000"), L("0000"))["f1"] == 0.0
    print("event metrics OK")


def check_vus():
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(25):
        n = int(rng.integers(200, 1200))
        lab = np.zeros(n)
        for _ in range(int(rng.integers(1, 4))):
            s = int(rng.integers(0, n - 30))
            lab[s:s + int(rng.integers(1, 120))] = 1
        sc = rng.random(n) + lab * rng.random() * 2
        w = int(rng.integers(0, 60))
        a = vus.range_auc_volume(lab, sc, w)
        b = _reference_volume_mem(lab, sc, w)
        worst = max(worst, abs(a[0] - b[0]), abs(a[1] - b[1]))
    assert worst < 1e-9, worst
    print(f"VUS opt == opt_mem (25 random cases, max |diff| {worst:.1e})")

    lab = np.zeros(500)
    lab[200:260] = 1
    roc, pr = vus.range_auc_volume(lab, lab.copy(), 0)       # 완벽한 점수, buffer 0
    assert roc > 0.99 and pr > 0.99, (roc, pr)
    print(f"VUS perfect score (buffer 0): ROC {roc:.3f}, PR {pr:.3f}")


def check_acf():
    rng = np.random.default_rng(1)
    x = np.sin(np.arange(3000) * 2 * np.pi / 50) + rng.normal(0, 0.3, 3000)
    xc = x - x.mean()
    direct = np.array([np.dot(xc[:len(xc) - k], xc[k:]) for k in range(401)]) / np.dot(xc, xc)
    assert np.allclose(vus._acf(x, 400), direct, atol=1e-10)
    clean = np.sin(np.arange(3000) * 2 * np.pi / 50)
    assert vus.find_length(clean) == 50, vus.find_length(clean)             # 노이즈 없는 주기 50
    assert vus.find_length(clean * 0 + np.arange(3000)) == 125              # 극대 없음 → 기본값 125
    print("ACF == direct computation, find_length(period 50 sine) = 50, no peak → 125")


if __name__ == "__main__":
    check_event_metrics()
    check_vus()
    check_acf()
    print("ALL CHECKS PASSED")
