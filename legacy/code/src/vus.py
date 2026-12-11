"""VUS-ROC / VUS-PR (Volume Under the Surface).

Paparrizos, Boniol, Palpanas, Tsay, Elmore, Franklin.
"Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection."
PVLDB 15(11): 2774-2787, 2022.

저자 공식 구현(https://github.com/TheDatumOrg/VUS, vus/utils/metrics.py 의
`metricor.RangeAUC_volume_opt`, `range_convers_new`, `new_sequence`, `sequencing` 와
vus/utils/slidingWindows.py 의 `find_length`)을 그대로 옮긴 것이다.
- 계산 로직은 바꾸지 않았다. 원본과 같은 값이 나오는지 검증함 (INFORMATION.md 채점 섹션).
- 바꾼 점: tqdm·pandas·statsmodels 의존성 제거. acf와 argrelextrema는 numpy로 같은 계산을 구현.
- PyPI의 `vus` 패키지는 저자 저장소가 아니고 numpy==1.21.6으로 고정되어 있어 사용하지 않음.

아이디어
    라벨 구간 양옆에 길이 ℓ의 완충 구간(buffer, 경계에서 멀어질수록 sqrt로 줄어드는 부분 정답)을 붙여
    Range-AUC를 계산하고, ℓ을 0부터 최대 길이(sliding window)까지 바꿔 가며 평균한다.
    → 라벨 경계의 애매함·시간 지연에 덜 흔들리는, 임계값 없는 구간형 지표.
"""
import numpy as np


# ---------------------------------------------------------------- vus/utils/metrics.py (metricor)

def range_convers_new(label):
    """0/1 배열 → 0이 아닌 연속 구간 [(시작, 끝), ...] (끝 포함)."""
    label = np.asarray(label)
    nz = np.concatenate([[False], label != 0, [False]])
    edges = np.flatnonzero(nz[1:] != nz[:-1])
    return [(int(s), int(e) - 1) for s, e in zip(edges[::2], edges[1::2])]


def new_sequence(label, sequence_original, window):
    a = max(sequence_original[0][0] - window // 2, 0)
    sequence_new = []
    for i in range(len(sequence_original) - 1):
        if sequence_original[i][1] + window // 2 < sequence_original[i + 1][0] - window // 2:
            sequence_new.append((a, sequence_original[i][1] + window // 2))
            a = sequence_original[i + 1][0] - window // 2
    sequence_new.append((a, min(sequence_original[len(sequence_original) - 1][1] + window // 2, len(label) - 1)))
    return sequence_new


def sequencing(x, L, window=5):
    label = x.copy().astype(float)
    length = len(label)

    s, e, d = np.array(L)[:, :1], np.array(L)[:, 1:], np.arange(1, window // 2 + 1)
    x1, x2, v = (e + d).ravel(), (s - d).ravel(), np.tile(np.sqrt(1 - d / (window)), len(L))
    label += np.bincount(x1[x1 < length], v[x1 < length], length)
    label += np.bincount(x2[x2 >= 0], v[x2 >= 0], length)

    label = np.minimum(np.ones(length), label)
    return label


def range_auc_volume(labels_original, score, window_size, thre=250):
    """metricor.RangeAUC_volume_opt. 반환: (VUS-ROC, VUS-PR)"""
    labels_original = np.asarray(labels_original, dtype=float)
    score = np.asarray(score, dtype=float)

    window_3d = np.arange(0, window_size + 1, 1)
    P = np.sum(labels_original)
    seq = range_convers_new(labels_original)
    l = new_sequence(labels_original, seq, window_size)

    score_sorted = -np.sort(-score)

    auc_3d = np.zeros(window_size + 1)
    ap_3d = np.zeros(window_size + 1)

    N_pred = np.zeros(thre)
    for k, i in enumerate(np.linspace(0, len(score) - 1, thre).astype(int)):
        threshold = score_sorted[i]
        pred = score >= threshold
        N_pred[k] = np.sum(pred)

    thr = score_sorted[np.linspace(0, len(score) - 1, thre).astype(int)]
    region = np.concatenate([np.arange(a, b + 1) for a, b in l])          # points near anomalies
    order = region[np.argsort(-score[region], kind='stable')]            # sorted by decreasing score
    kk = np.searchsorted(-score[order], -thr, side='right')              # nb of region points with score >= thr
    B = np.concatenate([[0], np.cumsum(labels_original[order] > 0)])

    for window in window_3d:
        labels_extended = sequencing(labels_original, seq, window)
        L = new_sequence(labels_extended, seq, window)
        csum = np.concatenate([[0], np.cumsum(np.where(labels_original[order] > 0, 1, labels_extended[order]))])
        seg_max = np.array([score[a:b + 1].max() for a, b in L])

        TF_list = np.zeros((thre + 2, 2))
        Precision_list = np.ones(thre + 1)
        j = thre
        TP = csum[kk]
        P_new = (P + (B[-1] + TP - B[kk])) / 2
        existence = (seg_max[:, None] >= thr).sum(0)
        TF_list[1:-1, 0] = np.minimum(TP / P_new, 1) * (existence / len(L))
        TF_list[1:-1, 1] = (N_pred - TP) / (len(score) - P_new)
        Precision_list[1:] = TP / N_pred

        TF_list[j + 1] = [1, 1]   # otherwise, range-AUC will stop earlier than (1,1)

        width = TF_list[1:, 1] - TF_list[:-1, 1]
        height = (TF_list[1:, 0] + TF_list[:-1, 0]) / 2
        auc_3d[window] = np.dot(width, height)

        width_PR = TF_list[1:-1, 0] - TF_list[:-2, 0]
        height_PR = Precision_list[1:]
        ap_3d[window] = np.dot(width_PR, height_PR)

    return float(sum(auc_3d) / len(window_3d)), float(sum(ap_3d) / len(window_3d))


# ---------------------------------------------------------------- vus/utils/slidingWindows.py

def _acf(x, nlags):
    """statsmodels.tsa.stattools.acf(x, nlags, fft=True) 와 같은 계산 (adjusted=False, 평균 제거)."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, n=2 * n)
    acov = np.fft.irfft(f * np.conj(f), n=2 * n)[:nlags + 1] / n
    return acov / acov[0]


def _local_maxima(a):
    """scipy.signal.argrelextrema(a, np.greater) 와 같음 (양 끝 제외, 엄격한 극대)."""
    return np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] > a[2:])) + 1


def find_length(data):
    """자기상관(ACF)으로 주기를 추정해 VUS의 최대 buffer 길이로 쓴다. 저자 기본 규칙 그대로:
    처음 20,000개, lag 3~400 중 가장 높은 극대. 없거나 범위(3~300) 밖이면 125.
    """
    data = np.asarray(data)
    if data.ndim > 1:
        return 0
    data = data[:min(20000, len(data))]
    base = 3
    auto_corr = _acf(data, nlags=400)[base:]
    local_max = _local_maxima(auto_corr)
    if len(local_max) == 0:
        return 125
    max_local_max = np.argmax([auto_corr[lcm] for lcm in local_max])
    if local_max[max_local_max] < 3 or local_max[max_local_max] > 300:
        return 125
    return int(local_max[max_local_max] + base)
