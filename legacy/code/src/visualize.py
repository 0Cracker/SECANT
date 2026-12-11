"""결과 그림. 계산은 하지 않고 evaluate.py가 넘겨준 배열만 그린다."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils import segments  # noqa: E402


def plot_detection(f, a, kind, title, path):
    """test 구간 한 장 요약.

    위: 실제값(검정)과 예측값(주황), 이상 구간(빨간 띠), "이상" 판정 시점(빨간 점)
    아래: 이상 점수(파랑)와 임계값(빨간 점선)
    """
    ts = f["timestamp"][a["t"]]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})

    actual = a["y"][:, 0]
    ax1.plot(ts, actual, color="black", lw=0.7, label="actual")
    if kind == "forecast":
        ax1.plot(ts, a["out"][:, 0], color="tab:orange", lw=0.7, alpha=0.8, label="predicted")
    elif kind == "reconstruct":   # 복원 기반: 각 윈도우의 마지막 시점 복원값
        ax1.plot(ts, a["out"][:, -1, 0], color="tab:orange", lw=0.7, alpha=0.8, label="reconstructed (last step)")
    ax1.scatter(ts[a["pred"]], actual[a["pred"]], color="red", s=8, zorder=3, label="detected")
    ax1.set_ylabel("value (z-score)")
    ax1.legend(loc="upper left", fontsize=8)

    ax2.plot(ts, a["score"], color="tab:blue", lw=0.7, label="anomaly score")
    ax2.axhline(a["threshold"], color="red", ls="--", lw=1, label=f"threshold = {a['threshold']:.3f}")
    ax2.set_ylabel("score")
    ax2.legend(loc="upper left", fontsize=8)

    for ax in (ax1, ax2):
        for s, e in segments(a["label"]):
            ax.axvspan(ts[s], ts[e - 1], color="red", alpha=0.15, lw=0)

    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_losses(hist, title, path):
    """epoch별 train/val 손실 곡선. val이 다시 오르기 시작하면 overfitting, 둘 다 높으면 underfitting."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(hist["epoch"], hist["train_loss"], label="train")
    ax.plot(hist["epoch"], hist["val_loss"], label="val (normal windows)")
    best = hist.loc[hist["val_loss"].idxmin()]
    ax.axvline(best["epoch"], color="gray", ls="--", lw=0.8, label=f"best epoch {int(best['epoch'])}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE (z-score)")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
