"""NAB 저장소에서 CPU 사용률 CSV와 이상 구간 라벨 JSON을 data/raw/ 로 내려받는 스크립트.

    docker compose run --rm secant python scripts/download_nab.py

- 재현성을 위해 NAB 커밋을 고정한다.
- 라벨 JSON의 파일 목록 중 이름에 'cpu_utilization'이 들어간 CSV만 받는다.
- NAB와 같은 폴더 구조로 저장한다 (예: data/raw/realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv).
- 이미 받은 파일은 건너뛴다.
"""
import json
import urllib.request
from pathlib import Path

NAB_COMMIT = "ea702d75cc2258d9d7dd35ca8e5e2539d71f3140"
BASE_URL = f"https://raw.githubusercontent.com/numenta/NAB/{NAB_COMMIT}"
LABEL_FILE = "labels/combined_windows.json"
POINT_LABEL_FILE = "labels/combined_labels.json"   # 이상 시점(구간의 기준점). 탐지 지연 계산에 사용
KEYWORD = "cpu_utilization"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def download(remote_path, local_path):
    """NAB 저장소의 remote_path를 data/raw/local_path 로 저장한다."""
    out = RAW_DIR / local_path
    if out.exists():
        print(f"skip      {local_path}")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{BASE_URL}/{remote_path}", timeout=30) as resp:
        out.write_bytes(resp.read())
    print(f"download  {local_path}")
    return out


def main():
    label_path = download(LABEL_FILE, LABEL_FILE)
    download(POINT_LABEL_FILE, POINT_LABEL_FILE)
    windows = json.loads(label_path.read_text())

    files = sorted(name for name in windows if KEYWORD in name)
    for name in files:
        download(f"data/{name}", name)   # NAB에서는 data/ 아래, 우리는 data/raw/ 바로 아래

    print(f"\n{len(files)} files in {RAW_DIR}")


if __name__ == "__main__":
    main()
