"""UCR Time Series Anomaly Archive 다운로드 (사전학습 실험용, 압축 파일 184MB).

    python scripts/download_ucr.py

data/raw/ucr/files/ 에 250개 txt 파일만 풀어 둔다. 출처: Wu & Keogh (TKDE 2021),
https://www.cs.ucr.edu/~eamonn/time_series_data_2018/
"""
import zipfile

import requests

from src.utils import ROOT

URL = "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip"
OUT = ROOT / "data" / "raw" / "ucr"
INNER = "AnomalyDatasets_2021/UCR_TimeSeriesAnomalyDatasets2021/FilesAreInHere/UCR_Anomaly_FullData/"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    zpath = OUT / URL.rsplit("/", 1)[1]
    if not zpath.exists():
        print(f"downloading {URL}")
        with requests.get(URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(zpath, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    (OUT / "files").mkdir(exist_ok=True)
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            if info.filename.startswith(INNER) and info.filename.endswith(".txt"):
                name = info.filename.rsplit("/", 1)[1]
                (OUT / "files" / name).write_bytes(z.read(info))
                n += 1
    print(f"extracted {n} files to {(OUT / 'files').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
