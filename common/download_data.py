"""
common/download_data.py - Downloading the data from the official sources
=========================================================================
Part: data collection and preparation (BENZETTA Sami)

    python main.py download            # everything
    python -m common.download_data --only kaggle

1. US EPA AQS: NATIONAL hourly files for PM2.5 (88101) and NO2 (42602),
   2013-2018, filtered on the fly to Minneapolis-Saint Paul (state 27,
   counties 053 and 123). Several tens of MB per file.
2. UCI Metro Interstate Traffic Volume (real I-94 traffic).
3. Kaggle: Air Quality Data in India and Urban Traffic Density (public
   Kaggle download link; if it asks for an account, download the files
   manually from Kaggle and put them in data/raw/).
Files that already exist are not downloaded again.
"""
from __future__ import annotations

import argparse
import gzip
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

REQUIRED_EPA_COLUMNS = [
    "State Code", "County Code", "Site Num", "Parameter Code", "POC",
    "Latitude", "Longitude", "Parameter Name", "Date Local", "Time Local",
    "Date GMT", "Time GMT", "Sample Measurement", "Units of Measure",
    "Method Name", "County Name",
]


def download(url: str, dest: Path) -> Path:
    """Download with progress; skipped if the file already exists."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [already present] {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  Downloading: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
        total, done = int(resp.headers.get("Content-Length", 0)), 0
        while chunk := resp.read(1024 * 1024):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="")
    print()
    tmp.replace(dest)
    return dest


def filter_epa_zip(zip_path: Path, state: str, counties: tuple[str, ...]) -> pd.DataFrame:
    """Reads the CSV of an EPA ZIP in chunks and keeps the wanted state / counties."""
    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        with zf.open(name) as fh:
            parts = []
            for i, chunk in enumerate(pd.read_csv(fh, dtype=str, chunksize=500_000)):
                if i == 0:
                    missing = [c for c in REQUIRED_EPA_COLUMNS if c not in chunk.columns]
                    if missing:
                        raise ValueError(f"Columns missing in {zip_path.name}: {missing}")
                keep = (chunk["State Code"].str.zfill(2) == state) & \
                       chunk["County Code"].str.zfill(3).isin(counties)
                if keep.any():
                    parts.append(chunk.loc[keep, REQUIRED_EPA_COLUMNS])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=REQUIRED_EPA_COLUMNS)


def fetch_epa(param: str, out_file: Path, keep_zips: bool = False) -> None:
    if out_file.exists():
        print(f"  [already present] {out_file.name}")
        return
    frames = []
    for year in config.STUDY_YEARS:
        zpath = config.RAW_DIR / "_epa_zips" / f"hourly_{param}_{year}.zip"
        try:
            download(f"{config.EPA_BASE_URL}/hourly_{param}_{year}.zip", zpath)
            df = filter_epa_zip(zpath, config.STATE_CODE, config.COUNTY_CODES)
            print(f"    {year}: {len(df):,} measurements kept")
            frames.append(df)
        except Exception as exc:                     # carry on with the other years
            print(f"    Failed for {year}: {exc} - run the script again")
        finally:
            if not keep_zips and zpath.exists():
                zpath.unlink()
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(out_file, index=False)
        print(f"  saved {out_file.name}")


def fetch_uci() -> None:
    if config.TRAFFIC_FILE.exists():
        print(f"  [already present] {config.TRAFFIC_FILE.name}")
        return
    zpath = download(config.UCI_TRAFFIC_URL, config.RAW_DIR / "_uci.zip")
    with zipfile.ZipFile(zpath) as zf:
        name = zf.namelist()[0]
        data = zf.read(name)
        config.TRAFFIC_FILE.write_bytes(gzip.decompress(data) if name.endswith(".gz") else data)
    zpath.unlink()
    print(f"  saved {config.TRAFFIC_FILE.name}")


def fetch_kaggle(ref: str, member: str, dest: Path) -> None:
    if dest.exists():
        print(f"  [already present] {dest.name}")
        return
    zpath = download(config.KAGGLE_DOWNLOAD_URL.format(ref=ref), config.RAW_DIR / "_kaggle.zip")
    with zipfile.ZipFile(zpath) as zf:
        dest.write_bytes(zf.read(member))
    zpath.unlink()
    print(f"  saved {dest.name}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["epa", "uci", "kaggle"])
    a = p.parse_args()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if a.only in (None, "uci"):
        print("\n[UCI] Metro Interstate Traffic Volume"); fetch_uci()
    if a.only in (None, "kaggle"):
        print("\n[Kaggle] Air Quality Data in India"); fetch_kaggle(config.KAGGLE_INDIA, "city_hour.csv", config.INDIA_FILE)
        print("\n[Kaggle] Urban Traffic Density"); fetch_kaggle(config.KAGGLE_URBAN_TRAFFIC, "futuristic_city_traffic.csv", config.URBAN_TRAFFIC_FILE)
    if a.only in (None, "epa"):
        print("\n[EPA] PM2.5 (88101)"); fetch_epa(config.AQS_PARAM_PM25, config.EPA_PM25_FILE)
        print("\n[EPA] NO2 (42602)"); fetch_epa(config.AQS_PARAM_NO2, config.EPA_NO2_FILE)
    print("\nDone:", config.RAW_DIR)


if __name__ == "__main__":
    main()
