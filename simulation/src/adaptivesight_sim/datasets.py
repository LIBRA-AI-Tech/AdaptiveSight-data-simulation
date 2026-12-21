"""Download the two public datasets and cache the days used by the simulation.

    python -m adaptivesight_sim.datasets atc      # ATC mall: 20 days, 1 Hz cache
    python -m adaptivesight_sim.datasets czech    # Czech stations: HB hall, 28 days
    python -m adaptivesight_sim.datasets all

ATC pedestrian tracking dataset (Brščić et al. 2013), https://dil.atr.jp/crest2010_HRI/ATC_dataset/
    Archives atc-tracking-part1.7z and part2.7z (about 8.7 GB) hold the 20 days used. Each
    day's CSV (about 1 GB) is extracted on its own, reduced to the first sample of each person
    in each second, converted to metres and cached as data/cache/atc/<date>.parquet; the CSV is
    then deleted. Extraction needs the `7z` command (p7zip) or the py7zr package.

Czech railway stations trajectory dataset (Apeltauer et al. 2024), CC-BY-4.0,
https://doi.org/10.6084/m9.figshare.27058384
    Data-2.zip (3.7 GB, MD5 checked) holds per-camera, per-day CSVs at 1 Hz. The 28 days from
    2023-03-06 of the five HB hall cameras are cached as data/cache/czech_hb.parquet.

Downloads resume when interrupted. Files already in data/raw/ are reused, so archives
fetched by hand can be placed there.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

DATA = Path("data")

ATC_URL = "https://dil.atr.jp/crest2010_HRI/ATC_dataset/"
ATC_ARCHIVES = ("atc-tracking-part1.7z", "atc-tracking-part2.7z")
# Wednesdays and Sundays, 24 Oct 2012 - 6 Jan 2013 (all days in parts 1 and 2). The dataset's
# list_of_days.txt marks 2012-12-09 as a day with partial tracking problems; it is kept, so the
# results match the reference results in the README.
ATC_DAYS = ("2012-10-24", "2012-10-28", "2012-10-31", "2012-11-04", "2012-11-07", "2012-11-11",
            "2012-11-14", "2012-11-18", "2012-11-21", "2012-11-25", "2012-11-28", "2012-12-02",
            "2012-12-05", "2012-12-09", "2012-12-12", "2012-12-16", "2012-12-19", "2012-12-23",
            "2012-12-26", "2013-01-06")
ATC_UTC_OFFSET_S = 9 * 3600.0  # Asia/Tokyo
_ATC_COLS = ["time", "person_id", "x", "y", "z", "velocity", "angle_of_motion", "facing_angle"]

CZECH_URL = "https://ndownloader.figshare.com/files/49279738"
CZECH_ZIP = "Data-2.zip"
CZECH_MD5 = "b6e4d096c18afc235d46d5e034685263"
CZECH_SITE, CZECH_START, CZECH_DAYS = "HB", "2023-03-06", 28


# --- download ----------------------------------------------------------------------------------

def download(url: str, dest: Path, md5: str | None = None) -> Path:
    """Fetch url to dest, resuming a partial file; check the MD5 when given."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
        size = int(r.headers.get("Content-Length", 0))
    have = dest.stat().st_size if dest.exists() else 0
    if size and have < size:
        print(f"download {url} -> {dest} ({size / 1e9:.1f} GB, have {have / 1e9:.1f} GB)", flush=True)
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(req) as r, open(dest, "ab" if have else "wb") as f:
            shutil.copyfileobj(r, f, length=8 << 20)
    if size and dest.stat().st_size != size:
        raise IOError(f"{dest}: {dest.stat().st_size} bytes, expected {size}")
    if md5:
        h = hashlib.md5()
        with open(dest, "rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != md5:
            raise IOError(f"{dest}: MD5 {h.hexdigest()}, expected {md5}")
    return dest


# --- ATC -----------------------------------------------------------------------------------------

def _7z_members(archive: Path) -> list[str]:
    if shutil.which("7z"):
        out = subprocess.run(["7z", "l", "-ba", str(archive)], capture_output=True, text=True, check=True).stdout
        return [line.split()[-1] for line in out.splitlines() if line.strip().endswith(".csv")]
    import py7zr
    with py7zr.SevenZipFile(archive) as z:
        return [n for n in z.getnames() if n.endswith(".csv")]


def _7z_extract(archive: Path, member: str, out_dir: Path) -> Path:
    if shutil.which("7z"):
        subprocess.run(["7z", "e", "-y", "-bso0", "-bsp0", str(archive), member, f"-o{out_dir}"], check=True)
    else:
        import py7zr
        with py7zr.SevenZipFile(archive) as z:
            z.extract(path=out_dir, targets=[member])
        found = next(out_dir.rglob(Path(member).name))
        found.rename(out_dir / Path(member).name)
    return out_dir / Path(member).name


def atc_day_to_1hz(csv: Path, block_size: int = 64 << 20) -> pd.DataFrame:
    """Stream one ATC day and keep the first sample of each person in each second.
    Returns time (unix s), person_id, x, y (m)."""
    ro = pacsv.ReadOptions(column_names=_ATC_COLS, block_size=block_size)
    co = pacsv.ConvertOptions(column_types={c: pa.float64() for c in _ATC_COLS} | {"person_id": pa.int64()},
                              include_columns=["time", "person_id", "x", "y"])
    frames, prev_t = [], -np.inf
    with pacsv.open_csv(csv, read_options=ro, convert_options=co) as reader:
        for batch in reader:
            df = batch.to_pandas()
            df = df[df.person_id >= 0]  # the file ends with an all-zero terminator row
            if len(df):
                if df.time.iloc[0] < prev_t:
                    raise ValueError(f"{csv}: not time-sorted at a batch boundary")
                prev_t = df.time.iloc[-1]
            df = df.assign(_slot=df.time.astype("int64"))
            frames.append(df.drop_duplicates(["person_id", "_slot"]))
    df = (pd.concat(frames, ignore_index=True).drop_duplicates(["person_id", "_slot"]).drop(columns="_slot")
          .sort_values(["person_id", "time"], ignore_index=True))
    df[["x", "y"]] = df[["x", "y"]] / 1000.0  # mm -> m
    return df


def prepare_atc(data: Path = DATA) -> None:
    raw, cache = data / "raw" / "atc", data / "cache" / "atc"
    cache.mkdir(parents=True, exist_ok=True)
    todo = [d for d in ATC_DAYS if not (cache / f"{d}.parquet").exists()]
    if not todo:
        print("ATC: all days cached")
        return
    tmp = data / "raw" / "atc_extract"
    tmp.mkdir(parents=True, exist_ok=True)
    for name in ATC_ARCHIVES:
        arc = download(ATC_URL + name, raw / name)
        for member in _7z_members(arc):
            s = Path(member).stem.split("-")[-1]
            day = f"{s[:4]}-{s[4:6]}-{s[6:]}"
            if day not in todo:
                continue
            print(f"ATC {day}: extract, reduce to 1 Hz", flush=True)
            csv = _7z_extract(arc, member, tmp)
            atc_day_to_1hz(csv).to_parquet(cache / f"{day}.parquet", index=False)
            csv.unlink()
    shutil.rmtree(tmp, ignore_errors=True)
    missing = [d for d in ATC_DAYS if not (cache / f"{d}.parquet").exists()]
    if missing:
        raise SystemExit(f"ATC days not found in the archives: {missing}")


def load_atc(data: Path = DATA, days: list[str] | None = None) -> tuple[pd.DataFrame, float]:
    """Cached ATC days: time, person_id (prefixed with the date), x, y. Returns samples, UTC offset."""
    days = list(days or ATC_DAYS)
    frames = []
    for d in days:
        f = data / "cache" / "atc" / f"{d}.parquet"
        if not f.exists():
            raise SystemExit(f"{f} missing: run `python -m adaptivesight_sim.datasets atc`")
        frames.append(pd.read_parquet(f, columns=["time", "person_id", "x", "y"])
                      .assign(person_id=lambda x, d=d: d + ":" + x.person_id.astype(str)))
    return pd.concat(frames), ATC_UTC_OFFSET_S


# --- Czech stations ------------------------------------------------------------------------------

def _camera_days(z: zipfile.ZipFile, camera: str) -> set[str]:
    return {n.rsplit("_", 2)[1] for n in z.namelist()
            if n.startswith(f"Data-2/{camera}/") and n.endswith("_trans.csv")}


def _camera_day(z: zipfile.ZipFile, camera: str, date: str) -> pd.DataFrame:
    """One camera-day: person_id (prefixed with the camera), time, t_local, x, y."""
    with z.open(f"Data-2/{camera}/{camera}_{date}_trans.csv") as fh:
        df = pd.read_csv(fh, skiprows=1, header=None, names=["raw_id", "rel_s", "t_local", "x", "y"])
    df["t_local"] = pd.to_datetime(df.t_local)
    df["time"] = (df.t_local - pd.Timestamp(0)) / pd.Timedelta(seconds=1)  # local, naive
    df["person_id"] = camera + ":" + df.raw_id.astype(str)
    df = df.sort_values(["person_id", "time"], kind="stable").reset_index(drop=True)
    return df[["person_id", "time", "t_local", "x", "y"]]


def prepare_czech(data: Path = DATA) -> None:
    out = data / "cache" / "czech_hb.parquet"
    if out.exists():
        print("Czech HB: cached")
        return
    zp = download(CZECH_URL, data / "raw" / "czech" / CZECH_ZIP, md5=CZECH_MD5)
    dates = [str(d.date()) for d in pd.date_range(CZECH_START, periods=CZECH_DAYS)]
    frames = []
    with zipfile.ZipFile(zp) as z:
        for cam in (f"{CZECH_SITE}-CAM{i}" for i in range(1, 7)):
            have = _camera_days(z, cam)
            if not have:
                continue
            if missing := [d for d in dates if d not in have]:
                raise ValueError(f"{cam} lacks {missing}")
            print(f"Czech {cam}: {len(dates)} days", flush=True)
            frames += [_camera_day(z, cam, d) for d in dates]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(out, index=False)


def load_czech(data: Path = DATA, days: list[str] | None = None) -> tuple[pd.DataFrame, float]:
    """Cached HB hall: time, person_id, x, y. Times are local, so the UTC offset is 0."""
    f = data / "cache" / "czech_hb.parquet"
    if not f.exists():
        raise SystemExit(f"{f} missing: run `python -m adaptivesight_sim.datasets czech`")
    d = pd.read_parquet(f, columns=["person_id", "time", "t_local", "x", "y"])
    if days is not None:
        d = d[d.t_local.dt.strftime("%Y-%m-%d").isin(days)]
    return d.drop(columns="t_local"), 0.0


def main():
    ap = argparse.ArgumentParser(description="Download and cache the datasets.")
    ap.add_argument("dataset", choices=["atc", "czech", "all"])
    ap.add_argument("--data", type=Path, default=DATA, help="data directory (default: ./data)")
    a = ap.parse_args()
    if a.dataset in ("czech", "all"):
        prepare_czech(a.data)
    if a.dataset in ("atc", "all"):
        prepare_atc(a.data)


if __name__ == "__main__":
    main()
