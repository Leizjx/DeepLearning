"""Download selected country archives from the RDD2022 authors' official links."""
import argparse
import hashlib
import json
import stat
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from scripts.http_range import HTTPRangeReader

BASE_URL = "https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/"
COUNTRIES = ["India", "Japan", "Czech", "United_States", "China_MotorBike", "China_Drone", "Norway"]
FIGSHARE_API = "https://api.figshare.com/v2/articles/21431547"


def copy_with_progress(source, destination, total=None):
    copied, last_report = 0, 0
    while chunk := source.read(8 * 1024 * 1024):
        destination.write(chunk)
        copied += len(chunk)
        if copied - last_report >= 32 * 1024 * 1024:
            suffix = f" / {total / 1024**2:.1f} MB" if total else " MB"
            print(f"Đã tải {copied / 1024**2:.1f}{suffix}", flush=True)
            last_report = copied
    return copied


def download_from_figshare(country, destination):
    """Extract just one nested country ZIP using HTTP Range requests."""
    print("Chuyển sang kho Figshare chính thức; chỉ tải phần quốc gia đã chọn.", flush=True)
    with urllib.request.urlopen(FIGSHARE_API, timeout=60) as response:
        article = json.load(response)
    matches = [item for item in article.get("files", [])
               if item["name"] == "RDD2022_released_through_CRDDC2022.zip"]
    if len(matches) != 1:
        raise ValueError("Không tìm thấy gói RDD2022 trong API Figshare. Hãy kiểm tra trang dữ liệu chính thức.")
    file = matches[0]
    with HTTPRangeReader(file["download_url"], file["size"]) as remote, zipfile.ZipFile(remote) as bundle:
        members = [item for item in bundle.infolist() if item.filename == f"RDD2022/{country}.zip"]
        if len(members) != 1:
            raise ValueError(f"Không tìm thấy ZIP của {country} trong gói Figshare.")
        member = members[0]
        print(f"Đang tải {country}: {member.file_size / 1024**2:.1f} MB (không tải cả gói).", flush=True)
        with bundle.open(member) as source, Path(destination).open("wb") as target:
            copied = copy_with_progress(source, target, member.file_size)
        if copied != member.file_size:
            raise OSError("Tệp quốc gia tải về chưa đầy đủ.")
    return {"url": file["download_url"], "member": member.filename}


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            name = member.filename.replace("\\", "/")
            parts = PurePosixPath(name).parts
            target = (destination / name).resolve()
            if (target != destination and destination not in target.parents) or any(":" in part for part in parts):
                raise ValueError(f"Đường dẫn ZIP không an toàn: {member.filename}")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Không hỗ trợ symbolic link trong ZIP.")
        zf.extractall(destination)


def download(country, destination):
    if country not in COUNTRIES:
        raise ValueError(country)
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / f"RDD2022_{country}.zip"
    url = BASE_URL + archive.name
    source_info = {"url": None}
    if not archive.is_file():
        partial = archive.with_suffix(".zip.part")
        print(f"Đang tải {country}: {url}", flush=True)
        try:
            try:
                with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as handle:
                    total = response.headers.get("Content-Length")
                    copied = copy_with_progress(response, handle, int(total) if total else None)
                    if total and copied != int(total):
                        raise OSError("Tệp quốc gia tải về chưa đầy đủ.")
                source_info = {"url": url}
            except (urllib.error.URLError, TimeoutError) as exc:
                print(f"Không tải được từ S3 ({exc}); thử Figshare.", flush=True)
                source_info = download_from_figshare(country, partial)
            if not zipfile.is_zipfile(partial):
                raise ValueError("Tệp tải về không phải ZIP hợp lệ.")
            partial.replace(archive)
        finally:
            partial.unlink(missing_ok=True)
    marker = destination / f"{country}.extracted.json"
    if marker.exists():
        print(f"Đã giải nén {country}; bỏ qua.")
        return
    print(f"Đang giải nén {archive.name}…", flush=True)
    safe_extract(archive, destination / "extracted")
    with archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    marker.write_text(json.dumps({"country": country, **source_info, "sha256": digest}, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--countries", nargs="+", choices=COUNTRIES, default=["India"])
    parser.add_argument("--output", default="data/raw")
    args = parser.parse_args()
    for country in args.countries:
        download(country, args.output)


if __name__ == "__main__":
    main()
