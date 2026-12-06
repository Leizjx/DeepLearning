import io
import json
import re
import subprocess
import sys
import urllib.error
import zipfile

import pytest

from scripts.download_dataset import BASE_URL, FIGSHARE_API, download
from scripts.http_range import HTTPRangeReader
from scripts.notebook_runtime import run_command


class Response(io.BytesIO):
    def __init__(self, data, status=200, headers=None):
        super().__init__(data)
        self.status = status
        self.headers = headers or {}


def test_s3_403_falls_back_to_only_selected_figshare_member(tmp_path, monkeypatch):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as zf:
        zf.writestr("India/train/annotations/xmls/India_000001.xml", "<annotation/>")
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("RDD2022/India.zip", inner.getvalue())
        zf.writestr("RDD2022/Norway.zip", b"x" * (2 * 1024 * 1024))
    data = outer.getvalue()
    bundle_url = "https://example.test/rdd.zip"
    transferred = []

    def urlopen(request, timeout=None):
        url = request if isinstance(request, str) else request.full_url
        if url.startswith(BASE_URL):
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        if url == FIGSHARE_API:
            return Response(json.dumps({"files": [{"name": "RDD2022_released_through_CRDDC2022.zip",
                "download_url": bundle_url, "size": len(data)}]}).encode())
        assert url.startswith(bundle_url)
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
        start, end = map(int, match.groups())
        chunk = data[start:end + 1]
        transferred.append(len(chunk))
        return Response(chunk, 206, {"Content-Range": f"bytes {start}-{end}/{len(data)}"})

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    download("India", tmp_path)
    assert (tmp_path / "extracted/India/train/annotations/xmls/India_000001.xml").read_text() == "<annotation/>"
    assert (tmp_path / "RDD2022_India.zip").read_bytes() == inner.getvalue()
    assert not (tmp_path / "extracted/Norway").exists()
    assert sum(transferred) < len(data) // 10
    marker = json.loads((tmp_path / "India.extracted.json").read_text())
    assert marker["url"] == bundle_url
    assert marker["member"] == "RDD2022/India.zip"
    assert len(marker["sha256"]) == 64


@pytest.mark.parametrize("status,content_range", [(200, None), (206, "bytes 5-9/100")])
def test_http_range_refuses_ignored_or_wrong_range_before_reading(monkeypatch, status, content_range):
    class RejectResponse(Response):
        def read(self, *args):
            pytest.fail("Must reject an unbounded/wrong response before consuming its body")
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: RejectResponse(
        b"", status=status, headers={"Content-Range": content_range}))
    with HTTPRangeReader("https://example.test/big.zip", 100) as remote:
        with pytest.raises(ValueError, match="HTTP Range"):
            remote.read(10)


def test_http_range_refuses_large_read_without_network(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: pytest.fail("No request expected"))
    with HTTPRangeReader("https://example.test/big.zip", 100_000_000) as remote:
        with pytest.raises(ValueError, match="Range quá lớn"):
            remote.read()


def test_notebook_subprocess_displays_original_stdout_and_stderr(tmp_path, capsys):
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_command(["-c", "import sys; print('download starting'); print('Lỗi tải dữ liệu: original HTTP error', file=sys.stderr); sys.exit(2)"], cwd=tmp_path)
    output = capsys.readouterr().out
    assert "download starting" in output
    assert "original HTTP error" in output
    assert "Lỗi tải dữ liệu" in output
    assert error.value.returncode == 2


def test_notebook_progress_is_throttled_but_full_log_is_saved(tmp_path, capsys):
    code = "\n".join([
        "for i in range(1, 101): print(f'{i}% progress {i}/100')",
        "print('ERROR: important error even at 50% 50/100')",
    ])
    run_command(["-c", code], cwd=tmp_path, progress_interval=9999)
    output = capsys.readouterr().out
    assert "100% progress 100/100" in output
    assert "ERROR: important error" in output
    assert output.count("% progress") < 10
    logs = list((tmp_path / "runs/notebook_logs").glob("*.log"))
    assert len(logs) == 1
    assert logs[0].read_text(encoding="utf-8").count("% progress") == 100


def test_notebook_interrupt_terminates_its_child(tmp_path, monkeypatch):
    class InterruptedProcess:
        terminated = False
        def __enter__(self): return self
        def __exit__(self, *args): pass
        @property
        def stdout(self):
            def lines():
                yield "started\n"
                raise KeyboardInterrupt
            return lines()
        def poll(self): return None
        def terminate(self): self.terminated = True
        def wait(self, timeout=None): return -15
    child = InterruptedProcess()
    monkeypatch.setattr("scripts.notebook_runtime.subprocess.Popen", lambda *a, **k: child)
    with pytest.raises(KeyboardInterrupt):
        run_command(["-c", "pass"], cwd=tmp_path)
    assert child.terminated
