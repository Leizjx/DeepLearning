"""Seekable HTTP reader for ZIP metadata and selected members, never the whole ZIP."""
import io
import time
import urllib.request


class HTTPRangeReader(io.RawIOBase):
    def __init__(self, url, size, max_read=16 * 1024 * 1024):
        super().__init__()
        self.url = url + ("&" if "?" in url else "?") + f"roadlens={time.time_ns()}"
        self.size = int(size)
        self.position = 0
        self.max_read = max_read

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError("Invalid whence")
        if position < 0:
            raise ValueError("Negative seek")
        self.position = position
        return position

    def read(self, size=-1):
        if self.closed:
            raise ValueError("Reader is closed")
        remaining = max(0, self.size - self.position)
        size = remaining if size is None or size < 0 else min(size, remaining)
        if not size:
            return b""
        if size > self.max_read:
            raise ValueError("Range quá lớn; từ chối tải toàn bộ gói RDD2022.")
        end = self.position + size - 1
        request = urllib.request.Request(self.url, headers={
            "Range": f"bytes={self.position}-{end}", "Accept-Encoding": "identity",
        })
        with urllib.request.urlopen(request, timeout=120) as response:
            expected = f"bytes {self.position}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("Máy chủ không hỗ trợ HTTP Range hợp lệ; đã dừng để tránh tải cả gói 12 GB.")
            data = response.read(size + 1)
        if len(data) != size:
            raise OSError(f"Tải thiếu dữ liệu: cần {size} byte, nhận {len(data)}.")
        self.position += size
        return data
