"""Offline tests for tools/download_replays.py (fake transport + local HTTP server)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import download_replays as DL  # noqa: E402

DOWNLOAD_SCRIPT = TOOLS_DIR / "download_replays.py"
OWNER = "owner"
DATASET = "ds"
API = "http://fake.local/api/v1"


class FakeResponse:
    def __init__(self, body: bytes, headers: dict | None = None, status: int = 200):
        self._body = bytes(body)
        self._pos = 0
        self.headers = dict(headers or {})
        self.status = int(status)
        self.closed = False

    def read(self, amt: int = -1) -> bytes:
        if amt is None or amt < 0:
            amt = len(self._body) - self._pos
        chunk = self._body[self._pos : self._pos + amt]
        self._pos += len(chunk)
        return chunk

    def close(self) -> None:
        self.closed = True


class FakeTransport:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[tuple[str, dict]] = []

    def open(self, url: str, headers: dict, timeout: float):
        self.calls.append((url, dict(headers)))
        result = self.handler(url, headers)
        if isinstance(result, BaseException):
            raise result
        return result


def _query(url: str) -> tuple[str, dict[str, list[str]]]:
    parsed = urllib.parse.urlparse(url)
    return parsed.path, urllib.parse.parse_qs(parsed.query)


def _listing_pages_handler(pages: dict[str, dict]):
    def handler(url: str, headers: dict):
        path, qs = _query(url)
        assert path == f"/api/v1/datasets/list/{OWNER}/{DATASET}", path
        assert int(qs["pageSize"][0]) >= 1
        token = qs.get("pageToken", [""])[0]
        page = pages.get(token)
        if page is None:
            return FakeResponse(b'{"errorMessage":"bad page token"}', status=400)
        return FakeResponse(
            json.dumps(page).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    return handler


def _run_cli(args: list[str], timeout: float = 60.0):
    return subprocess.run(
        [sys.executable, str(DOWNLOAD_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Mode inference / planning / parsing
# ---------------------------------------------------------------------------
def test_infer_mode_from_path_name_and_metadata() -> None:
    assert DL.infer_mode("high_level/1v1/0000.replay") == "1v1"
    assert DL.infer_mode("high_level\\2v2\\abc.replay") == "2v2"
    assert DL.infer_mode("ranked-3v3/match.replay") == "3v3"
    assert DL.infer_mode("ranked-duels/abc.replay") == "1v1"
    assert DL.infer_mode("ranked-doubles/abc.replay") == "2v2"
    assert DL.infer_mode("ranked-standard/abc.replay") == "3v3"
    assert DL.infer_mode("uuid-only.replay") == "unknown"
    assert DL.infer_mode("uuid-only.replay", {"teamSize": 2}) == "2v2"
    assert DL.infer_mode("uuid-only.replay", {"mode": "3v3"}) == "3v3"
    assert DL.infer_mode("misc/1v12_training.txt") == "unknown"
    assert DL.infer_mode("dataset_1v1_2024/x.replay") == "1v1"
    assert DL.infer_mode("misc/metadata.json") == "unknown"


def test_parse_dataset_slug_and_plan_targets_collision() -> None:
    assert DL.parse_dataset_slug("owner/name") == ("owner", "name", None)
    assert DL.parse_dataset_slug("/owner/name/3/") == ("owner", "name", "3")
    with pytest.raises(ValueError):
        DL.parse_dataset_slug("only-one")

    e1 = DL.DatasetFile("a/1v1/same.replay", 10, "1v1")
    e2 = DL.DatasetFile("b/1v1/same.replay", 20, "1v1")
    e3 = DL.DatasetFile("a/1v1/unique.replay", 30, "1v1")
    targets = DL.plan_targets([e1, e2, e3], "out")
    assert len(set(targets)) == 3
    assert targets[0].name == "a__1v1__same.replay"
    assert targets[1].name == "b__1v1__same.replay"
    assert targets[2].name == "unique.replay"


def test_download_url_encodes_file_path_and_version() -> None:
    c = DL.KaggleClient("owner/my dataset/7", api_base=API)
    url = c.download_url("high level/1v1/a b.replay")
    assert url == (
        "http://fake.local/api/v1/datasets/download/owner/my%20dataset/"
        "high%20level/1v1/a%20b.replay?datasetVersionNumber=7"
    )


# ---------------------------------------------------------------------------
# Pagination / filtering / limit with fake transport
# ---------------------------------------------------------------------------
def _make_pages():
    page1 = {
        "datasetFiles": [
            {"name": "high_level/1v1/a.replay", "totalBytes": 100},
            {"name": "high_level/metadata.json", "totalBytes": 50},
            {"name": "high_level/2v2/b.replay", "totalBytes": 200},
        ],
        "nextPageToken": "tok2",
    }
    page2 = {
        "datasetFiles": [
            {"name": "high_level/1v1/c.replay", "size": 300},
            {"name": "high_level/3v3/d.replay", "totalBytes": 400},
            {"name": "uuid_only.replay", "totalBytes": 500, "teamSize": 2},
        ],
        "nextPageToken": "",
    }
    return {"": page1, "tok2": page2}


def test_client_pagination_mode_filter_limit_and_listing_requests() -> None:
    transport = FakeTransport(_listing_pages_handler(_make_pages()))
    client = DL.KaggleClient("owner/ds", api_base=API, transport=transport, page_size=2)
    files_1v1 = client.iter_files("1v1")
    assert [f.name for f in files_1v1] == ["high_level/1v1/a.replay", "high_level/1v1/c.replay"]
    assert [f.size for f in files_1v1] == [100, 300]
    assert len(transport.calls) == 2
    # Page 2 request carries pageToken=tok2.
    assert "pageToken=tok2" in transport.calls[1][0]
    assert "pageSize=2" in transport.calls[0][0]

    all_files = client.iter_files("all")
    assert [f.name for f in all_files] == [
        "high_level/1v1/a.replay",
        "high_level/2v2/b.replay",
        "high_level/1v1/c.replay",
        "high_level/3v3/d.replay",
        "uuid_only.replay",
    ]
    # Metadata json is skipped; teamSize metadata infers 2v2.
    assert all_files[-1].mode == "2v2"

    # Limit stops fetching further pages once enough matches are found.
    transport2 = FakeTransport(_listing_pages_handler(_make_pages()))
    client2 = DL.KaggleClient("owner/ds", api_base=API, transport=transport2, page_size=2)
    limited = client2.iter_files("1v1", limit=1)
    assert [f.name for f in limited] == ["high_level/1v1/a.replay"]
    assert len(transport2.calls) == 1

    with pytest.raises(ValueError):
        client.iter_files("bad-mode")
    with pytest.raises(ValueError):
        client.iter_files("1v1", limit=0)


def test_client_listing_error_message_is_clear() -> None:
    def handler(url: str, headers: dict):
        return FakeResponse(b'{"errorMessage":"dataset not found"}', status=200)

    client = DL.KaggleClient("owner/ds", api_base=API, transport=FakeTransport(handler))
    with pytest.raises(DL.DownloadError, match="dataset not found"):
        client.iter_files("1v1")


# ---------------------------------------------------------------------------
# Download / resume / verification with fake transport
# ---------------------------------------------------------------------------
def _download_handler(file_map: dict[str, bytes], declared_sizes=None, listing_sizes=None):
    declared_sizes = declared_sizes or {}
    listing_sizes = listing_sizes or {}

    def handler(url: str, headers: dict):
        path, _qs = _query(url)
        prefix = f"/api/v1/datasets/download/{OWNER}/{DATASET}/"
        assert path.startswith(prefix), path
        rel = urllib.parse.unquote(path[len(prefix) :])
        if rel not in file_map:
            return DL.DownloadError(f"HTTP 404 for {rel}")
        body = file_map[rel]
        if rel in declared_sizes:
            cl = declared_sizes[rel]
        else:
            cl = len(body)
        resp_headers = {}
        if cl is not None:
            resp_headers["Content-Length"] = str(cl)
        return FakeResponse(body, headers=resp_headers)

    return handler


def _entry(name: str, size: int | None) -> DL.DatasetFile:
    return DL.DatasetFile(name=name, size=size, mode=DL.infer_mode(name))


def test_download_stream_atomic_and_resume_semantics(tmp_path: Path) -> None:
    name = "high_level/1v1/a.replay"
    payload = b"R" * 2048
    transport = FakeTransport(_download_handler({name: payload}))
    client = DL.KaggleClient("owner/ds", api_base=API, transport=transport)
    entry = _entry(name, len(payload))
    target = tmp_path / "a.replay"

    res = client.download_file(entry, target, resume=False, chunk_size=128)
    assert res.ok and not res.skipped
    assert res.bytes_downloaded == len(payload)
    assert target.read_bytes() == payload
    assert not (tmp_path / "a.replay.part").exists()
    download_calls = len(transport.calls)
    assert download_calls == 1

    # Resume skips verified complete file without any HTTP request.
    res_skip = client.download_file(entry, target, resume=True)
    assert res_skip.ok and res_skip.skipped
    assert res_skip.bytes_downloaded == 0
    assert len(transport.calls) == download_calls

    # Without resume, existing file is re-downloaded/replaced.
    res_over = client.download_file(entry, target, resume=False)
    assert res_over.ok and not res_over.skipped
    assert len(transport.calls) == download_calls + 1
    assert target.read_bytes() == payload

    # Resume with wrong-size target removes and re-downloads it.
    target.write_bytes(b"short")
    res_retry = client.download_file(entry, target, resume=True)
    assert res_retry.ok and not res_retry.skipped
    assert res_retry.bytes_downloaded == len(payload)
    assert target.read_bytes() == payload

    # Stale .part is removed and retried even when target absent.
    target.unlink()
    part = tmp_path / "a.replay.part"
    part.write_bytes(b"leftover")
    res_part = client.download_file(entry, target, resume=True)
    assert res_part.ok and not res_part.skipped
    assert not part.exists()
    assert target.read_bytes() == payload


def test_download_size_verification_failures_clean_up(tmp_path: Path) -> None:
    # Header Content-Length conflicts with listing size -> fail before writing.
    name = "high_level/1v1/bad.replay"
    transport = FakeTransport(_download_handler({name: b"12345"}, declared_sizes={name: 5}))
    client = DL.KaggleClient("owner/ds", api_base=API, transport=transport)
    target = tmp_path / "bad.replay"
    with pytest.raises(DL.DownloadError, match="Content-Length 5 does not match dataset listing size 10"):
        client.download_file(_entry(name, 10), target)
    assert not target.exists()
    assert not (tmp_path / "bad.replay.part").exists()

    # Body shorter than declared expected size -> mismatch error + cleanup.
    name2 = "high_level/1v1/truncated.replay"
    transport2 = FakeTransport(_download_handler({name2: b"12345"}, declared_sizes={name2: 10}))
    client2 = DL.KaggleClient("owner/ds", api_base=API, transport=transport2)
    target2 = tmp_path / "truncated.replay"
    with pytest.raises(DL.DownloadError, match="size mismatch: downloaded 5 bytes, expected 10"):
        client2.download_file(_entry(name2, 10), target2)
    assert not target2.exists()
    assert not (tmp_path / "truncated.replay.part").exists()

    # Body longer than expected -> exceeded error + cleanup.
    name3 = "high_level/1v1/long.replay"
    transport3 = FakeTransport(_download_handler({name3: b"123456789012"}, declared_sizes={name3: 4}))
    client3 = DL.KaggleClient("owner/ds", api_base=API, transport=transport3)
    target3 = tmp_path / "long.replay"
    with pytest.raises(DL.DownloadError, match="exceeded expected size|size mismatch|Content-Length"):
        client3.download_file(_entry(name3, 10), target3)
    assert not target3.exists()
    assert not (tmp_path / "long.replay.part").exists()

    # Listing size unknown: Content-Length is used when present; error if absent.
    name4 = "high_level/1v1/nolist.replay"
    transport4 = FakeTransport(_download_handler({name4: b"abcdef"}))
    client4 = DL.KaggleClient("owner/ds", api_base=API, transport=transport4)
    res4 = client4.download_file(_entry(name4, None), tmp_path / "nolist.replay")
    assert res4.ok and res4.expected_size == 6
    assert (tmp_path / "nolist.replay").read_bytes() == b"abcdef"

    name5 = "high_level/1v1/nosize.replay"
    transport5 = FakeTransport(_download_handler({name5: b"abcdef"}, declared_sizes={name5: None}))
    client5 = DL.KaggleClient("owner/ds", api_base=API, transport=transport5)
    with pytest.raises(DL.DownloadError, match="cannot verify size"):
        client5.download_file(_entry(name5, None), tmp_path / "nosize.replay")
    assert not (tmp_path / "nosize.replay").exists()


def test_download_all_parallel_preserves_order_and_reports_errors(tmp_path: Path) -> None:
    files = {
        "high_level/1v1/a.replay": b"A" * 100,
        "high_level/1v1/b.replay": b"B" * 200,
        "high_level/1v1/c.replay": b"C" * 300,
    }
    transport = FakeTransport(_download_handler(files))
    client = DL.KaggleClient("owner/ds", api_base=API, transport=transport)
    entries = [_entry(n, len(b)) for n, b in files.items()]
    targets = DL.plan_targets(entries, tmp_path)
    progress = []
    results = DL.download_all(
        client, entries, targets, resume=False, workers=3, chunk_size=64,
        progress_cb=progress.append,
    )
    assert [r.entry.name for r in results] == list(files.keys())
    assert all(r.ok and not r.skipped for r in results)
    assert len(progress) == 3
    for name, target in zip(files, targets):
        assert target.read_bytes() == files[name]

    # Second pass with resume skips all three without new HTTP calls.
    calls_before = len(transport.calls)
    results2 = DL.download_all(client, entries, targets, resume=True, workers=2)
    assert all(r.ok and r.skipped for r in results2)
    assert len(transport.calls) == calls_before


# ---------------------------------------------------------------------------
# Local HTTP server fixture for CLI tests
# ---------------------------------------------------------------------------
class _ReplayHandler(BaseHTTPRequestHandler):
    pages: dict[str, dict] = {}
    files: dict[str, bytes] = {}
    bad_files: dict[str, tuple[bytes, int]] = {}

    def log_message(self, format, *args):  # noqa: A002
        return

    def _send(self, status: int, body: bytes, content_type: str, content_length: int | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body) if content_length is None else content_length))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        list_prefix = f"/api/v1/datasets/list/{OWNER}/{DATASET}"
        dl_prefix = f"/api/v1/datasets/download/{OWNER}/{DATASET}/"
        if path == list_prefix:
            token = qs.get("pageToken", [""])[0]
            page = self.pages.get(token)
            if page is None:
                self._send(400, b'{"errorMessage":"bad token"}', "application/json")
                return
            body = json.dumps(page).encode("utf-8")
            self._send(200, body, "application/json")
            return
        if path.startswith(dl_prefix):
            rel = urllib.parse.unquote(path[len(dl_prefix) :])
            if rel in self.bad_files:
                body, declared = self.bad_files[rel]
                self._send(200, body, "application/octet-stream", content_length=declared)
                return
            data = self.files.get(rel)
            if data is None:
                self._send(404, b"not found", "text/plain")
                return
            self._send(200, data, "application/octet-stream")
            return
        self._send(404, b"not found", "text/plain")


@pytest.fixture()
def local_kaggle_server():
    files = {
        "high_level/1v1/a.replay": b"A" * 128,
        "high_level/1v1/c.replay": b"C" * 256,
        "high_level/2v2/b.replay": b"B" * 192,
        "high_level/3v3/d.replay": b"D" * 64,
    }
    bad_files = {"high_level/1v1/bad.replay": (b"short", 5)}
    pages = {
        "": {
            "datasetFiles": [
                {"name": "high_level/1v1/a.replay", "totalBytes": len(files["high_level/1v1/a.replay"])},
                {"name": "high_level/metadata.json", "totalBytes": 2},
                {"name": "high_level/1v1/bad.replay", "totalBytes": 10},
                {"name": "high_level/2v2/b.replay", "totalBytes": len(files["high_level/2v2/b.replay"])},
            ],
            "nextPageToken": "p2",
        },
        "p2": {
            "datasetFiles": [
                {"name": "high_level/1v1/c.replay", "totalBytes": len(files["high_level/1v1/c.replay"])},
                {"name": "high_level/3v3/d.replay", "totalBytes": len(files["high_level/3v3/d.replay"])},
            ],
            "nextPageToken": "",
        },
    }
    _ReplayHandler.pages = pages
    _ReplayHandler.files = files
    _ReplayHandler.bad_files = bad_files
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ReplayHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/api/v1", files
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_cli_list_dry_run_download_resume_local_server(tmp_path: Path, local_kaggle_server) -> None:
    api_base, files = local_kaggle_server
    out = tmp_path / "out"
    base = [
        "--dataset", f"{OWNER}/{DATASET}",
        "--api-base", api_base,
        "--mode", "1v1",
    ]

    # --list paginates and filters mode, skipping metadata.json and bad mode.
    r_list = _run_cli([*base, "--out", str(tmp_path / "unused"), "--list"])
    assert r_list.returncode == 0, r_list.stderr
    assert "high_level/1v1/a.replay" in r_list.stdout
    assert "high_level/1v1/bad.replay" in r_list.stdout
    assert "high_level/1v1/c.replay" in r_list.stdout
    assert "2v2/b.replay" not in r_list.stdout
    assert "metadata.json" not in r_list.stdout

    # --dry-run prints planned targets and creates no files.
    r_dry = _run_cli([*base, "--out", str(out), "--dry-run", "--limit", "2"])
    assert r_dry.returncode == 0, r_dry.stderr
    assert "[dry-run] download" in r_dry.stdout
    assert "to_download=2" in r_dry.stdout
    assert not out.exists() or not any(out.iterdir())

    # Download limit 2 (paginates to page 2 to find c.replay; skips mode 2v2).
    # Order in listing is a.replay, bad.replay, c.replay; limit 2 selects a + bad.
    # First test successful selection with mode 1v1 limit 1.
    r_dl = _run_cli([*base, "--out", str(out), "--limit", "1", "--workers", "2"])
    assert r_dl.returncode == 0, r_dl.stderr
    assert (out / "a.replay").read_bytes() == files["high_level/1v1/a.replay"]
    assert not (out / "a.replay.part").exists()
    assert not (out / "metadata.json").exists()
    assert sorted(p.name for p in out.iterdir()) == ["a.replay"]

    # Resume skips the verified complete file without rewriting it.
    mtime_before = (out / "a.replay").stat().st_mtime_ns
    r_res = _run_cli([*base, "--out", str(out), "--limit", "1", "--workers", "2", "--resume"])
    assert r_res.returncode == 0, r_res.stderr
    assert "skipped=1" in r_res.stdout
    assert (out / "a.replay").stat().st_mtime_ns == mtime_before

    # Incomplete target gets replaced on resume (simulate truncated file).
    (out / "a.replay").write_bytes(b"trunc")
    r_repair = _run_cli([*base, "--out", str(out), "--limit", "1", "--workers", "1", "--resume"])
    assert r_repair.returncode == 0, r_repair.stderr
    assert (out / "a.replay").read_bytes() == files["high_level/1v1/a.replay"]

    # Bad size file (listing says 10, server says 5) fails clearly, no target/part.
    out_bad = tmp_path / "out_bad"
    r_bad = _run_cli([*base, "--out", str(out_bad), "--workers", "1"])
    assert r_bad.returncode == 1
    assert "FAIL" in r_bad.stderr or "Content-Length" in r_bad.stderr
    assert not (out_bad / "bad.replay").exists()
    assert not (out_bad / "bad.replay.part").exists()
    # Good files in the same run still downloaded.
    assert (out_bad / "a.replay").read_bytes() == files["high_level/1v1/a.replay"]
    assert (out_bad / "c.replay").read_bytes() == files["high_level/1v1/c.replay"]

    # Mode all flattens and downloads all .replay files (excluding bad size run).
    out_all = tmp_path / "out_all"
    r_all = _run_cli([
        "--dataset", f"{OWNER}/{DATASET}",
        "--api-base", api_base,
        "--mode", "all",
        "--out", str(out_all),
        "--workers", "4",
        "--limit", "1",
    ])
    # limit=1 selects the first .replay in API order (a.replay).
    assert r_all.returncode == 0, r_all.stderr
    assert (out_all / "a.replay").is_file()
