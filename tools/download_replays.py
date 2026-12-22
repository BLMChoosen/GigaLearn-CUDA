#!/usr/bin/env python3
"""Download Rocket League replay files from a Kaggle dataset (public file API).

Designed to run on the Linux L40S host (and fully testable offline against a
local HTTP server or injected transport).  Uses only the Python standard
library (``urllib.request``) and streams downloads to atomic ``*.part`` files
with Content-Length / dataset-listing size verification.

Default dataset: ``rolvarild/high-level-rocket-league-replay-dataset`` (the
"High-Level Rocket League Replay Dataset": ~146k GC+/SSL replays across
1v1/2v2/3v3, ~168 GB).  **License warning:** that Kaggle dataset is listed with
license "Unknown"; verify the dataset terms and confirm permitted use (including
any redistribution/commercial use and review of the originating ballchasing.com
replays) before publishing derived data or models.

Kaggle API endpoints used:
* Listing: ``GET {api_base}/datasets/list/{owner}/{dataset}`` with paginated
  ``pageSize`` / ``pageToken`` query parameters (``nextPageToken`` in response,
  ``datasetFiles`` list with ``name`` and ``totalBytes``).
* Download: ``GET {api_base}/datasets/download/{owner}/{dataset}/{filePath}``.

Modes are inferred from dataset file paths/names (e.g. ``high_level/1v1/...``
matches ``1v1``, ``2v2``, ``3v3``; common synonyms like duels/doubles/standard
and optional team-size metadata fields are also recognized).  Non-``.replay``
files such as ``metadata.json`` are skipped.

``--resume`` skips existing files whose size matches the dataset listing,
removes/retries incomplete or mismatched files and deletes stale ``.part``
files.  Without ``--resume`` existing files are re-downloaded and atomically
replaced.  ``--list`` prints the selected files; ``--dry-run`` prints the
planned target/actions without downloading bodies.

Tests never contact Kaggle: they use an injected fake transport and/or a local
``http.server`` fixture.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

DEFAULT_DATASET = "rolvarild/high-level-rocket-league-replay-dataset"
DEFAULT_API_BASE = "https://www.kaggle.com/api/v1"
DEFAULT_PAGE_SIZE = 200
DEFAULT_CHUNK_SIZE = 1 << 20
USER_AGENT = "gigalearn-cuda-download-replays/1.0"
VALID_MODES = ("1v1", "2v2", "3v3")
_MODE_RE = re.compile(r"(?<![0-9a-z])(1v1|2v2|3v3)(?![0-9a-z])", re.IGNORECASE)
_SYNONYM_RES = (
    ("1v1", re.compile(r"(?<![0-9a-z])(?:duel|duels)(?![0-9a-z])", re.IGNORECASE)),
    ("2v2", re.compile(r"(?<![0-9a-z])(?:doubles)(?![0-9a-z])", re.IGNORECASE)),
    ("3v3", re.compile(r"(?<![0-9a-z])(?:standard)(?![0-9a-z])", re.IGNORECASE)),
)


class DownloadError(RuntimeError):
    """Raised for listing/download/verification failures."""


@dataclass
class DatasetFile:
    name: str
    size: int | None
    mode: str = "unknown"
    creation_date: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class DownloadResult:
    entry: DatasetFile
    target: Path
    expected_size: int | None
    bytes_downloaded: int = 0
    skipped: bool = False
    ok: bool = True
    error: str | None = None


def parse_dataset_slug(dataset: str) -> tuple[str, str, str | None]:
    parts = [p for p in str(dataset).strip().strip("/").split("/") if p]
    if len(parts) < 2:
        raise ValueError(
            f"Invalid Kaggle dataset {dataset!r}; expected 'owner/dataset' or 'owner/dataset/version'"
        )
    version = parts[2] if len(parts) >= 3 else None
    return parts[0], parts[1], version


def _parse_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        out = int(value)
    except (TypeError, ValueError):
        try:
            out = int(float(value))
        except (TypeError, ValueError):
            return None
    return out


def _parse_size(raw: Mapping[str, Any]) -> int | None:
    for key in (
        "totalBytes",
        "total_bytes",
        "totalBytesNullable",
        "size",
        "sizeNullable",
        "bytes",
    ):
        if key in raw and raw[key] is not None:
            val = _parse_int(raw[key])
            if val is not None and val >= 0:
                return val
    return None


def infer_mode(name: str, raw: Mapping[str, Any] | None = None) -> str:
    """Infer '1v1'/'2v2'/'3v3' from path/name or optional metadata fields."""
    text = str(name).replace("\\", "/").lower()
    if raw:
        for key in ("mode", "playlist", "gameMode", "game_mode"):
            val = raw.get(key)
            if isinstance(val, str):
                match = _MODE_RE.search(val)
                if match:
                    return match.group(1).lower()
        for key in (
            "teamSize",
            "team_size",
            "teamSizeMetadata",
            "team_size_metadata",
            "playersPerTeam",
            "players_per_team",
        ):
            if raw.get(key) is not None:
                val = _parse_int(raw.get(key))
                if val == 1:
                    return "1v1"
                if val == 2:
                    return "2v2"
                if val == 3:
                    return "3v3"
    match = _MODE_RE.search(text)
    if match:
        return match.group(1).lower()
    for mode, regex in _SYNONYM_RES:
        if regex.search(text):
            return mode
    return "unknown"


def _entry_name(raw: Mapping[str, Any]) -> str:
    for key in ("name", "nameNullable", "path"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _get_header(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    try:
        val = headers.get(name)
    except Exception:
        val = None
    if val is None:
        try:
            val = headers.get(name.lower())
        except Exception:
            val = None
    return None if val is None else str(val)


class UrllibTransport:
    """Thin transport wrapper over urllib.request (injectable in tests)."""

    def open(self, url: str, headers: Mapping[str, str], timeout: float) -> Any:
        request = urllib.request.Request(url, headers=dict(headers))
        return urllib.request.urlopen(request, timeout=timeout)


def _auth_headers(transport: UrllibTransport | Any | None = None) -> dict[str, str]:
    headers: dict[str, str] = {"User-Agent": USER_AGENT}
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
        return headers
    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if username and key:
        basic = base64.b64encode(f"{username}:{key}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {basic}"
    return headers


class KaggleClient:
    def __init__(
        self,
        dataset: str = DEFAULT_DATASET,
        *,
        api_base: str = DEFAULT_API_BASE,
        transport: Any | None = None,
        timeout: float = 60.0,
        page_size: int = DEFAULT_PAGE_SIZE,
    ) -> None:
        self.dataset = str(dataset)
        self.owner, self.name, self.version = parse_dataset_slug(self.dataset)
        self.api_base = str(api_base).rstrip("/")
        self.transport = transport if transport is not None else UrllibTransport()
        self.timeout = float(timeout)
        self.page_size = max(1, int(page_size))

    def _list_url(self, page_token: str | None) -> str:
        params: dict[str, str] = {"pageSize": str(self.page_size)}
        if page_token:
            params["pageToken"] = page_token
        if self.version:
            params["datasetVersionNumber"] = str(self.version)
        base = (
            f"{self.api_base}/datasets/list/"
            f"{urllib.parse.quote(self.owner, safe='')}/"
            f"{urllib.parse.quote(self.name, safe='')}"
        )
        return f"{base}?{urllib.parse.urlencode(params)}"

    def download_url(self, file_name: str) -> str:
        quoted_file = urllib.parse.quote(str(file_name).replace("\\", "/"), safe="/")
        url = (
            f"{self.api_base}/datasets/download/"
            f"{urllib.parse.quote(self.owner, safe='')}/"
            f"{urllib.parse.quote(self.name, safe='')}/{quoted_file}"
        )
        if self.version:
            url += "?" + urllib.parse.urlencode({"datasetVersionNumber": str(self.version)})
        return url

    def _open(self, url: str, headers: Mapping[str, str]) -> Any:
        try:
            return self.transport.open(url, headers, self.timeout)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read(400).decode("utf-8", errors="replace").strip()
            except Exception:
                body = ""
            raise DownloadError(
                f"HTTP {exc.code} for {url}" + (f": {body[:200]}" if body else "")
            ) from exc
        except urllib.error.URLError as exc:
            raise DownloadError(f"network error for {url}: {exc.reason}") from exc
        except OSError as exc:
            raise DownloadError(f"network error for {url}: {exc}") from exc
        except DownloadError:
            raise
        except Exception as exc:
            raise DownloadError(f"transport error for {url}: {type(exc).__name__}: {exc}") from exc

    def _get_json(self, url: str) -> dict[str, Any]:
        headers = _auth_headers()
        headers["Accept"] = "application/json"
        resp = self._open(url, headers)
        try:
            status = getattr(resp, "status", None)
            if status is None:
                status = getattr(resp, "code", 200)
            if int(status) != 200:
                raise DownloadError(f"unexpected HTTP status {status} for {url}")
            raw = resp.read()
        finally:
            close = getattr(resp, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        if isinstance(raw, bytes):
            text = raw.decode("utf-8-sig", errors="replace")
        else:
            text = str(raw)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise DownloadError(f"invalid JSON listing response from {url}: {exc}") from exc
        if not isinstance(payload, dict):
            raise DownloadError(f"unexpected listing response type from {url}: {type(payload).__name__}")
        return payload

    def list_pages(self) -> Iterator[list[dict[str, Any]]]:
        token: str | None = None
        seen_tokens: set[str] = set()
        page_count = 0
        while True:
            if token:
                if token in seen_tokens:
                    raise DownloadError("Kaggle listing pagination loop detected")
                seen_tokens.add(token)
            url = self._list_url(token)
            payload = self._get_json(url)
            err = str(payload.get("errorMessage") or payload.get("error_message") or "").strip()
            files = payload.get("datasetFiles")
            if files is None:
                files = payload.get("files")
            if files is None:
                files = []
            if not isinstance(files, list):
                raise DownloadError(f"unexpected datasetFiles field type in listing: {type(files).__name__}")
            if err and not files:
                raise DownloadError(f"Kaggle API error listing {self.dataset}: {err}")
            yield [f for f in files if isinstance(f, dict)]
            page_count += 1
            if page_count > 100_000:
                raise DownloadError("Kaggle listing pagination did not terminate")
            next_token = payload.get("nextPageToken")
            if next_token is None:
                next_token = payload.get("next_page_token")
            if not next_token:
                break
            token = str(next_token)

    def iter_files(
        self,
        mode: str = "1v1",
        limit: int | None = None,
    ) -> list[DatasetFile]:
        mode_norm = str(mode).strip().lower()
        if mode_norm not in VALID_MODES and mode_norm != "all":
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES + ('all',)}")
        if limit is not None and int(limit) < 1:
            raise ValueError("--limit must be >= 1")
        selected: list[DatasetFile] = []
        seen_names: set[str] = set()
        for page in self.list_pages():
            for raw in page:
                name = _entry_name(raw)
                if not name:
                    continue
                if not name.lower().endswith(".replay"):
                    continue
                if name in seen_names:
                    continue
                inferred = infer_mode(name, raw)
                if mode_norm != "all" and inferred != mode_norm:
                    continue
                seen_names.add(name)
                selected.append(
                    DatasetFile(
                        name=name,
                        size=_parse_size(raw),
                        mode=inferred,
                        creation_date=str(raw.get("creationDate") or raw.get("creation_date") or ""),
                        raw=dict(raw),
                    )
                )
                if limit is not None and len(selected) >= int(limit):
                    return selected
        return selected

    def download_file(
        self,
        entry: DatasetFile,
        target: str | os.PathLike[str],
        *,
        resume: bool = False,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> DownloadResult:
        target_path = Path(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        expected = entry.size if entry.size is not None and entry.size > 0 else None

        if target_path.exists():
            if resume:
                actual = target_path.stat().st_size
                if expected is not None and actual == expected:
                    return DownloadResult(
                        entry=entry,
                        target=target_path,
                        expected_size=expected,
                        bytes_downloaded=0,
                        skipped=True,
                        ok=True,
                    )
                # Incomplete or mismatched size: remove and retry.
                try:
                    target_path.unlink()
                except OSError as exc:
                    raise DownloadError(f"{entry.name}: cannot remove incomplete file {target_path}: {exc}") from exc

        part_path = target_path.with_name(target_path.name + ".part")
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError as exc:
                raise DownloadError(f"{entry.name}: cannot remove stale part file {part_path}: {exc}") from exc

        url = self.download_url(entry.name)
        headers = _auth_headers()
        headers["Accept"] = "application/octet-stream"
        resp = None
        try:
            resp = self._open(url, headers)
            status = getattr(resp, "status", None)
            if status is None:
                status = getattr(resp, "code", 200)
            if int(status) != 200:
                raise DownloadError(f"{entry.name}: unexpected HTTP status {status}")
            resp_headers = getattr(resp, "headers", None)
            content_length_raw = _get_header(resp_headers, "Content-Length")
            content_length = _parse_int(content_length_raw) if content_length_raw is not None else None
            if content_length is not None and content_length < 0:
                content_length = None
            if (
                content_length is not None
                and expected is not None
                and content_length != expected
            ):
                raise DownloadError(
                    f"{entry.name}: Content-Length {content_length} does not match "
                    f"dataset listing size {expected}"
                )
            effective_expected = expected if expected is not None else content_length
            if effective_expected is None:
                raise DownloadError(
                    f"{entry.name}: cannot verify size (no dataset listing totalBytes and no Content-Length)"
                )

            written = 0
            with open(part_path, "wb") as fh:
                while True:
                    chunk = resp.read(int(chunk_size))
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > effective_expected:
                        raise DownloadError(
                            f"{entry.name}: response exceeded expected size {effective_expected} bytes"
                        )
                    fh.write(chunk)
                fh.flush()
                os.fsync(fh.fileno())
            if written != effective_expected:
                raise DownloadError(
                    f"{entry.name}: size mismatch: downloaded {written} bytes, expected {effective_expected}"
                )
            os.replace(part_path, target_path)
            return DownloadResult(
                entry=entry,
                target=target_path,
                expected_size=effective_expected,
                bytes_downloaded=written,
                skipped=False,
                ok=True,
            )
        except DownloadError:
            try:
                if part_path.exists():
                    part_path.unlink()
            except OSError:
                pass
            raise
        except Exception as exc:
            try:
                if part_path.exists():
                    part_path.unlink()
            except OSError:
                pass
            raise DownloadError(
                f"{entry.name}: download failed: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            if resp is not None:
                close = getattr(resp, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass


def plan_targets(entries: Sequence[DatasetFile], out_dir: str | os.PathLike[str]) -> list[Path]:
    """Map selected dataset files to flat output paths (``out/<basename>``).

    Basename collisions across folders are disambiguated by replacing path
    separators with ``__`` (deterministic, keeps ``out/*.replay`` usable).
    """
    out = Path(out_dir)
    basenames = [PurePosixPath(e.name.replace("\\", "/")).name for e in entries]
    counts = Counter(basenames)
    used: set[str] = set()
    targets: list[Path] = []
    for idx, (entry, basename) in enumerate(zip(entries, basenames)):
        if counts[basename] == 1:
            candidate = basename
        else:
            candidate = entry.name.replace("\\", "/").replace("/", "__")
        if candidate in used:
            candidate = f"{candidate}.{idx}"
        used.add(candidate)
        targets.append(out / candidate)
    return targets


def _preview_action(entry: DatasetFile, target: Path, resume: bool) -> str:
    if target.exists():
        expected = entry.size if entry.size is not None and entry.size > 0 else None
        actual = target.stat().st_size
        if resume and expected is not None and actual == expected:
            return "skip-complete"
        if expected is not None and actual != expected:
            return "replace-incomplete" if resume else "overwrite"
        return "skip-complete" if resume else "overwrite"
    part = target.with_name(target.name + ".part")
    if part.exists():
        return "retry-incomplete"
    return "download"


def _safe_download(
    client: KaggleClient,
    entry: DatasetFile,
    target: Path,
    resume: bool,
    chunk_size: int,
) -> DownloadResult:
    try:
        return client.download_file(entry, target, resume=resume, chunk_size=chunk_size)
    except DownloadError as exc:
        return DownloadResult(
            entry=entry,
            target=target,
            expected_size=entry.size,
            ok=False,
            error=str(exc),
        )
    except Exception as exc:  # pragma: no cover - defensive isolation per file
        return DownloadResult(
            entry=entry,
            target=target,
            expected_size=entry.size,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )


def download_all(
    client: KaggleClient,
    entries: Sequence[DatasetFile],
    targets: Sequence[Path],
    *,
    resume: bool = False,
    workers: int = 8,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    progress_cb: Callable[[DownloadResult], None] | None = None,
) -> list[DownloadResult]:
    if len(entries) != len(targets):
        raise ValueError("entries and targets length mismatch")
    if not entries:
        return []
    if int(workers) < 1:
        raise ValueError("--workers must be >= 1")
    results: list[DownloadResult | None] = [None] * len(entries)
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=int(workers)) as executor:
        futures = {
            executor.submit(_safe_download, client, entry, target, resume, chunk_size): idx
            for idx, (entry, target) in enumerate(zip(entries, targets))
        }
        for fut in as_completed(futures):
            idx = futures[fut]
            result = fut.result()
            results[idx] = result
            if progress_cb is not None:
                with lock:
                    progress_cb(result)
    return [r for r in results if r is not None]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download Rocket League replays from a public Kaggle dataset."
    )
    parser.add_argument(
        "--mode",
        default="1v1",
        choices=(*VALID_MODES, "all"),
        help="Replay mode filter (default: 1v1).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of replay files.")
    parser.add_argument("--out", required=True, help="Output directory for .replay files.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel downloads (default: 8).")
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"Kaggle dataset slug owner/dataset[/version] (default: {DEFAULT_DATASET}).",
    )
    parser.add_argument("--resume", action="store_true", help="Skip complete files, retry incomplete.")
    parser.add_argument("--dry-run", action="store_true", help="List planned actions without downloading.")
    parser.add_argument("--list", action="store_true", help="List selected dataset files and exit.")
    parser.add_argument(
        "--api-base",
        default=DEFAULT_API_BASE,
        help=f"Kaggle API base URL (default: {DEFAULT_API_BASE}).",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=DEFAULT_PAGE_SIZE,
        help=f"Kaggle listing page size (default: {DEFAULT_PAGE_SIZE}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP timeout in seconds (default: 60).",
    )
    return parser


def run(args: argparse.Namespace, *, transport: Any | None = None) -> int:
    if args.limit is not None and int(args.limit) < 1:
        raise ValueError("--limit must be >= 1")
    if int(args.workers) < 1:
        raise ValueError("--workers must be >= 1")
    client = KaggleClient(
        args.dataset,
        api_base=args.api_base,
        transport=transport,
        timeout=float(args.timeout),
        page_size=int(args.page_size),
    )
    entries = client.iter_files(mode=args.mode, limit=args.limit)
    targets = plan_targets(entries, args.out)

    if args.list:
        for entry, target in zip(entries, targets):
            size_str = str(entry.size) if entry.size is not None else "?"
            print(f"{entry.mode}\t{size_str}\t{entry.name}\t->\t{target}")
        print(
            f"listed {len(entries)} .replay file(s) from {args.dataset} "
            f"(mode={args.mode}, limit={args.limit})"
        )
        return 0

    if not entries:
        raise DownloadError(
            f"No .replay files matched mode {args.mode!r} in dataset {args.dataset}"
        )

    if args.dry_run:
        planned = 0
        skipped = 0
        for entry, target in zip(entries, targets):
            action = _preview_action(entry, target, bool(args.resume))
            if action == "skip-complete":
                skipped += 1
            else:
                planned += 1
            size_str = str(entry.size) if entry.size is not None else "?"
            print(f"[dry-run] {action}\t{target}\t<- {entry.name}\t({size_str} bytes)")
        print(
            f"dry-run summary: selected={len(entries)} to_download={planned} "
            f"skip_complete={skipped} out={args.out}"
        )
        return 0

    Path(args.out).mkdir(parents=True, exist_ok=True)

    def _progress(result: DownloadResult) -> None:
        if not result.ok:
            print(f"FAIL {result.target}: {result.error}", file=sys.stderr, flush=True)
        elif result.skipped:
            print(f"SKIP {result.target} ({result.expected_size} bytes, verified)", flush=True)
        else:
            print(f"OK   {result.target} ({result.bytes_downloaded} bytes)", flush=True)

    results = download_all(
        client,
        entries,
        targets,
        resume=bool(args.resume),
        workers=int(args.workers),
        progress_cb=_progress,
    )
    failed = [r for r in results if not r.ok]
    skipped = [r for r in results if r.ok and r.skipped]
    downloaded = [r for r in results if r.ok and not r.skipped]
    total_bytes = sum(r.bytes_downloaded for r in downloaded)
    print(
        f"download summary: selected={len(entries)} downloaded={len(downloaded)} "
        f"skipped={len(skipped)} failed={len(failed)} bytes={total_bytes} out={args.out}"
    )
    if failed:
        print("errors:", file=sys.stderr)
        for r in failed:
            print(f"  {r.entry.name}: {r.error}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return run(args)
    except (ValueError, DownloadError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
