"""NVOpt profiling helper for Autoresearch profile rounds: guarded, capped output in $NVOPT_ARTIFACTS_DIR.

Copy this file into the repository (for example autoresearch/profiling/nvopt_prof.py) and import it. Every call is a
no-op unless the run has NVOPT_PROFILE=1 and NVOPT_ARTIFACTS_DIR set, as NVOpt's profile rounds do. Caps are
configurable in code, never by editing this file, and nothing is dropped silently: nvopt_prof.txt counts what every cap
left out. nvopt_prof.hpp is the same helper for C++ and writes the same files.

    import nvopt_prof as prof

    prof.configure(max_points=400)                  # optional, before recording; see Config
    with prof.scope("find_move", lane=3):           # wall time of a phase (cpu=True adds thread CPU time)
        ...
    prof.count("moves", n, lane=3)                  # add n to a counter
    prof.series("best_violation", t, v, lane=3)     # one (x, y) point; lane: a climber, worker, or instance
    prof.note(f"inst07 climber 3: restart {k}")     # free-form lines, in order, in notes.txt
    prof.summary(f"inst07 best={b} time_ms={ms}")   # one SUMMARY line in summary.txt
    prof.write("cuts/inst07.txt", text)             # a free-form file of your own; each call appends
    prof.dump()                                     # writes everything so far; runs again at exit

Files, all under $NVOPT_ARTIFACTS_DIR (and Config.subdir):
    nvopt_prof.txt  start here: every file written, every cap hit (DROPPED and CUT lines), scopes, counters
    summary.txt     SUMMARY lines; keep it within one analyst read (about 12,000 characters: 50 lines of 200)
    notes.txt       note lines in order, up to max_note_lines and max_note_bytes
    series.csv      series,lane,i,x,y rows grouped by series and lane; a series past max_points keeps every
                    2^k-th point and its last one, so it still spans the whole run
    series.txt      one line per series and lane: points seen and kept, x range, y min, max and last
    <your names>    files from write(), each up to max_file_bytes

The analyst reads about 12,000 characters per call, searches whole files, and sees 300 characters of a line in a
search, so the defaults keep a short-named series within one read and SUMMARY lines within one search line. Names past
48 bytes are cut and end in "~" and a hash of the whole name. One process writes one directory: processes that share
$NVOPT_ARTIFACTS_DIR each set their own Config.subdir (at most 3 parts; a run stores at most 50 files).
"""

from __future__ import annotations

import atexit
import os
import re
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields

ANALYST_READ_CHARS = 12_000
ANALYST_LINE_CHARS = 300
INDEX = "nvopt_prof.txt"
SUMMARY = "summary.txt"
NOTES = "notes.txt"
SERIES = "series.csv"
SERIES_STATS = "series.txt"
RESERVED = (INDEX, SUMMARY, NOTES, SERIES, SERIES_STATS)
CUT_MARK = b" [...]"
# Longer series, scope, counter and lane names are cut and end in "~" and a hash of the whole name.
MAX_NAME_BYTES = 48
# Past a cap, this many distinct rejected series and write names are kept for the record; the rest are only counted.
MAX_DROPPED_NAMES = 32
_NAME_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,99}")
_UNSAFE = re.compile(r"[\t\n\x0b\x0c\r ,\"]")


@dataclass
class Config:
    """Caps on what one process records. The defaults fit the analyst's reads and a run's artifact limits (at most
    50 files, 20 MiB each, 100 MiB in all)."""

    max_series: int = 512  # series and lane pairs, such as 64 instances of 8 lanes
    max_points: int = 200  # rows of one series and lane in series.csv: about half of one analyst read
    max_note_lines: int = 20_000
    max_note_bytes: int = 2 << 20
    max_line_bytes: int = 2_000  # a longer note line is cut, ending in " [...]"
    max_summary_lines: int = 1_000
    max_summary_bytes: int = ANALYST_LINE_CHARS  # a longer SUMMARY line is cut, ending in " [...]"
    max_files: int = 16  # names given to write()
    max_file_bytes: int = 2 << 20  # per name given to write()
    subdir: str = ""  # a relative directory of at most 3 parts under $NVOPT_ARTIFACTS_DIR for this process's files


class _Series:
    __slots__ = ("seen", "stride", "kept", "x_first", "last", "y_min", "y_max")

    def __init__(self) -> None:
        self.seen = 0
        self.stride = 1
        self.kept: list[tuple[int, float, float]] = []
        self.x_first = 0.0
        self.last = (0, 0.0, 0.0)
        self.y_min = self.y_max = 0.0

    def add(self, x: float, y: float, max_points: int) -> None:
        i = self.seen
        self.seen += 1
        if i == 0:
            self.x_first, self.y_min, self.y_max = x, y, y
        else:
            self.y_min = y if y < self.y_min else self.y_min
            self.y_max = y if y > self.y_max else self.y_max
        self.last = (i, x, y)
        if i % self.stride == 0:
            self.kept.append(self.last)
            while len(self.kept) >= max_points:
                self.stride *= 2
                self.kept = [p for p in self.kept if p[0] % self.stride == 0]

    def rows(self) -> list[tuple[int, float, float]]:
        return self.kept + [self.last] if self.kept[-1][0] != self.last[0] else list(self.kept)


class _File:
    __slots__ = ("path", "rel", "size", "dropped")

    def __init__(self, path: str, rel: str, size: int) -> None:
        self.path, self.rel, self.size, self.dropped = path, rel, size, 0


class _State:
    def __init__(self) -> None:
        self.config = Config()
        self.scopes: dict[tuple[str, object], list[float]] = {}
        self.counters: dict[tuple[str, object], int] = {}
        self.series: dict[tuple[str, object], _Series] = {}
        self.notes: list[bytes] = []
        self.note_bytes = 0
        self.notes_full = False
        self.notes_dropped = [0, 0]
        self.notes_cut = 0
        self.summaries: list[bytes] = []
        self.summaries_dropped = 0
        self.summaries_cut = 0
        self.series_dropped: dict[tuple[str, object], None] = {}
        self.series_dropped_more = False
        self.series_dropped_points = 0
        self.files: dict[str, _File] = {}
        self.refused: dict[str, list] = {}
        self.refused_other = [0, 0]


_lock = threading.RLock()
_state = _State()
_enabled: bool | None = None
_registered = False


def enabled() -> bool:
    """Whether this run records: NVOPT_PROFILE=1 and NVOPT_ARTIFACTS_DIR set (checked once)."""
    global _enabled, _registered
    if _enabled is None:
        _enabled = os.environ.get("NVOPT_PROFILE") == "1" and bool(os.environ.get("NVOPT_ARTIFACTS_DIR"))
        if _enabled and not _registered:
            atexit.register(dump)
            _registered = True
    return _enabled


def _reset() -> None:
    """Forget everything recorded and check the environment again (for tests)."""
    global _state, _enabled
    with _lock:
        _state, _enabled = _State(), None


def configure(**caps: object) -> Config:
    """Set caps (the fields of Config) before recording; returns the configuration in force."""
    known = {f.name for f in fields(Config)}
    with _lock:
        for key, value in caps.items():
            if key not in known:
                raise TypeError(f"nvopt_prof.configure: unknown cap {key!r}")
            setattr(_state.config, key, value)
        _state.config.max_points = max(2, int(_state.config.max_points))
        return _state.config


def _fnv1a(data: bytes) -> int:
    value = 0x811C9DC5
    for byte in data:
        value = ((value ^ byte) * 0x01000193) & 0xFFFFFFFF
    return value


def _field(text: object) -> str:
    """The text as one field of the output: separators become "_", and a name past MAX_NAME_BYTES is cut and ends in
    "~" and the FNV-1a hash of the whole name, so long names stay apart."""
    data = (_UNSAFE.sub("_", str(text)) or "_").encode("utf-8", "replace")
    if len(data) > MAX_NAME_BYTES:
        data = data[: _utf8_floor(data, MAX_NAME_BYTES - 9)] + b"~" + b"%08x" % _fnv1a(data)
    return data.decode("utf-8", "replace")


def _lane(lane: object) -> str:
    return "-" if lane is None else _field(lane)


def _lane_order(key: tuple[str, object]) -> tuple:
    name, lane = key
    if lane is None:
        return (name, 0, -1, "")
    return (name, 0, lane, "") if isinstance(lane, int) else (name, 1, 0, str(lane))


def _utf8_floor(data: bytes, limit: int) -> int:
    """The largest length within limit that ends data on a character boundary."""
    end = max(0, min(limit, len(data)))
    while 0 < end < len(data) and data[end] & 0xC0 == 0x80:
        end -= 1
    return end


def _capped(line: bytes, limit: int) -> tuple[bytes, bool]:
    if len(line) <= limit:
        return line, False
    return line[: _utf8_floor(line, limit - len(CUT_MARK))] + CUT_MARK, True


def _subdir() -> str:
    """Config.subdir without its slashes, or "" when the helper's files under it would not be valid artifact names
    (at most 4 parts and 200 characters), since NVOpt never stores those."""
    subdir = _state.config.subdir.strip("/")
    parts = subdir.split("/")
    fits = len(parts) <= 3 and len(subdir) + 1 + max(map(len, RESERVED)) <= 200
    return subdir if fits and all(_NAME_PART.fullmatch(part) for part in parts) else ""


def _dir() -> str:
    return os.path.join(os.environ.get("NVOPT_ARTIFACTS_DIR", ""), _subdir())


def _rel(name: str) -> str:
    subdir = _subdir()
    return f"{subdir}/{name}" if subdir else name


@contextmanager
def scope(name: str, lane: object = None, cpu: bool = False) -> Iterator[None]:
    """Time the block: calls, total, mean and max wall time per (name, lane); cpu=True adds thread CPU time."""
    if not enabled():
        yield
        return
    start, cpu_start = time.perf_counter_ns(), time.thread_time_ns() if cpu else 0
    try:
        yield
    finally:
        took = time.perf_counter_ns() - start
        cpu_took = time.thread_time_ns() - cpu_start if cpu else 0
        with _lock:
            stat = _state.scopes.setdefault((_field(name), lane), [0, 0, 0, 0])
            stat[0] += 1
            stat[1] += took
            stat[2] = max(stat[2], took)
            stat[3] += cpu_took


def count(name: str, n: int = 1, lane: object = None) -> None:
    """Add n to the counter (name, lane)."""
    if not enabled():
        return
    with _lock:
        key = (_field(name), lane)
        _state.counters[key] = _state.counters.get(key, 0) + int(n)


def series(name: str, x: float, y: float, lane: object = None) -> None:
    """One (x, y) point of the series (name, lane)."""
    if not enabled():
        return
    with _lock:
        key = (_field(name), lane)
        st = _state
        found = st.series.get(key)
        if found is None:
            if len(st.series) >= st.config.max_series:
                st.series_dropped_points += 1
                if key not in st.series_dropped:
                    if len(st.series_dropped) < MAX_DROPPED_NAMES:
                        st.series_dropped[key] = None
                    else:
                        st.series_dropped_more = True
                return
            found = st.series[key] = _Series()
        found.add(float(x), float(y), max(2, int(_state.config.max_points)))


def note(text: str) -> None:
    """Free-form lines (split at newlines) at the end of notes.txt; past a cap every later line is only counted."""
    if not enabled():
        return
    with _lock:
        st, cfg = _state, _state.config
        for part in str(text).split("\n"):
            line, cut = _capped(part.rstrip("\r").encode("utf-8", "replace"), cfg.max_line_bytes)
            full = len(st.notes) >= cfg.max_note_lines or st.note_bytes + len(line) + 1 > cfg.max_note_bytes
            if st.notes_full or full:
                st.notes_full = True
                st.notes_dropped[0] += 1
                st.notes_dropped[1] += len(line) + 1
                continue
            st.notes.append(line)
            st.note_bytes += len(line) + 1
            st.notes_cut += cut


def summary(text: str) -> None:
    """One SUMMARY line in summary.txt, such as "inst07 best=12 time_ms=340"; keep it under 200 characters."""
    if not enabled():
        return
    line = " ".join(str(text).replace("\r", " ").split("\n"))
    line = line if line.startswith("SUMMARY") else f"SUMMARY {line}"
    with _lock:
        st, cfg = _state, _state.config
        if len(st.summaries) >= cfg.max_summary_lines:
            st.summaries_dropped += 1
            return
        data, cut = _capped(line.encode("utf-8", "replace"), cfg.max_summary_bytes)
        st.summaries.append(data)
        st.summaries_cut += cut


def _refusal(name: str) -> str | None:
    rel = _rel(name)
    parts = rel.split("/")
    if len(rel) > 200 or len(parts) > 4 or not all(_NAME_PART.fullmatch(part) for part in parts):
        return "not a valid artifact name (1 to 4 parts of letters, digits, '.', '_', '-'; at most 200 characters)"
    if name in RESERVED:
        return "a name nvopt_prof writes itself"
    if len(_state.files) >= _state.config.max_files:
        return f"past max_files={_state.config.max_files}"
    return None


def write(name: str, data: str | bytes) -> None:
    """Append data to the free-form file name (a relative path), up to max_file_bytes; what does not fit is
    counted. The cut keeps whole lines when it can and never splits a UTF-8 character."""
    if not enabled():
        return
    raw = data.encode("utf-8", "replace") if isinstance(data, str) else bytes(data)
    with _lock:
        st, cfg = _state, _state.config
        found = st.files.get(name)
        if found is None:
            reason = _refusal(name)
            if reason is not None:
                refused = st.refused.get(name)
                if refused is None and len(st.refused) >= MAX_DROPPED_NAMES:
                    refused = st.refused_other
                elif refused is None:
                    refused = st.refused[name] = [reason, 0, 0]
                refused[-2] += len(raw)
                refused[-1] += 1
                return
            path = os.path.join(_dir(), name)
            found = st.files[name] = _File(path, _rel(name), os.path.getsize(path) if os.path.isfile(path) else 0)
        room = max(0, cfg.max_file_bytes - found.size)
        keep = len(raw)
        if keep > room:
            keep = _utf8_floor(raw, room)
            line_end = raw.rfind(b"\n", 0, keep)
            keep = line_end + 1 if line_end >= 0 else keep
        if keep:
            try:
                os.makedirs(os.path.dirname(found.path), exist_ok=True)
                with open(found.path, "ab") as handle:
                    handle.write(raw[:keep])
            except OSError as exc:
                print(f"nvopt_prof: could not write {found.rel}: {exc}", file=sys.stderr)
                keep = 0
        found.size += keep
        found.dropped += len(raw) - keep


def _put(path: str, lines: list[bytes]) -> int:
    data = b"".join(line + b"\n" for line in lines)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(data)
    except OSError as exc:
        print(f"nvopt_prof: could not write {path}: {exc}", file=sys.stderr)
    return len(data)


def _g(value: float) -> str:
    return "%.9g" % value


def _dropped() -> list[str]:
    st, cfg = _state, _state.config
    out = []
    if cfg.subdir.strip("/") and not _subdir():
        out.append(f"DROPPED subdir {_field(cfg.subdir)}: not a valid artifact path; wrote to the top directory")
    if st.notes_dropped[0]:
        out.append(
            f"DROPPED notes: {st.notes_dropped[0]} lines ({st.notes_dropped[1]} bytes) past "
            f"max_note_lines={cfg.max_note_lines} or max_note_bytes={cfg.max_note_bytes}"
        )
    if st.summaries_dropped:
        out.append(f"DROPPED summary: {st.summaries_dropped} lines past max_summary_lines={cfg.max_summary_lines}")
    if st.series_dropped:
        first_name, first_lane = min(st.series_dropped, key=_lane_order)
        more = "+" if st.series_dropped_more else ""
        out.append(
            f"DROPPED series: {len(st.series_dropped)}{more} series ({st.series_dropped_points} points) past "
            f"max_series={cfg.max_series}, first {first_name} lane={_lane(first_lane)}"
        )
    thinned = [s for s in st.series.values() if s.seen > len(s.rows())]
    if thinned:
        seen = sum(s.seen for s in thinned)
        kept = sum(len(s.rows()) for s in thinned)
        out.append(
            f"DROPPED points: {seen - kept} of {seen} points in {len(thinned)} series past max_points="
            f"{cfg.max_points}; each keeps every 2^k-th point and its last (series.txt)"
        )
    if st.notes_cut:
        out.append(f"CUT notes: {st.notes_cut} lines cut to max_line_bytes={cfg.max_line_bytes}")
    if st.summaries_cut:
        out.append(f"CUT summary: {st.summaries_cut} lines cut to max_summary_bytes={cfg.max_summary_bytes}")
    for found in st.files.values():
        if found.dropped:
            out.append(f"DROPPED write {found.rel}: {found.dropped} bytes past max_file_bytes={cfg.max_file_bytes}")
    for name, (reason, size, calls) in st.refused.items():
        out.append(f"DROPPED write {_field(name)}: {reason}; {size} bytes in {calls} calls")
    if st.refused_other[1]:
        size, calls = st.refused_other
        out.append(f"DROPPED write: {calls} more calls ({size} bytes) to names past the {MAX_DROPPED_NAMES} above")
    return out


def dump() -> None:
    """Write every file from what was recorded so far (free-form files are already written). Safe to call often."""
    if not enabled():
        return
    with _lock:
        st, base = _state, _dir()
        listed: list[str] = []
        if st.summaries:
            size = _put(os.path.join(base, SUMMARY), st.summaries)
            listed.append(f"{_rel(SUMMARY)}: {len(st.summaries)} lines, {size} bytes")
        if st.notes:
            size = _put(os.path.join(base, NOTES), st.notes)
            listed.append(f"{_rel(NOTES)}: {len(st.notes)} lines, {size} bytes")
        if st.series:
            keys = sorted(st.series, key=_lane_order)
            rows, stats = [b"series,lane,i,x,y"], [b"# one line per series and lane; the points are in series.csv"]
            for key in keys:
                found = st.series[key]
                name, lane = key[0], _lane(key[1])
                points = found.rows()
                rows += [f"{name},{lane},{i},{_g(x)},{_g(y)}".encode() for i, x, y in points]
                stats.append(
                    f"{name} lane={lane} points={found.seen} kept={len(points)} stride={found.stride} "
                    f"x={_g(found.x_first)}..{_g(found.last[1])} y_min={_g(found.y_min)} y_max={_g(found.y_max)} "
                    f"y_last={_g(found.last[2])}".encode()
                )
            size = _put(os.path.join(base, SERIES), rows)
            listed.append(f"{_rel(SERIES)}: {len(rows)} lines, {size} bytes ({len(keys)} series)")
            size = _put(os.path.join(base, SERIES_STATS), stats)
            listed.append(f"{_rel(SERIES_STATS)}: {len(stats)} lines, {size} bytes")
        listed += [f"{found.rel}: {found.size} bytes" for found in st.files.values()]
        index = [
            f"# nvopt_prof (NVOPT_PROFILE=1): start here. One analyst read holds about {ANALYST_READ_CHARS} "
            "characters; artifact_grep searches whole files.",
            "# files",
            *listed,
            "# dropped",
            *(_dropped() or ["none"]),
            "# scopes: name lane calls total_ms mean_us max_us cpu_ms (wall time summed over threads)",
        ]
        by_time = sorted(st.scopes.items(), key=lambda kv: (-kv[1][1], _lane_order(kv[0])))
        for key, (calls, total, most, cpu) in by_time:
            index.append(
                f"{key[0]} {_lane(key[1])} {calls} {total / 1e6:.3f} {total / 1e3 / calls:.3f} {most / 1e3:.3f} "
                f"{cpu / 1e6:.3f}"
            )
        index.append("# counters: name lane value")
        for key in sorted(st.counters, key=_lane_order):
            index.append(f"{key[0]} {_lane(key[1])} {st.counters[key]}")
        _put(os.path.join(base, INDEX), [line.encode("utf-8", "replace") for line in index])
