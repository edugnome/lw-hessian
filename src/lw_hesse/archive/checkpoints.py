"""One real step per archival trajectory. Raw checkpoint bytes are never written."""

import csv
import gzip
import hashlib
import io
import json
import re
import struct
import zlib
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

CORPUS = "2025-05-20 21:34:23"
VARIANTS = ("no", "sure", "huge")
STEP = 50
CHUNK = 1 << 20
MAX_MEMBER = 3 << 30
PATTERN = re.compile(r"results/([^/]+)/([^/]+)/(no|sure|huge)/([0-9]+)-data\.pkl")


def _tasks(archive: ZipFile) -> dict[str, str]:
    log = archive.getinfo(f"results/{CORPUS}/common_results.txt")
    if log.file_size > 2_000_000:
        raise ValueError("oversize common log")
    tasks: dict[str, str] = {}
    for ds, task in re.findall(
        r"Starting training for dataset '([^'\n]+)' \((classification|regression)\)",
        archive.read(log).decode(),
    ):
        if ds in tasks and tasks[ds] != task:
            raise ValueError("conflicting task labels")
        tasks[ds] = task
    return tasks


def select_members(archive: ZipFile, *, steps=None) -> list[dict]:
    groups: defaultdict[tuple[str, str], dict[int, ZipInfo]] = defaultdict(dict)
    for entry in archive.infolist():
        match = PATTERN.fullmatch(entry.filename)
        if not match:
            continue
        date, ds, v, number = match.groups()
        if date != CORPUS:
            raise ValueError("unexpected second corpus")
        bucket = groups[ds, v]
        step = int(number)
        if step in bucket:
            raise ValueError(f"duplicate checkpoint: {entry.filename}")
        bucket[step] = entry
    if steps is None:
        common = (
            set.intersection(*(set(b) for b in groups.values())) if groups else set()
        )
        if not common or min(common) != STEP:
            raise ValueError("unexpected earliest common step")
        steps = (STEP,)
    else:
        steps = tuple(steps)
        if (
            not steps
            or len(set(steps)) != len(steps)
            or any(type(s) is not int or s not in (50, 100) for s in steps)
        ):
            raise ValueError("steps must be a nonempty selection of 50 and 100")
        steps = tuple(sorted(steps))
    tasks = _tasks(archive)
    result = []
    for ds, v in sorted(groups, key=lambda pair: (pair[0], VARIANTS.index(pair[1]))):
        for step in steps:
            if step not in groups[ds, v]:
                continue
            entry = groups[ds, v][step]
            if not 0 < entry.file_size <= MAX_MEMBER:
                raise ValueError("member exceeds inspection budget")
            result.append(
                dict(
                    dataset=ds,
                    variant=v,
                    step=step,
                    task=tasks.get(ds, "unknown"),
                    member=entry.filename,
                    bytes=entry.file_size,
                    crc32=f"{entry.CRC:08x}",
                )
            )
    return result


def read_archive(path: Path, *, steps=None):
    with ZipFile(path) as z:
        for rec in select_members(z, steps=steps):
            try:
                with z.open(rec["member"]) as stream:
                    yield rec, stream
            except (BadZipFile, EOFError, OSError, KeyError, zlib.error) as exc:
                raise ValueError(f"{rec['member']}: {exc}") from exc


def pack_selection(path: Path, target, *, steps=None) -> None:
    """Transport existing deflate payloads unchanged, with gzip framing for bounded reads."""
    with (
        ZipFile(path) as src,
        path.open("rb") as disk,
        ZipFile(target, "w", compression=ZIP_STORED) as dst,
    ):
        selections = select_members(src, steps=steps)
        dst.writestr(
            "selection.json", json.dumps(selections, ensure_ascii=False).encode("utf8")
        )
        for i, rec in enumerate(selections):
            info = src.getinfo(rec["member"])
            disk.seek(info.header_offset)
            h = disk.read(30)
            if (
                h[:4] != b"PK\x03\x04"
                or info.compress_type != ZIP_DEFLATED
                or info.flag_bits & 1
            ):
                raise ValueError("non-deflate or encrypted input")
            nl, extra = struct.unpack_from("<HH", h, 26)
            if disk.read(nl).decode("utf8") != info.filename:
                raise ValueError("local header disagrees with directory")
            disk.seek(extra, 1)
            with dst.open(f"{i:03}.gz", "w") as out:
                out.write(bytes.fromhex("1f8b08000000000000ff"))
                left = info.compress_size
                while left:
                    data = disk.read(min(left, CHUNK))
                    if not data:
                        raise ValueError("truncated zip")
                    out.write(data)
                    left -= len(data)
                out.write(struct.pack("<II", info.CRC, info.file_size % 2**32))


def read_bundle(path: Path):
    with ZipFile(path) as z:
        info = z.getinfo("selection.json")
        if info.file_size > 1_000_000:
            raise ValueError("unexpected bundle index size")
        records = json.loads(z.read(info))
        if len(records) != len(z.infolist()) - 1:
            raise ValueError("bundle cardinality")
        for i, rec in enumerate(records):
            if not 0 < rec["bytes"] <= MAX_MEMBER:
                raise ValueError("bundle member size")
            try:
                with (
                    z.open(f"{i:03}.gz") as packed,
                    gzip.GzipFile(fileobj=packed) as stream,
                ):
                    yield rec, stream
            except (BadZipFile, EOFError, OSError, KeyError, zlib.error) as exc:
                raise ValueError(f"{rec.get('member', i)}: {exc}") from exc


class _Digest(io.RawIOBase):
    def __init__(self, source, limit):
        self.source = source
        self.limit = limit
        self.sha = hashlib.sha256()
        self.crc = 0
        self.n = 0

    def readable(self):
        return True

    def readinto(self, b):
        data = self.source.read(min(len(b), CHUNK))
        self.n += len(data)
        if self.n > self.limit:
            raise ValueError("decoded member exceeds declared size")
        self.sha.update(data)
        self.crc = zlib.crc32(data, self.crc)
        b[: len(data)] = data
        return len(data)


def export_rows(records, output: Path, *, extract=None) -> None:
    if extract is None:
        from .reader import extract_stream as extract
    rows = []
    keys = set()
    for rec, raw in records:
        key = rec["dataset"], rec["variant"]
        if (
            key in keys
            or rec["step"] != STEP
            or rec["variant"] not in VARIANTS
            or rec["member"] != f"results/{CORPUS}/{key[0]}/{key[1]}/{STEP}-data.pkl"
        ):
            raise ValueError(f"inconsistent key: {key}")
        keys.add(key)
        pipe = _Digest(raw, rec["bytes"])
        with io.BufferedReader(pipe, buffer_size=65536) as stream:
            try:
                metrics = extract(stream, expected_step=STEP)
            except (ValueError, EOFError) as exc:
                raise ValueError(f"{rec['member']}: {exc}") from exc
            if (
                stream.read(1)
                or pipe.n != rec["bytes"]
                or f"{pipe.crc:08x}" != rec["crc32"]
            ):
                raise ValueError(f"size, CRC or trailing bytes: {key}")
        shapes = metrics.pop("weight_shapes")
        step = metrics.pop("step")
        if (
            step != STEP
            or len(shapes) < 2
            or any(len(s) != 2 for s in shapes)
            or any(a[0] != b[1] for a, b in zip(shapes, shapes[1:]))
        ):
            raise ValueError(f"inconsistent MLP chain: {key}")
        widths = ";".join(str(s[0]) for s in shapes[:-1])
        rows.append(
            dict(
                dataset=key[0],
                variant=key[1],
                task=rec["task"],
                step=step,
                unit="checkpoint",
                source_kind="historical",
                member_sha256=pipe.sha.hexdigest(),
                member_crc32=rec["crc32"],
                input_width=shapes[0][1],
                hidden_widths=widths,
                output_width=shapes[-1][0],
                block="layer.1",
                activation="unknown",
                batch_indices="unknown",
                operator_reconstructed="false",
                **metrics,
            )
        )
    if not rows:
        raise ValueError("empty selection")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def archive_coverage(archive: ZipFile) -> list[dict]:
    """One slot per named dataset x variant; absence of files is not a failed training run."""
    tasks = _tasks(archive)
    names = set(archive.namelist())
    snapshots = defaultdict(set)
    for n in names:
        m = PATTERN.fullmatch(n)
        if m and m[1] == CORPUS:
            if m[2] not in tasks:
                raise ValueError("checkpoint has no dataset start label")
            snapshots[m[2], m[3]].add(int(m[4]))
    return [
        dict(
            dataset=d,
            variant=v,
            task=tasks[d],
            has_variant_log=f"results/{CORPUS}/{d}/{v}/logs.log" in names,
            snapshots=len(snapshots[d, v]),
            has_step50=STEP in snapshots[d, v],
        )
        for d in sorted(tasks)
        for v in VARIANTS
    ]
