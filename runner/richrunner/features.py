"""VOLT features, read from RICH's sources every time (no list to maintain).

A VOLT loop names its feature where it runs:

    VOLT::Stage stage("rich.hydro");
    VOLT::HostParallelFor("madvoro.build", n, ...);
    arrays.feature = "rich.hydro";        // a string a loop receives later (any name containing "feature")

Feature names form a hierarchy: "rich.hydro" (or "rich/hydro") is a child of "rich", which is a child of the
default feature ("default", VOLT's ""). A setting on a parent is inherited by every child that does not set it
itself. VOLT matches feature names exactly, so the runner writes one VOLT_CONFIG line per feature found in the
code, with the inherited values filled in.

The scan covers source/ (without examples, tests and builds of the submodules: they are not in a RICH binary),
the selected test's directory and the headers directly under runs/.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

DEFAULT = "default"
BACKENDS = ("serial", "openmp", "gpu")
SOURCE_SUFFIXES = {".cpp", ".cc", ".cxx", ".c", ".hpp", ".hh", ".hxx", ".h", ".ipp", ".tpp", ".inl", ".cu"}
SKIP_DIRS = {"examples", "example", "regression_tests", "tests", "test", "THUNDER", "build", "__pycache__", ".git",
             "CMakeFiles", "external_libraries"}
_NAME = r'"([A-Za-z0-9_][A-Za-z0-9_./\-]*)"'
_IDENT = r'([A-Za-z_][\w]*(?:(?:::|\.|->)[A-Za-z_]\w*)*)'

# Loops (and VOLT calls) that take a feature first
_LITERAL_USES = [
    ("stage", re.compile(r'\bStage\s+\w+\s*[({]\s*' + _NAME)),
    ("stage", re.compile(r'\bVOLT::Stage\s*[({]\s*' + _NAME)),
    ("host_parallel_for", re.compile(r'\bHostParallelFor\s*\(\s*' + _NAME)),
    ("query", re.compile(r'\bVOLT::(?:GetExecution|SetExecution|Threads)\s*\(\s*' + _NAME)),
    ("assignment", re.compile(r'\b\w*[Ff]eature\w*\s*(?:=|\{|\()\s*' + _NAME)),
]
# Loops given a feature through a variable: resolved when the file assigns that variable a literal
_VARIABLE_USES = [
    ("stage", re.compile(r'\bVOLT::Stage\s+\w+\s*[({]\s*' + _IDENT + r'\s*[)}]')),
    ("stage", re.compile(r'\bStage\s+\w+\s*[({]\s*' + _IDENT + r'\s*[)}]')),
    ("host_parallel_for", re.compile(r'\bVOLT::HostParallelFor\s*\(\s*' + _IDENT + r'\s*,\s*[^,()]+,')),
]


def parent_of(name: str) -> str:
    """The parent feature: "rich.hydro" -> "rich", "rich" -> "default"."""
    if name == DEFAULT:
        return ""
    cut = max(name.rfind("."), name.rfind("/"))
    return name[:cut] if cut > 0 else DEFAULT


def ancestors(name: str) -> List[str]:
    """From the default feature down to `name`'s parent."""
    chain = []
    parent = parent_of(name)
    while parent:
        chain.append(parent)
        parent = parent_of(parent)
    return list(reversed(chain))


def strip_comments(text: str) -> str:
    """C/C++ source with comments blanked (newlines kept, so line numbers stay); string literals are kept."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif c == "R" and text.startswith('R"', i) and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            open_paren = text.find("(", i + 2)
            if open_paren < 0:
                out.append(c)
                i += 1
                continue
            delimiter = ")" + text[i + 2:open_paren] + '"'
            j = text.find(delimiter, open_paren)
            j = n if j < 0 else j + len(delimiter)
            out.append(text[i:j])
            i = j
        elif c == '"' or (c == "'" and not (i > 0 and text[i - 1].isalnum())):  # 1'000 digit separators
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(text[i:j])
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


@dataclass
class Use:
    file: str   # relative to the repository
    line: int
    kind: str   # stage, host_parallel_for, query, assignment


@dataclass
class Feature:
    name: str
    uses: List[Use] = field(default_factory=list)


@dataclass
class DynamicUse:
    """A loop whose feature comes from a variable the scan could not resolve."""
    file: str
    line: int
    expression: str


@dataclass
class Scan:
    features: Dict[str, Feature]
    dynamic: List[DynamicUse]
    files_scanned: int

    def tree(self) -> List[Dict]:
        """Every node of the hierarchy (features and the groups above them), parents before children, as dicts:
        name, parent, depth, is_feature, uses (count), files (a few)."""
        names = {DEFAULT}
        for name in self.features:
            names.add(name)
            names.update(ancestors(name))
        nodes = []

        def visit(name: str, depth: int) -> None:
            feature = self.features.get(name)
            uses = feature.uses if feature else []
            nodes.append({
                "name": name, "parent": parent_of(name), "depth": depth, "is_feature": feature is not None,
                "uses": len(uses),
                "locations": [f"{use.file}:{use.line}" for use in uses[:12]],
            })
            for child in sorted(child for child in names if parent_of(child) == name):
                visit(child, depth + 1)

        visit(DEFAULT, 0)
        return nodes

    def to_dict(self) -> Dict:
        return {"features": {name: [asdict(use) for use in feature.uses] for name, feature in self.features.items()},
                "dynamic": [asdict(use) for use in self.dynamic], "files_scanned": self.files_scanned,
                "tree": self.tree()}


def source_files(repo_root: Path, test_dir: Optional[Path] = None) -> List[Path]:
    """The files a RICH binary is built from: source/ (minus submodules' examples, tests and builds), the test's
    directory and the headers directly under runs/."""
    files: List[Path] = []
    roots = [repo_root / "source"]
    if test_dir is not None and test_dir.is_dir():
        roots.append(test_dir)
    for root in roots:
        for directory, subdirs, names in os.walk(root):
            subdirs[:] = [d for d in subdirs if d not in SKIP_DIRS and not d.startswith("build")]
            files.extend(Path(directory) / name for name in names if Path(name).suffix in SOURCE_SUFFIXES)
    runs = repo_root / "runs"
    if runs.is_dir():
        files.extend(path for path in runs.iterdir() if path.is_file() and path.suffix in SOURCE_SUFFIXES)
    return files


_cache: Dict[Path, Tuple[float, List[Tuple[str, int, str]], List[Tuple[int, str]]]] = {}


def _scan_file(path: Path) -> Tuple[List[Tuple[str, int, str]], List[Tuple[int, str]]]:
    """(feature, line, kind) found in the file, and (line, expression) of loops given a variable it cannot resolve.
    Cached by modification time, so the GUI rescans only what changed."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return [], []
    cached = _cache.get(path)
    if cached and cached[0] == mtime:
        return cached[1], cached[2]
    raw = path.read_text(errors="replace")
    found: List[Tuple[str, int, str]] = []
    dynamic: List[Tuple[int, str]] = []
    if "Stage" in raw or "HostParallelFor" in raw or "eature" in raw or "VOLT::" in raw:
        text = strip_comments(raw)
        line_of = _line_index(text)
        literal_values: Dict[str, str] = {}
        for match in re.finditer(r'\b([A-Za-z_]\w*)\s*(?:=|\{|\()\s*' + _NAME, text):
            literal_values.setdefault(match.group(1), match.group(2))
        for kind, pattern in _LITERAL_USES:
            for match in pattern.finditer(text):
                found.append((match.group(1), line_of(match.start()), kind))
        seen = {(line, kind) for _, line, kind in found}
        for kind, pattern in _VARIABLE_USES:
            for match in pattern.finditer(text):
                line = line_of(match.start())
                if (line, kind) in seen:
                    continue
                expression = match.group(1)
                last = re.split(r"::|\.|->", expression)[-1]
                if last in literal_values:
                    found.append((literal_values[last], line, kind))
                elif "eature" in last or kind == "stage":
                    dynamic.append((line, expression))
                seen.add((line, kind))
    _cache[path] = (mtime, found, dynamic)
    return found, dynamic


def _line_index(text: str):
    starts = [0] + [m.end() for m in re.finditer("\n", text)]

    def line_of(offset: int) -> int:
        low, high = 0, len(starts) - 1
        while low < high:
            middle = (low + high + 1) // 2
            if starts[middle] <= offset:
                low = middle
            else:
                high = middle - 1
        return low + 1

    return line_of


def scan(repo_root: Path, test_dir: Optional[Path] = None, files: Optional[Iterable[Path]] = None) -> Scan:
    """The VOLT features RICH's code runs loops as (with the test's own, when `test_dir` is given)."""
    repo_root = Path(repo_root).resolve()
    paths = list(files) if files is not None else source_files(repo_root, test_dir)
    features: Dict[str, Feature] = {}
    dynamic: List[DynamicUse] = []
    for path in paths:
        found, unresolved = _scan_file(path)
        try:
            relative = str(path.resolve().relative_to(repo_root))
        except ValueError:
            relative = str(path)
        for name, line, kind in found:
            name = DEFAULT if name == "default" else name
            features.setdefault(name, Feature(name)).uses.append(Use(relative, line, kind))
        dynamic.extend(DynamicUse(relative, line, expression) for line, expression in unresolved)
    features.pop(DEFAULT, None)  # the default feature is always there
    for feature in features.values():
        feature.uses.sort(key=lambda use: (use.file, use.line))
    return Scan(dict(sorted(features.items())), dynamic, len(paths))


# ---------------------------------------------------------------------------------------------------------------
# Settings and inheritance

@dataclass
class Setting:
    """What a node of the hierarchy sets; None inherits the parent's value."""
    backend: Optional[str] = None
    threads: Optional[int] = None  # host threads (openmp); None: the parent's, and at the top all of the rank's cores
    gpus: Optional[int] = None     # GPUs per rank (gpu); None: the parent's, and at the top the rank's GPUs

    @classmethod
    def from_value(cls, value) -> "Setting":
        """From a dict ({"backend": "openmp", "threads": 4}) or the short text form (see `parse`)."""
        if isinstance(value, Setting):
            return value
        if isinstance(value, str):
            return cls.parse(value)
        value = value or {}
        setting = cls(value.get("backend") or None,
                      None if value.get("threads") in (None, "") else int(value["threads"]),
                      None if value.get("gpus") in (None, "") else int(value["gpus"]))
        setting.validate()
        return setting

    @classmethod
    def parse(cls, text: str) -> "Setting":
        """"serial", "openmp", "openmp:8", "gpu", "gpu:2" (GPUs per rank), "threads:4" (only the thread count),
        or "inherit" (nothing)."""
        text = text.strip().lower()
        if text in ("", "inherit"):
            return cls()
        head, _, number = text.partition(":")
        if head == "threads":
            return cls(threads=int(number))
        setting = cls(backend="gpu" if head == "device" else head)
        if number:
            if setting.backend == "openmp":
                setting.threads = int(number)
            elif setting.backend == "gpu":
                setting.gpus = int(number)
            else:
                raise ValueError(f"'{text}': serial takes no number")
        setting.validate()
        return setting

    def validate(self) -> None:
        if self.backend is not None and self.backend not in BACKENDS:
            raise ValueError(f"unknown backend '{self.backend}' (expected {', '.join(BACKENDS)} or inherit)")
        if self.threads is not None and self.threads < 1:
            raise ValueError("threads must be at least 1")
        if self.gpus is not None and self.gpus < 1:
            raise ValueError("gpus must be at least 1")

    def is_empty(self) -> bool:
        return self.backend is None and self.threads is None and self.gpus is None

    def to_dict(self) -> Dict:
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass
class Resolved:
    """How a feature runs once inheritance is applied."""
    backend: str
    threads: int     # host threads the feature's loops use (1 for serial)
    gpus: int        # GPUs per rank (0 unless gpu)
    origin: Dict[str, str]  # field -> the node that set it ("built-in" for the top default)

    def volt_line(self, name: str) -> str:
        return f"{name:<28} {self.backend:<7} {self.threads:>3} {self.gpus:>3}"


def resolve(names: Iterable[str], settings: Dict[str, Setting], cores_per_rank: int,
            gpus_per_rank: int) -> Dict[str, Resolved]:
    """The resolved execution of every name in `names` (and of the default feature)."""
    cores_per_rank = max(1, cores_per_rank)
    raw: Dict[str, Tuple[Setting, Dict[str, str]]] = {}

    def raw_of(name: str) -> Tuple[Setting, Dict[str, str]]:
        if name in raw:
            return raw[name]
        if name == DEFAULT:
            base, origin = Setting("openmp", None, None), {"backend": "built-in", "threads": "built-in",
                                                          "gpus": "built-in"}
        else:
            parent, parent_origin = raw_of(parent_of(name))
            base, origin = Setting(parent.backend, parent.threads, parent.gpus), dict(parent_origin)
        own = settings.get(name)
        if own is not None:
            for key in ("backend", "threads", "gpus"):
                value = getattr(own, key)
                if value is not None:
                    setattr(base, key, value)
                    origin[key] = name
        raw[name] = (base, origin)
        return raw[name]

    result: Dict[str, Resolved] = {}
    for name in [DEFAULT, *names]:
        setting, origin = raw_of(name)
        backend = setting.backend or "openmp"
        threads = 1 if backend == "serial" else (setting.threads or cores_per_rank)
        gpus = (setting.gpus or max(1, gpus_per_rank)) if backend == "gpu" else 0
        result[name] = Resolved(backend, threads, gpus, origin)
    return result


def volt_config(resolved: Dict[str, Resolved], header: str = "") -> str:
    """The VOLT_CONFIG file: the default feature first, then every feature."""
    lines = [f"# {line}" for line in header.splitlines()] if header else []
    lines.append(f"# {'feature':<26} {'backend':<7} threads gpus")
    lines.append(resolved[DEFAULT].volt_line(DEFAULT))
    lines.extend(value.volt_line(name) for name, value in resolved.items() if name != DEFAULT)
    return "\n".join(lines) + "\n"
