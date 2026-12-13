"""The tests under runs/: each directory with a C++ main() that build_rich.sh can compile (--test_name=<dir>).

What a test accepts is read from its sources without building it:
  - the arguments it declares with utils/arguments/ArgumentParser:
        arguments.addOption<int>("n", o.n, "cells per Cartesian axis");
        arguments.addOption<std::string>("manager", o.m, "MC backend").choices({"rdma", "p2p"});
        arguments.addFlag("octant", "...");    arguments.addPositional<int>("photons", 8, "...");
    A default given as a variable (o.n) is looked up in the declarations (struct Options { int n = 32; };).
  - the environment variables it declares with utils/arguments/EnvironmentParser (addRequired / addOptional).
Its sources are its directory's files and the runs/ headers they include (runs/mc_results_dir.hpp asks for
RICH_OUTPUT_DIR), followed recursively.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .features import SOURCE_SUFFIXES, strip_comments

_INCLUDE = re.compile(r'#\s*include\s*"([^"]+)"')
_MAIN = re.compile(r'\bint\s+main\s*\(')
_CALL = re.compile(r'\b(addOption|option|addFlag|flag|addPositional|positional|addRequired|addOptional)\s*'
                   r'(?:<\s*([^>()]+?)\s*>)?\s*\(')
_LITERAL = re.compile(r'^(?:-?[\d.]+(?:[eE][-+]?\d+)?[fFuUlL]*|true|false|"(?:[^"\\]|\\.)*")$')


def _call_arguments(text: str, open_paren: int) -> Tuple[List[str], int]:
    """The top-level arguments of the call whose '(' is at `open_paren`, and the index after its ')'.
    Strings, parentheses and braces nest correctly."""
    depth, i, start, parts = 0, open_paren + 1, open_paren + 1, []
    while i < len(text):
        c = text[i]
        if c == '"':
            i += 1
            while i < len(text) and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                parts.append(text[start:i].strip())
                return [p for p in parts if p != ""], i + 1
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
        i += 1
    return [], len(text)


def _string(expression: str) -> Optional[str]:
    """The value of a string literal (adjacent literals joined), or None."""
    literals = re.findall(r'"((?:[^"\\]|\\.)*)"', expression)
    if not literals or re.sub(r'"(?:[^"\\]|\\.)*"', "", expression).strip():
        return None
    return "".join(literals).replace('\\"', '"').replace("\\\\", "\\")


def _literal_value(expression: str) -> Optional[str]:
    expression = expression.strip()
    if _string(expression) is not None:
        return _string(expression)
    if _LITERAL.match(expression):
        return re.sub(r"(?<=[\d.])[fFuUlL]+$", "", expression)
    return None


def _declared_value(texts: List[str], name: str) -> Optional[str]:
    """The initializer of a declaration `type ... name = value` in the sources (e.g. a member of Options)."""
    pattern = re.compile(r'\b' + re.escape(name) + r'\s*=\s*([^,;{}()]+?)\s*[,;}]')
    for text in texts:
        for match in pattern.finditer(text):
            statement_start = max(text.rfind(";", 0, match.start()), text.rfind("{", 0, match.start()),
                                  text.rfind("}", 0, match.start())) + 1
            statement = text[statement_start:match.start()]
            if "(" in statement or "=" in statement.split(",")[0] and "," not in statement:
                continue
            if re.match(r'\s*(?:(?:static|const|constexpr|inline|mutable)\s+)*[A-Za-z_][\w:]*(?:<[^;]*?>)?[\s&*]+',
                        statement):
                value = _literal_value(match.group(1))
                if value is not None:
                    return value
    return None


@dataclass
class Option:
    name: str
    type: str          # C++ type, or "flag"
    kind: str          # option, flag, positional
    default: str       # the default's C++ expression
    default_value: str  # its value when it could be read ("" otherwise)
    help: str
    choices: List[str] = field(default_factory=list)


@dataclass
class EnvVariable:
    name: str
    type: str
    required: bool
    default: str
    help: str


@dataclass
class Test:
    name: str
    path: str              # relative to the repository
    description: str = ""
    sources: List[str] = field(default_factory=list)
    options: List[Option] = field(default_factory=list)
    environment: List[EnvVariable] = field(default_factory=list)

    def required_env(self) -> List[str]:
        return [variable.name for variable in self.environment if variable.required]

    def option(self, name: str) -> Optional[Option]:
        return next((option for option in self.options if option.name == name), None)

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["required_env"] = self.required_env()
        return data


def _description(directory: Path) -> str:
    for name in ("README.md", "README", "readme.md", "AGENTS.md"):
        path = directory / name
        if path.is_file():
            for line in path.read_text(errors="replace").splitlines():
                text = line.strip().lstrip("#").strip()
                if text:
                    return text[:200]
    return ""


def _own_sources(directory: Path) -> List[Path]:
    return sorted(path for path in directory.rglob("*")
                  if path.suffix in SOURCE_SUFFIXES and path.is_file()
                  and not any(part.startswith("build") or part == "__pycache__"
                              for part in path.relative_to(directory).parts[:-1]))


def list_tests(runs_dir: Path) -> List[str]:
    """Names of the directories under runs/ with a main() in a top-level source file."""
    names = []
    if not runs_dir.is_dir():
        return names
    for directory in sorted(runs_dir.iterdir(), key=lambda p: p.name.lower()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        for path in directory.iterdir():
            if path.suffix in {".cpp", ".cc", ".cxx"} and path.is_file():
                try:
                    if _MAIN.search(path.read_text(errors="replace")):
                        names.append(directory.name)
                        break
                except OSError:
                    pass
    return names


def _read_sources(runs_dir: Path, files: List[Path]) -> List[str]:
    """The comment-free texts of `files` and the runs/ headers they include, recursively (own files first)."""
    seen: Dict[Path, str] = {}
    queue = list(reversed(files))
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        try:
            seen[path] = strip_comments(path.read_text(errors="replace"))
        except OSError:
            continue
        for include in _INCLUDE.findall(seen[path]):
            for candidate in (path.parent / include, runs_dir / include, runs_dir.parent / include):
                candidate = candidate.resolve()
                if candidate.is_file() and runs_dir.resolve() in candidate.parents:
                    queue.append(candidate)
                    break
    return list(seen.values())


def load_test(runs_dir: Path, name: str, repo_root: Path) -> Optional[Test]:
    """A test with its arguments and environment variables, or None when runs/<name> does not exist."""
    directory = runs_dir / name
    if not name or not directory.is_dir():
        return None
    files = _own_sources(directory)
    texts = _read_sources(runs_dir, files)
    test = Test(name, str(directory.relative_to(repo_root)), _description(directory),
                [str(path.relative_to(directory)) for path in files])
    options: Dict[str, Option] = {}
    order: Dict[str, int] = {}
    variables: Dict[str, EnvVariable] = {}
    for text in texts:
        for match in _CALL.finditer(text):
            call, cpp_type = match.group(1), (match.group(2) or "").strip()
            arguments, end = _call_arguments(text, match.end() - 1)
            if not arguments:
                continue
            key = _string(arguments[0])
            if key is None:
                continue
            key = key.lstrip("-")
            rest = arguments[1:]
            if call in ("addRequired", "addOptional"):
                if call == "addRequired":
                    variables[key] = EnvVariable(key, cpp_type, True, "", _string(rest[0]) if rest else "" or "")
                else:
                    default = rest[0] if rest else ""
                    help_text = _string(rest[1]) if len(rest) > 1 else ""
                    variables.setdefault(key, EnvVariable(key, cpp_type, False, default, help_text or ""))
                continue
            if key in options:
                continue
            kind = "flag" if call in ("addFlag", "flag") else \
                ("positional" if call in ("addPositional", "positional") else "option")
            help_text, default = "", ""
            if rest and _string(rest[-1]) is not None and (kind == "flag" or len(rest) >= 1):
                if len(rest) == 2 or kind == "flag" or (len(rest) == 1 and _literal_value(rest[0]) is not None
                                                        and cpp_type != "std::string"):
                    help_text = _string(rest[-1]) or ""
                    rest = rest[:-1]
                elif len(rest) == 1:  # ("name", "description") for a string option is ambiguous: a description
                    help_text = _string(rest[0]) or ""
                    rest = []
            if rest:
                default = rest[0]
            chain = text[end:end + 400]
            default_call = re.match(r'\s*\.\s*defaultValue\s*\(', chain)
            if default_call:
                values, _ = _call_arguments(chain, default_call.end() - 1)
                default = values[0] if values else default
            choices: List[str] = []
            choices_call = re.match(r'\s*(?:\.\s*\w+\s*\([^;]*?\)\s*)*?\.\s*choices\s*\(', chain)
            if choices_call:
                inner, _ = _call_arguments(chain, choices_call.end() - 1)
                if inner:
                    choices = [v for v in (_literal_value(item) for item in
                                           _call_arguments("(" + inner[0].strip().strip("{}") + ")", 0)[0])
                               if v is not None]
            value = ""
            if kind != "flag" and default:
                value = _literal_value(default)
                if value is None:
                    value = _declared_value(texts, re.split(r"\.|->|::", default)[-1]) or ""
            order[key] = len(order)
            options[key] = Option(key, "flag" if kind == "flag" else cpp_type, kind, default, value,
                                  help_text, choices)
    test.options = sorted(options.values(), key=lambda option: (option.kind != "positional",
                                                                  order[option.name] if option.kind == "positional"
                                                                  else 0, option.name))
    test.environment = sorted(variables.values(), key=lambda variable: (not variable.required, variable.name))
    return test
