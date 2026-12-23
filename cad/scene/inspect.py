"""
Zero-execution pre-flight inspector for ``.cadpkg`` archives.

Inspects archive structure, file/asset/cache sizes, manifest validity, and runs a
static Python AST security scan across all ``.py`` files without extracting to disk
or executing a single line of scene code.
"""

from __future__ import annotations

import ast
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cad.core.common.paths import CADPaths
from .package import (
    _effective_package_limits,
    _is_safe_member_name,
    _is_zip_symlink,
    validate_package_manifest,
)
from .trust import has_mark_of_the_web


MAX_AST_SCAN_BYTES = 2 * 1024 * 1024  # 2 MiB per .py file

# Module top-level name -> (severity, category, plain-English explanation)
_SUSPICIOUS_IMPORTS: Dict[str, Tuple[str, str, str]] = {
    "ctypes": ("high", "native_ffi", "Loads native C/OS libraries directly (ctypes)"),
    "cffi": ("high", "native_ffi", "Loads native C libraries directly (cffi)"),
    "win32api": ("high", "native_ffi", "Calls Windows native APIs directly (win32api)"),
    "win32process": ("high", "native_ffi", "Spawns or manipulates Windows processes (win32process)"),
    "win32gui": ("high", "native_ffi", "Interacts with Windows GUI/desktop directly (win32gui)"),
    "winreg": ("high", "system", "Accesses the Windows Registry (winreg)"),
    "subprocess": ("high", "subprocess", "Attempts to run external programs or shell commands (subprocess)"),
    "pty": ("high", "subprocess", "Spawns pseudo-terminal processes (pty)"),
    "socket": ("high", "network", "Opens raw network/internet connections (socket)"),
    "urllib": ("high", "network", "Makes HTTP/internet requests (urllib)"),
    "requests": ("high", "network", "Makes HTTP/internet requests (requests)"),
    "httpx": ("high", "network", "Makes HTTP/internet requests (httpx)"),
    "aiohttp": ("high", "network", "Makes async HTTP/internet requests (aiohttp)"),
    "http": ("high", "network", "Uses HTTP client/server networking (http)"),
    "ftplib": ("high", "network", "Uses FTP network transfers (ftplib)"),
    "smtplib": ("high", "network", "Sends email over SMTP (smtplib)"),
    "xmlrpc": ("high", "network", "Uses XML-RPC network calls (xmlrpc)"),
    "webbrowser": ("medium", "network", "Opens URLs in the system web browser (webbrowser)"),
    "ssl": ("medium", "network", "Uses TLS/SSL networking (ssl)"),
    "pickle": ("high", "deserialization", "Unsafe binary deserialization (pickle can execute arbitrary code)"),
    "marshal": ("medium", "deserialization", "Low-level Python bytecode deserialization (marshal)"),
    "shelve": ("medium", "deserialization", "Pickle-backed persistent storage (shelve)"),
    "importlib": ("medium", "dynamic_exec", "Dynamically imports modules at runtime (importlib)"),
    "runpy": ("high", "dynamic_exec", "Executes Python modules dynamically (runpy)"),
    "code": ("medium", "dynamic_exec", "Interactive/dynamic Python code execution (code)"),
    "multiprocessing": ("medium", "subprocess", "Spawns worker processes (multiprocessing)"),
    "shutil": ("low", "filesystem", "High-level file copy/delete operations (shutil)"),
}

# Builtin / bare function calls -> (severity, category, plain-English explanation)
_SUSPICIOUS_BUILTIN_CALLS: Dict[str, Tuple[str, str, str]] = {
    "eval": ("high", "dynamic_exec", "Evaluates dynamic Python expression (eval)"),
    "exec": ("high", "dynamic_exec", "Executes dynamic Python code string (exec)"),
    "compile": ("medium", "dynamic_exec", "Compiles dynamic Python code at runtime (compile)"),
    "__import__": ("high", "dynamic_exec", "Dynamically imports a module via __import__()"),
    "open": ("low", "filesystem", "Opens a file directly with open()"),
}

# Attribute calls (root_name, attr_name) -> (severity, category, plain-English explanation)
_SUSPICIOUS_ATTR_CALLS: Dict[Tuple[str, str], Tuple[str, str, str]] = {
    ("os", "system"): ("high", "subprocess", "Executes a shell command via os.system()"),
    ("os", "popen"): ("high", "subprocess", "Executes a shell command via os.popen()"),
    ("os", "startfile"): ("high", "subprocess", "Launches an external file/program via os.startfile()"),
    ("os", "remove"): ("medium", "filesystem", "Deletes a file via os.remove()"),
    ("os", "unlink"): ("medium", "filesystem", "Deletes a file via os.unlink()"),
    ("os", "rmdir"): ("medium", "filesystem", "Deletes a directory via os.rmdir()"),
    ("os", "chmod"): ("medium", "filesystem", "Changes file permissions via os.chmod()"),
    ("pickle", "load"): ("high", "deserialization", "Deserializes untrusted pickle data via pickle.load()"),
    ("pickle", "loads"): ("high", "deserialization", "Deserializes untrusted pickle data via pickle.loads()"),
    ("importlib", "import_module"): ("medium", "dynamic_exec", "Dynamically imports a module via importlib.import_module()"),
    ("shutil", "rmtree"): ("medium", "filesystem", "Recursively deletes a directory via shutil.rmtree()"),
}

_SEVERITY_RANK: Dict[str, int] = {"clean": 0, "low": 1, "medium": 2, "high": 3}


def _format_bytes(num_bytes: int) -> str:
    val = float(max(0, int(num_bytes)))
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{int(val)} B" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.1f} GB"


@dataclass
class PackageFileEntry:
    """Metadata for a single file entry inside a ``.cadpkg`` archive."""

    path: str
    category: str  # "scene" | "asset" | "cache" | "metadata"
    size_bytes: int
    compressed_bytes: int
    is_entry: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "category": self.category,
            "size_bytes": self.size_bytes,
            "compressed_bytes": self.compressed_bytes,
            "is_entry": self.is_entry,
        }


@dataclass
class PackageSecurityFinding:
    """A single static security or archive-integrity finding."""

    file: str
    line: int
    severity: str  # "high" | "medium" | "low"
    category: str
    symbol: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "severity": self.severity,
            "category": self.category,
            "symbol": self.symbol,
            "detail": self.detail,
        }


@dataclass
class PackageInspectionReport:
    """Complete zero-execution pre-flight inspection report for a ``.cadpkg`` archive."""

    package_path: Path
    name: str
    entry_scene: str
    archive_size_bytes: int
    total_files: int
    total_uncompressed_bytes: int
    scene_count: int
    scene_bytes: int
    asset_count: int
    asset_bytes: int
    cache_count: int
    cache_bytes: int
    metadata_count: int
    metadata_bytes: int
    has_mark_of_the_web: bool = False
    files: List[PackageFileEntry] = field(default_factory=list)
    findings: List[PackageSecurityFinding] = field(default_factory=list)
    manifest: Dict[str, Any] = field(default_factory=dict)

    @property
    def risk_level(self) -> str:
        highest = "clean"
        for f in self.findings:
            if _SEVERITY_RANK.get(f.severity, 0) > _SEVERITY_RANK[highest]:
                highest = f.severity
        return highest

    def to_dict(self) -> Dict[str, Any]:
        return {
            "package_path": str(self.package_path),
            "name": self.name,
            "entry_scene": self.entry_scene,
            "risk_level": self.risk_level,
            "has_mark_of_the_web": self.has_mark_of_the_web,
            "archive_size_bytes": self.archive_size_bytes,
            "total_files": self.total_files,
            "total_uncompressed_bytes": self.total_uncompressed_bytes,
            "summary": {
                "scenes": {"count": self.scene_count, "bytes": self.scene_bytes},
                "assets": {"count": self.asset_count, "bytes": self.asset_bytes},
                "cache": {"count": self.cache_count, "bytes": self.cache_bytes},
                "metadata": {"count": self.metadata_count, "bytes": self.metadata_bytes},
            },
            "files": [f.to_dict() for f in self.files],
            "findings": [f.to_dict() for f in self.findings],
            "manifest": dict(self.manifest),
        }

    def format_text(self, *, show_files: bool = True) -> str:
        lines: List[str] = [
            f"=== CAD Package Inspection (Zero-Execution): {self.package_path.name} ===",
            f"  Name:             {self.name}",
            f"  Entry Scene:      {self.entry_scene}",
            f"  Archive Size:     {_format_bytes(self.archive_size_bytes)} "
            f"(Uncompressed: {_format_bytes(self.total_uncompressed_bytes)})",
            f"  Breakdown:        {self.scene_count} scene(s) ({_format_bytes(self.scene_bytes)}), "
            f"{self.asset_count} asset(s) ({_format_bytes(self.asset_bytes)}), "
            f"{self.cache_count} cache file(s) ({_format_bytes(self.cache_bytes)})",
            f"  Risk Assessment:  {self.risk_level.upper()}"
            + (" [Downloaded from Internet / Mark of the Web]" if self.has_mark_of_the_web else ""),
        ]

        if show_files:
            lines.append("")
            lines.append(f"Files ({len(self.files)}):")
            for entry in self.files:
                tag = f"[{entry.category.upper()}]"
                entry_mark = " (entry)" if entry.is_entry else ""
                lines.append(
                    f"  {tag:<10} {entry.path}{entry_mark}  ({_format_bytes(entry.size_bytes)})"
                )

        lines.append("")
        if not self.findings:
            lines.append("Static Security Scan: [OK] No suspicious imports or calls detected.")
        else:
            lines.append(f"Static Security Scan: {len(self.findings)} finding(s):")
            for f in self.findings:
                loc = f"{f.file}:{f.line}" if f.line > 0 else f.file
                lines.append(f"  [{f.severity.upper()}] {loc} — {f.symbol}: {f.detail}")
        return "\n".join(lines)


def scan_python_source_ast(source: str, rel_path: str) -> List[PackageSecurityFinding]:
    """
    Statically scan Python source code via ``ast.parse`` without executing anything.

    Flags suspicious imports (``ctypes``, ``subprocess``, ``socket``, ``urllib``,
    ``requests``, ``pickle``, etc.) and calls (``eval``, ``exec``, ``__import__``,
    ``os.system``, ``os.popen``, etc.).
    """
    findings: List[PackageSecurityFinding] = []
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        findings.append(
            PackageSecurityFinding(
                file=rel_path,
                line=int(exc.lineno or 0),
                severity="medium",
                category="syntax_error",
                symbol="SyntaxError",
                detail=f"Python syntax error prevents full static inspection: {exc.msg}",
            )
        )
        return findings

    # Track local alias -> original top-level module name (e.g. `import subprocess as sp`)
    aliases: Dict[str, str] = {}
    seen: set[Tuple[int, str]] = set()

    def _add(line: int, severity: str, category: str, symbol: str, detail: str) -> None:
        key = (line, symbol)
        if key in seen:
            return
        seen.add(key)
        findings.append(
            PackageSecurityFinding(
                file=rel_path,
                line=line,
                severity=severity,
                category=category,
                symbol=symbol,
                detail=detail,
            )
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                local_name = alias.asname or top
                aliases[local_name] = top
                if top in _SUSPICIOUS_IMPORTS:
                    sev, cat, detail = _SUSPICIOUS_IMPORTS[top]
                    _add(int(getattr(node, "lineno", 0)), sev, cat, f"import {alias.name}", detail)

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".", 1)[0] if mod else ""
            if top in _SUSPICIOUS_IMPORTS:
                sev, cat, detail = _SUSPICIOUS_IMPORTS[top]
                _add(int(getattr(node, "lineno", 0)), sev, cat, f"from {mod} import ...", detail)
            for alias in node.names:
                local_name = alias.asname or alias.name
                if top:
                    aliases[local_name] = f"{top}.{alias.name}"

        elif isinstance(node, ast.Call):
            lineno = int(getattr(node, "lineno", 0))
            func = node.func
            if isinstance(func, ast.Name):
                fname = func.id
                if fname in _SUSPICIOUS_BUILTIN_CALLS:
                    sev, cat, detail = _SUSPICIOUS_BUILTIN_CALLS[fname]
                    _add(lineno, sev, cat, f"{fname}()", detail)
                elif fname in aliases and "." in aliases[fname]:
                    mod_top, attr = aliases[fname].split(".", 1)
                    if (mod_top, attr) in _SUSPICIOUS_ATTR_CALLS:
                        sev, cat, detail = _SUSPICIOUS_ATTR_CALLS[(mod_top, attr)]
                        _add(lineno, sev, cat, f"{mod_top}.{attr}()", detail)
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                root = aliases.get(func.value.id, func.value.id)
                attr = func.attr
                if (root, attr) in _SUSPICIOUS_ATTR_CALLS:
                    sev, cat, detail = _SUSPICIOUS_ATTR_CALLS[(root, attr)]
                    _add(lineno, sev, cat, f"{root}.{attr}()", detail)
                elif root == "os" and (attr.startswith("exec") or attr.startswith("spawn")):
                    _add(
                        lineno,
                        "high",
                        "subprocess",
                        f"os.{attr}()",
                        f"Spawns or replaces process via os.{attr}()",
                    )

    findings.sort(key=lambda f: (-_SEVERITY_RANK.get(f.severity, 0), f.file, f.line, f.symbol))
    return findings


def _classify_member(rel_path: str) -> str:
    norm = rel_path.replace("\\", "/").lstrip("/")
    cache_prefix = f"{CADPaths.cache_relpath().as_posix()}/"
    if norm.startswith(cache_prefix):
        return "cache"
    if norm in (CADPaths.MANIFEST_FILE, CADPaths.PARAMS_FILE, CADPaths.PROJECT_FILE, CADPaths.IGNORE_FILE):
        return "metadata"
    if norm.lower().endswith(CADPaths.PYTHON_EXT):
        return "scene"
    return "asset"


def inspect_package(package_path: Path) -> PackageInspectionReport:
    """
    Safely inspect a ``.cadpkg`` archive without extracting files or running any code.

    Lists every file, computes scene/asset/cache sizes, validates archive safety and
    manifest signature, and runs static AST analysis on every ``.py`` file.
    """
    pkg = Path(package_path).expanduser().resolve()
    if not pkg.is_file():
        raise FileNotFoundError(f"Package file not found: {pkg}")

    archive_size = int(pkg.stat().st_size)
    max_files, max_bytes = _effective_package_limits()
    findings: List[PackageSecurityFinding] = []
    files: List[PackageFileEntry] = []

    if not zipfile.is_zipfile(pkg):
        raise ValueError(f"Not a valid {CADPaths.PACKAGE_EXT} zip archive: {pkg.name}")

    with zipfile.ZipFile(pkg, "r") as zf:
        infos = zf.infolist()
        if max_files > 0 and len(infos) > max_files:
            findings.append(
                PackageSecurityFinding(
                    file=pkg.name,
                    line=0,
                    severity="high",
                    category="archive_safety",
                    symbol="max_files",
                    detail=f"Archive contains {len(infos)} entries, exceeding limit ({max_files}).",
                )
            )

        names = set(zf.namelist())
        if CADPaths.MANIFEST_FILE not in names:
            raise ValueError(f"Invalid {CADPaths.PACKAGE_EXT}: missing {CADPaths.MANIFEST_FILE} in {pkg.name}")

        manifest_info = zf.getinfo(CADPaths.MANIFEST_FILE)
        if manifest_info.file_size > 1024 * 1024:
            raise ValueError(f"Invalid {CADPaths.PACKAGE_EXT}: {CADPaths.MANIFEST_FILE} exceeds 1 MiB limit")
        raw_manifest = zf.read(CADPaths.MANIFEST_FILE)
        manifest = validate_package_manifest(json.loads(raw_manifest.decode("utf-8")), pkg.name)

        entry_rel = str(manifest.get("entry_scene", "")).replace("\\", "/")
        pkg_name = str(manifest.get("name") or pkg.stem)

        total_uncompressed = 0
        scene_count = scene_bytes = 0
        asset_count = asset_bytes = 0
        cache_count = cache_bytes = 0
        metadata_count = metadata_bytes = 0

        for info in infos:
            rel = info.filename.replace("\\", "/")
            if not _is_safe_member_name(info.filename):
                findings.append(
                    PackageSecurityFinding(
                        file=rel,
                        line=0,
                        severity="high",
                        category="archive_safety",
                        symbol="zip_slip",
                        detail=f"Unsafe path in archive (blocked on extraction): {rel!r}",
                    )
                )
                continue
            if _is_zip_symlink(info):
                findings.append(
                    PackageSecurityFinding(
                        file=rel,
                        line=0,
                        severity="high",
                        category="archive_safety",
                        symbol="symlink",
                        detail=f"Symlink entry in archive (blocked on extraction): {rel!r}",
                    )
                )
                continue
            if info.is_dir() or rel.endswith("/"):
                continue

            size_b = max(0, int(info.file_size))
            comp_b = max(0, int(info.compress_size))
            total_uncompressed += size_b

            cat = _classify_member(rel)
            is_entry = rel == entry_rel
            files.append(
                PackageFileEntry(
                    path=rel,
                    category=cat,
                    size_bytes=size_b,
                    compressed_bytes=comp_b,
                    is_entry=is_entry,
                )
            )
            if cat == "scene":
                scene_count += 1
                scene_bytes += size_b
                if size_b > MAX_AST_SCAN_BYTES:
                    findings.append(
                        PackageSecurityFinding(
                            file=rel,
                            line=0,
                            severity="medium",
                            category="archive_safety",
                            symbol="large_python_file",
                            detail=f"Python file exceeds {_format_bytes(MAX_AST_SCAN_BYTES)} static scan limit.",
                        )
                    )
                else:
                    with zf.open(info, "r") as stream:
                        raw_py = stream.read(MAX_AST_SCAN_BYTES + 1)
                    if len(raw_py) > MAX_AST_SCAN_BYTES:
                        findings.append(
                            PackageSecurityFinding(
                                file=rel,
                                line=0,
                                severity="high",
                                category="archive_safety",
                                symbol="header_mismatch",
                                detail="Decompressed Python file exceeds header/scan limit (possible zip bomb).",
                            )
                        )
                    else:
                        src_text = raw_py.decode("utf-8", errors="replace")
                        findings.extend(scan_python_source_ast(src_text, rel))
            elif cat == "asset":
                asset_count += 1
                asset_bytes += size_b
            elif cat == "cache":
                cache_count += 1
                cache_bytes += size_b
            else:
                metadata_count += 1
                metadata_bytes += size_b

        if max_bytes > 0 and total_uncompressed > max_bytes:
            findings.append(
                PackageSecurityFinding(
                    file=pkg.name,
                    line=0,
                    severity="high",
                    category="archive_safety",
                    symbol="max_uncompressed_bytes",
                    detail=(
                        f"Total uncompressed size ({_format_bytes(total_uncompressed)}) "
                        f"exceeds active limit ({_format_bytes(max_bytes)})."
                    ),
                )
            )

    findings.sort(key=lambda f: (-_SEVERITY_RANK.get(f.severity, 0), f.file, f.line, f.symbol))
    files.sort(key=lambda e: (not e.is_entry, e.category, e.path))

    return PackageInspectionReport(
        package_path=pkg,
        name=pkg_name,
        entry_scene=entry_rel,
        archive_size_bytes=archive_size,
        total_files=len(files),
        total_uncompressed_bytes=total_uncompressed,
        scene_count=scene_count,
        scene_bytes=scene_bytes,
        asset_count=asset_count,
        asset_bytes=asset_bytes,
        cache_count=cache_count,
        cache_bytes=cache_bytes,
        metadata_count=metadata_count,
        metadata_bytes=metadata_bytes,
        has_mark_of_the_web=has_mark_of_the_web(pkg),
        files=files,
        findings=findings,
        manifest=manifest,
    )


__all__ = [
    "MAX_AST_SCAN_BYTES",
    "PackageFileEntry",
    "PackageSecurityFinding",
    "PackageInspectionReport",
    "scan_python_source_ast",
    "inspect_package",
]
