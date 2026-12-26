"""
Zero-execution pre-flight inspector for ``.cadpkg`` archives.

Inspects archive structure, file/asset/cache sizes, manifest validity, and runs a
static Python AST security scan across all ``.py`` files without extracting to disk
or executing a single line of scene code.
"""

from __future__ import annotations

import ast
import datetime
import hashlib
import json
import os
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from cad.core.common.paths import CADPaths
from .package import (
    _effective_package_limits,
    _is_safe_member_name,
    _is_zip_symlink,
    validate_package_manifest,
    verify_zip_package_hashes,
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
        """Serialize this archive entry to a JSON-friendly dictionary."""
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
        """Serialize this archive entry to a JSON-friendly dictionary."""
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
    integrity_status: str = "unhashed"  # "verified" | "tampered" | "unhashed"
    content_digest: str = ""
    signature_status: str = "unsigned"  # "unsigned" | "signed_unverified" | "verified" | "invalid"
    signature_signer: Optional[str] = None
    files: List[PackageFileEntry] = field(default_factory=list)
    findings: List[PackageSecurityFinding] = field(default_factory=list)
    manifest: Dict[str, Any] = field(default_factory=dict)

    @property
    def risk_level(self) -> str:
        """Highest severity across all static security findings (``clean``, ``low``, ``medium``, or ``high``)."""
        highest = "clean"
        for f in self.findings:
            if _SEVERITY_RANK.get(f.severity, 0) > _SEVERITY_RANK[highest]:
                highest = f.severity
        return highest

    @property
    def is_risky(self) -> bool:
        """Return True when the static inspection detected medium- or high-risk findings."""
        return self.risk_level in ("medium", "high")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this archive entry to a JSON-friendly dictionary."""
        return {
            "package_path": str(self.package_path),
            "name": self.name,
            "entry_scene": self.entry_scene,
            "risk_level": self.risk_level,
            "integrity_status": self.integrity_status,
            "content_digest": self.content_digest,
            "signature_status": self.signature_status,
            "signature_signer": self.signature_signer,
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
        """
        Render a human-readable plain-text inspection summary.

        Args:
            show_files: If ``True``, include the full per-file listing in the formatted report.
        """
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
            f"  Integrity:        {self.integrity_status.upper()}"
            + (f" (sha256:{self.content_digest[:12]}...)" if self.content_digest else "")
            + f" | Signature: {self.signature_status.upper()}"
            + (f" (trusted key: {self.signature_signer})" if self.signature_signer else ""),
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

    Args:
        source: Python source code text to statically analyze via ``ast.parse``.
        rel_path: Relative path of the source file used in reported findings.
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


def inspect_package(
    package_path: Path,
    *,
    verify_signature_fn: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
    keyring_path: Optional[Path] = None,
) -> PackageInspectionReport:
    """
    Safely inspect a ``.cadpkg`` archive without extracting files or running any code.

    Lists every file, computes scene/asset/cache sizes, validates archive safety,
    manifest signature, SHA-256 ``file_hashes`` integrity, optional author signature,
    and runs static AST analysis on every ``.py`` file.

    Args:
        package_path: Path to the ``.cadpkg`` archive to inspect.
        verify_signature_fn: Optional custom signature verifier callable ``(content_digest, signature) -> (status, signer)``.
        keyring_path: Optional override path to the host-owned trusted public keyring JSON file.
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

        integrity_status, hash_issues = verify_zip_package_hashes(zf, manifest)
        for rel_i, sym_i, det_i in hash_issues:
            findings.append(
                PackageSecurityFinding(
                    file=rel_i,
                    line=0,
                    severity="high",
                    category="integrity",
                    symbol=sym_i,
                    detail=det_i,
                )
            )

        content_digest = str(manifest.get("content_digest") or "")
        sig_obj = manifest.get("signature")
        signature_status = "unsigned"
        signature_signer: Optional[str] = None
        if sig_obj is not None and sig_obj != {}:
            if verify_signature_fn is not None and isinstance(sig_obj, dict) and content_digest:
                try:
                    sig_ok = bool(verify_signature_fn(content_digest, sig_obj))
                except Exception:
                    sig_ok = False
                signature_status = "verified" if sig_ok else "invalid"
                signature_signer = str(sig_obj.get("signer") or sig_obj.get("key_id") or "") or None
            else:
                from .signing import verify_manifest_signature
                signature_status, signature_signer = verify_manifest_signature(
                    content_digest,
                    sig_obj,
                    keyring_path=keyring_path,
                )
            if signature_status == "invalid":
                findings.append(
                    PackageSecurityFinding(
                        file=CADPaths.MANIFEST_FILE,
                        line=0,
                        severity="high",
                        category="integrity",
                        symbol="invalid_signature",
                        detail="Package author signature verification failed (forged or corrupted signature).",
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
        integrity_status=integrity_status,
        content_digest=content_digest,
        signature_status=signature_status,
        signature_signer=signature_signer,
        files=files,
        findings=findings,
        manifest=manifest,
    )


def _scan_py_file_on_disk(py_path: Path, rel_label: str) -> Tuple[int, List[PackageSecurityFinding]]:
    """Bounded read + static AST scan of a single ``.py`` file on disk."""
    try:
        size_b = int(py_path.stat().st_size)
    except OSError:
        return 0, []
    if size_b > MAX_AST_SCAN_BYTES:
        return size_b, [
            PackageSecurityFinding(
                file=rel_label,
                line=0,
                severity="medium",
                category="archive_safety",
                symbol="large_python_file",
                detail=f"Python file exceeds {_format_bytes(MAX_AST_SCAN_BYTES)} static scan limit.",
            )
        ]
    try:
        src = py_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return size_b, []
    return size_b, scan_python_source_ast(src, rel_label)


def inspect_project_dir(project_dir: Path, *, max_py_files: int = 200) -> PackageInspectionReport:
    """
    Zero-execution static AST inspection of all non-ignored ``.py`` files in a project directory.

    Args:
        project_dir: Path to the CAD project directory.
        max_py_files: Maximum number of Python files to scan inside the directory.
    """
    from .package import is_ignored_by_patterns, load_pack_ignore_rules

    root = Path(project_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Project directory not found: {root}")

    ignore_rules, _ = load_pack_ignore_rules(root)
    has_negations = any(neg for neg, _, _ in ignore_rules)
    files: List[PackageFileEntry] = []
    findings: List[PackageSecurityFinding] = []
    scene_count = scene_bytes = 0

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur_dir = Path(dirpath)
        kept: List[str] = []
        for d in dirnames:
            d_path = cur_dir / d
            if d_path.is_symlink() or d == CADPaths.DIR_NAME:
                continue
            d_rel = d_path.relative_to(root).as_posix()
            if not has_negations and is_ignored_by_patterns(d_rel, True, ignore_rules):
                continue
            kept.append(d)
        dirnames[:] = kept

        for fname in sorted(filenames):
            if not fname.endswith(CADPaths.PYTHON_EXT):
                continue
            fpath = cur_dir / fname
            if fpath.is_symlink():
                continue
            rel = fpath.relative_to(root).as_posix()
            if is_ignored_by_patterns(rel, False, ignore_rules):
                continue
            size_b, file_findings = _scan_py_file_on_disk(fpath, rel)
            scene_count += 1
            scene_bytes += size_b
            files.append(PackageFileEntry(path=rel, category="scene", size_bytes=size_b, compressed_bytes=size_b))
            findings.extend(file_findings)
            if scene_count >= max_py_files:
                break
        if scene_count >= max_py_files:
            break

    findings.sort(key=lambda f: (-_SEVERITY_RANK.get(f.severity, 0), f.file, f.line, f.symbol))
    return PackageInspectionReport(
        package_path=root,
        name=root.name,
        entry_scene=files[0].path if files else "",
        archive_size_bytes=scene_bytes,
        total_files=len(files),
        total_uncompressed_bytes=scene_bytes,
        scene_count=scene_count,
        scene_bytes=scene_bytes,
        asset_count=0,
        asset_bytes=0,
        cache_count=0,
        cache_bytes=0,
        metadata_count=0,
        metadata_bytes=0,
        has_mark_of_the_web=False,
        files=files,
        findings=findings,
        manifest={},
    )


def inspect_python_file(py_path: Path) -> PackageInspectionReport:
    """
    Zero-execution static AST inspection of a standalone ``.py`` scene (or its Trusted Project Folder).

    Args:
        py_path: Path to a standalone ``.py`` scene file.
    """
    from .trust import find_trusted_project_root

    resolved = Path(py_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Scene file not found: {resolved}")

    trusted_root = find_trusted_project_root(resolved)
    if trusted_root is not None and trusted_root.is_dir():
        rep = inspect_project_dir(trusted_root)
        rep.package_path = resolved
        try:
            rep.entry_scene = resolved.relative_to(trusted_root).as_posix()
        except ValueError:
            rep.entry_scene = resolved.name
        rep.has_mark_of_the_web = has_mark_of_the_web(resolved)
        return rep

    size_b, findings = _scan_py_file_on_disk(resolved, resolved.name)
    return PackageInspectionReport(
        package_path=resolved,
        name=resolved.stem,
        entry_scene=resolved.name,
        archive_size_bytes=size_b,
        total_files=1,
        total_uncompressed_bytes=size_b,
        scene_count=1,
        scene_bytes=size_b,
        asset_count=0,
        asset_bytes=0,
        cache_count=0,
        cache_bytes=0,
        metadata_count=0,
        metadata_bytes=0,
        has_mark_of_the_web=has_mark_of_the_web(resolved),
        files=[PackageFileEntry(path=resolved.name, category="scene", size_bytes=size_b, compressed_bytes=size_b, is_entry=True)],
        findings=findings,
        manifest={},
    )


def inspect_scene_target(target: Union[str, Path]) -> Optional[PackageInspectionReport]:
    """
    Run zero-execution pre-flight inspection on a ``.cadpkg``, ``.py`` scene, or project directory.
    Returns ``None`` for static 3D asset formats (``.stl``, ``.glb``, ``.fbx``, etc.) or missing paths.

    Args:
        target: Path to a ``.cadpkg`` archive, project directory, or ``.py`` scene file.
    """
    p = Path(target).expanduser()
    if not p.exists():
        return None
    if p.is_dir():
        return inspect_project_dir(p)
    ext = p.suffix.lower()
    if ext == CADPaths.PACKAGE_EXT:
        return inspect_package(p)
    if ext == CADPaths.PYTHON_EXT:
        return inspect_python_file(p)
    return None


_ISOLATION_RISK_RANK: Dict[str, int] = {"full": 0, "reduced": 1, "disabled": 2}


def _windows_volume_supports_ntfs_acls(path: Path) -> bool:
    """Return True if ``path`` resides on an NTFS/ReFS volume supporting Windows AppContainer ACLs."""
    if sys.platform != "win32":
        return True
    try:
        import ctypes
        resolved = path.resolve()
        drive = resolved.drive
        if not drive:
            return False
        root = f"{drive}\\"
        fs_buf = ctypes.create_unicode_buffer(64)
        ok = ctypes.windll.kernel32.GetVolumeInformationW(
            root, None, 0, None, None, None, fs_buf, len(fs_buf)
        )
        if not ok:
            return False
        return fs_buf.value.upper() in ("NTFS", "REFS")
    except Exception:
        return True


def check_target_isolation_mode(target: Union[str, Path]) -> Tuple[str, Optional[str]]:
    """
    Predict the OS sandbox isolation strength for ``target`` before launching a worker.

    Returns ``(mode, warning_message)`` where ``mode`` is ``"full"``, ``"reduced"``,
    or ``"disabled"``.

    Args:
        target: Path to a ``.cadpkg`` archive, project directory, or ``.py`` scene file.
    """
    from cad.scene.loader import is_sandbox_enabled

    if not is_sandbox_enabled():
        return (
            "disabled",
            "Safety sandbox is OFF (--unsafe-no-sandbox / config). Scenes will have full access "
            "to your files and internet.",
        )

    p = Path(target).expanduser().resolve()
    ext = p.suffix.lower() if p.is_file() else ""

    if sys.platform == "win32":
        if os.environ.get("CAD_SANDBOX_DISABLE_APPCONTAINER", "").strip().lower() in ("1", "true", "yes", "on"):
            return (
                "reduced",
                "Reduced Safety Mode: Full Windows isolation was turned off (CAD_SANDBOX_DISABLE_APPCONTAINER).",
            )
        # .cadpkg extracts into local NTFS temp; standalone untrusted .py is sent over IPC.
        # Live directories and files inside Trusted Project Folders are read directly from disk.
        needs_direct_fs = p.is_dir()
        if p.is_file() and ext == CADPaths.PYTHON_EXT:
            from .trust import find_trusted_project_root
            needs_direct_fs = find_trusted_project_root(p) is not None
        elif p.is_file() and ext != CADPaths.PACKAGE_EXT:
            needs_direct_fs = True
        if needs_direct_fs and not _windows_volume_supports_ntfs_acls(p):
            return (
                "reduced",
                "Reduced Safety Mode: Full Windows isolation isn't supported for this folder "
                "(e.g. a cloud or network drive like Google Drive). Only Python-level protection applies; "
                "copy the project to a local drive (like C:\\) for full isolation.",
            )
        return ("full", None)

    from cad.scene.sandbox.backends import get_default_backend
    backend = get_default_backend()
    if backend.name == "process_fallback":
        return (
            "reduced",
            "Reduced Safety Mode: Full OS container is unavailable on this computer; "
            "only Python-level protection applies.",
        )
    return ("full", None)


def compute_target_fingerprint(target: Union[str, Path]) -> str:
    """
    Compute a deterministic SHA-256 content fingerprint for a ``.cadpkg``, ``.py`` file,
    or project directory so approvals automatically invalidate if any code/package changes.

    Args:
        target: Path to a ``.cadpkg`` archive, project directory, or ``.py`` scene file.
    """
    p = Path(target).expanduser().resolve()
    h = hashlib.sha256()
    if p.is_file() and p.suffix.lower() == CADPaths.PACKAGE_EXT:
        with open(p, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    # For a .py file (or Trusted Project Folder / directory), hash all scanned .py files
    if p.is_dir():
        root = p
        rep = inspect_project_dir(root)
    elif p.is_file() and p.suffix.lower() == CADPaths.PYTHON_EXT:
        from .trust import find_trusted_project_root
        trusted_root = find_trusted_project_root(p)
        if trusted_root is not None and trusted_root.is_dir():
            root = trusted_root
            rep = inspect_project_dir(root)
        else:
            h.update(p.name.encode("utf-8"))
            h.update(b"\x00")
            h.update(p.read_bytes())
            return h.hexdigest()
    else:
        return ""

    for entry in sorted(rep.files, key=lambda e: e.path):
        fpath = root / entry.path
        h.update(entry.path.encode("utf-8"))
        h.update(b"\x00")
        try:
            h.update(fpath.read_bytes())
        except OSError:
            pass
        h.update(b"\x00")
    return h.hexdigest()


def _approval_key(target: Union[str, Path]) -> str:
    p = Path(target).expanduser().resolve()
    return os.path.normcase(str(p))


def _load_approvals_store(registry_path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    path = registry_path or CADPaths.approvals_registry_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("approved"), dict):
            return dict(data["approved"])
    except Exception:
        pass
    return {}


def is_target_approved(
    target: Union[str, Path],
    fingerprint: str,
    isolation_mode: str = "full",
    *,
    registry_path: Optional[Path] = None,
) -> bool:
    """
    Return True if ``target`` was previously approved with the exact same ``fingerprint``
    and at an equal or weaker ``isolation_mode`` (so weakening isolation re-prompts).

    Args:
        target: Path to a ``.cadpkg`` archive, project directory, or ``.py`` scene file.
        fingerprint: SHA-256 content fingerprint representing the exact inspected state of ``target``.
        isolation_mode: Isolation tier string (e.g. ``"full"`` or ``"reduced"``).
        registry_path: Optional override path to the host-owned trust or approvals registry JSON file.
    """
    if not fingerprint:
        return False
    store = _load_approvals_store(registry_path=registry_path)
    rec = store.get(_approval_key(target))
    if not isinstance(rec, dict):
        return False
    if rec.get("fingerprint") != fingerprint:
        return False
    saved_mode = str(rec.get("isolation_mode", "full"))
    return _ISOLATION_RISK_RANK.get(saved_mode, 0) >= _ISOLATION_RISK_RANK.get(isolation_mode, 0)


def approve_target(
    target: Union[str, Path],
    fingerprint: str,
    isolation_mode: str = "full",
    *,
    registry_path: Optional[Path] = None,
) -> Path:
    """
    Persist a content-hashed approval in host-owned app-data (never inside the project).

    Args:
        target: Path to a ``.cadpkg`` archive, project directory, or ``.py`` scene file.
        fingerprint: SHA-256 content fingerprint representing the exact inspected state of ``target``.
        isolation_mode: Isolation tier string (e.g. ``"full"`` or ``"reduced"``).
        registry_path: Optional override path to the host-owned trust or approvals registry JSON file.
    """
    path = registry_path or CADPaths.approvals_registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    store = _load_approvals_store(registry_path=path)
    store[_approval_key(target)] = {
        "fingerprint": fingerprint,
        "isolation_mode": isolation_mode,
        "approved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    tmp = CADPaths.temp_file_for(path)
    tmp.write_text(json.dumps({"schema_version": 1, "approved": store}, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def confirm_risky_target_cli(
    target: Union[str, Path],
    *,
    assume_yes: bool = False,
    registry_path: Optional[Path] = None,
) -> bool:
    """
    Inspect ``target`` without running code.

    - If clean (or low-risk only): returns ``True`` silently with zero interruption.
    - If medium/high risk: checks content-hashed host approval registry; if not
      approved (or if files changed / isolation weakened), prints flagged findings
      AND any Reduced Safety Mode / Sandbox OFF warning upfront, then prompts
      ``[y=once / a=always until changed / N=cancel]`` when running interactively.

    Args:
        target: Path to a ``.cadpkg`` archive, project directory, or ``.py`` scene file.
        assume_yes: If ``True``, automatically accept confirmation prompts without blocking for input.
        registry_path: Optional override path to the host-owned trust or approvals registry JSON file.
    """
    try:
        report = inspect_scene_target(target)
    except Exception:
        return True
    if report is None or not report.is_risky:
        return True

    iso_mode, iso_warn = check_target_isolation_mode(target)
    fingerprint = compute_target_fingerprint(target)
    if is_target_approved(target, fingerprint, iso_mode, registry_path=registry_path):
        return True

    flagged = [f for f in report.findings if f.severity in ("high", "medium")]
    print(
        f"[WARN] Pre-flight security scan flagged {len(flagged)} {report.risk_level.upper()}-risk item(s) "
        f"in '{report.package_path.name}':",
        file=sys.stderr,
    )
    for f in flagged[:10]:
        loc = f"{f.file}:{f.line}" if f.line > 0 else f.file
        print(f"  [{f.severity.upper()}] {loc} — {f.symbol}: {f.detail}", file=sys.stderr)
    if len(flagged) > 10:
        print(f"  ... and {len(flagged) - 10} more.", file=sys.stderr)

    if iso_warn:
        print(f"[WARN] {iso_warn}", file=sys.stderr)

    if assume_yes:
        return True
    if sys.stdin is not None and hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
        if iso_mode == "disabled":
            prompt = "Open anyway with SAFETY SANDBOX OFF? [y=once / a=always until changed / N=cancel]: "
        elif iso_mode == "reduced":
            prompt = "Open anyway in REDUCED SAFETY MODE? [y=once / a=always until changed / N=cancel]: "
        else:
            prompt = "Open anyway inside the safety sandbox? [y=once / a=always until changed / N=cancel]: "
        try:
            resp = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        if resp in ("a", "always"):
            approve_target(target, fingerprint, iso_mode, registry_path=registry_path)
            return True
        return resp in ("y", "yes")
    return True


__all__ = [
    "MAX_AST_SCAN_BYTES",
    "PackageFileEntry",
    "PackageSecurityFinding",
    "PackageInspectionReport",
    "scan_python_source_ast",
    "inspect_package",
    "inspect_project_dir",
    "inspect_python_file",
    "inspect_scene_target",
    "check_target_isolation_mode",
    "compute_target_fingerprint",
    "is_target_approved",
    "approve_target",
    "confirm_risky_target_cli",
]
