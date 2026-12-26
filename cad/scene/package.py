"""
``.cadpkg`` Self-Contained CAD Scene Package Manager.

Provides:
- Packing a local project folder into a shareable ``.cadpkg`` zip archive
  (with optional prepacked ``.cad/cache/``)
- Safe, validated extraction into an isolated ephemeral session directory
  (zip-slip, symlink, file-count, total-size, and `.npz` cache validation)
- Host-side tweak & save (`params.json` + optional `.cad/cache/` update)
  without touching `.py` source code or weakening the sandbox
- Unpacking a `.cadpkg` into a clean local project directory for code editing
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cad.core.common.paths import CADPaths
from cad.core.common.sandbox_config import (
    DEFAULT_PACKAGE_MAX_BYTES as MAX_PACKAGE_UNCOMPRESSED_BYTES,
    DEFAULT_PACKAGE_MAX_FILES as MAX_PACKAGE_FILES,
    get_sandbox_config,
)
from .cache import validate_npz_cache_file


CADPKG_EXTENSION = CADPaths.PACKAGE_EXT
CADPKG_SCHEMA_VERSION = 1
CADPKG_FORMAT_SIGNATURE = "sanchousf/ai-toolkit/cad/cadpkg"


def validate_package_manifest(manifest: Any, pkg_name: str) -> Dict[str, Any]:
    """
    Validate that ``manifest`` is a dict carrying the CAD package signature and schema version.

    Args:
        manifest: Parsed ``manifest.json`` dictionary.
        pkg_name: Archive filename used in error messages.
    """
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid {CADPaths.PACKAGE_EXT} manifest in {pkg_name}")
    if manifest.get("format") != CADPKG_FORMAT_SIGNATURE:
        raise ValueError(
            f"Not a valid {CADPaths.PACKAGE_EXT} archive (missing or invalid format signature "
            f"'{CADPKG_FORMAT_SIGNATURE}' in {CADPaths.MANIFEST_FILE}): {pkg_name}"
        )
    if manifest.get("schema_version") != CADPKG_SCHEMA_VERSION:
        raise ValueError(f"Unsupported {CADPaths.PACKAGE_EXT} manifest schema in {pkg_name}")
    return manifest

DEFAULT_CADIGNORE_CONTENT = """# .cadignore — Files and folders excluded when running `cad project pack`.
# Uses gitignore-style glob patterns; prefix a line with `!` to re-include a path.
# Note: .cad/tmp/ and .cad/cache/ (unless --include-cache) are always managed automatically.

# AI agent & IDE tooling
.agents/
.claude/
.cursor/
.gemini/
.codex/
.vscode/
.idea/
.github/

# Version control & environments
.git/
.venv/
venv/
node_modules/

# Python & build artifacts
__pycache__/
*.pyc
*.pyo
.mypy_cache/
.pytest_cache/
.ruff_cache/

# Nested CAD packages & OS clutter
*.cadpkg
.DS_Store
Thumbs.db
"""


def parse_ignore_patterns(lines: Sequence[str]) -> List[Tuple[bool, bool, str]]:
    """
    Parse ``.cadignore`` / ``--exclude`` lines into ``(is_negated, dir_only, pattern)`` tuples.

    Args:
        lines: Iterable of ``.cadignore`` or glob rule lines.
    """
    rules: List[Tuple[bool, bool, str]] = []
    for raw in lines:
        line = str(raw).strip()
        if not line or line.startswith("#"):
            continue
        negated = False
        if line.startswith("!"):
            negated = True
            line = line[1:].strip()
            if not line:
                continue
        line = line.replace("\\", "/")
        dir_only = line.endswith("/")
        pat = line.strip("/")
        if pat:
            rules.append((negated, dir_only, pat))
    return rules


def _rule_matches_path(rel_posix: str, is_dir: bool, dir_only: bool, pat: str) -> bool:
    norm = rel_posix.replace("\\", "/").strip("/")
    if not norm:
        return False
    parts = norm.split("/")
    has_slash = "/" in pat
    if dir_only:
        # Matches the directory itself or any descendant path inside it
        if has_slash:
            if is_dir and fnmatch.fnmatch(norm, pat):
                return True
            for i in range(1, len(parts)):
                if fnmatch.fnmatch("/".join(parts[:i]), pat):
                    return True
            return False
        search_parts = parts if is_dir else parts[:-1]
        return any(fnmatch.fnmatch(seg, pat) for seg in search_parts)

    if has_slash:
        return fnmatch.fnmatch(norm, pat)
    return fnmatch.fnmatch(parts[-1], pat) or any(fnmatch.fnmatch(seg, pat) for seg in parts[:-1])


def is_ignored_by_patterns(
    rel_posix: str,
    is_dir: bool,
    rules: Sequence[Tuple[bool, bool, str]],
) -> bool:
    """
    Evaluate gitignore-style rules in order (last matching rule wins, supporting ``!`` negation).

    Args:
        rel_posix: Forward-slash relative path inside the project root.
        is_dir: Whether ``rel_posix`` refers to a directory.
        rules: Parsed ignore rules returned by ``parse_ignore_patterns()``.
    """
    ignored = False
    for negated, dir_only, pat in rules:
        if _rule_matches_path(rel_posix, is_dir, dir_only, pat):
            ignored = not negated
    return ignored


def load_pack_ignore_rules(
    proj_root: Path,
    *,
    exclude: Optional[Sequence[str]] = None,
    use_default_ignore: bool = True,
) -> Tuple[List[Tuple[bool, bool, str]], bool]:
    """
    Load ignore rules for ``proj_root``.

    Returns ``(rules, used_defaults)`` where ``used_defaults`` is True when no
    ``.cadignore`` file existed and default exclusions were applied.

    Args:
        proj_root: Resolved root directory of the CAD project.
        exclude: Optional extra glob patterns to exclude from packaging.
        use_default_ignore: If ``True``, apply built-in default exclusions when no ``.cadignore`` exists.
    """
    ignore_file = CADPaths.ignore_file_path(proj_root)
    used_defaults = False
    base_lines: List[str] = []
    if ignore_file.is_file():
        base_lines = ignore_file.read_text(encoding="utf-8", errors="replace").splitlines()
    elif use_default_ignore:
        base_lines = DEFAULT_CADIGNORE_CONTENT.splitlines()
        used_defaults = True
    if exclude:
        base_lines.extend(str(p) for p in exclude)
    return parse_ignore_patterns(base_lines), used_defaults


@dataclass
class ExtractedPackage:
    """Metadata and isolated paths for an extracted ``.cadpkg`` session."""

    package_path: Path
    extract_dir: Path
    session_cache_dir: Path
    prepacked_cache_dir: Optional[Path]
    manifest: Dict[str, Any]
    saved_params: Dict[str, Dict[str, Any]]
    entry_scene_path: Path
    scene_files: Dict[str, Path]
    integrity_status: str = "unhashed"
    signature_status: str = "unsigned"
    signature_signer: Optional[str] = None

    def cleanup(self) -> None:
        """Delete the ephemeral extraction and session cache directories."""
        shutil.rmtree(self.extract_dir, ignore_errors=True)
        shutil.rmtree(self.session_cache_dir, ignore_errors=True)


_WINDOWS_RESERVED_NAMES = frozenset({
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
})


def _is_safe_member_name(name: str) -> bool:
    """Reject absolute paths, drive letters, NTFS ADS colons, null bytes, reserved Windows names, and traversal."""
    if not name or "\x00" in name:
        return False
    norm = name.replace("\\", "/")
    if norm.startswith("/") or ":" in norm:
        return False
    parts = [p for p in norm.split("/") if p]
    for p in parts:
        if p in ("..", "."):
            return False
        base = p.split(".", 1)[0].rstrip(" ").lower()
        if base in _WINDOWS_RESERVED_NAMES:
            return False
    return True


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    """Detect Unix symlink entries encoded in ZipInfo.external_attr."""
    unix_mode = (info.external_attr >> 16) & 0xFFFF
    return stat.S_ISLNK(unix_mode)


def _effective_package_limits() -> tuple[int, int]:
    """Return active ``(max_files, max_uncompressed_bytes)`` honoring both SandboxConfig and module constants."""
    cfg = get_sandbox_config()
    eff_files = min(MAX_PACKAGE_FILES, cfg.package_max_files) if cfg.package_max_files > 0 else MAX_PACKAGE_FILES
    if cfg.package_max_bytes == 0:
        eff_bytes = 0
    elif MAX_PACKAGE_UNCOMPRESSED_BYTES != cfg.package_max_bytes:
        # Respect explicit SandboxConfig overrides AND test monkeypatches on MAX_PACKAGE_UNCOMPRESSED_BYTES
        eff_bytes = min(MAX_PACKAGE_UNCOMPRESSED_BYTES, cfg.package_max_bytes) if MAX_PACKAGE_UNCOMPRESSED_BYTES < cfg.package_max_bytes else cfg.package_max_bytes
    else:
        eff_bytes = cfg.package_max_bytes
    return eff_files, eff_bytes


def _validate_archive_and_extract(pkg_path: Path, dest_dir: Path) -> None:
    """Safely extract ``pkg_path`` into ``dest_dir`` with zip-slip, symlink, and streaming bomb checks."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    max_files, max_bytes = _effective_package_limits()

    with zipfile.ZipFile(pkg_path, "r") as zf:
        infos = zf.infolist()
        if max_files > 0 and len(infos) > max_files:
            raise ValueError(f"Package exceeds maximum file count ({max_files}).")

        header_total_size = 0
        for info in infos:
            if not _is_safe_member_name(info.filename):
                raise ValueError(f"Unsafe path in package archive (zip-slip blocked): {info.filename!r}")
            if _is_zip_symlink(info):
                raise ValueError(f"Symlink entry blocked in package archive: {info.filename!r}")
            header_total_size += max(0, int(info.file_size))
            if max_bytes > 0 and header_total_size > max_bytes:
                raise ValueError(
                    f"Package uncompressed size exceeds {max_bytes} bytes limit "
                    "(increase via --sandbox-max-package-size or sandbox.json package_max_mb)."
                )

        # Stream-extract with real decompressed byte counting to defeat header-spoofed zip bombs
        actual_total_bytes = 0
        chunk_size = 65536
        for info in infos:
            rel = info.filename.replace("\\", "/")
            target = (dest_root / rel).resolve()
            try:
                target.relative_to(dest_root)
            except ValueError as exc:
                raise ValueError(f"Extracted path escapes destination root: {info.filename!r}") from exc

            if info.is_dir() or rel.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, open(target, "wb") as dst:
                    while True:
                        chunk = src.read(chunk_size)
                        if not chunk:
                            break
                        actual_total_bytes += len(chunk)
                        if max_bytes > 0 and actual_total_bytes > max_bytes:
                            raise ValueError(
                                f"Package actual decompressed size exceeds {max_bytes} bytes limit "
                                "(possible zip bomb; increase via --sandbox-max-package-size if legitimate)."
                            )
                        dst.write(chunk)


def _discover_scene_files_in_dir(root: Path) -> List[Path]:
    """Return sorted candidate ``.py`` scene files inside ``root``."""
    candidates: List[Path] = []
    scenes_sub = CADPaths.scenes_dir(root)
    search_dirs = [scenes_sub, root] if scenes_sub.is_dir() else [root]
    seen: set[Path] = set()
    for d in search_dirs:
        for p in sorted(d.glob(f"*{CADPaths.PYTHON_EXT}")):
            if p.name.startswith("_") or p in seen:
                continue
            seen.add(p)
            candidates.append(p)
    return candidates


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_stream(stream: Any) -> str:
    h = hashlib.sha256()
    while True:
        chunk = stream.read(65536)
        if not chunk:
            break
        h.update(chunk)
    return h.hexdigest()


def _is_mutable_package_member(rel_posix: str) -> bool:
    """Return True for files allowed to change after packing (manifest, params.json, .cad/cache/*)."""
    norm = rel_posix.replace("\\", "/").lstrip("/")
    if norm in (CADPaths.MANIFEST_FILE, CADPaths.PARAMS_FILE):
        return True
    cache_prefix = f"{CADPaths.cache_relpath().as_posix()}/"
    return norm.startswith(cache_prefix)


def compute_content_digest(file_hashes: Dict[str, str]) -> str:
    """
    Compute a deterministic SHA-256 digest over the sorted ``file_hashes`` map (signing target).

    Args:
        file_hashes: Mapping of archive-relative POSIX paths to lowercase hex SHA-256 digests.
    """
    canonical = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_zip_package_hashes(
    zf: zipfile.ZipFile,
    manifest: Dict[str, Any],
) -> Tuple[str, List[Tuple[str, str, str]]]:
    """
    Zero-extraction SHA-256 integrity check directly against a ``ZipFile``.

    Returns ``(status, issues)`` where ``status`` is ``"verified"``, ``"tampered"``,
    or ``"unhashed"`` (legacy package without ``file_hashes``), and each issue is
    ``(rel_path, symbol, detail)``.

    Args:
        zf: Open ``zipfile.ZipFile`` handle for the ``.cadpkg`` archive.
        manifest: Parsed ``manifest.json`` dictionary.
    """
    recorded = manifest.get("file_hashes")
    if recorded is None:
        return "unhashed", []
    if not isinstance(recorded, dict):
        return "tampered", [(CADPaths.MANIFEST_FILE, "invalid_file_hashes", "manifest.json 'file_hashes' is not a dict.")]

    issues: List[Tuple[str, str, str]] = []
    expected_hashes = {str(k).replace("\\", "/").lstrip("/"): str(v).lower() for k, v in recorded.items()}

    rec_digest = manifest.get("content_digest")
    if rec_digest is not None:
        actual_digest = compute_content_digest(expected_hashes)
        if str(rec_digest).lower() != actual_digest:
            issues.append((
                CADPaths.MANIFEST_FILE,
                "content_digest_mismatch",
                "manifest.json 'content_digest' does not match 'file_hashes' (possible tampering).",
            ))

    actual_members: Dict[str, zipfile.ZipInfo] = {}
    for info in zf.infolist():
        if info.is_dir() or info.filename.endswith("/"):
            continue
        rel = info.filename.replace("\\", "/").lstrip("/")
        if _is_mutable_package_member(rel):
            continue
        actual_members[rel] = info

    for rel, expected_sha in sorted(expected_hashes.items()):
        info_opt = actual_members.get(rel)
        if info_opt is None:
            issues.append((rel, "missing_file", f"Hashed file '{rel}' is missing from the archive."))
            continue
        with zf.open(info_opt, "r") as stream:
            actual_sha = _sha256_stream(stream)
        if actual_sha != expected_sha:
            issues.append((
                rel,
                "hash_mismatch",
                f"SHA-256 mismatch for '{rel}' (file was modified or corrupted after packing).",
            ))

    for rel in sorted(set(actual_members.keys()) - set(expected_hashes.keys())):
        issues.append((
            rel,
            "unexpected_file",
            f"Unhashed file '{rel}' was added to the archive after packing.",
        ))

    return ("tampered" if issues else "verified"), issues


def verify_extracted_package_hashes(extract_dir: Path, manifest: Dict[str, Any]) -> List[str]:
    """
    Verify SHA-256 ``file_hashes`` on an extracted ``.cadpkg`` directory; returns error strings.

    Args:
        extract_dir: Directory where the package contents were extracted.
        manifest: Parsed ``manifest.json`` dictionary.
    """
    recorded = manifest.get("file_hashes")
    if recorded is None:
        return []
    if not isinstance(recorded, dict):
        return ["manifest.json 'file_hashes' is invalid."]

    errors: List[str] = []
    root = extract_dir.resolve()
    expected_hashes = {str(k).replace("\\", "/").lstrip("/"): str(v).lower() for k, v in recorded.items()}

    rec_digest = manifest.get("content_digest")
    if rec_digest is not None and str(rec_digest).lower() != compute_content_digest(expected_hashes):
        errors.append("manifest.json 'content_digest' mismatch")

    actual_files: set[str] = set()
    for dirpath, _, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        for fname in filenames:
            fpath = cur / fname
            rel = fpath.relative_to(root).as_posix()
            if _is_mutable_package_member(rel):
                continue
            actual_files.add(rel)

    for rel, expected_sha in sorted(expected_hashes.items()):
        target = (root / rel).resolve()
        if not target.is_file():
            errors.append(f"missing hashed file '{rel}'")
            continue
        if _sha256_file(target) != expected_sha:
            errors.append(f"SHA-256 mismatch for '{rel}'")

    for rel in sorted(actual_files - set(expected_hashes.keys())):
        errors.append(f"unexpected unhashed file '{rel}'")
    return errors


def pack_project(
    project_dir: Path,
    output_path: Optional[Path] = None,
    *,
    include_cache: bool = False,
    entry_scene: Optional[str] = None,
    name: Optional[str] = None,
    exclude: Optional[Sequence[str]] = None,
    use_default_ignore: bool = True,
    sign_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Path:
    """
    Bundle a local CAD project folder into a shareable ``.cadpkg`` archive.

    Honors the project's ``.cadignore`` (or ``DEFAULT_CADIGNORE_CONTENT`` when no
    ``.cadignore`` exists and ``use_default_ignore=True``) plus any ``exclude`` globs.
    Records SHA-256 ``file_hashes`` (excluding mutable ``params.json`` and ``.cad/cache/``)
    and ``content_digest`` in ``manifest.json``, with optional signing via ``sign_fn``.

    Args:
        project_dir: Path to the CAD project directory.
        output_path: Optional destination path for the generated ``.cadpkg`` file.
        include_cache: If ``True``, include precomputed ``.cad/cache/`` entries inside the package.
        entry_scene: Optional relative path to the default entry scene (e.g. ``"scenes/main.py"``).
        name: Display name for the project, package, scene, or trusted key.
        exclude: Optional extra glob patterns to exclude from packaging.
        use_default_ignore: If ``True``, apply built-in default exclusions when no ``.cadignore`` exists.
        sign_fn: Optional callback ``(content_digest: str) -> dict`` that signs the manifest digest.
    """
    proj_root = project_dir.resolve()
    if not proj_root.is_dir():
        raise ValueError(f"Project directory does not exist: {proj_root}")

    out = Path(output_path).resolve() if output_path is not None else (proj_root.parent / f"{proj_root.name}{CADPKG_EXTENSION}")
    if out.suffix.lower() != CADPKG_EXTENSION:
        out = out.with_suffix(CADPKG_EXTENSION)
    out.parent.mkdir(parents=True, exist_ok=True)

    ignore_rules, _ = load_pack_ignore_rules(
        proj_root,
        exclude=exclude,
        use_default_ignore=use_default_ignore,
    )
    has_negations = any(neg for neg, _, _ in ignore_rules)

    scene_paths = [
        p for p in _discover_scene_files_in_dir(proj_root)
        if not is_ignored_by_patterns(p.relative_to(proj_root).as_posix(), False, ignore_rules)
    ]
    if not scene_paths:
        raise ValueError(f"No .py scene files found in project directory: {proj_root}")

    scene_rels = [p.relative_to(proj_root).as_posix() for p in scene_paths]
    chosen_entry = entry_scene
    if chosen_entry is not None:
        chosen_entry = chosen_entry.replace("\\", "/").lstrip("/")
        if chosen_entry not in scene_rels:
            raise ValueError(f"Specified entry_scene {chosen_entry!r} not found in {scene_rels}")
    else:
        chosen_entry = scene_rels[0]

    try:
        from cad.version import __version__ as cad_ver
    except Exception:
        cad_ver = "0.0.0"

    has_cache = include_cache and CADPaths.cache_dir(proj_root).is_dir()
    file_hashes: Dict[str, str] = {}

    tmp_out = CADPaths.temp_file_for(out)
    try:
        with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            has_params_file = CADPaths.params_path(proj_root).is_file()
            if not has_params_file:
                zf.writestr(CADPaths.PARAMS_FILE, json.dumps({}, indent=2))

            for dirpath, dirnames, filenames in os.walk(proj_root, followlinks=False):
                cur_dir = Path(dirpath)
                # Structural invariants: never follow symlinks, never pack .cad/tmp,
                # and skip .cad/cache unless --include-cache.
                in_dot_cad = cur_dir.name == CADPaths.DIR_NAME and cur_dir.parent == proj_root
                kept_dirs: List[str] = []
                for d in dirnames:
                    d_path = cur_dir / d
                    if d_path.is_symlink():
                        continue
                    if in_dot_cad and d == CADPaths.TMP_SUBDIR:
                        continue
                    if in_dot_cad and d == CADPaths.CACHE_SUBDIR and not include_cache:
                        continue
                    d_rel = d_path.relative_to(proj_root).as_posix()
                    if not has_negations and is_ignored_by_patterns(d_rel, True, ignore_rules):
                        continue
                    kept_dirs.append(d)
                dirnames[:] = kept_dirs

                for fname in sorted(filenames):
                    fpath = cur_dir / fname
                    if fpath.is_symlink():
                        continue
                    if fpath.resolve() == out or fpath.resolve() == tmp_out:
                        continue
                    rel = fpath.relative_to(proj_root).as_posix()
                    if rel == CADPaths.MANIFEST_FILE:
                        continue
                    if is_ignored_by_patterns(rel, False, ignore_rules):
                        continue
                    if not _is_mutable_package_member(rel):
                        file_hashes[rel] = _sha256_file(fpath)
                    zf.write(fpath, arcname=rel)

            sorted_hashes = dict(sorted(file_hashes.items()))
            content_digest = compute_content_digest(sorted_hashes)
            signature: Optional[Dict[str, Any]] = None
            if sign_fn is not None:
                sig_val = sign_fn(content_digest)
                if not isinstance(sig_val, dict):
                    raise ValueError("sign_fn must return a signature metadata dict.")
                signature = dict(sig_val)

            manifest: Dict[str, Any] = {
                "format": CADPKG_FORMAT_SIGNATURE,
                "schema_version": CADPKG_SCHEMA_VERSION,
                "name": name or proj_root.name,
                "entry_scene": chosen_entry,
                "scenes": scene_rels,
                "cad_version": cad_ver,
                "has_prepacked_cache": bool(has_cache),
                "hash_algorithm": "sha256",
                "file_hashes": sorted_hashes,
                "content_digest": content_digest,
                "signature": signature,
            }
            zf.writestr(CADPaths.MANIFEST_FILE, json.dumps(manifest, indent=2))
        tmp_out.replace(out)
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
    return out


def extract_package_to_session(
    pkg_path: Path,
    session_root: Optional[Path] = None,
) -> ExtractedPackage:
    """
    Safely extract a ``.cadpkg`` archive into an isolated ephemeral session directory
    and validate its manifest, params, and optional prepacked ``.cad/cache/``.

    Args:
        pkg_path: Path to the ``.cadpkg`` archive.
        session_root: Optional parent directory for ephemeral extraction and cache folders.
    """
    resolved_pkg = pkg_path.resolve()
    if not resolved_pkg.is_file():
        raise FileNotFoundError(f"Package file not found: {resolved_pkg}")

    base = session_root or Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    extract_dir = Path(tempfile.mkdtemp(prefix=CADPaths.PACKAGE_EXTRACT_PREFIX, dir=str(base)))
    session_cache_dir = Path(tempfile.mkdtemp(prefix=CADPaths.PACKAGE_CACHE_PREFIX, dir=str(base)))

    try:
        _validate_archive_and_extract(resolved_pkg, extract_dir)

        manifest_path = CADPaths.manifest_path(extract_dir)
        if not manifest_path.is_file():
            raise ValueError(f"Invalid {CADPaths.PACKAGE_EXT} archive (missing {CADPaths.MANIFEST_FILE}): {resolved_pkg.name}")
        manifest = validate_package_manifest(json.loads(manifest_path.read_text(encoding="utf-8")), resolved_pkg.name)

        hash_errors = verify_extracted_package_hashes(extract_dir, manifest)
        if hash_errors:
            raise ValueError(
                f"Package integrity check failed for {resolved_pkg.name} (tampered or corrupted): "
                + "; ".join(hash_errors[:5])
            )
        integrity_status = "verified" if manifest.get("file_hashes") is not None else "unhashed"

        from .signing import verify_manifest_signature
        content_digest = str(manifest.get("content_digest") or "")
        sig_status, sig_signer = verify_manifest_signature(content_digest, manifest.get("signature"))
        if sig_status == "invalid":
            raise ValueError(
                f"Package signature verification failed for {resolved_pkg.name} "
                "(forged or corrupted Ed25519 signature)."
            )
        if get_sandbox_config().require_signed_packages and sig_status != "verified":
            raise ValueError(
                f"Refusing to open {sig_status} package '{resolved_pkg.name}': "
                "--sandbox-require-signed / require_signed_packages requires a valid signature "
                "from a trusted key in your host keyring (`cad trust key-add`)."
            )

        entry_rel = str(manifest.get("entry_scene", "")).replace("\\", "/").lstrip("/")
        entry_path = (extract_dir / entry_rel).resolve()
        entry_path.relative_to(extract_dir.resolve())
        if not entry_path.is_file():
            raise ValueError(f"Package entry_scene not found: {entry_rel!r}")

        scene_files: Dict[str, Path] = {}
        for sc_rel in manifest.get("scenes", [entry_rel]):
            sc_p = (extract_dir / str(sc_rel)).resolve()
            sc_p.relative_to(extract_dir.resolve())
            if sc_p.is_file():
                scene_files[str(sc_rel)] = sc_p

        saved_params: Dict[str, Dict[str, Any]] = {}
        params_path = CADPaths.params_path(extract_dir)
        if params_path.is_file():
            try:
                raw_p = json.loads(params_path.read_text(encoding="utf-8"))
                if isinstance(raw_p, dict):
                    for k, v in raw_p.items():
                        if isinstance(v, dict):
                            saved_params[str(k)] = v
            except Exception:
                saved_params = {}

        # Validate any prepacked .cad/cache/*.npz entries (drop corrupt/unsafe ones)
        prepacked_cache_dir: Optional[Path] = None
        cand_cache = CADPaths.cache_dir(extract_dir)
        if cand_cache.is_dir():
            for npz in list(cand_cache.glob(CADPaths.CACHE_GLOB)):
                try:
                    validate_npz_cache_file(npz)
                except Exception:
                    try:
                        npz.unlink()
                    except OSError:
                        pass
            prepacked_cache_dir = cand_cache

        return ExtractedPackage(
            package_path=resolved_pkg,
            extract_dir=extract_dir,
            session_cache_dir=session_cache_dir,
            prepacked_cache_dir=prepacked_cache_dir,
            manifest=manifest,
            saved_params=saved_params,
            entry_scene_path=entry_path,
            scene_files=scene_files,
            integrity_status=integrity_status,
            signature_status=sig_status,
            signature_signer=sig_signer,
        )
    except Exception:
        shutil.rmtree(extract_dir, ignore_errors=True)
        shutil.rmtree(session_cache_dir, ignore_errors=True)
        raise


def unpack_package(pkg_path: Path, dest_dir: Path) -> Path:
    """
    Safely unpack a ``.cadpkg`` archive into a clean local project directory.

    Args:
        pkg_path: Path to the ``.cadpkg`` archive.
        dest_dir: Destination directory into which the package will be unpacked.
    """
    resolved_pkg = pkg_path.resolve()
    dest = dest_dir.resolve()
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"Destination directory is not empty: {dest}")
    _validate_archive_and_extract(resolved_pkg, dest)
    return dest


def _sanitize_param_values(params: Dict[str, Any]) -> Dict[str, Any]:
    """Allow only JSON primitive values (and 4-int RGBA lists) in saved ``params.json``."""
    clean: Dict[str, Any] = {}
    for k, v in params.items():
        ks = str(k).strip()
        if not ks:
            continue
        if isinstance(v, (bool, int, float, str)):
            clean[ks] = v
        elif isinstance(v, (list, tuple)) and len(v) in (3, 4) and all(isinstance(x, (int, float)) for x in v):
            clean[ks] = [int(x) if isinstance(x, int) else float(x) for x in v]
    return clean


def save_package_tweaks(
    pkg_path: Path,
    scene_key: str,
    params: Dict[str, Any],
    *,
    session_cache_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Host-side update of a ``.cadpkg`` archive's ``params.json`` (and optionally its
    ``.cad/cache/`` from ``session_cache_dir``) without modifying any ``.py`` source files.

    Args:
        pkg_path: Path to the ``.cadpkg`` archive.
        scene_key: Scene identifier under which parameter tweaks are stored in ``params.json``.
        params: Dictionary mapping parameter keys to values.
        session_cache_dir: Optional session cache directory to copy back into the saved package.
        output_path: Optional destination path for the generated ``.cadpkg`` file.
    """
    src_pkg = pkg_path.resolve()
    if not src_pkg.is_file():
        raise FileNotFoundError(f"Package file not found: {src_pkg}")
    dst_pkg = Path(output_path).resolve() if output_path is not None else src_pkg
    if dst_pkg.suffix.lower() != CADPKG_EXTENSION:
        dst_pkg = dst_pkg.with_suffix(CADPKG_EXTENSION)
    dst_pkg.parent.mkdir(parents=True, exist_ok=True)

    clean_params = _sanitize_param_values(params)

    # Read existing params.json if present
    existing_params: Dict[str, Dict[str, Any]] = {}
    with zipfile.ZipFile(src_pkg, "r") as zf_in:
        if CADPaths.PARAMS_FILE in zf_in.namelist():
            try:
                raw = json.loads(zf_in.read(CADPaths.PARAMS_FILE).decode("utf-8"))
                if isinstance(raw, dict):
                    existing_params = raw
            except Exception:
                existing_params = {}

    existing_params[str(scene_key)] = clean_params

    # Collect validated new cache entries if requested
    new_cache_files: Dict[str, Path] = {}
    if session_cache_dir is not None and session_cache_dir.is_dir():
        for npz in session_cache_dir.glob(CADPaths.CACHE_GLOB):
            try:
                validate_npz_cache_file(npz)
                new_cache_files[CADPaths.cache_archive_path(npz.name)] = npz
            except Exception:
                pass

    tmp_out = CADPaths.temp_file_for(dst_pkg)
    try:
        with zipfile.ZipFile(src_pkg, "r") as zf_in, zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED) as zf_out:
            for info in zf_in.infolist():
                if info.filename == CADPaths.PARAMS_FILE:
                    continue
                if info.filename in new_cache_files:
                    continue
                if info.filename == CADPaths.MANIFEST_FILE and new_cache_files:
                    m = json.loads(zf_in.read(info).decode("utf-8"))
                    if isinstance(m, dict):
                        m["has_prepacked_cache"] = True
                        zf_out.writestr(CADPaths.MANIFEST_FILE, json.dumps(m, indent=2))
                        continue
                zf_out.writestr(info, zf_in.read(info))

            zf_out.writestr(CADPaths.PARAMS_FILE, json.dumps(existing_params, indent=2))
            for arcname, npz_path in new_cache_files.items():
                zf_out.write(npz_path, arcname=arcname)

        tmp_out.replace(dst_pkg)
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
    return dst_pkg


__all__ = [
    "CADPKG_EXTENSION",
    "CADPKG_SCHEMA_VERSION",
    "CADPKG_FORMAT_SIGNATURE",
    "DEFAULT_CADIGNORE_CONTENT",
    "parse_ignore_patterns",
    "is_ignored_by_patterns",
    "load_pack_ignore_rules",
    "compute_content_digest",
    "verify_zip_package_hashes",
    "verify_extracted_package_hashes",
    "validate_package_manifest",
    "ExtractedPackage",
    "pack_project",
    "extract_package_to_session",
    "unpack_package",
    "save_package_tweaks",
]
