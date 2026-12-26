"""
MCP tools for managing CAD projects, `.cadpkg` bundles, and Trusted Project Folders.

These tools run in the host-side MCP server process so AI agents can initialize,
pack, unpack, and trust CAD project directories on the first attempt without
hitting terminal-sandbox restrictions on the host-owned trust registry or
Windows Store Python script paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cad.core.common.paths import CADPaths
from cad.scene.inspect import inspect_package
from cad.scene.package import pack_project, unpack_package
from cad.scene.project_cli import init_cadignore, init_trusted_project
from cad.scene.signing import (
    add_trusted_key,
    generate_keypair_files,
    list_trusted_keys,
    remove_trusted_key,
    sign_content_digest,
)
from cad.scene.trust import (
    add_trusted_project,
    get_trust_registry_path,
    list_trusted_projects,
    remove_trusted_project,
)

from .schema import ToolHandler


def build_project_tools(
    *,
    registry_path: Optional[Path] = None,
    keyring_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, ToolHandler]]:
    """Build MCP tool definitions and handlers for `cad project` and `cad trust` operations."""

    def _require_str(arguments: Dict[str, Any], key: str) -> str:
        val = arguments.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Missing required string argument '{key}'.")
        return val.strip()

    def _tool_project_init(arguments: Dict[str, Any]) -> Dict[str, Any]:
        directory = Path(_require_str(arguments, "directory"))
        name = arguments.get("name")
        trust = bool(arguments.get("trust", True))
        proj = init_trusted_project(
            directory,
            name=str(name) if name is not None else None,
            trust=trust,
            registry_path=registry_path,
        )
        return {
            "status": "ok",
            "project_dir": str(proj),
            "trusted": trust,
            "entry_scene": str(proj / CADPaths.default_entry_scene_relpath()),
        }

    def _tool_project_pack(arguments: Dict[str, Any]) -> Dict[str, Any]:
        directory = Path(_require_str(arguments, "directory"))
        output = arguments.get("output")
        include_cache = bool(arguments.get("include_cache", False))
        entry = arguments.get("entry")
        name = arguments.get("name")
        exclude_raw = arguments.get("exclude")
        exclude = [str(p) for p in exclude_raw] if isinstance(exclude_raw, list) else None
        use_default_ignore = bool(arguments.get("use_default_ignore", True))
        sign_flag = bool(arguments.get("sign", False))
        sign_key_raw = arguments.get("sign_key")
        use_sign = sign_flag or bool(sign_key_raw)
        sign_key_path = Path(str(sign_key_raw)) if sign_key_raw else None
        out_path = pack_project(
            directory,
            Path(str(output)) if output else None,
            include_cache=include_cache,
            entry_scene=str(entry) if entry else None,
            name=str(name) if name else None,
            exclude=exclude,
            use_default_ignore=use_default_ignore,
            sign_fn=(lambda d, kp=sign_key_path: sign_content_digest(d, kp)) if use_sign else None,
        )
        report = inspect_package(out_path, keyring_path=keyring_path)
        return {
            "status": "ok",
            "package_path": str(out_path),
            "include_cache": include_cache,
            "risk_level": report.risk_level,
            "integrity_status": report.integrity_status,
            "signature_status": report.signature_status,
            "signature_signer": report.signature_signer,
            "content_digest": report.content_digest,
            "archive_size_bytes": report.archive_size_bytes,
            "total_files": report.total_files,
            "findings": [f.to_dict() for f in report.findings],
        }

    def _tool_project_unpack(arguments: Dict[str, Any]) -> Dict[str, Any]:
        package = Path(_require_str(arguments, "package"))
        directory = Path(_require_str(arguments, "directory"))
        trust = bool(arguments.get("trust", False))
        dest = unpack_package(package, directory)
        if trust:
            add_trusted_project(dest, registry_path=registry_path)
        return {
            "status": "ok",
            "project_dir": str(dest),
            "trusted": trust,
        }

    def _tool_project_inspect(arguments: Dict[str, Any]) -> Dict[str, Any]:
        package = Path(_require_str(arguments, "package"))
        report = inspect_package(package, keyring_path=keyring_path)
        return {"status": "ok", **report.to_dict()}

    def _tool_project_init_ignore(arguments: Dict[str, Any]) -> Dict[str, Any]:
        directory = Path(_require_str(arguments, "directory"))
        ignore_path = init_cadignore(directory)
        return {"status": "ok", "ignore_file": str(ignore_path)}

    def _tool_trust_list(_arguments: Dict[str, Any]) -> Dict[str, Any]:
        reg = registry_path or get_trust_registry_path()
        projects = [str(p) for p in list_trusted_projects(registry_path=registry_path)]
        return {
            "status": "ok",
            "registry_path": str(reg),
            "trusted_projects": projects,
            "count": len(projects),
        }

    def _tool_trust_add(arguments: Dict[str, Any]) -> Dict[str, Any]:
        directory = Path(_require_str(arguments, "directory"))
        resolved = add_trusted_project(directory, registry_path=registry_path)
        return {
            "status": "ok",
            "trusted_dir": str(resolved),
            "registry_path": str(registry_path or get_trust_registry_path()),
        }

    def _tool_trust_remove(arguments: Dict[str, Any]) -> Dict[str, Any]:
        directory = Path(_require_str(arguments, "directory"))
        removed = remove_trusted_project(directory, registry_path=registry_path)
        return {
            "status": "ok",
            "directory": str(directory.resolve()),
            "removed": removed,
        }

    def _tool_trust_keygen(arguments: Dict[str, Any]) -> Dict[str, Any]:
        raw_prefix = arguments.get("file") or arguments.get("prefix")
        prefix = Path(str(raw_prefix)) if raw_prefix else None
        name = arguments.get("name")
        overwrite = bool(arguments.get("overwrite", False))
        trust = bool(arguments.get("trust", False))
        priv_p, pub_p, key_id, pub_str = generate_keypair_files(
            prefix,
            name=str(name) if name is not None else None,
            overwrite=overwrite,
        )
        trusted_entry = None
        if trust:
            label = (str(name) if name else (prefix.name if prefix else "default")).strip() or "default"
            trusted_entry = add_trusted_key(label, pub_str, keyring_path=keyring_path)
        return {
            "status": "ok",
            "private_key_path": str(priv_p),
            "public_key_path": str(pub_p),
            "key_id": key_id,
            "public_key": pub_str,
            "trusted": bool(trusted_entry is not None),
        }

    def _tool_trust_new_signature(arguments: Dict[str, Any]) -> Dict[str, Any]:
        args_copy = dict(arguments)
        args_copy.setdefault("trust", True)
        return _tool_trust_keygen(args_copy)

    def _tool_trust_key_add(arguments: Dict[str, Any]) -> Dict[str, Any]:
        name = _require_str(arguments, "name")
        public_key = _require_str(arguments, "public_key")
        entry = add_trusted_key(name, public_key, keyring_path=keyring_path)
        return {"status": "ok", "key": entry}

    def _tool_trust_key_list(_arguments: Dict[str, Any]) -> Dict[str, Any]:
        keys = list_trusted_keys(keyring_path=keyring_path)
        return {
            "status": "ok",
            "keyring_path": str(keyring_path or CADPaths.trusted_keys_path()),
            "keys": keys,
            "count": len(keys),
        }

    def _tool_trust_key_remove(arguments: Dict[str, Any]) -> Dict[str, Any]:
        target = _require_str(arguments, "target")
        removed = remove_trusted_key(target, keyring_path=keyring_path)
        return {"status": "ok", "target": target, "removed": removed}

    tools: List[Dict[str, Any]] = [
        {
            "name": "cad_project_init",
            "description": (
                "Create a new empty CAD project skeleton (cad_project.json, scenes/main.py, assets/) "
                "and optionally register it in the host Trusted Project Folder registry."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Path to a new or empty project directory.",
                    },
                    "name": {
                        "type": "string",
                        "description": "Optional project display name.",
                    },
                    "trust": {
                        "type": "boolean",
                        "description": "Register as a Trusted Project Folder after creation (default: true).",
                        "default": True,
                    },
                },
                "required": ["directory"],
                "additionalProperties": False,
            },
        },
        {
            "name": "cad_project_pack",
            "description": (
                "Pack a CAD project directory into a shareable .cadpkg archive "
                "(optionally bundling .cad/cache/*.npz for instant loading)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Source project directory to pack.",
                    },
                    "output": {
                        "type": "string",
                        "description": "Optional output .cadpkg file path.",
                    },
                    "include_cache": {
                        "type": "boolean",
                        "description": "Bundle .cad/cache/*.npz files inside the package (default: false).",
                        "default": False,
                    },
                    "entry": {
                        "type": "string",
                        "description": "Optional relative path to the entry scene .py inside the project.",
                    },
                    "name": {
                        "type": "string",
                        "description": "Optional package display name.",
                    },
                    "exclude": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional glob patterns to exclude from the package (complements .cadignore).",
                    },
                    "use_default_ignore": {
                        "type": "boolean",
                        "description": "Apply default exclusions (.agents/, .git/, .venv/, *.cadpkg, etc.) when no .cadignore exists (default: true).",
                        "default": True,
                    },
                    "sign": {
                        "type": "boolean",
                        "description": "Sign the package using ~/.cad/.cadkey.json (or sign_key if also provided).",
                        "default": False,
                    },
                    "sign_key": {
                        "type": "string",
                        "description": "Optional path to a specific Ed25519 .cadkey.json private key to sign the package.",
                    },
                },
                "required": ["directory"],
                "additionalProperties": False,
            },
        },
        {
            "name": "cad_project_unpack",
            "description": (
                "Unpack a .cadpkg archive into a clean empty local directory, "
                "optionally registering it as a Trusted Project Folder."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "package": {
                        "type": "string",
                        "description": "Path to the .cadpkg archive.",
                    },
                    "directory": {
                        "type": "string",
                        "description": "Destination empty directory.",
                    },
                    "trust": {
                        "type": "boolean",
                        "description": "Register the unpacked directory as a Trusted Project Folder (default: false).",
                        "default": False,
                    },
                },
                "required": ["package", "directory"],
                "additionalProperties": False,
            },
        },
        {
            "name": "cad_project_inspect",
            "description": (
                "Zero-execution pre-flight inspection of a .cadpkg archive: lists every file, "
                "scene/asset/cache sizes, manifest metadata, and static Python AST security findings "
                "(ctypes, subprocess, socket, eval/exec, urllib, requests, etc.) without running code."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "package": {
                        "type": "string",
                        "description": "Path to the .cadpkg archive to inspect.",
                    },
                },
                "required": ["package"],
                "additionalProperties": False,
            },
        },
        {
            "name": "cad_project_init_ignore",
            "description": (
                "Create a default .cadignore file inside an existing project directory. "
                "Returns an error if .cadignore already exists."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Path to the existing project directory.",
                    },
                },
                "required": ["directory"],
                "additionalProperties": False,
            },
        },
        {
            "name": "cad_trust_list",
            "description": "List all registered Trusted Project Folders from the host CAD trust registry.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
        {
            "name": "cad_trust_add",
            "description": (
                "Register an existing project directory as a Trusted Project Folder "
                "(scoped OS sandbox to that folder; refuses home/root/Downloads/Desktop/sensitive directories)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Existing project directory to trust.",
                    },
                },
                "required": ["directory"],
                "additionalProperties": False,
            },
        },
        {
            "name": "cad_trust_remove",
            "description": "Remove a directory from the host Trusted Project Folder registry.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Directory path to remove from the trust registry.",
                    },
                },
                "required": ["directory"],
                "additionalProperties": False,
            },
        },
        {
            "name": "cad_trust_new_signature",
            "description": (
                "Create a new Ed25519 signing keypair (defaults to ~/.cad/.cadkey.json + ~/.cad/.cadpub) "
                "and automatically add the public key to the host trusted keyring (trusted_keys.json). "
                "Fails if the key file already exists unless overwrite=true."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Optional author or library display label.",
                    },
                    "file": {
                        "type": "string",
                        "description": "Optional output path prefix (if omitted: stores .cadkey.json and .cadpub in ~/.cad/).",
                    },
                    "trust": {
                        "type": "boolean",
                        "description": "Automatically add the new public key to the host trusted keyring (default: true).",
                        "default": True,
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "Overwrite existing key files if present (default: false).",
                        "default": False,
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "cad_trust_keygen",
            "description": (
                "Generate a zero-dependency RFC 8032 Ed25519 signing keypair "
                "(<prefix>.cadkey.json private key + <prefix>.cadpub shareable public key). "
                "Fails if either file already exists unless overwrite=true."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prefix": {
                        "type": "string",
                        "description": "Optional base output path without extension (if omitted: uses ~/.cad/.cadkey.json and ~/.cad/.cadpub).",
                    },
                    "file": {
                        "type": "string",
                        "description": "Alias for prefix.",
                    },
                    "name": {
                        "type": "string",
                        "description": "Optional author or library display label stored in key metadata.",
                    },
                    "trust": {
                        "type": "boolean",
                        "description": "Also add the generated public key to the host trusted keyring (default: false).",
                        "default": False,
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "Overwrite existing key files if present (default: false).",
                        "default": False,
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "cad_trust_key_add",
            "description": (
                "Add a trusted author or community library Ed25519 public key to the host keyring "
                "so cad_project_inspect verifies packages signed by that key."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Local display label for this trusted author or library.",
                    },
                    "public_key": {
                        "type": "string",
                        "description": "Path to a .cadpub file OR raw 'cadpub1:<base64url>' public key string.",
                    },
                },
                "required": ["name", "public_key"],
                "additionalProperties": False,
            },
        },
        {
            "name": "cad_trust_key_list",
            "description": "List all trusted Ed25519 public keys in the host keyring.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
        {
            "name": "cad_trust_key_remove",
            "description": "Remove a trusted Ed25519 public key from the host keyring by display name or 16-char key_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Trusted key display name OR 16-char key_id.",
                    },
                },
                "required": ["target"],
                "additionalProperties": False,
            },
        },
    ]

    handlers: Dict[str, ToolHandler] = {
        "cad_project_init": _tool_project_init,
        "cad_project_pack": _tool_project_pack,
        "cad_project_unpack": _tool_project_unpack,
        "cad_project_inspect": _tool_project_inspect,
        "cad_project_init_ignore": _tool_project_init_ignore,
        "cad_trust_list": _tool_trust_list,
        "cad_trust_add": _tool_trust_add,
        "cad_trust_remove": _tool_trust_remove,
        "cad_trust_new_signature": _tool_trust_new_signature,
        "cad_trust_keygen": _tool_trust_keygen,
        "cad_trust_key_add": _tool_trust_key_add,
        "cad_trust_key_list": _tool_trust_key_list,
        "cad_trust_key_remove": _tool_trust_key_remove,
    }
    return tools, handlers
