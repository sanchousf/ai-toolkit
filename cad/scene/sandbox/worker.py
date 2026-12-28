"""
Isolated out-of-process CAD scene worker.

Launched by ``SceneSandboxRunner`` via ``python -I <worker.py> --cad-root <dir>``.
Enforces defense-in-depth Python audit hooks on top of the OS sandbox, blocks
``dearpygui`` inside scenes, configures scoped ``GeometryCache`` directories,
and serves scene UI specs, models, parameter updates, and actions over the
pickle-free binary IPC protocol.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import traceback
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _bootstrap_sys_path(
    cad_root: str,
    user_site: Optional[str] = None,
    extra_sites: Optional[Sequence[str]] = None,
) -> None:
    """Insert only the trusted ``cad`` package parent (and host site-packages if present) on ``sys.path``."""
    root = str(Path(cad_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    if extra_sites:
        for site_dir in extra_sites:
            sd = str(Path(site_dir).resolve())
            if sd not in sys.path and Path(sd).is_dir():
                sys.path.insert(1, sd)
    if user_site:
        us = str(Path(user_site).resolve())
        if us not in sys.path and Path(us).is_dir():
            sys.path.append(us)


def _norm_prefix(p: Path) -> str:
    s = os.path.normcase(os.path.abspath(str(p)))
    if not s.endswith(os.sep):
        s += os.sep
    return s


def _norm_file(p: Path) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def _install_audit_hook(
    policy_dict: Dict[str, Any],
    cad_root: Path,
    user_site: Optional[Path] = None,
    extra_sites: Optional[Sequence[Path]] = None,
) -> None:
    """
    Install a CPython ``sys.addaudithook`` defense-in-depth policy.
    Note: Real security enforcement is provided by the OS sandbox backend; this hook
    provides clear diagnostics and blocks unauthorized Python-level operations even
    when running under the fallback backend.
    """
    allow_network = bool(policy_dict.get("allow_network", False))
    allow_subprocesses = bool(policy_dict.get("allow_subprocesses", False))

    ro_dirs: List[str] = []
    rw_dirs: List[str] = []
    ro_files: set[str] = set()

    # Always allow reading Python runtime & cad package
    runtime_dirs = [
        Path(sys.prefix),
        Path(sys.base_prefix),
        Path(sys.exec_prefix),
        Path(sys.base_exec_prefix),
        cad_root / "cad",
    ]
    if user_site is not None and user_site.exists():
        runtime_dirs.append(user_site)
    if extra_sites:
        for sd in extra_sites:
            if sd.exists():
                runtime_dirs.append(sd)
    for d in runtime_dirs:
        if d.exists():
            ro_dirs.append(_norm_prefix(d))

    for d_str in policy_dict.get("read_only_dirs", []):
        ro_dirs.append(_norm_prefix(Path(d_str)))
    for d_str in policy_dict.get("cache_ro_dirs", []):
        ro_dirs.append(_norm_prefix(Path(d_str)))
    for f_str in policy_dict.get("read_only_files", []):
        ro_files.add(_norm_file(Path(f_str)))

    for d_str in policy_dict.get("read_write_dirs", []):
        p = _norm_prefix(Path(d_str))
        rw_dirs.append(p)
        ro_dirs.append(p)
    if policy_dict.get("cache_rw_dir"):
        p = _norm_prefix(Path(policy_dict["cache_rw_dir"]))
        rw_dirs.append(p)
        ro_dirs.append(p)
    if policy_dict.get("scratch_dir"):
        p = _norm_prefix(Path(policy_dict["scratch_dir"]))
        rw_dirs.append(p)
        ro_dirs.append(p)

    ro_prefixes = tuple(dict.fromkeys(ro_dirs))
    rw_prefixes = tuple(dict.fromkeys(rw_dirs))

    # Active flag: only enforce after our own worker bootstrap imports complete
    state = {"active": True}

    def _is_in_prefixes(norm_p: str, prefixes: Tuple[str, ...]) -> bool:
        if not prefixes:
            return False
        if norm_p.startswith(prefixes):
            return True
        if (norm_p + os.sep) in prefixes:
            return True
        return False

    def _check_path(raw_path: Any, write: bool, event: str) -> None:
        if raw_path is None or isinstance(raw_path, int):
            return
        try:
            path_str = os.fspath(raw_path)
        except TypeError:
            return
        if isinstance(path_str, bytes):
            path_str = path_str.decode("utf-8", errors="replace")
        if not path_str:
            return
        norm_p = os.path.normcase(os.path.abspath(path_str))
        if write:
            if not _is_in_prefixes(norm_p, rw_prefixes):
                raise PermissionError(
                    f"[Sandbox] Blocked write ({event}) to '{path_str}'. "
                    "Scenes may only write to their scoped cache or trusted project folder."
                )
        else:
            if norm_p in ro_files or _is_in_prefixes(norm_p, ro_prefixes):
                return
            raise PermissionError(
                f"[Sandbox] Blocked read ({event}) of '{path_str}'. "
                "Untrusted scenes cannot read external files. Package the scene (.cadpkg) or use a Trusted Project Folder."
            )

    NETWORK_EVENTS = frozenset({
        "socket.connect",
        "socket.bind",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.sendto",
        "urllib.Request",
        "http.client.connect",
        "ftplib.connect",
        "smtplib.connect",
    })
    SUBPROC_EVENTS = frozenset({
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
        "os.spawn",
        "os.exec",
        "os.startfile",
        "webbrowser.open",
    })
    BLOCKED_SYS_EVENTS = frozenset({
        "winreg.OpenKey",
        "winreg.CreateKey",
        "winreg.SetValue",
        "winreg.DeleteKey",
        "winreg.DeleteValue",
    })

    def _hook(event: str, args: Tuple[Any, ...]) -> None:
        if not state["active"]:
            return
        if not allow_network and event in NETWORK_EVENTS:
            raise PermissionError(f"[Sandbox] Blocked network operation: {event}")
        if not allow_subprocesses and event in SUBPROC_EVENTS:
            raise PermissionError(f"[Sandbox] Blocked subprocess/execution operation: {event}")
        if event in BLOCKED_SYS_EVENTS:
            raise PermissionError(f"[Sandbox] Blocked registry operation: {event}")
        if event == "open" and len(args) >= 2:
            path_arg, mode_arg = args[0], args[1]
            mode_s = str(mode_arg) if mode_arg is not None else "r"
            is_write = any(ch in mode_s for ch in ("w", "a", "x", "+"))
            _check_path(path_arg, write=is_write, event=event)
        elif event in ("os.listdir", "os.scandir"):
            if args:
                _check_path(args[0], write=False, event=event)
        elif event in ("os.remove", "os.unlink", "os.mkdir", "os.rmdir", "os.truncate", "os.chmod"):
            if args:
                _check_path(args[0], write=True, event=event)
        elif event in ("os.rename", "os.replace"):
            for a in args[:2]:
                _check_path(a, write=True, event=event)

    sys.addaudithook(_hook)


def _configure_scoped_cache(policy_dict: Dict[str, Any]) -> None:
    """Restrict GeometryCache default instance to the sandbox's scoped directories."""
    from cad.scene.cache import GeometryCache

    ro_dirs = [Path(p) for p in policy_dict.get("cache_ro_dirs", [])]
    rw_dir = Path(policy_dict["cache_rw_dir"]) if policy_dict.get("cache_rw_dir") else None
    project_root = Path(policy_dict["project_root"]) if policy_dict.get("project_root") else None

    if rw_dir is not None or ro_dirs:
        GeometryCache.configure_sandbox(
            write_dir=rw_dir,
            read_only_dirs=ro_dirs,
            root_dir=project_root,
        )


def _load_scene_in_worker(msg: Dict[str, Any]) -> Any:
    """Instantiate a BaseScene from code, file, or static 3D asset inside the worker."""
    from cad.scene.base import BaseScene, ModelWrapperScene
    from cad.scene.loader import _extract_scene_from_module

    mode = str(msg.get("mode", "code"))
    scene_name = str(msg.get("scene_name") or "Sandboxed Scene")

    if mode == "asset":
        asset_path = Path(str(msg["file_path"]))
        from cad.core.io.loader import CADLoader
        model = CADLoader.load(asset_path)
        return ModelWrapperScene(model, name=asset_path.stem)

    if mode == "code":
        code_str = str(msg.get("code", ""))
        project_root = msg.get("project_root")
        if project_root:
            root_p = Path(project_root).resolve()
            root_str = str(root_p)
            if root_str not in sys.path:
                sys.path.append(root_str)
            scenes_dir = root_p / "scenes"
            if scenes_dir.is_dir() and str(scenes_dir) not in sys.path:
                sys.path.append(str(scenes_dir))

        mod_name = "_cad_sandbox_scene"
        mod = types.ModuleType(mod_name)
        mod.__file__ = f"<sandbox:{scene_name}>"
        try:
            exec(compile(code_str, mod.__file__, "exec"), mod.__dict__)
        except ModuleNotFoundError as exc:
            if project_root:
                raise
            missing = getattr(exc, "name", None) or str(exc)
            raise ImportError(
                f"External/local import '{missing}' is blocked in Untrusted Sandbox mode. "
                "Untrusted .py scenes cannot import sibling modules. "
                "Trust this project folder (`cad trust add <dir>`) or package it as a .cadpkg."
            ) from exc
        _, factory, display_name = _extract_scene_from_module(mod, scene_name)
        scene = factory()
        if not getattr(scene, "name", None) or scene.name == "Base Scene":
            scene.name = display_name
        return scene

    if mode == "file":
        file_path = Path(str(msg["file_path"])).resolve()
        # Allow importing sibling modules inside the allowed project/package root
        project_root = msg.get("project_root")
        if project_root:
            root_str = str(Path(project_root).resolve())
            if root_str not in sys.path:
                sys.path.append(root_str)
        parent_str = str(file_path.parent)
        if parent_str not in sys.path:
            sys.path.append(parent_str)

        mod_name = f"_cad_sandbox_file_{file_path.stem}"
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load scene file: {file_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        _, factory, display_name = _extract_scene_from_module(mod, file_path.stem)
        scene = factory()
        if not getattr(scene, "name", None) or scene.name == "Base Scene":
            scene.name = display_name
        return scene

    raise ValueError(f"Unknown sandbox scene load mode: {mode!r}")


def _ensure_worker_tempdir(policy_dict: Dict[str, Any]) -> Optional[str]:
    """
    Guarantee a usable, writable temporary directory inside the sandbox worker.

    Avoids ``Path.resolve()`` (which can raise ``PermissionError`` under Windows AppContainer
    when traversing ungranted parent directories) and falls back across ``scratch_dir``,
    ``cache_rw_dir``, existing ``TEMP``/``TMP``/``TMPDIR`` env vars, and ``os.getcwd()``.
    """
    import tempfile as _tempfile

    candidates: List[str] = []
    for raw in (
        policy_dict.get("scratch_dir"),
        policy_dict.get("cache_rw_dir"),
        os.environ.get("TEMP"),
        os.environ.get("TMP"),
        os.environ.get("TMPDIR"),
    ):
        if raw and str(raw).strip():
            s = os.path.abspath(str(raw).strip())
            if s not in candidates:
                candidates.append(s)
    try:
        cwd_s = os.getcwd()
        if cwd_s and cwd_s not in candidates:
            candidates.append(cwd_s)
    except OSError:
        pass

    for cand in candidates:
        try:
            if not os.path.isdir(cand):
                os.makedirs(cand, exist_ok=True)
            probe = os.path.join(cand, f".cad_tmp_probe_{os.getpid()}")
            with open(probe, "wb") as f:
                f.write(b"1")
            try:
                os.unlink(probe)
            except OSError:
                pass
            for _tmp_key in ("TMP", "TEMP", "TMPDIR"):
                os.environ[_tmp_key] = cand
            _tempfile.tempdir = cand
            return cand
        except OSError:
            continue
    return None


def _eval_rig_template_in_worker(code: str, *, scene: Optional[Any] = None) -> Dict[str, Any]:
    """
    Evaluate Python rig-template construction code inside the isolated sandbox worker.

    Supports:
      1. A single expression returning a ``RigTemplate`` (e.g. ``templates["horse"].mod(...)``)
      2. Function-body style with ``return template`` (wrapped in ``def _build_template(...)``)
      3. Imperative script style assigning ``template = ...`` or ``result = ...``

    When executed inside an active scene's sandbox worker, ``scene`` is also provided
    in scope and the worker's working directory / read-only mounts give access to the
    scene's own files and custom assets.
    """
    import textwrap
    from cad.core.rigging.templates import (
        RIG_TEMPLATES,
        RigTemplate,
        RigTemplateNode,
        resolve_template,
    )

    src = str(code or "").strip()
    if not src:
        raise ValueError("Template code is empty.")

    # Allow optional outer braces like `{ template = ...; return template }`
    if src.startswith("{") and src.endswith("}"):
        inner = src[1:-1].strip("\r\n")
        if inner.strip():
            src = inner

    ns: Dict[str, Any] = {
        "templates": RIG_TEMPLATES,
        "RIG_TEMPLATES": RIG_TEMPLATES,
        "RigTemplate": RigTemplate,
        "RigTemplateNode": RigTemplateNode,
        "scene": scene,
    }

    result: Any = None
    # 1. Try single expression first
    try:
        expr_code = compile(src, "<rig_template>", "eval")
    except SyntaxError:
        expr_code = None

    if expr_code is not None:
        result = eval(expr_code, ns)
    else:
        # 2. Wrap as function body so `return template` works naturally
        indented = textwrap.indent(textwrap.dedent(src), "    ")
        fn_src = (
            "def _build_template(templates, RIG_TEMPLATES, RigTemplate, RigTemplateNode, scene):\n"
            f"{indented}\n"
            "    return locals().get('template', locals().get('result'))\n"
        )
        exec(compile(fn_src, "<rig_template>", "exec"), ns)
        result = ns["_build_template"](RIG_TEMPLATES, RIG_TEMPLATES, RigTemplate, RigTemplateNode, scene)

    if result is None:
        raise ValueError(
            "Template code must return a RigTemplate (via expression, `return template`, or `template = ...`)."
        )
    tpl = resolve_template(result)
    return tpl.to_dict()


def _run_worker_loop(
    cad_root: Path,
    user_site: Optional[Path] = None,
    extra_sites: Optional[Sequence[Path]] = None,
) -> int:
    # Duplicate raw OS fd 1 for binary IPC, then redirect OS fd 1 -> fd 2 (stderr)
    # so native C/C++ libraries (e.g. Blender bpy, OpenCascade) writing directly
    # to C stdout can never corrupt the binary IPC framing.
    stdin_bin = sys.stdin.buffer
    ipc_fd = os.dup(1)
    os.dup2(2, 1)
    stdout_bin = os.fdopen(ipc_fd, "wb", buffering=0)
    sys.stdout = sys.stderr

    from cad.scene.base import bind_scene_progress_callback
    from cad.scene.sandbox.protocol import (
        capture_model_snapshot,
        compute_model_delta,
        recv_frame,
        send_frame,
        serialize_model,
    )

    # Pre-import core modules before installing restrictive audit hook so runtime
    # lazy imports inside cad.core/numpy don't fail on harmless internal metadata reads.
    import numpy  # noqa: F401
    import cad.scene  # noqa: F401
    import cad.core.io.loader  # noqa: F401

    scene: Any = None
    last_snapshot: Any = None
    audit_installed = False

    def _emit_progress(progress: Optional[float], stage: Optional[str]) -> None:
        try:
            send_frame(stdout_bin, {
                "type": "progress",
                "progress": progress,
                "stage": stage,
            })
        except Exception:
            pass

    while True:
        try:
            msg, _ = recv_frame(stdin_bin)
        except EOFError:
            return 0
        except Exception as exc:
            send_frame(stdout_bin, {
                "type": "error",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })
            return 1

        msg_type = msg.get("type")
        if msg_type == "shutdown":
            send_frame(stdout_bin, {"type": "bye"})
            return 0

        try:
            if msg_type == "init_scene":
                policy_dict = msg.get("policy") or {}
                _ensure_worker_tempdir(policy_dict)
                _configure_scoped_cache(policy_dict)
                max_cpu_s = policy_dict.get("max_cpu_s")
                if max_cpu_s is not None and float(max_cpu_s) > 0 and sys.platform != "win32":
                    try:
                        import resource
                        cpu_sec = max(1, int(round(float(max_cpu_s))))
                        resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
                    except Exception:
                        pass
                max_cpu_pct = policy_dict.get("max_cpu_percent")
                max_cpu_count = policy_dict.get("max_cpu_count")
                if sys.platform != "win32":
                    try:
                        from cad.core.common.sandbox_config import resolve_cpu_limits
                        n_cores, eff_pct = resolve_cpu_limits(max_cpu_pct, max_cpu_count)
                        if n_cores is not None and hasattr(os, "sched_setaffinity"):
                            avail = sorted(os.sched_getaffinity(0))
                            if len(avail) > n_cores:
                                os.sched_setaffinity(0, set(avail[:n_cores]))
                        if 0.0 < eff_pct < 100.0 and hasattr(os, "nice"):
                            os.nice(10 if eff_pct <= 25.0 else 5)
                    except Exception:
                        pass
                if not audit_installed:
                    _install_audit_hook(policy_dict, cad_root, user_site=user_site, extra_sites=extra_sites)
                    audit_installed = True

                with bind_scene_progress_callback(_emit_progress):
                    scene = _load_scene_in_worker(msg)
                    ui_spec = scene.build_ui_spec() if hasattr(scene, "build_ui_spec") else {"version": 1, "controls": [], "params": {}, "actions": []}
                    init_params = msg.get("initial_params")
                    if isinstance(init_params, dict) and init_params and hasattr(scene, "apply_params"):
                        model = scene.apply_params(init_params, rebuild=True)
                    else:
                        model = scene.get_model()

                tree, buffers = serialize_model(model)
                last_snapshot = capture_model_snapshot(model)
                params = scene.get_params() if hasattr(scene, "get_params") else {}
                ui_updates = scene.get_ui_updates() if hasattr(scene, "get_ui_updates") else {}
                if hasattr(scene, "consume_ui_dirty") and scene.consume_ui_dirty() and hasattr(scene, "build_ui_spec"):
                    ui_spec = scene.build_ui_spec()
                send_frame(
                    stdout_bin,
                    {
                        "type": "init_result",
                        "scene_name": str(getattr(scene, "name", "Sandboxed Scene")),
                        "ui_spec": ui_spec,
                        "ui_updates": ui_updates,
                        "params": params,
                        "is_animated": bool(getattr(scene, "is_animated", False)),
                        "model": tree,
                    },
                    buffers=buffers,
                )

            elif msg_type == "set_params":
                if scene is None:
                    raise RuntimeError("Worker has no initialized scene.")
                params_in = msg.get("params") or {}
                rebuild = bool(msg.get("rebuild", True))
                with bind_scene_progress_callback(_emit_progress):
                    model = scene.apply_params(params_in, rebuild=rebuild)
                delta = None
                tree = None
                buffers = {}
                if rebuild:
                    delta, last_snapshot = compute_model_delta(model, last_snapshot)
                    if delta is None:
                        tree, buffers = serialize_model(model)
                params = scene.get_params() if hasattr(scene, "get_params") else {}
                ui_updates = scene.get_ui_updates() if hasattr(scene, "get_ui_updates") else {}
                ui_dirty = bool(scene.consume_ui_dirty()) if hasattr(scene, "consume_ui_dirty") else False
                new_ui_spec = scene.build_ui_spec() if (ui_dirty and hasattr(scene, "build_ui_spec")) else None
                send_frame(
                    stdout_bin,
                    {
                        "type": "model_result",
                        "params": params,
                        "ui_updates": ui_updates,
                        "ui_dirty": ui_dirty,
                        "ui_spec": new_ui_spec,
                        "is_animated": bool(getattr(scene, "is_animated", False)),
                        "model": tree,
                        "delta": delta,
                        "rebuilt": rebuild,
                    },
                    buffers=buffers,
                )

            elif msg_type == "invoke_action":
                if scene is None:
                    raise RuntimeError("Worker has no initialized scene.")
                action_key = str(msg.get("action_key", ""))
                rebuild_flag = bool(msg.get("rebuild", True))
                with bind_scene_progress_callback(_emit_progress):
                    model = scene.invoke_action(action_key)
                    rebuilt = rebuild_flag or (model is not None)
                    if rebuilt and model is None and hasattr(scene, "get_model"):
                        model = scene.get_model()
                delta = None
                tree = None
                buffers = {}
                if rebuilt and model is not None:
                    delta, last_snapshot = compute_model_delta(model, last_snapshot)
                    if delta is None:
                        tree, buffers = serialize_model(model)
                params = scene.get_params() if hasattr(scene, "get_params") else {}
                ui_updates = scene.get_ui_updates() if hasattr(scene, "get_ui_updates") else {}
                ui_dirty = bool(scene.consume_ui_dirty()) if hasattr(scene, "consume_ui_dirty") else False
                new_ui_spec = scene.build_ui_spec() if (ui_dirty and hasattr(scene, "build_ui_spec")) else None
                send_frame(
                    stdout_bin,
                    {
                        "type": "model_result",
                        "params": params,
                        "ui_updates": ui_updates,
                        "ui_dirty": ui_dirty,
                        "ui_spec": new_ui_spec,
                        "is_animated": bool(getattr(scene, "is_animated", False)),
                        "model": tree,
                        "delta": delta,
                        "rebuilt": rebuilt,
                    },
                    buffers=buffers,
                )

            elif msg_type == "eval_rig_template":
                policy_dict = msg.get("policy") or {}
                if not audit_installed:
                    _install_audit_hook(policy_dict, cad_root, user_site=user_site, extra_sites=extra_sites)
                    audit_installed = True
                tpl_dict = _eval_rig_template_in_worker(str(msg.get("code", "")), scene=scene)
                send_frame(
                    stdout_bin,
                    {
                        "type": "rig_template_result",
                        "template": tpl_dict,
                    },
                )

            elif msg_type == "detect_rig_landmarks":
                landmarks = None
                if scene is not None and hasattr(scene, "detect_rig_landmarks"):
                    landmarks = scene.detect_rig_landmarks(
                        str(msg.get("profile", "")),
                        msg.get("context") or {},
                    )
                send_frame(
                    stdout_bin,
                    {
                        "type": "rig_landmarks_result",
                        "landmarks": landmarks,
                    },
                )

            elif msg_type == "build_model":
                if scene is None:
                    raise RuntimeError("Worker has no initialized scene.")
                with bind_scene_progress_callback(_emit_progress):
                    model = scene.construct_model()
                delta, last_snapshot = compute_model_delta(model, last_snapshot)
                if delta is None:
                    tree, buffers = serialize_model(model)
                else:
                    tree, buffers = None, {}
                params = scene.get_params() if hasattr(scene, "get_params") else {}
                ui_updates = scene.get_ui_updates() if hasattr(scene, "get_ui_updates") else {}
                ui_dirty = bool(scene.consume_ui_dirty()) if hasattr(scene, "consume_ui_dirty") else False
                new_ui_spec = scene.build_ui_spec() if (ui_dirty and hasattr(scene, "build_ui_spec")) else None
                send_frame(
                    stdout_bin,
                    {
                        "type": "model_result",
                        "params": params,
                        "ui_updates": ui_updates,
                        "ui_dirty": ui_dirty,
                        "ui_spec": new_ui_spec,
                        "is_animated": bool(getattr(scene, "is_animated", False)),
                        "model": tree,
                        "delta": delta,
                        "rebuilt": True,
                    },
                    buffers=buffers,
                )

            else:
                raise ValueError(f"Unknown worker command: {msg_type!r}")

        except Exception as exc:
            send_frame(stdout_bin, {
                "type": "error",
                "error": str(exc),
                "error_type": type(exc).__name__,
                "traceback": traceback.format_exc(),
            })


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for the isolated out-of-process CAD scene sandbox worker."""
    parser = argparse.ArgumentParser(description="Isolated CAD Scene Sandbox Worker")
    parser.add_argument("--cad-root", required=True, help="Path to parent directory containing the 'cad' package.")
    parser.add_argument("--user-site", default=None, help="Optional host user site-packages directory.")
    parser.add_argument("--extra-site", action="append", default=[], help="Optional extra site-packages directory (e.g. host venv).")
    args = parser.parse_args(argv)
    _bootstrap_sys_path(args.cad_root, user_site=args.user_site, extra_sites=args.extra_site)
    user_site_path = Path(args.user_site).resolve() if args.user_site else None
    extra_site_paths = [Path(s).resolve() for s in (args.extra_site or []) if s]
    return _run_worker_loop(Path(args.cad_root).resolve(), user_site=user_site_path, extra_sites=extra_site_paths)


if __name__ == "__main__":
    raise SystemExit(main())
