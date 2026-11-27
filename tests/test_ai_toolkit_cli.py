"""Unit tests for ai_toolkit registry and CLI manager."""

from __future__ import annotations

import json
import sys
import pytest

from ai_toolkit import __version__, cli, registry


def test_parse_target_plain_and_extras() -> None:
    sub, spec = registry.parse_target("cad")
    assert sub.name == "cad"
    assert spec == "sanchousf-ai-toolkit-cad"

    sub, spec = registry.parse_target("CAD[remesh,blender]")
    assert sub.name == "cad"
    assert spec == "sanchousf-ai-toolkit-cad[remesh,blender]"


def test_parse_target_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown subproject"):
        registry.parse_target("nonexistent")


def test_install_all_and_extras() -> None:
    calls: list[list[str]] = []
    rc = cli.main(["install", "all"], pip_runner=lambda args: (calls.append(args), 0)[1])
    assert rc == 0
    assert calls == [["install", "sanchousf-ai-toolkit-cad", "sanchousf-ai-toolkit-video"]]

    calls.clear()
    rc = cli.main(["install", "-U", "cad[remesh]", "video"], pip_runner=lambda args: (calls.append(args), 0)[1])
    assert rc == 0
    assert calls == [["install", "--upgrade", "sanchousf-ai-toolkit-cad[remesh]", "sanchousf-ai-toolkit-video"]]


def test_install_unknown_returns_error() -> None:
    calls: list[list[str]] = []
    rc = cli.main(["install", "nope"], pip_runner=lambda args: (calls.append(args), 0)[1])
    assert rc == 2
    assert calls == []


def test_update_installed_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli,
        "get_installed_version",
        lambda pkg: "1.2.3" if pkg == "sanchousf-ai-toolkit-video" else None,
    )
    calls: list[list[str]] = []
    rc = cli.main(["update"], pip_runner=lambda args: (calls.append(args), 0)[1])
    assert rc == 0
    assert calls == [["install", "--upgrade", "sanchousf-ai-toolkit-video"]]


def test_update_with_self(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "get_installed_version", lambda pkg: None)
    calls: list[list[str]] = []
    rc = cli.main(["update", "--self"], pip_runner=lambda args: (calls.append(args), 0)[1])
    assert rc == 0
    assert calls == [["install", "--upgrade", "sanchousf-ai-toolkit"]]


def test_uninstall_only_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli,
        "get_installed_version",
        lambda pkg: "0.5.0" if pkg == "sanchousf-ai-toolkit-cad" else None,
    )
    calls: list[list[str]] = []
    rc = cli.main(["uninstall", "-y", "all"], pip_runner=lambda args: (calls.append(args), 0)[1])
    assert rc == 0
    assert calls == [["uninstall", "-y", "sanchousf-ai-toolkit-cad"]]


def test_list_json_and_installed_filter(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(
        cli,
        "get_installed_version",
        lambda pkg: "0.9.0" if pkg == "sanchousf-ai-toolkit-cad" else None,
    )
    rc = cli.main(["list", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    by_name = {item["name"]: item for item in payload["subprojects"]}
    assert by_name["cad"]["installed"] is True
    assert by_name["cad"]["version"] == "0.9.0"
    assert by_name["video"]["installed"] is False

    rc = cli.main(["list", "--installed", "--json"])
    assert rc == 0
    installed_payload = json.loads(capsys.readouterr().out)
    assert [item["name"] for item in installed_payload["subprojects"]] == ["cad"]


def test_version_command(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["version"])
    assert rc == 0
    assert capsys.readouterr().out.strip() == f"sanchousf-ai-toolkit {__version__}"

    rc = cli.main(["version", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"package": "sanchousf-ai-toolkit", "version": __version__}


def test_help_command(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["help"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "install-skills" in out

    rc = cli.main(["help", "install-skills"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "--scope" in out
    assert "--agent" in out

    rc = cli.main(["help", "nonexistent"])
    assert rc == 2


def test_install_skills_default_installed_with_scope_and_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli,
        "get_installed_version",
        lambda pkg: "1.0.0" if pkg in ("sanchousf-ai-toolkit-cad", "sanchousf-ai-toolkit-video") else None,
    )
    cmds: list[list[str]] = []
    rc = cli.main(
        ["install-skills", "--scope", "global", "--agent", "claude"],
        cmd_runner=lambda cmd: (cmds.append(cmd), 0)[1],
    )
    assert rc == 0
    assert cmds == [
        [sys.executable, "-m", "cad.view", "--install-skill", "global", "--agent", "claude", "--all"],
        [sys.executable, "-m", "video.cli", "install-skills", "global", "--agent", "claude", "--all"],
    ]


def test_install_skills_skips_uninstalled_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "get_installed_version", lambda pkg: None)
    cmds: list[list[str]] = []
    rc = cli.main(["install-skills", "cad"], cmd_runner=lambda cmd: (cmds.append(cmd), 0)[1])
    assert rc == 1
    assert cmds == []
