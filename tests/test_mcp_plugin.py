"""Tests for kg_utils.mcp.plugin -- a module's Claude Code and Codex plugin, generated.

The server is a real ``make_server`` server whose factory refuses to open a
KG, and the package metadata is this repo's own installed distribution, so
nothing is mocked: plugin generation must never open the graph.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from importlib.metadata import metadata
from pathlib import Path

import pytest

pytest.importorskip("mcp")

import click  # noqa: E402
from click.testing import CliRunner  # noqa: E402

from kg_utils.mcp import add_mcp_command, make_server, manifest  # noqa: E402
from kg_utils.mcp.plugin import WRAPPER_MODE, render_plugin, write_plugin  # noqa: E402
from kg_utils.mcp.server import KGServer, ServableKG  # noqa: E402

PACKAGE = "kgmodule-utils"
BASH = shutil.which("bash")


def _never_open() -> ServableKG:
    raise AssertionError("plugin generation opened the KG")


def _server(version: str | None = "1.2.3") -> KGServer:
    server = make_server(_never_open, name="mkg", kind="test", version=version)

    @server.tool()
    def callers(node_id: str, limit: int = 10) -> list[dict]:
        """Every node that calls this one.

        :param node_id: The callee.
        :param limit: Most callers to return.
        """
        return []

    return server


def test_renders_the_six_generated_files() -> None:
    files = render_plugin(_server(), package=PACKAGE)
    assert list(files) == [
        ".claude-plugin/plugin.json",
        ".codex-mcp.json",
        ".codex-plugin/plugin.json",
        ".mcp.json",
        "bin/mkg-mcp",
        "skills/mkg/references/tools.md",
    ]


def test_plugin_json_comes_from_the_server_and_package_metadata() -> None:
    meta = metadata(PACKAGE)
    data = json.loads(render_plugin(_server(), package=PACKAGE)[".claude-plugin/plugin.json"])
    assert data["name"] == "mkg"
    assert data["version"] == "1.2.3"
    assert data["description"] == meta["Summary"]
    assert data["author"] == {"name": meta["Author"]}
    assert data["license"] == (meta.get("License-Expression") or meta.get("License"))


def test_mcp_json_runs_the_wrapper_on_the_project() -> None:
    data = json.loads(render_plugin(_server(), package=PACKAGE)[".mcp.json"])
    assert data == {
        "mcpServers": {
            "mkg": {
                "command": "${CLAUDE_PLUGIN_ROOT}/bin/mkg-mcp",
                "args": ["--repo", "${CLAUDE_PROJECT_DIR}"],
            }
        }
    }


def test_codex_manifest_reuses_metadata_and_names_the_config_files() -> None:
    files = render_plugin(_server(), package=PACKAGE)
    claude = json.loads(files[".claude-plugin/plugin.json"])
    codex = json.loads(files[".codex-plugin/plugin.json"])
    assert codex == {
        **claude,
        "skills": "./skills/",
        "mcpServers": "./.codex-mcp.json",
    }


def test_codex_mcp_uses_the_same_wrapper_and_forwards_environment_names() -> None:
    defaults = render_plugin(_server(), package=PACKAGE)
    assert json.loads(defaults[".codex-mcp.json"])["mcpServers"]["mkg"]["env_vars"] == [
        "MKG_REPO",
        "KG_EMBED_DEVICE",
        "KGRAG_MODEL_DIR",
    ]

    files = render_plugin(
        _server(), package=PACKAGE, env_vars=("MKG_DATASET", "MKG_REPO", "KG_EMBED_DEVICE")
    )
    config = json.loads(files[".codex-mcp.json"])
    assert config == {
        "mcpServers": {
            "mkg": {
                "command": "bash",
                "args": ["-c", files["bin/mkg-mcp"], "mkg-mcp", "--repo", "."],
                "env_vars": ["MKG_REPO", "KG_EMBED_DEVICE", "KGRAG_MODEL_DIR", "MKG_DATASET"],
            }
        }
    }


def test_tools_md_lists_every_tool_with_its_parameters() -> None:
    server = _server()
    text = render_plugin(server, package=PACKAGE)["skills/mkg/references/tools.md"]
    for tool in manifest(server)["tools"]:
        assert f"## `{tool['name']}`" in text
    assert "- `node_id` (string, required)" in text
    assert "- `limit` (integer, default `10`)" in text
    assert "\n:param node_id: The callee.\n" in text  # docstring indentation removed
    assert "mcp__" not in text
    assert '"`query` on the `mkg` server"' in text


def test_skill_folder_can_differ_from_the_server_name() -> None:
    files = render_plugin(_server(), package=PACKAGE, skill="m-kg")
    assert "skills/m-kg/references/tools.md" in files


def test_a_server_without_a_version_is_refused() -> None:
    with pytest.raises(ValueError, match="no version"):
        render_plugin(_server(version=None), package=PACKAGE)


def test_write_makes_the_wrapper_executable_and_leaves_skills_alone(tmp_path: Path) -> None:
    skill = tmp_path / "skills" / "mkg" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("hand-written\n", encoding="utf-8")

    written = write_plugin(_server(), tmp_path, package=PACKAGE)

    assert [p.relative_to(tmp_path).as_posix() for p in written] == sorted(
        render_plugin(_server(), package=PACKAGE)
    )
    assert stat.S_IMODE((tmp_path / "bin" / "mkg-mcp").stat().st_mode) == WRAPPER_MODE
    assert skill.read_text(encoding="utf-8") == "hand-written\n"


def test_regenerating_gives_identical_bytes(tmp_path: Path) -> None:
    first = {p: p.read_bytes() for p in write_plugin(_server(), tmp_path, package=PACKAGE)}
    second = {p: p.read_bytes() for p in write_plugin(_server(), tmp_path, package=PACKAGE)}
    assert first == second


# ---------------------------------------------------------------------------
# The wrapper, run for real
# ---------------------------------------------------------------------------


def _fake_tool(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\necho "{path}" "$@"\n', encoding="utf-8")
    path.chmod(0o755)


def _run_wrapper(
    tmp_path: Path, home: Path, path_dirs: list[Path], repo: str
) -> subprocess.CompletedProcess:
    plugin_dir = tmp_path / "plugin"
    write_plugin(_server(), plugin_dir, package=PACKAGE)
    if repo == ".":
        config = json.loads((plugin_dir / ".codex-mcp.json").read_text(encoding="utf-8"))
        command = [BASH, *config["mcpServers"]["mkg"]["args"]]
    else:
        command = [BASH, str(plugin_dir / "bin" / "mkg-mcp"), "--repo", repo]
    env = {"HOME": str(home), "PATH": os.pathsep.join([*map(str, path_dirs), "/usr/bin", "/bin"])}
    return subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("repo", ["/some/project", "."], ids=["claude", "codex"])
def test_wrapper_runs_the_uv_tool_bin_first(tmp_path: Path, repo: str) -> None:
    home = tmp_path / "home"
    _fake_tool(home / ".local" / "bin" / "mkg")
    on_path = tmp_path / "elsewhere" / "bin"
    _fake_tool(on_path / "mkg")
    result = _run_wrapper(tmp_path, home, [on_path], repo)
    assert result.returncode == 0
    assert result.stdout.strip() == f"{home}/.local/bin/mkg mcp --repo {repo}"


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("repo", ["/some/project", "."], ids=["claude", "codex"])
def test_wrapper_falls_back_to_path(tmp_path: Path, repo: str) -> None:
    on_path = tmp_path / "elsewhere" / "bin"
    _fake_tool(on_path / "mkg")
    result = _run_wrapper(tmp_path, tmp_path / "home", [on_path], repo)
    assert result.returncode == 0
    assert result.stdout.strip() == f"{on_path}/mkg mcp --repo {repo}"


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("repo", ["/some/project", "."], ids=["claude", "codex"])
def test_wrapper_refuses_a_venv_copy_and_names_the_install(tmp_path: Path, repo: str) -> None:
    venv_bin = tmp_path / "proj" / ".venv" / "bin"
    _fake_tool(venv_bin / "mkg")
    result = _run_wrapper(tmp_path, tmp_path / "home", [venv_bin], repo)
    assert result.returncode == 127
    assert "refusing project virtualenv copy" in result.stderr
    assert f"uv tool install {PACKAGE}" in result.stderr


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("repo", ["/some/project", "."], ids=["claude", "codex"])
def test_wrapper_names_the_install_when_the_tool_is_missing(tmp_path: Path, repo: str) -> None:
    result = _run_wrapper(tmp_path, tmp_path / "home", [], repo)
    assert result.returncode == 127
    assert f"uv tool install {PACKAGE}" in result.stderr
    assert "refusing" not in result.stderr


# ---------------------------------------------------------------------------
# The --write-plugin option of the standard command
# ---------------------------------------------------------------------------


def _cli(*, package: str | None = None, env_vars: tuple[str, ...] = ()) -> click.Group:
    @click.group()
    def cli() -> None:
        pass

    add_mcp_command(
        cli, lambda repo, db, vectors, model: _server(), package=package, env_vars=env_vars
    )
    return cli


def test_write_plugin_option_writes_and_exits(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        _cli(package=PACKAGE, env_vars=("MKG_DATASET",)),
        ["mcp", "--write-plugin", str(tmp_path / "plugin")],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "plugin" / ".claude-plugin" / "plugin.json").is_file()
    assert len(result.output.splitlines()) == 6
    config = json.loads((tmp_path / "plugin" / ".codex-mcp.json").read_text(encoding="utf-8"))
    assert config["mcpServers"]["mkg"]["env_vars"] == [
        "MKG_REPO",
        "KG_EMBED_DEVICE",
        "KGRAG_MODEL_DIR",
        "MKG_DATASET",
    ]


def test_write_plugin_option_needs_a_package_it_can_name(tmp_path: Path) -> None:
    result = CliRunner().invoke(_cli(), ["mcp", "--write-plugin", str(tmp_path / "plugin")])
    assert result.exit_code != 0
    assert "pass package= to add_mcp_command" in result.output
