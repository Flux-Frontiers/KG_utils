# Release Notes -- v0.40.0

> Released: 2026-12-26

### Added

- **Generate Codex and Claude Code plugins together.** The existing
  `--write-plugin` command writes the Codex manifest and MCP configuration
  alongside the Claude files, using the same package metadata, global-tool
  launcher and generated tool reference. Codex forwards the default-store
  variable, `KG_EMBED_DEVICE` and `KGRAG_MODEL_DIR`; modules can explicitly
  add domain variables through `env_vars`. No changes to existing MCP tool names or schemas.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
