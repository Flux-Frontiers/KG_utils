# Release Notes -- v0.39.0

> Released: 2026-12-20

### Added

- **A default store for a KG that does not live in the project.** When
  `$<SERVER>_REPO` is set (`$VAULTKG_REPO` for the `vaultkg` server) and the
  project under `--repo` has nothing to serve, `<tool> mcp` answers from that
  root instead. A plugin starts a module's server on whatever project is
  open, and a vault, a dataset or a journal is rarely in it. The project's
  own built graph always wins, `--db` or `--vectors` turn the default off,
  and when neither store opens the error gives both reasons. The log names
  the store that answers. `KGServer.set_default_store()` is the same thing
  for a module that builds its server by hand, and
  `kg_utils.mcp.cli.default_store_variable()` gives the variable's name.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
