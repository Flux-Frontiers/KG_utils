# Release Notes -- v0.38.0

> Released: 2026-12-20

### Changed

- **An MCP server starts in a project with no graph.** `make_server()` now
  opens the KG on the session's first tool call, not at session start. A KG
  whose graph file does not exist is still never served: each call returns a
  tool error naming the missing file, and the first call after the graph is
  built opens it, with no restart. A plugin installs a module's server for
  every project, and refusing to start hid its tools everywhere the graph
  was not built. An `open_kg` factory that raises is reported the same way.
  A module test that expects the session itself to fail on a missing graph
  must expect the tool error instead.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
