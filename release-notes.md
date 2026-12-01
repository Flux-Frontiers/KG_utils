# Release Notes — v0.33.0

> Released: 2026-11-30

### Changed

- **Fir habit synced with the web forest.** `SPECIES["fir"]` now has
  `clear_bole=0.16` and `lift=0.2` (were 0.10 and -0.3), the values the
  Knowledge Press web forest has grown since its fir fix: the lowest, widest
  tier stays off the ground instead of sagging onto it. Fir crowns start a
  little higher than before.

### Added

- **Sugar maple.** `SPECIES["maple"]` (*Acer saccharum*): a straight trunk
  under a dense, upright oval crown, for the Knowledge Press web forest's
  American-literature grove.
- **Douglas fir.** `SPECIES["douglas"]` (*Pseudotsuga menziesii*): a tall
  clean trunk under a narrow, open cone on one leader, for the web forest's
  natural-history grove. Eleven species now.
- **`scripts/species_table.py`** writes `species_table()` as JSON, the fixture
  the web forest's parity test compares its mirrored habits against.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
