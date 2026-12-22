# Release Notes — v0.39.1

> Released: 2026-12-22

### Fixed

- **`synthesize_rag` tells the model each passage's date.** A hit with a
  `timestamp`, such as a diary entry, now has its date in the passage label
  ("23 April 1661"). The label held only genre, author and title, so the model
  answered questions about dated passages without seeing any date. Undated
  passages are labeled as before.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
