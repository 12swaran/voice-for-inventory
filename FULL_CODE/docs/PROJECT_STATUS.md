# Project history

The current submission is ZE26R32_RT05.zip. See the [root README](../../README.md) for the current build and evaluation steps. These are earlier development notes.

Checked on 17 December 2026 on macOS (Apple M5, Python 3.14). Test counts and outputs are in [`README_COMPLIANCE_AUDIT.md`](README_COMPLIANCE_AUDIT.md).

**Working:** classifier v1.2, the `H_final` detector, submission files, 156 one-page briefs with appendices, incidents, website, API, one-command run, packaging.

**Changed in the Phase-0 fixes**

- The classifier was retrained to read only the customer's side of call transcripts. Detector settings are unchanged.
- Alerts are still 12. Because labels changed, IT30 at ST-BWWKH (25 May) dropped out and IT10 at ST-BWWKH (6 July) came in.
- Two ideas were built, tested and left off: channel boost and shorthand expansion. Safety words send records to review and do not raise severity.

**Open**

- The commands have not been run on Windows or Python 3.12 for this version.
- The honest local score is 0.773, below the plan's 0.80.
- The old figure of 0.909 on an AI-labelled sample belongs to classifier v1.1. The labels are not shipped, so it could not be measured again.

**Known limits:** see [ARCHITECTURE.md, section 6](ARCHITECTURE.md).
