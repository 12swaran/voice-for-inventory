# Review of the old site (before)

17 December 2026, unslop-anything 4.0.0, from the running app at 1440 and 390 px. Screens: Overview, Action centre, Emerging issues. Tasks: find what to act on this week, and save a status.

**Score: 12/24 (Admitted).** This is Claude's own judgement using the tool's scale, not a measurement.

| Dimension | Score | Reason |
|---|---|---|
| Task path | 2 | Overview sends people to another page to act. An incident is opened from a drop-down below its table, and the status form is about 2,000 px down |
| Truth | 3 | Figures come from real data. Severity in the top five is the worst single report, so all five rows say CRITICAL |
| Native fit | 1 | Pages are radio buttons, not links: no page addresses, and Back does not return to the last page |
| States | 2 | Good empty messages; no designed error or offline state |
| Access | ~2 | Focus ring and phone layout exist; the screen-reader path and 200% zoom were not tested |
| Specificity | 2 | The words are specific; the layout is a standard template |

## Findings

- Six equal tiles with teal tops fill the first screen and lead to no action.
- Suggested next steps are cut off at the right edge of the table.
- Raw names are visible: `feedback_id`, `call_centre_ticket`, `IT29`.
- Boxes marked by a thick coloured side stripe, and details joined with middle dots.
- The Streamlit "Deploy" button is visible.
- The detector finds 610 hits in the 312 HTML brief and appendix files: template-punctuation 286, emoji-icon 168, edge-stripe 156.

Worth keeping: real quotes beside each decision, the reason for each escalation, plain empty messages, and the note on what was known at the time.

Not checked: speed was not profiled; screen reader and 200% zoom.
