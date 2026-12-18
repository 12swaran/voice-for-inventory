# Website audit (19 Dec 2026)

Every page was opened at desktop width (1440 px) and phone width (375 px), in light and dark mode. The API behind each page was also called with normal and bad input. The browser console showed no errors.

## Internal fixes

| # | Fault | Where | Effect | Fix |
|---|---|---|---|---|
| I1 | A week value that is not a date makes the server crash (500). | Every page's API (`view()`), and `/email/preview` | A bad or old link shows "Something went wrong (500)". | The server answers 422 with a plain message. |
| I2 | Numbers that count up overshoot before they settle. | Every stat card and headline number | For about half a second, the totals are wrong: 1,533 instead of 1,506, and 695 instead of 682. | Numbers settle without overshoot (critically damped spring). |
| I3 | Trend charts cut off numbers of 1,000 and above. | Reports → Compare regions, and the store and report trend charts | "1,500" shows as "500", so the scale misleads. | Axis labels are shortened (1.5k) and get the room they need. |
| I4 | "Fix today" means two different things. | Fix page (11 problems at stores) vs. Home and Reports (12 messages) | The two pages seem to disagree. | The Fix page now says "Problems to fix today" and explains the count. |
| I5 | Messages that name no store go by six names. | Compare chart ("Store not identified"), Reports ("Chain-wide"), lists ("Store not named", "no store named", "store unknown") | People can't tell these are the same group. | The group is called "Online orders (no store)" everywhere, and a single message without a store says "No store named". |
| I6 | CSV downloads can carry spreadsheet formulas. | `/messages.csv`, and the Download button on the Fix page | Uploaded data that starts with `=`, `+`, `-` or `@` would run as a formula in Excel. | Such cells are made plain text. |
| I7 | The urgency chart's legend is out of order, and the red and amber are hard to tell apart. | Compare regions, and Work for each team | The legend reads Fix today, within a day, **Minor**, this week. Red and amber differ by only ΔE 12.5. | The legend is in urgency order. Chart colours were checked with the palette validator (ΔE 23 in light mode, 19.5 in dark), with a 2 px gap between segments. |
| I8 | The report's region choice stays behind after the region at the top changes. | Reports → This week's report | The choice no longer matches what is shown. | The choice resets when the region at the top changes. |
| I9 | A bad search date range, or an impossible date such as 2026-13-45 in the judges' detector, also makes the server crash (500). | Find a store → Pick dates, and For judges | Same as I1. | Both answer 422 with a plain message. A From date after the To date is refused. |
| I10 | Screen readers read the counting number, not the true one. | Every number that counts up | A screen reader heard "11 messages need someone today" when the true number was 12. | A hidden copy of the true number is read instead. |

## UI fixes

| # | Fault | Where | Fix |
|---|---|---|---|
| U1 | Plain browser "details" toggles look different from the rest of the site. | Technical details on Try it, Warnings, messages, Ghost Manager and For judges | Replaced with the shadcn Collapsible and its animated chevron, the same as elsewhere. |
| U2 | Plain browser date boxes. | For judges → Run the detector, and Search → Pick dates | Replaced with a shadcn date picker (Popover + Calendar). |
| U3 | Home has no picture of how the weeks are going. | Home | Added a weekly trend area chart, and an urgency bar for the chosen week. |
| U4 | The Fix page is a long list with no overview. | What to fix | Added a "Work for each team" chart, split by urgency. |
| U5 | The store page shows urgency only in badges, one per row. | Find a store | Added the store's urgency bar for the week. |
| U6 | Ranks are written two ways: "01" on Reports and a circled "1" elsewhere. | Reports → Top problems | Reports uses the same circled rank. |
| U7 | On a phone, the urgency bars lose half their width to labels. | Compare regions, Work for each team | The label column shrinks on narrow screens. |
| U8 | The Ghost Manager panel appears three times. | Home, What to fix, Warnings | Removed from What to fix, which already has the warning callout. |
| U9 | Chart animations ignore "reduce motion". | Every recharts chart | Animations are off when the device asks for less motion. |
| U10 | On a phone, a card's buttons squeeze its title to one word per line. | What to fix → Most urgent first, and any card with buttons in its header | The buttons move under the title on narrow screens. |

## How it was checked

- **Tests:** 226 pass, including 3 new API tests for I1, I5, I6 and I9. The CSV test found that the first version of the I6 fix did nothing, because this pandas version does not store text columns as type `object`. That is fixed.
- **Build:** `tsc -b` is clean. `oxlint` shows only warnings that were already there. The main bundle grew by about 15 KB.
- **Browser:** every changed page was checked at 1440 px and 375 px, and Home in dark mode. Nothing scrolls sideways on a phone.
