# Feature parity checklist

Everything the Streamlit site did, and where it is on the React website that replaced it (`FULL_CODE/web`, served by `FULL_CODE/api/main.py`). An item is ticked only when the named test passes. Tests are in `FULL_CODE/tests/`.

## Pages

| Done | Streamlit page and view | React page and view | Test |
|---|---|---|---|
| [x] | Overview | Home (`/`) | `test_web_api.py::test_home_tells_the_week_in_plain_words` |
| [x] | Action centre, Incidents | What to fix → Grouped by problem | `test_web_api.py::test_what_to_fix_groups_every_complaint_once` |
| [x] | Action centre, All complaints | What to fix → Every complaint | `test_web_api.py::test_messages_filter_page_and_download` |
| [x] | Action centre, Needs review | What to fix → Needs a person to check | `test_dashboard_extended.py::test_website_flows_and_persistence` |
| [x] | Emerging issues | Warnings → Warnings this week | `test_web_api.py::test_warnings_show_only_what_was_known_then` |
| [x] | Emerging issues, Store replay | Warnings → Replay a store over time | `test_replay.py`, `test_integration.py::test_dashboard_pages` |
| [x] | Explore, One store | Find a store → One store | `test_web_api.py::test_one_store` |
| [x] | Explore, Search feedback | Find a store → Search all messages | `test_judge_workflows.py::test_historical_feedback_can_be_found_filtered_and_reset` |
| [x] | Weekly reports, Brief | Reports → This week's report | `test_web_api.py::test_reports_and_downloads` |
| [x] | Weekly reports, Compare regions | Reports → Compare regions | `test_judge_workflows.py::test_regional_brief_and_linked_search_share_scope` |
| [x] | Ask | Ask Zenvo | `test_assistant.py::test_ask_page_answers_with_the_messages_behind_it` |
| [x] | Data workspace, Test a complaint | Try it → Test a complaint | `test_web_api.py::test_try_a_complaint_and_a_file` |
| [x] | Data workspace, Classify a file | Try it → Check a whole file | `test_web_api.py::test_try_a_complaint_and_a_file` |
| [x] | Data workspace, Switch dataset | Try it → Use different data | `test_end_to_end_fixes.py::test_fix1_website_local_dir_zip_isolation_and_reset` |
| [x] | Evaluation lab, Run the detector | For judges → Run the detector | `test_lab_and_explanations.py::test_lab_and_workspace_in_the_website` |
| [x] | Evaluation lab, Ghost Manager | For judges → Ghost Manager | `test_web_api.py::test_ghost_manager_practice_incident` |
| [x] | Evaluation lab, Test a complaint | For judges → Test a complaint | `test_web_api.py::test_try_a_complaint_and_a_file` |
| [x] | Evaluation lab, Scores and precision | For judges → Scores and precision | `test_dashboard_extended.py::test_responsibility_view_matches_the_evidence_files` |
| [x] | Evaluation lab, Run it yourself | For judges → Run it yourself | `test_web_api.py::test_judges_pages` |
| [x] | Evaluation lab, Method and records | For judges → Method and records | `test_responsive.py::test_evaluation_page_reflects_eight_factor_priority_formula` |

## Controls and data

| Done | Feature | Test |
|---|---|---|
| [x] | Week selector with the warning count for each week | `test_web_api.py::test_meta_lists_weeks_newest_first_with_their_warnings` |
| [x] | Region selector: every region, five regions, and online orders (no store) | `test_web_api.py::test_meta_lists_weeks_newest_first_with_their_warnings` |
| [x] | Note that records without a store belong to no region | `test_web_api.py::test_reports_and_downloads` (bars add up to all messages) |
| [x] | Filters: words, when, store, team, problem, urgency, clear action, where from, language, why it needs checking | `test_web_api.py::test_messages_filter_page_and_download` |
| [x] | Message list with CSV download | `test_web_api.py::test_messages_filter_page_and_download` |
| [x] | Problem list with CSV download | What to fix → Download (built in the browser from `/api/fix`) |
| [x] | Evidence for one message, with the reason for its urgency and escalation | `message_json` in `voice/dashboard_data.py`; `test_web_api.py::test_messages_filter_page_and_download` |
| [x] | Correction: problem, urgency, clear action, store, reason, reviewer; can be removed; never changes the submission | `test_web_api.py::test_corrections_are_checked_and_can_be_removed`, `test_dashboard_extended.py::test_website_flows_and_persistence` |
| [–] | Status and alert status forms | Removed in the earlier redesign (d9de986), before the React website |
| [x] | Warnings and history use only weeks up to the selected one | `test_web_api.py::test_warnings_show_only_what_was_known_then` |
| [x] | Week each warning was first noticed | Warnings card; `test_dashboard_extended.py::test_first_detected_week_and_severity_badges` |
| [x] | Detector arithmetic for one warning | `test_web_api.py::test_warnings_show_only_what_was_known_then` (`math`) |
| [x] | Alarms held back, with the reason | Warnings → "Problems that are still high but already had a warning" |
| [x] | Report preview; PDF and HTML downloads; appendix; every region as a ZIP | `test_dashboard_extended.py::test_chain_wide_scope_and_appendix_downloads`, `test_web_api.py::test_reports_and_downloads` |
| [x] | Store view: details, problems, trend against the region | `test_web_api.py::test_one_store` |
| [x] | Charts: urgency by team and by region, weekly trend, review reasons, languages | `test_web_api.py::test_reports_and_downloads`, `test_messages_filter_page_and_download` |
| [x] | Official score, out-of-fold score, precision statement, results by language | `test_dashboard_extended.py::test_responsibility_view_matches_the_evidence_files` |
| [x] | Priority formula, corrections and activity log | `test_responsive.py::test_evaluation_page_reflects_eight_factor_priority_formula` |
| [x] | Run the official detector for a week and download the flags | `test_lab_and_explanations.py::test_lab_and_workspace_in_the_website` |
| [x] | Test one complaint, and a CSV file of complaints | `test_web_api.py::test_try_a_complaint_and_a_file` |
| [x] | Different data: folder path, ZIP upload, name, check, preview, process with progress, open again, go back, build time | `test_end_to_end_fixes.py::test_fix1_website_local_dir_zip_isolation_and_reset` |
| [x] | First-run screen when the data has not been built | `test_lab_and_explanations.py::test_first_run_screen_without_artifacts` |
| [x] | Urgency order and plain words (Fix today, Fix within a day, Fix this week, Minor) | `test_web_api.py::test_corrections_are_checked_and_can_be_removed` |
| [x] | Ghost Manager looks into each warning and its report can be downloaded | `test_web_api.py::test_ghost_manager_looks_into_a_warning_offline` |
| [x] | Answers only to this computer | `test_responsive.py::test_site_answers_only_to_this_computer` |
| [x] | Light and dark mode, reduced motion, visible keyboard focus | `test_responsive.py::test_theme_motion_and_accessibility_rules` |
