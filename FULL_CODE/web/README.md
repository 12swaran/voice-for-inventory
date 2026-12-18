# Zenvo website

Follow the [root setup instructions](../../README.md) to install Python dependencies and prepare the official data. The Python server serves a local React build. Only source files and the npm lockfile are shipped.

## Development

Use Node.js 22.22+ with npm. From the project root run

```bash
npm --prefix FULL_CODE/web ci
npm --prefix FULL_CODE/web run lint
npm --prefix FULL_CODE/web run build
python FULL_CODE/api/main.py
```

Open http://127.0.0.1:8600. For live reload, keep that server running and run `npm --prefix FULL_CODE/web run dev` in another terminal. Vite forwards API requests to the local Python server.

| Folder | What is in it |
| --- | --- |
| `src/pages/` | One file for each page in the sidebar, plus the first-run screen |
| `src/components/` | Shared pieces: the layout, message list, filters, charts and Ghost Manager panel |
| `src/components/ui/` | shadcn/ui components |
| `src/lib/` | Talking to the API (`api.ts`), the chosen week and region (`scope.ts`), spring motion (`motion.ts`) |
| `src/index.css` | Colours, fonts and motion. Change `--primary` to change the accent colour |

Every number and word on the pages comes from the JSON API under `/api` (`FULL_CODE/api/dashboard.py`, `FULL_CODE/api/workspace.py` and `FULL_CODE/api/team_mail.py`).

## Emailing the teams (EmailJS)

**Reports → Email the teams** sends each team its own problems with [EmailJS](https://www.emailjs.com/), straight from the browser.
The three EmailJS IDs live only in the private `FULL_CODE/.env` (`EMAILJS_PUBLIC_KEY`, `EMAILJS_SERVICE_ID`, `EMAILJS_TEMPLATE_ID`).
The page reads them from the Python server while it runs, so they are never built into `dist/` or pushed to GitHub.

Set up the email template once in the EmailJS dashboard (**Email Templates →** your template):

| Field | Set it to |
| --- | --- |
| To Email | `{{to_email}}` |
| Subject | `{{subject}}` |
| Content | `Hi {{to_name}},` then `{{{message_html}}}` on the next line (three braces, so the list shows as a table) |
| Attachments → Add attachment → Variable attachment | Parameter name `report`, file name `{{file_name}}`, content type PDF |

Each email also carries `summary` (one plain sentence) and `week_label` if you want them in the template.
The free EmailJS plan sends about 200 emails a month and only small messages; each team's email with its report is kept under 45 KB.
