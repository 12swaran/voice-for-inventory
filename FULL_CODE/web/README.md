# Zenvo website

The dashboard is a React app (Vite, Tailwind CSS v4 and shadcn/ui on Base UI).
The finished build in `dist/` is committed, and the Python server (`FULL_CODE/api/main.py`) serves it,
so **running Zenvo needs only Python**:

```bash
.venv/bin/python FULL_CODE/api/main.py      # then open http://127.0.0.1:8600
```

## Changing the website

Node.js 20 or later is needed only to change the website.

```bash
cd FULL_CODE/web
npm install
npm run dev          # live-reloading copy at http://localhost:5173 (start the Python server too)
npm run build        # type-checks, then writes dist/ — commit dist/ afterwards
```

| Folder | What is in it |
| --- | --- |
| `src/pages/` | One file for each page in the sidebar, plus the first-run screen |
| `src/components/` | Shared pieces: the layout, message list, filters, charts and Ghost Manager panel |
| `src/components/ui/` | shadcn/ui components |
| `src/lib/` | Talking to the API (`api.ts`), the chosen week and region (`scope.tsx`), spring motion (`motion.ts`) |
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
