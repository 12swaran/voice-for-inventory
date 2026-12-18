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

Every number and word on the pages comes from the JSON API under `/api` (`FULL_CODE/api/dashboard.py` and `FULL_CODE/api/workspace.py`).
