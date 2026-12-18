# Origin and third-party notices

## Inputs and implementation

The competition materials are from [ZENITH ’26, RT-05](https://www.zenith2k26.tech/problem-statements/?id=RT-05). The data is synthetic and distributed by the organizer. The organizer's evaluator is included unchanged for reproducibility. The training script fits the shipped model from the public labelled sample. The competition detector uses no downloaded model.

The dashboard uses a Vite React/TypeScript project structure and adapted shadcn/ui Base UI components. Spring motion in `FULL_CODE/web/src/lib/motion.ts` draws on the team-supplied d3motion-pro reference. Its distribution did not provide a separate license file. No skill package is redistributed. ChatGPT, OpenAI Codex and Claude Code supported development. See the [root README](../../README.md) for runtime AI providers, the optional messaging services and limitations.

## Dependencies

The Python [requirements](../requirements.txt) and npm [lockfile](../web/package-lock.json) specify versions. Third-party packages are installed separately under their upstream terms. Examples include

| Component | Upstream license |
|---|---|
| scikit-learn, pandas, SciPy, NumPy core, joblib, Uvicorn, pypdf | BSD 3-Clause, with additional notices in the respective distributions |
| FastAPI, Pydantic, RapidFuzz, pytest | MIT |
| Apache Arrow, Requests, Google Gen AI SDK, Anthropic SDK | Apache 2.0 |
| React, React Router, Base UI, Tailwind CSS, TanStack Query, Recharts, Vite and shadcn/ui | MIT |
| TypeScript, class-variance-authority | Apache 2.0 |
| Lucide React | ISC, including upstream icon notices |
| Plus Jakarta Sans | SIL Open Font License 1.1 |
| EmailJS browser client | BSD 3-Clause |

## shadcn/ui

```text
MIT License

Copyright (c) 2023 shadcn

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Vite

```text
# Vite core license
Vite is released under the MIT license:

MIT License

Copyright (c) 2019-present, VoidZero Inc. and Vite contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
