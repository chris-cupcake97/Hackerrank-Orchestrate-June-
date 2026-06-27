# Stubbed claim-review pipeline

The pipeline supports a fixed stub and cached Gemini multimodal strategies. It uses the Gemini REST API directly and does not require a model SDK.

Run from the repository root:

```powershell
python -B code/main.py
```

Choose a strategy explicitly:

```powershell
python code/main.py --strategy stub
python code/evaluation/main.py --strategy vision_basic
python code/evaluation/main.py --strategy vision_contextual
python code/evaluation/main.py --strategy vision_v5
```

`vision_v5` loads both prompt blocks from `prompts/vision_prompt_v5.md`. Its five labeled few-shot rows are excluded from v5 evaluation and from the frozen v4 comparison, so both scores use the same 15 held-out sample rows.

Real strategies read `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) from the environment. Set `GEMINI_MODEL` to override model selection; otherwise the client selects an available Gemini 3.1 Flash Lite model. Responses are cached under `code/.cache/`, which is excluded from Git.

The command reads the provided CSVs and images, then writes `output.csv` at the repository root using the official 14-column schema. OCR is optional and disabled by default; setting `ENABLE_OCR=true` attempts OCR only when both Pillow and pytesseract are installed.

All analyzer output, including cached model responses, passes through deterministic validation in `code/src/rules.py`.
