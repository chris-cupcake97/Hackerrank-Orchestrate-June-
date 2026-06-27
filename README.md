# Multimodal Damage-Claim Evidence Reviewer

This repository contains a sanitized portfolio version of a multimodal claim-review system built for HackerRank Orchestrate June Edition. My overall submission ranked 19th out of 1,773 participants worldwide.
The system reviews a short claim conversation, submitted images, user-history context, and evidence requirements. It then produces a structured CSV verdict for each claim: whether the image evidence supports the claim, contradicts it, or does not provide enough information.

## What is included

- A runnable Python pipeline under `code/`
- Modular source files under `code/src/`
- Deterministic rule and schema validation
- A sample-set evaluation harness under `code/evaluation/`
- A Gemini multimodal analyzer strategy with caching, retries, and safe fallback behavior
- Prompt/config file support under `prompts/`
- A final evaluation and design summary at `code/evaluation/evaluation_report.md`

## What is intentionally not included

This public version does **not** include competition-owned or sensitive artifacts:

- no official dataset CSVs
- no claim images
- no generated final `output.csv`
- no model-response cache
- no API keys or `.env` files
- no generated prediction/error CSVs
- no submission zip
- no private chat transcript

That keeps the repository useful as a portfolio/code-review artifact without redistributing private challenge material.

## Architecture

```text
code/main.py
  -> loads claims and metadata
  -> resolves image paths and image IDs
  -> runs local prechecks
  -> calls selected analyzer strategy
  -> normalizes through deterministic rules
  -> validates the final 14-column CSV
  -> atomically writes output.csv

code/src/load.py        CSV loading, joins, image-path parsing
code/src/prechecks.py   image existence/readability checks and optional OCR signals
code/src/analyze.py     stub + Gemini multimodal strategies, cache, retries, fallback
code/src/rules.py       enum coercion and verdict consistency rules
code/src/validate.py    final output schema and safety validation
code/evaluation/main.py sample evaluation metrics and error reporting
```

## Strategy summary

The final selected strategy was `vision_basic`, backed by Gemini Flash Lite at temperature `0`.

Important design choices:

- one multimodal model call per claim, with all claim images sent together
- images are treated as the primary source of truth
- user conversation scopes what to check, but does not prove damage
- user history can only add risk flags, never override the visual verdict
- model output is never trusted directly; it is normalized by `rules.py`
- API/model/JSON failures safely fall back to `not_enough_information` with `manual_review_required`
- repeated runs use a content-addressed cache keyed by strategy, model, prompt version, claim context, and image hashes

## Expected data layout

To run this on your own compatible data, place files like this:

```text
dataset/
  claims.csv
  sample_claims.csv
  user_history.csv
  evidence_requirements.csv
  images/
    ...
```

The pipeline expects each claim row to contain:

```text
user_id,image_paths,user_claim,claim_object
```

`image_paths` should be semicolon-separated repository-relative paths. Image IDs are filename stems, for example `img_1.jpg` becomes `img_1`.

## Running

From the repository root:

```powershell
python code/main.py --strategy stub
```

For the real vision strategy, set an API key first:

```powershell
$env:GEMINI_API_KEY="your_key_here"
python code/main.py --strategy vision_basic
```

Evaluation, if a labeled `dataset/sample_claims.csv` is available:

```powershell
python code/evaluation/main.py --strategy vision_basic
```

## Output schema

The generated `output.csv` uses exactly these 14 columns:

```text
user_id,
image_paths,
user_claim,
claim_object,
evidence_standard_met,
evidence_standard_met_reason,
risk_flags,
issue_type,
object_part,
claim_status,
claim_status_justification,
supporting_image_ids,
valid_image,
severity
```

## Notes for reviewers

This is a portfolio-safe snapshot. It is meant to show the engineering approach: pipeline design, multimodal prompting, caching, validation, failure handling, and evaluation discipline. The hidden competition data and final predictions are deliberately omitted.
