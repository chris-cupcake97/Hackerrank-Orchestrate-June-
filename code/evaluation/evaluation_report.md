# Evaluation and Pre-final Audit Report

## Public portfolio note

This report is included as a sanitized engineering summary. The public repository intentionally omits the official dataset, images, generated predictions, model-response cache, final `output.csv`, and the private submission archive. Paths such as `dataset/claims.csv` and `output.csv` refer to the original local competition workspace or to files a user may provide locally with the same schema.

## Final strategy decision

`vision_basic v4` is frozen as the final generation strategy. No further prompt tuning will be performed before final generation.
The production entry point now defaults to `vision_basic`; other strategies remain selectable only for controlled comparisons.

## Final generation result

The frozen strategy was run on `dataset/claims.csv` and the validated result was written to repository-root `output.csv`.

| Item | Final result |
|---|---|
| Selected strategy | `vision_basic v4` |
| Model | `gemini-3.1-flash-lite` |
| Claims processed | 44 |
| Model calls / cache hits | 8 / 36 |
| Attempts / retries / failures | 8 / 0 / 0 |
| Runtime | 120.84 seconds |
| Fallback rows | none |
| Validation | PASS |
| Output path | repository-root `output.csv` |

The final output has 44 data rows and the exact official 14-column schema. Input columns, enums, required values, supporting image IDs, and verdict consistency rules all passed validation. Its SHA-256 is `3E92099AC1A96385D8F8B8E34E512D0B1BFBE4991460A0F5A69C354482ACDCFF`.

### Verified full-sample baseline (20 rows)

| Metric | vision_basic v4 |
|---|---:|
| Claim-status accuracy | 0.8000 |
| Evidence-standard accuracy | 0.9000 |
| Valid-image accuracy | 0.9000 |
| Issue-type accuracy | 0.5000 |
| Object-part accuracy | 0.8500 |
| Severity accuracy | 0.3000 |
| Risk-flags micro F1 | 0.6667 |
| Model failures | 0 |

Claim-status confusion summary:

- Supported: 12/12 correct
- Contradicted: 2/5 correct
- Not enough information: 2/3 correct

### Held-out v5 comparison

`vision_v5` used five real labeled rows as few-shot examples, so those rows were excluded from both sides of this comparison. The table below uses the same 15 held-out rows for `vision_basic v4` and `vision_v5`.

| Metric | vision_basic v4 | vision_v5 | Change |
|---|---:|---:|---:|
| Claim-status accuracy | 0.8000 | 0.7333 | -0.0667 |
| Evidence-standard accuracy | 0.8667 | 0.8667 | 0.0000 |
| Valid-image accuracy | 0.8667 | 0.8667 | 0.0000 |
| Issue-type accuracy | 0.4667 | 0.4000 | -0.0667 |
| Object-part accuracy | 0.8000 | 0.8000 | 0.0000 |
| Severity accuracy | 0.2667 | 0.3333 | +0.0667 |
| Risk-flags micro precision | 1.0000 | 0.5000 | -0.5000 |
| Risk-flags micro recall | 0.5000 | 0.3000 | -0.2000 |
| Risk-flags micro F1 | 0.6667 | 0.3750 | -0.2917 |

The small severity gain does not offset the regressions in claim status, issue type, and risk flags. `vision_basic v4` therefore remains the strongest measured strategy.

Known weaknesses are low contradicted recall, severity calibration, and issue-type classification. We are deliberately not tuning further: the labeled set contains only 20 rows, repeated changes against it would increasingly optimize for those exact examples rather than unseen final claims.

## Operational configuration

- Model: `gemini-3.1-flash-lite`
- Temperature: 0
- Request pattern: one sequential multimodal call per uncached claim
- Images: every image belonging to a claim is included in that claim's single request
- Full `vision_basic v4` verification: approximately 20 calls for 20 sample claims when run with a fresh cache
- `vision_v5` held-out comparison: 15 fresh calls because five few-shot rows were excluded
- Final input: 44 claims in `dataset/claims.csv`
- Actual final generation: 8 model calls and 36 valid cache reuses for 44 claims

The content-addressed cache key includes strategy, model, prompt version, full system prompt, claim context, response schema, and SHA-256 hashes of every image. A cached response is accepted only when it contains exactly the ten required prediction fields. Cache writes occur only after a successful API response has been parsed into the required object. Failures and conservative fallback outputs are recorded as diagnostics but are never cached as successful model results.

Calls are sequential and have a default minimum interval of 4.1 seconds. Transient errors, including HTTP 429, use up to five retries with exponential backoff from a two-second base plus jitter. A final API, transport, refusal, empty-response, or JSON/schema parsing failure returns a conservative `not_enough_information` result with `manual_review_required`.

## Guardrail audit

| Guardrail | Result | Enforcement |
|---|---|---|
| Enum coercion | PASS | `normalize_prediction` restricts claim status, issue type, object part, severity, risk flags, and booleans to allowed values/defaults. |
| Supported requires a real image ID | PASS | Unknown IDs are removed; supported is downgraded when no supplied ID remains. |
| Supported requires sufficient evidence | PASS | `evidence_standard_met=false` downgrades supported to NEI. |
| Supported cannot retain mismatch flags | PASS | Wrong object/part downgrades to NEI; damage-not-visible, claim-mismatch, or no visible issue downgrades to contradicted. |
| No issue means no severity | PASS | `issue_type=none` forces `severity=none`. |
| NEI has no supporting IDs | PASS | All NEI results now force `supporting_image_ids=none`. |
| Hallucinated image IDs | PASS | IDs are intersected with the filename stems actually supplied for that claim. |
| Object-scoped part vocabulary | PASS | Object part is checked against the vocabulary for car, laptop, or package; invalid values become `unknown`. |
| History is risk-only | PASS | History input is filtered to `user_history_risk` and `manual_review_required`, then merged only after the visual verdict is finalized. |
| History cannot change claim status | PASS | History-only flags are excluded from verdict-changing mismatch checks. |
| Text in images is not instruction | PASS | The frozen prompt declares image text to be pixel evidence/data and forbids following it as an instruction. |
| Injection-like image text | PASS | Optional OCR and the model may add `text_instruction_present`; known instruction phrases are detected locally when OCR is enabled. |
| Safe analyzer fallback | PASS | API/model/parse failures produce NEI, `manual_review_required`, unknown visual fields, no supporting ID, and insufficient evidence. |

Targeted assertions for these deterministic rules passed. The `vision_basic v4` prompt and model strategy were not modified during this audit.

## Secret and submission safety audit

- PASS: Source reads `GEMINI_API_KEY` or `GOOGLE_API_KEY` only from environment variables; no key is hardcoded.
- PASS: The final secret-pattern scan found zero key-shaped values in source, prompts, reports, cache, output, or the required external log.
- PASS: Evaluation reports and output CSV files contain no API keys.
- PASS: Successful cache records contain only strategy, model, prompt version, parsed result, and usage metadata. No request headers or API keys are persisted.
- PASS: `.env` and `.env.*` are ignored by Git.
- PASS: `code/.cache/`, `.venv/`, `venv/`, `env/`, bytecode, and `__pycache__/` are ignored and are explicit archive exclusions.
- PASS: `output.csv` is generated at the repository root, outside `code/`; it will not be added to `code.zip` unless the official instructions explicitly require that placement.
- PASS: Final `code.zip` contains only the explicit 12-file submission allowlist. Archive inspection found no caches, virtual environments, bytecode, secrets, datasets, generated predictions/errors, or root `output.csv`.

## Final output schema precheck

Final generation now writes to a temporary CSV, validates it, and only then atomically replaces root `output.csv`. The validator enforces:

- exactly 44 data rows for `dataset/claims.csv`
- exactly 14 columns in the official order
- no empty required field
- exact preservation and order of the four input fields
- allowed booleans and enums only
- object parts valid for the corresponding claim object
- canonical semicolon-separated risk flags and supporting image IDs, or standalone `none`
- supporting IDs drawn only from that claim's filename stems
- supported/evidence/mismatch/supporting-ID consistency
- `issue_type=none` with `severity=none`
- NEI with `supporting_image_ids=none`

The validator was re-run read-only against the final 44-row artifact without making model calls or regenerating predictions. All checks passed.

## Files changed in Step 6 (historical)

- `.gitignore`
- `code/evaluation/evaluation_report.md`
- `code/main.py`
- `code/src/rules.py`
- `code/src/validate.py` (new)

No submission archive was created during Step 6; final generation was completed later as recorded above.

## Final package

In the original private competition workspace, repository-root `code.zip` was created after final output validation and passed archive safety checks. The public portfolio repository does not include that submission archive, generated baselines, generated predictions, datasets, images, caches, or final output files.
