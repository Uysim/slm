# Data sources and licenses

Verified from the dataset cards on 2026-11-28. Re-check before publishing.

| Task | Dataset | License | Size | Notes |
|---|---|---|---|---|
| receipt | `naver-clova-ix/cord-v1` | CC-BY-4.0 | 1,000 (800/100/100) | Mostly Indonesian retail receipts. Keys vary per receipt. Attribution required. |
| ingredients | `napsternxg/nyt_ingredients` | Apache-2.0 | 100K–1M phrases | Labels from a CRF trained on human-tagged data; label quality not reported. |
| job_posting | `HelixCipher/job-training-data` | CC BY 4.0 | 12,000 | Template-generated markdown, programmatic labels. Attribution required: creator HelixCipher, link github.com/HelixCipher/fine-tuning-an-local-llm-for-web-scraping, say if changes were made, cite CC BY 4.0. |
| product_listing | `av-generation/oa-mine-dataset` | **not stated** | 1,943 | Cannot redistribute derived data until the license is clarified. `json_answer` omits some values, so labels are incomplete. Candidate to replace: MAVE or WDC PAVE (license unchecked). |

Synthetic data (Task 3) is for training only and never used for evaluation.
