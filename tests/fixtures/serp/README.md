# Recorded search replies

Real replies of Bright Data's SERP API, as `BrightDataSERP` requests them (`brd_json=1`). Each file is one reply body, served to the tests exactly as it is.

Scrubbed: every `request_id` is replaced with `<request id>`, and every embedded image (a string that starts with `data:`) is cut to its first 200 characters, keeping the `data:` prefix. Nothing else was changed, and no file holds an API key, a zone name or a customer id.

| File | Search | Recorded |
| - | - | - |
| `google-products.json` | Google, "lego star wars millennium falcon": `popular_products`, `ai_overview`, `images`, ads. 290,307 characters before the images were cut | 2026-12-03 |
| `google-web.json` | Google, a plain web search | 2026-12-03 |
| `google-page2.json` | Google, page 2 (`start=10`) | 2026-12-03 |
| `bing-web.json` | Bing, a plain web search | 2026-12-03 |
| `bing-page2.json` | Bing, page 2 (`first=`) | 2026-12-03 |
| `google-shop.json` | Google, `search_type="shop"`, "wireless mouse". 251,926 characters before the images were cut | 2026-12-03 |
| `google-isch.json` | Google, `search_type="isch"`, "golden retriever puppy". 861,038 characters before the images were cut | 2026-12-03 |
| `google-jobs.json` | Google, `search_type="jobs"`, "software engineer jobs new york" | 2026-12-03 |
| `google-nws.json` | Google, `search_type="nws"`, "climate change", from a run of the search eval | 2026-12-02 |
