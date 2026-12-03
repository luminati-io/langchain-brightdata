# Recorded search replies

Real replies of Bright Data's SERP API, as `BrightDataSERP` requests them (`brd_json=1`). Each file is one reply body, served to the tests exactly as it is.

Scrubbed: every `request_id` is replaced with `<request id>` (it holds the customer id), and every embedded image (a string that starts with `data:`) is cut to its first 200 characters, keeping the `data:` prefix. Nothing else was changed, and no file holds an API key, a zone name or a customer id.

| File | Search | Recorded |
| - | - | - |
| `google-products.json` | Google, "lego star wars millennium falcon": `popular_products`, `ai_overview`, `images`, ads. 290,307 characters before the images were cut | 2026-12-03 |
| `google-web.json` | Google, a plain web search | 2026-12-03 |
| `google-page2.json` | Google, page 2 (`start=10`) | 2026-12-03 |
| `bing-web.json` | Bing, a plain web search | 2026-12-03 |
| `bing-page2.json` | Bing, page 2 (`first=`) | 2026-12-03 |
| `google-shop.json` | Google, `search_type="shop"`, "wireless mouse": 40 products, `next_page_start` 10. 633,641 characters before the images were cut | 2026-12-03 |
| `google-shop-page2.json` | The same search with `start=10`, sent 10 seconds later: 40 products, 3 of them also on page 1, and no `pagination`. 346,084 characters before the images were cut | 2026-12-03 |
| `google-isch.json` | Google, `search_type="isch"`, "golden retriever puppy": 50 images, `next_page_start` 10. 735,766 characters before the images were cut | 2026-12-03 |
| `google-isch-page2.json` | The same search with `start=10`, sent 10 seconds later: 100 images, none of them on page 1, and no `pagination`. 808,175 characters before the images were cut | 2026-12-03 |
| `google-web-jobs-box.json` | Google, `search_type="jobs"`, "software engineer jobs new york". Not a jobs page: Bright Data dropped the jobs parameter `ibp=htl;jobs` (its `input.original_url` has no `ibp`), so this is a web search page (`general.search_type` is `"text"`) with a box of 3 jobs in `jobs.items`. A live request on 2026-12-03 got the same kind of page | 2026-12-03 |
| `google-nws.json` | Google, `search_type="nws"`, "climate change", from a run of the search eval | 2026-12-02 |

The two shopping files and the two image files were recorded live together to check where `next_start` leads: products are compared by their `cid`, images by their `original_image`.
