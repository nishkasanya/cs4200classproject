# Class Project: Stock Picker + Trade Planner

One desktop app (Python / Tkinter) that runs the whole pipeline end to end:

```
price history → features → neural network (expected return) → LLM reads headlines (sentiment)
→ rank → whole-share portfolio → Assignment 1 A* trade planner → LLM explains the plan
```

## Quick start

Requires Python 3.10+ with Tk (python.org installers include it; Linux: `sudo apt install python3-tk`).

```sh
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 main.py
```

1. Click **Download real data…**, keep the default 25 large-cap tickers (or enter your own, 6–60) and 5 years of history, then click **Download**. This pulls daily adjusted prices, volume and the latest Yahoo Finance headlines through `yfinance` (internet required) and saves `data/prices.csv` and `data/news.csv`. The next launch reloads them automatically.
2. Click **Run whole pipeline ▶**. With the LLM off, training takes about 20–60 seconds.

You can also load your own CSVs with **Load price history…** and **Load news…**:

```
prices:  date,symbol,close,volume
news:    date,symbol,headline
```

## API key and LLM modes

**No API key is needed.** This project does not call a hosted LLM provider (OpenAI, Anthropic, etc.), so there is no key to set, no account, and no network call to a model provider. The "LLM" is an open model that runs on your own machine through Hugging Face `transformers`: `microsoft/Phi-3-mini-4k-instruct` by default, with greedy decoding.

There are two modes, selected by the **Use LLM** checkbox in the GUI.

| | **LLM on** (local model) | **LLM off** (offline mode) |
|---|---|---|
| Needs | `pip install -r requirements-local.txt` and a one-time model download | nothing extra |
| Sentiment | model reads headlines, returns JSON `{score, reason}` | keyword lexicon, same shape |
| Explanation | model-written paragraph | template paragraph |
| Network use | only the first-run model download from Hugging Face | none (apart from the optional data download) |

### Running with the local LLM

```sh
pip install -r requirements-local.txt     # torch, transformers, accelerate
python3 main.py
```

Leave **Use LLM (local Phi-3 model)** checked and run. The first run downloads about 7 GB from Hugging Face; it is cached afterwards. The status line shows the model, precision and progress, and the Explanation tab's source reads `local` when the model actually produced the text.

- **Speed.** Only the shortlist (about 10 stocks) is scored, 4 prompts per batch, with at most 6 headlines per stock and replies capped at 60 tokens. Expect a few minutes on a CPU and seconds on a GPU. Results appear stage by stage, and **Stop** works between batches.
- **Memory.** Full-precision Phi-3-mini needs about 15 GB of RAM. On CPU with under 20 GB of RAM the app loads it in bfloat16 (about half) to avoid swapping. If it is still too slow, type a smaller model into the **MODEL** box, for example `Qwen/Qwen2.5-1.5B-Instruct` (about 3 GB). You can also set the `LOCAL_LLM_MODEL` environment variable.

### Running in offline mode (no model, no network)

Untick **Use LLM**. Sentiment comes from a keyword lexicon and the explanation from a template. Nothing is downloaded and no model is loaded. (Downloading market data is a separate, optional step; offline mode works on previously saved or user-supplied CSVs.)

The same fallback is used automatically, with the reason shown in the status line, if `torch` or the model can't be loaded. Any per-stock failure (bad JSON after one retry) also degrades to the keyword scorer for that stock, and the **source** column shows what actually produced each score.

### The rule: the LLM handles words, code handles numbers

- Sentiment prompts contain only headlines. No prices or dates are included and no arithmetic is requested.
- Headlines are limited to a window ending on the ranking date, never after it.
- The explanation prompt is assembled entirely from computed values and displayed verbatim next to the model's paragraph. After the response arrives, the app checks that every number in it also appears in the prompt and warns if not.

Small local models are less reliable than large ones at strict JSON and at sticking to the given numbers, which is why the retry, fallback and number check exist.

## Using the interface

| Control | Meaning |
|---|---|
| Validation starts / Test starts | Split dates (defaults are set from the loaded data at 60% / 80%) |
| Hidden layers | Comma-separated sizes, e.g. `32,16` (1–6 layers, 1–1024 units) |
| Learning rate, Epochs | Network training settings |
| Trees, Depth | Forest settings for the comparison table |
| Sentiment weight | 0 ignores news; higher values lean on sentiment |
| Stocks to pick | Number of stocks in the goal portfolio |
| Cash, Fee per trade | Money available and the fee charged on every trade |
| News window (days) | How far back headlines count |
| Current holdings (optional) | e.g. `ALFA:10, BRAV:5`; holdings not in the goal are sold |
| Goal tolerance % | The planner's own tolerance option; can help when a large goal hits the search limit |
| Use LLM | Toggles local-model mode vs. offline mode |

The results are shown in six tabs: **1** Data · Split · Normalize, **2** Network training (live loss curve), **3** Model comparison (test set), **4** Predictions · Sentiment · Ranking, **5** Goal portfolio · Trade plan, **6** Explanation (written text beside the raw prompt).

## Method

- **Features / label.** The six Assignment 2 features, built from past data only. Label = continuous 20-session forward return.
- **Split.** User-set validation and test start dates. A row belongs to a set only if its entire label window closes before the next boundary (`label_end < boundary`), which is the Assignment 2 embargo/purge applied at both boundaries. The Data tab displays each range.
- **Normalization.** Mean/std from the training set only. The Data tab shows the stats and proves train scales to mean 0 / std 1 while val and test do not.
- **Network.** scikit-learn `MLPRegressor` (Adam), trained one pass per epoch so train and validation loss are recorded live. Targets are standardized with training statistics; loss is MSE in those units (1.0 = no better than predicting the training mean). The best-validation epoch is kept.
- **Comparison (test set only).** Train-mean baseline, forest regressor, the Assignment 2 forest classifier (ranked by P(up), so no RMSE/MAE), and the network. Metrics: RMSE, MAE, direction accuracy, per-date Spearman rank correlation, and average realized return of the top-N picks. The app reports whichever model wins, including the baseline.
- **Shortlist + ranking.** The network predicts every stock (shown immediately). Only the best candidates by predicted return (2 × picks, at least 8) are sent to the language model. Among those, `final = z(predicted return) + weight × z(sentiment)`. Stocks outside the shortlist show "not scored" and are never picked.
- **Allocation + planning.** Equal-dollar whole shares at cent-rounded closes, leaving a fee reserve. The goal goes to the unchanged Assignment 1 A* planner (`trade_planner/`). If the planner reports `impossible` or `limit`, the reserve is increased and it retries up to 8 times; the final status is always displayed. Cash plus holdings value is the budget.
- Planner trades come in lots of 1/10/100 shares, so plans contain many small trades. That is the Assignment 1 rule, not a bug.

## What the real data can and cannot do

- **Prices** are split/dividend adjusted and rounded to cents (the Assignment 1 planner works in cents).
- **Headlines.** Yahoo serves only the most recent few dozen per stock, not years of history. News therefore feeds *today's* ranking only, which is exactly where the pipeline uses it, but **sentiment cannot be back-tested**. Only the price model is evaluated on the test set. Headlines published up to 4 days after the last close (weekends, after-hours) count as current.
- A stock with no headlines in the window gets sentiment 0 and "No recent headlines."
- Yahoo's unofficial API changes and rate-limits occasionally. A ticker that fails is skipped and listed in the status line; if everything fails, check your connection and retry later.
- Data is for education, not trading advice.

## Tests

```sh
python3 -m unittest discover -s tests -v
```

28 tests, run offline using a test-only synthetic fixture. They cover: past-only features, the purged three-way split, the continuous label, train-only normalization, JSON parsing (good, clamped, malformed), retry and fallback, the headline window, ranking weight, whole-share budget, planner round trip, the downloader against a fake `yfinance` (both news layouts, failed tickers), empty news, weekend headlines, an offline run, a mocked local-model run, graceful fallback when the local model is unavailable, and input validation. The Assignment 1 engine tests live with that project.

## Screenshots

Screenshots of a completed end-to-end run are in `screenshots/` (add them before submitting):

- `01_data_split_normalize.png` — data info, split ranges, normalization proof
- `02_training.png` — live train/validation loss
- `03_comparison.png` — baseline vs forest vs network
- `04_predictions_sentiment.png` — per-stock predictions, sentiment and reasons
- `05_portfolio_trades.png` — goal portfolio and trade sequence with total fee
- `06_explanation.png` — written explanation beside the raw prompt

## Honest limitations

- One chronological split is weak evidence. With real prices the signal is usually small and the forest often beats the network; the comparison tab reports whichever wins.
- The real-data download and the local model were not run live in the development environment (no access to Yahoo or Hugging Face). They are covered by tests with fakes and mocks. On a first live run, download data, check the status line, then check that the Explanation tab's source says `local`.
- Prices are historical closes: no slippage, no live orders.

## Layout

```
main.py, gui.py            Tk application
picker/data.py             loading and validation
picker/market.py           real data download (yfinance)
picker/features.py         features + forward return
picker/split.py            3-way split, normalizer
picker/nn.py               network + loss history
picker/evaluate.py         model comparison
picker/llm.py              local model calls, offline fallbacks, parsing, number check
picker/portfolio.py        ranking, allocation, planner loop, explanation facts
picker/pipeline.py         whole pipeline
trade_planner/             Assignment 1 planner
tests/                     tests + test-only synthetic fixture
data/                      created on first download (prices.csv, news.csv)
requirements.txt           core dependencies
requirements-local.txt     extra dependencies for the local LLM
```
