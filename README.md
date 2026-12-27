# Ghost Job Detector 👻

**Which job postings are never going to be filled?**

A "ghost job" is a listing that stays up with no real intent to hire: it pads a careers page, collects résumés for "the pipeline", or is a role that was quietly filled or frozen months ago. Job seekers spend hours on them. This project measures them.

It collects every open role from 62 company job boards **once a day**, tracks each posting over time, flags the ones that sit open for months or get taken down and relisted, and trains a model that tries to spot the same pattern **on the day a posting goes live**, with a plain-English reason for every score.

**[Open the interactive dashboard →](https://shreeyashar23-prog.github.io/ghost-job-detector/)**

![Dashboard screenshot](docs/screenshot.png)

---

## What I found (first snapshot, 19 Dec 2026)

14,555 open postings across 62 companies (Stripe, OpenAI, Anthropic, Airbnb, Databricks, Palantir, Ramp, Notion and more).

- **1 in 3 open postings has been up for 90+ days.** 17% have been up for over six months, and 8% for over a year. The oldest Palantir listing in the data was first published in 2009.
- **Companies differ a lot.** At Palantir 83% of open roles are 90+ days old (median age 540 days), and at Veeva it's 70%. At Dropbox it's 1%, and at SoFi and Checkr it's under 10%. Same market, very different boards.
- **Engineering roles go stale most often** (41% are 90+ days old), compared with 28% in marketing and ops.
- **Posting a pay range doesn't mean a role is real.** Postings with a salary range are *slightly more* likely to be stale (35% vs 31%). Pay transparency laws changed what gets written, not who is hiring.
- **Copy-pasting is a mild tell.** When a company has several postings open with the same title, 38% of them are stale, compared with 31% otherwise.
- **People rarely say it outright.** Only 32 of 14,555 postings openly say there's no specific role ("Future Opportunities", "join our talent community"). My first keyword list flagged over 700. Almost all of those were false alarms from company boilerplate like "Airbnb works with the broadest talent pool possible". Fixing that changed how the whole pipeline handles text (see [Boilerplate](#boilerplate-the-bug-that-shaped-the-design)).

## How it works

```
companies.yaml ─► collect ─► warehouse ─► lifecycle + reposts ─► features ─► weak labels ─► model + reasons ─► dashboard
 (62 boards)     (daily)    (Parquet)     (open/closed, relists)   (day-one)   (stale/relist)   (grouped CV)    (static HTML)
```

| Stage | What it does | Code |
|---|---|---|
| **Ingestion** | Pulls every board from the official public job-board APIs of **Greenhouse**, **Lever** and **Ashby**. It maps all three into one schema, strips HTML, and parses pay ranges from structured fields or free text. | `sources/` |
| **Warehouse** | Stores three Parquet tables: `postings` (one row per job ever seen), `sightings` (job × day, which is the time series) and `runs` (did each board fetch succeed). Descriptions are stored once per job, not once per day, so a daily commit stays small. Re-running a day replaces that day, so runs are idempotent. | `warehouse.py` |
| **Lifecycle** | Works out each posting's age, open/closed status and close date. A posting only counts as **closed** if its company's board was fetched *successfully* on a later day and the posting was missing, so a flaky API can never fake a hire. | `tracking.py` |
| **Repost detection** | Groups postings by fingerprint (company + normalized title + location), then clusters them by text similarity (Jaccard on 5-word shingles). If a job closes and a near-identical one reappears under a new ID, that's a **relist**. | `tracking.py` |
| **Features** | Only signals you could see on day one: text specificity (named tools, team or manager named, concrete first-90-day work), buzzword density, pay range and spread, seniority and job family, duplicate copies, posts per requisition, and the company's board size and habits. | `features.py` |
| **Labels** | Weak supervision (see below). | `labels.py` |
| **Model** | A TF-IDF + logistic regression on the posting's wording sets the score. It's linear, so every score splits exactly into words, and the top three are shown as reasons. LightGBM (explained with SHAP) and a logistic regression on all the features run on the same folds as challengers. Cross-validation is grouped by company. | `model.py` |
| **Dashboard** | A single self-contained HTML file with no server or CDN. It has filters, a company leaderboard, an age histogram, a SHAP chart for the LightGBM challenger, a family × level heatmap, the strongest words, and a posting explorer. Dark mode included. | `dashboard.py` |
| **Automation** | A GitHub Action runs `ghostjobs all` every day and commits the new snapshot, scores and dashboard. | `.github/workflows/collect.yml` |

### Labels: being honest about ground truth

Nobody publishes which jobs were fake, so there's no true label. I used **transparent, observable proxies** instead:

- **ghost = 1** if the posting has been open **90+ days**, *or* it was **relisted**, *or* its own text says there's **no specific opening**.
- **ghost = 0** if it was **taken down within 45 days**. That's what a normally filled role looks like. Real closures build up slowly, so postings under 45 days old that are still open stand in for the rest of this class. Each posting that closes fast replaces one stand-in (see [The day every job looked like a ghost](#the-day-every-job-looked-like-a-ghost)).
- Everything else stays **unlabelled**. Those postings get a score but are never graded.

The model **never sees a posting's age**. The label is built from age, so any age-derived feature would leak the answer. That forces the question that matters to a job seeker: *can you tell from the posting itself?*

### Results

From the 26 Dec 2026 snapshot; the [dashboard](https://shreeyashar23-prog.github.io/ghost-job-detector/) shows today's numbers. Cross-validation is grouped by company: every fold is scored on **companies the model never trained on**.

| Model | ROC AUC | PR AUC | Brier |
|---|---:|---:|---:|
| Chance (prior) | 0.500 | 0.473 | |
| Logistic regression: structured features + text score | 0.559 | 0.502 | 0.285 |
| **TF-IDF text model (sets the score)** | **0.636** | **0.614** | **0.235** |
| LightGBM: structured features + stacked text score | 0.606 | 0.573 | 0.252 |

The model is weak but better than chance, and it's most useful at the extremes. In the riskiest tenth of labelled postings, 74% are labelled ghost, compared with 19% in the safest tenth: a **4× spread**. In between, it barely separates them. A few honest takeaways:

- **The simplest model won.** LightGBM with pay, duplicates and board size used to set the score. I re-checked it on three different ways of splitting the companies, and wording alone beat it every time (ROC AUC 0.635 vs 0.610, 0.661 vs 0.654, 0.649 vs 0.626). The extra features mostly teach the trees each company's habits, which don't carry over to a new one. So the text model now sets the score, and the trees stay as a reported challenger.
- **The reasons are exact but small.** Each word shown is its real share of the score, but a score adds up hundreds of words. Read the reasons as the strongest hints, not the whole story.
- **Generalising across companies is the hard part.** A random split would let the model memorise each company's habits and inflate the scores. Grouping folds by company rules that out, which is why these numbers are modest.
- **The labels are noisy by design.** Some evergreen roles hire continuously (Palantir's Forward Deployed Engineer is open all the time and really does hire). A high score means *"looks like postings that sat unfilled"*, not proof of bad faith.

### Boilerplate: the bug that shaped the design

The first version flagged 700+ postings as "evergreen". Almost all were false positives from text every company repeats: EEO statements ("the broadest talent pool possible"), culture blurbs ("always looking for ways to improve") and benefits sections. The text model also learned company names ("veeva", "snowflake") instead of how ghost postings are written.

Three fixes, all now part of the pipeline:

1. **Boilerplate stripping.** Any line that appears on 25%+ of a company's postings is removed before text features are computed. "Share of text that is boilerplate" became a feature in its own right.
2. **Cross-company vocabulary.** The text model only keeps words used by 8+ different companies, and each company's own name is removed from its postings.
3. **Tight phrase patterns.** For example "join our talent community" and "consider you for future opportunities", instead of bare "talent pool".

The AUC dropped a little after these fixes. The model got more honest.

### The day every job looked like a ghost

The pipeline used to drop all the stand-ins as soon as the first real closure appeared. On 21 December the negative class collapsed from 6,655 postings to 34. By the 26th, 93% of the training labels were still "ghost" and the dashboard scored 93% of open jobs as high risk. Dropbox ranked as the worst company, even though only 1% of its postings were stale.

PR AUC looked great at 0.967, but chance was 0.928. That's why the chance row is in the table above. Closures now replace stand-ins one for one, and a test checks that a single closure can't tip the balance.

## Run it yourself

```bash
pip install -e ".[dev]"
ghostjobs collect -v     # fetch today's snapshot into data/warehouse (about 5 min, polite 1 s pacing)
ghostjobs analyze        # lifecycle, features, labels, model -> data/outputs
ghostjobs dashboard      # analyze + write docs/index.html
pytest -q                # parsers, idempotent ingest, failed-fetch safety, reposts, end-to-end
```

To track different companies, edit `companies.yaml`. Boards that don't exist are skipped.

## Data ethics

- Only **official, documented, unauthenticated job-board APIs** are used ([Greenhouse](https://developers.greenhouse.io/job-board.html), [Lever](https://github.com/lever/postings-api), [Ashby](https://developers.ashbyhq.com/docs/public-job-posting-api)). They exist so job listings can be shown elsewhere. There's no HTML scraping, no login, and no getting around rate limits.
- The collector identifies itself, waits 1 second between requests, retries politely and respects `Retry-After`.
- The data covers company job postings only. No personal data is collected.
- Scores describe **postings**, not intent. "Ghost index" is a statistical pattern, not an accusation.

## What's next

- **Survival analysis** (Kaplan-Meier, Cox) of time-to-close by company and role once a few weeks of history accumulate. The warehouse already records close dates.
- **Relist rates** per company. The detection is built and tested, but it needs history to fire.
- **Calibrated probabilities** with isotonic regression once the label set includes real closures.
- **A browser extension** that shows the score next to a posting.

## Project layout

```
src/ghostjobs/
  sources/        greenhouse.py, lever.py, ashby.py, salary.py, http.py
  warehouse.py    Parquet warehouse with idempotent daily ingest
  tracking.py     lifecycle (open/closed/age) and repost clustering
  features.py     day-one features + boilerplate stripping
  labels.py       weak labels
  model.py        text model and its reasons, challengers, grouped CV, SHAP
  pipeline.py     end-to-end analysis + company table
  dashboard.py    renders docs/index.html from dashboard_template.html
data/warehouse/   the time series (committed daily by the Action)
data/outputs/     scored postings, company ghost index, feature importance, metrics
docs/             the dashboard (GitHub Pages)
```

Built with Python, pandas, scikit-learn, LightGBM and SHAP. The dashboard is plain HTML/SVG/JS.
