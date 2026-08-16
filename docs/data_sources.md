# 1: Data Source Selection 🕵️

### NewsAPI
`+` Simple API<br>
`+` Structures JSON Responses<br>
`+` Wide range of news outlets<br>
`-` Limited to 100 Free requests per day<br>
`-` Free tier articles delayed by 24 hours<br>
&rarr; ***Selected for analysis***

### Google News RSS
`+` Free to access<br>
`+` Easy to automate<br>
`+` Articles from reputable news outlets<br>
`+` Frequent Updates<br>
`-` Google News RSS gives redirect links whose article IDs are opaque tokens<br>
`-` No full-text articles from some publishers<br>
`-` Limited metadata<br>
&rarr; ***Selected for analysis***

### GDELT
`+` Free to access<br>
`+` Large global news database<br>
`+` 15 minute updates<br>
`+` Good metadata<br>
`+` Google BigQuery access available<br>
`-` Focused on event metrics, not full-text articles<br>


### Reddit
`+` Great source for public opinion<br>
`+` Informal source<br>
`+` Great for analysing user sentiment<br>
`+` Large AI-focused communities available<br>
`-` Official API access very restrictive<br>
`-` Greater amount of noise and bias than traditional news<br>
<br>
<br>
# 2: Full-Text Collection 📄

## Data Source Limitations
Neither selected source provides usable article text:
- **NewsAPI** truncates 'content' to roughly 200 characters, ending in '… [+1464 chars]'.
- **Google News RSS** returns the headline wrapped in HTML link markup as the description.

### Scraping
`src/scraping/article_scraper.py` visits each article URL and extracts
the body text with **trafilatura**, which removes navigation, adverts, cookie
banners and comments. Requests are spaced one second apart.

This only works with **NewsAPI** links, as **Google News RSS** is unscrapeable.

### Google News RSS links cannot be scraped
Google News RSS does not publish the original article URL. Each `link` is a
redirect stub of the form `news.google.com/rss/articles/CBMi...`, where the
identifier is an opaque token rather than an encoded URL. Following the stub
from an EU IP address is intercepted by Google's consent page, and Google's
internal resolution endpoint rejects unsigned requests.

Working around a consent mechanism was judged out of scope. **Google News RSS is
therefore used for headline-level analysis only**, since its titles are clean and
complete. Its 586 rows are marked `unscrapeable` and excluded from full-text
analysis.

## Exclusion rules
Broad search terms such as `GPU`, `Data Centre` and `Cloud Computing` match
material that is not news coverage. Two filters are applied:

| Rule | Status assigned | Reason |
| --- | --- | --- |
| Blocked domains | `non_news_source` | Package registries (`pypi.org`), academic journals (`nature.com`, `journals.plos.org`), aggregator stubs (`biztoc.com`), mailing lists |
| Over 5,000 words | `too_long` | Research papers, live market blogs and podcast transcripts, not news articles |
| Under 50 words | `too_short` | Paywall teasers |

`pypi.org` alone accounted for 60 rows on the first scrape: Python package descriptions matching the
term "GPU". 

Academic sources were excluded on prasctical and methodological grounds. A peer-reviewed paper is not *public discussion* of the AI
industry, which is what the research question examines.

## Deduplication
`src/preprocessing/deduplicate.py` addresses two problems:

**Failed extractions.** Twenty-one rows shared character-identical body text
across *different* headlines. Identical text under six different headlines cannot
be six articles — the extractor had captured a publisher's headline sidebar
instead of the article. These are marked `boilerplate`. Genuine duplicates share
both text and headline, so requiring more than one distinct title separates the
two cases. Without this check, navigation menus would have entered the analysis
as article content.

**Repeated stories.** The same story arrives syndicated across outlets, published
at two URLs by one outlet, or collected by both collectors. Rows are grouped on a
normalised headline (publisher suffix removed, punctuation flattened) so that
`AI data-centre race` and `AI data centre race` match. Within each group the most
complete row is kept, longer text over shorter, earlier publication over later. 

On first scrape, 75 rows were flagged as duplicates.

## First collection outcome
From 1,634 unique articles collected:

| Status | Rows | Meaning | Percent of Collected Links|
| --- | --- | --- | --- |
| `ok` | 813 | Clean full text extracted | 49.8% |
| `unscrapeable` | 586 | Google News RSS redirect links | 35.9% |
| `non_news_source` | 161 | Blocked domain | 9.9% |
| `request_failed` | 23 | Blocked by publisher, timed out, or dead link | 1.4% |
| `boilerplate` | 21 | Extracted site furniture, not article text | 1.3% |
| `too_long` | 16 | Exceeds the news-article length bound | 1% |
| `too_short` | 10 | Paywall teaser | 0.6% |
| `extraction_failed` | 4 | Page could not be parsed | 0.1% |

Of 887 articles actually attempted, 813 yielded clean text — a **91.7% success
rate**. After removing 75 duplicates, **779 articles** are available for
full-text sentiment analysis, alongside 1,559 distinct headlines.
<br>
<br>

# 3: Known limitations 🚩
- **Paywall bias.** Subscription outlets (typically the *Financial Times*, *Wall Street Journal*) fail or return teasers, so the sample skews toward freely accessible publishers.
- **Headline-only coverage for Google News RSS**, which cannot be mixed directly with full-text sentiment scores; article text and headlines carry different sentiment characteristics and should be analysed separately.
- **English-language sources only**, per the NewsAPI `language` parameter.
- **Near-duplicate stories are not detected.** Deduplication matches on exact normalised headlines, so a rewritten headline over the same wire copy survives as a separate story.
- **Source bias.** News sources may present a biased sentiment, swayed by sponsorship or type of publication. Some outlets may choose to adopt a more impartial stance. These tendencies however highlight how News reports on the topic of AI and paint a picture worth investigating.
- **Sarcasm and Irony go undetected.** Sentiment analysis on use of irony or sarcasm may misinterpret the real sentiment of the article and author.