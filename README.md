### 🚧 *In Development* 🚧

# AI Market Intelligence Dashboard

**An automated pipeline that collects AI-related news, scores sentiment across the Generative AI ecosystem, and presents the results in an interactive dashboard and a written research report.**

## Why this project exists

Generative AI is discussed constantly and unevenly: attention concentrates on a handful of companies and products, while coverage, infrastructure investment and technical development move faster than any person can read. Businesses, investors, analysts and consumers face thousands of AI-related articles and announcements every week, and extracting meaning from that volume by hand is not realistic.

### Business problem 
Organisations and individuals struggle to keep up with, and make sense of, how public discussion reflects broader developments in the Generative AI ecosystem.

## Research questions

### *What does public sentiment reveal about the Generative AI ecosystem?*

**Supporting Questions:**
- Which companies receive the greatest share of public attention?
- Which ecosystem categories receive the most positive and negative sentiment?
- How does sentiment change over time?
- Which topics dominate AI-related discussion?
- Are there notable differences in discussion volume and sentiment between foundation model companies, infrastructure providers and semiconductor manufacturers?

## Objectives

| Business | Technical |
| --- | --- |
| 🔲 Measure public sentiment toward the AI ecosystem | ☑️ Build an automated data pipeline |
| 🔲 Identify discussion trends over time | ☑️ Apply NLP techniques to text |
| 🔲 Compare sentiment across ecosystem categories | ☑️ Store and clean structured datasets |
| 🔲 Surface patterns worth further investigation | 🔲 Create an interactive dashboard |
|  | 🔲 Produce a research report |

## Scope

| In Scope | Out Of Scope |
| --- | --- |
| AI news | stock price prediction |
| major AI companies | investment recommendations |
| data centre companies | real-time streaming |
| semiconductor companies | Twitter/X data |
| NLP sentiment analysis | LinkedIn data |
| dashboard | Reddit data |
| research report | custom LLM training |

### What is tracked

The catalogue is deliberately split into five categories so that sentiment can be compared across layers of the ecosystem rather than pooled into one number.

**1. GenAI companies**<br>
These build and operate the models underpinning much of today's GenAI ecosystem, and attract enough media attention to serve as a proxy for sentiment toward the industry as a whole.
- OpenAI
- Anthropic
- Google
- Meta



**2. GenAI models** <br>
Held separately from their parent companies so that perception of a product can be distinguished from perception of the company. This matters for events that touch one but not the other: launches, controversies, and ordinary customer feedback.
-  ChatGPT
- Claude
- Gemini
- Meta AI



**3. AI infrastructure providers**<br>
The data centres and data centre infrastructure that rising AI workloads depend on. Indirect beneficiaries of AI adoption, and a window onto sentiment about the wider supply chain.
- Equinix
- Digital Realty
- Vertiv



**4. AI hardware providers**<br>
Manufacturers and enablers of the hardware needed to train and deploy modern models, in a period of dramatic demand growth for GPUs and semiconductor fabrication.
- NVIDIA
- AMD
- TSMC



**5. Cloud services providers** <br>
The scalable compute that makes training, deployment and hosting possible.
- Amazon Web Services
- Microsoft Azure
- Google Cloud



## Data sources
*ref. `docs/data_sources.md`*
Four sources were evaluated, two selected.

**NewsAPI *(selected)***<br>
 Simple API, structured JSON responses, wide range of outlets. Limited to 100 free requests per day, and free-tier articles are delayed by 24 hours.

**Google News RSS *(selected)*** <br>
Free, easy to automate, reputable outlets, frequent updates. But it returns redirect links whose article IDs are opaque tokens, offers no full text from some publishers, and carries limited metadata.

**GDELT** <br>
Free, large global database, 15-minute updates, good metadata, BigQuery access — but focused on event metrics rather than full-text articles.

**Reddit** <br>
An excellent source of informal public opinion with large AI-focused communities, but official API access is very restrictive and the noise and bias levels exceed those of traditional news.

### Full-text collection

Neither selected source provides usable article text on its own. NewsAPI truncates its content field to roughly 200 characters, Google News RSS returns the headline wrapped in HTML link markup as its description.

`src/scraping/article_scraper.py` therefore visits each article URL and extracts body text with trafilatura, which strips navigation, adverts, cookie banners and comments. Requests are spaced one second apart.

This however only works for NewsAPI links, as in Google News RSS each link is a redirect stub of the form news.google.com/rss/articles/CBMi..., where the identifier is an opaque token rather than an encoded URL. Instead of working around thr consent mechanism, Google News RSS is used for headline-level analysis only. The titles are clean and complete, and its rows are marked unscrapeable and excluded from full-text analysis.

*see `docs/pipeline.md` for more information about the pipeline structure*