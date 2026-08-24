# The topics collected from NewsAPI and Google News.
#
# Each is sent to the APIs as a QUOTED phrase (see utils.text.as_search_phrase)
# and recorded on each row unquoted, so `query` stays a readable topic label.
#
# "GPU" was removed on 2026-08-19. Hand-labelling put it at 52% off topic:
# it matched correctly, but the word belongs to consumer gaming as much as to
# AI infrastructure, so it returned laptop deals, Newegg pricing and software
# release listings. Measured against the rest of the corpus it also added the
# least - 197 articles no other query reached, at a median topic density of
# 11.2 mentions per 1,000 words against a corpus median of 13.7. The relevant
# hardware coverage it did find arrives anyway through "AI Chip" and through
# the company names.
SEARCH_TERMS = [
    "Generative AI",
    "Large Language Model",
    "AI Infrastructure",
    "AI Chip",
    "Data Centre",
    "Cloud Computing"
]

COMPANIES = {
    "OpenAI": "GenAI Company",
    "Anthropic": "GenAI Company",
    "Google": "GenAI Company",
    "Meta": "GenAI Company",

    "Equinix": "AI Infrastructure Provider",
    "Digital Realty": "AI Infrastructure Provider",
    "Vertiv": "AI Infrastructure Provider",

    "NVIDIA": "AI Hardware Provider",
    "AMD": "AI Hardware Provider",
    "TSMC": "AI Hardware Provider",

    "Amazon Web Services": "Cloud Services Provider",
    "Microsoft Azure": "Cloud Services Provider",
    "Google Cloud": "Cloud Services Provider"
}

PRODUCTS = {
    "ChatGPT": "OpenAI",
    "Claude": "Anthropic",
    "Gemini": "Google",
    "Meta AI": "Meta"
}


# The words that mark an article as being ABOUT this project's subject.
#
# Used by preprocessing/topic_relevance.py, which counts how often they
# appear per 1,000 words. Hand-labelling 150 articles showed the measure
# separates cleanly: articles a person judged relevant carry a median of 14
# mentions per 1,000 words, off-topic ones carry 1.
#
# Deliberately generous rather than precise. Its job is to tell an article
# that mentions AI in passing from one that is about it, and the precision
# comes from the density threshold, not from a narrow word list. A short
# list would fail on the many genuine articles that never use the exact
# phrase we searched for.
#
# FROZEN as the list the 150 labels were measured against. Adding terms -
# the tracked company names are the obvious candidate - would change what
# the threshold means, so the two have to move together and the change has
# to be re-validated against labels. Do not extend this casually.
#
# Two entries are looser than they look and are kept on purpose:
#   "model"     catches "the model was trained on", and does bring in the
#               occasional fashion or climate model. The density threshold
#               absorbs it - one stray hit in 1,000 words is well under the
#               cut - and removing it would lose genuine ML coverage.
#   "cloud"     same trade, against weather.
# Both were present when the threshold was validated, so their cost is
# already inside the measured 85% figure rather than unaccounted for.
TOPIC_VOCABULARY = [
    r"ai",
    r"artificial intelligence",
    r"machine learning",
    r"llm",
    r"large language model",
    r"generative",
    r"genai",
    r"gpu",
    r"chip",
    r"semiconductor",
    r"data ?cent(?:re|er)",
    r"cloud",
    r"nvidia",
    r"openai",
    r"anthropic",
    r"inference",
    r"training",
    r"model",
]


# Names that appear in this corpus and collide with the sentiment lexicon,
# but that we do NOT track as companies in their own right.
#
# They exist purely so the masking step can neutralise them before scoring.
# "Riot" is the clearest case: VADER scores it -2.6 as a word about civil
# unrest, so all twelve headlines about Riot Platforms' $9.1bn Anthropic
# deal - including "surges 20%" and "Rockets 21%" - came out negative.
#
# Keeping these separate from COMPANIES is deliberate. Adding a name here
# changes only how text is scored; adding one to COMPANIES would change
# what the analysis is *about*, and that is an editorial decision.
MASK_ONLY_NAMES = [
    "Riot Platforms",
    "Riot",
    "Hugging Face",
    "Super Micro Computer",
    "Super Micro",
]


ALIASES = {
    # Amazon
    "AWS": "Amazon",
    "Amazon Web Services": "Amazon",

    # Google
    "Google CLoud": "Google",
    "Google Cloud Platform": "Google",
    "GCP": "Google",
    "Alphabet": "Google",

    # Meta
    "Facebook": "Meta",

    # Microsoft
    "MSFT": "Microsoft",
    "Microsoft Azure": "Microsoft",
    "Azure": "Microsoft",

    # TSCM
    "Taiwan Semiconductor": "TSCM",

    # NVIDIA
    "NVDA": "NVIDIA",

    # AMD
    "Advanced Micro Devices": "AMD"
}