# Lens: Circle to Search

A multimodal "search what you see" web app. Upload an image, crop the part you care about, and Lens works out what it is and returns a useful result: product listings with prices, an answer to a question or equation, a summary of text, or a description of a scene.

Inspired by Google's Circle to Search. Selection in this project is a rectangular crop box rather than a freehand circle.

![Scene description](docs/scene.png)

*Example: a scene is described, with a source tag, a confidence tag and an on-the-spot translation option.*

![Product search](docs/product.png)

*Example: a product photo is turned into shopping listings with a price range in INR.*

![Factual question](docs/factual.png)

*Example: a question or equation image is answered, with the source type and confidence shown.*

---

## How it works

```
Image (cropped in the browser)
        |
        v
Gemini vision: classify + extract   (structured JSON output)
        |
        +-- product ------------> SerpAPI Google Shopping (Tavily fallback)
        |                          -> Groq product summary, USD -> INR, price range
        |
        +-- factual_query ------> math?  SymPy solves it directly
        |                          otherwise two answers in parallel:
        |                            (A) Tavily web search + Groq
        |                            (B) plain Groq answer
        |                          compare -> agree / numbers conflict / LLM judge
        |
        +-- descriptive_text ---> Groq summary (Gemini fallback)
        |
        +-- general_image_description -> Groq description (Gemini fallback)
        |
        +-- unclear ------------> no result
        |
        v
Formatted output: summary, details, source type, confidence,
detected actions (emails, URLs, phone numbers), optional translation
```

### Answer validation for factual questions

For questions that are not plain math, the system does not trust a single model call. It gets two answers at the same time: one grounded in live web search results and one from the model alone. Then:

1. A fuzzy text similarity score (`rapidfuzz`, threshold 50) compares them.
2. If they are similar but their numbers do not overlap at all, the web-grounded answer is used and confidence is lowered.
3. If they differ a lot, an LLM judge picks one (Groq first, Gemini as fallback, web-grounded answer as the default if both fail).

Every result carries a **source type** (`calculation`, `web_search`, `llm_grounded`, `llm_only`) and a **confidence** level (`high`, `medium`, `low`) so the user can see how much to trust it.

### Reliability

Each branch has a fallback: SerpAPI falls back to Tavily, and Groq falls back to Gemini for summaries, formatting, translation and judging. If everything fails, the response says so instead of inventing an answer.

---

## Features

- Image classification into 5 categories with Gemini structured output
- Crop-to-select in the browser (Cropper.js), or use the whole image
- Product search with prices converted to INR and a price range
- Direct math and equation solving with SymPy
- Web-grounded answers with a parallel plain-LLM check and an LLM judge
- Detection of emails, URLs and phone numbers in extracted text
- Translation of any result into another language
- Free-text product search endpoint

---

## Tech stack

| Part | Tools |
|---|---|
| Backend | FastAPI, Uvicorn, Pillow, Pydantic |
| Vision and fallback LLM | Google Gemini (`gemini-3.6-flash`) |
| Fast LLM | Groq (`qwen/qwen3.8-27b`) |
| Web data | SerpAPI (Google Shopping), Tavily (search) |
| Math | SymPy |
| Comparison | rapidfuzz |
| Frontend | HTML, CSS, JavaScript, Cropper.js |

---

## Project structure

```
app.py               FastAPI routes
main.py              pipeline: classification, branches, validation, formatting
index.html           single-page frontend
test_validation.py   manual demo of the answer-validation logic
requirements.txt
.env.example
docs/                screenshots
```

---

## Getting started

### 1. Install

```bash
git clone https://github.com/varnikasharma155-cell/lens-circle-to-search.git
cd lens-circle-to-search
pip install -r requirements.txt
```

### 2. Add your API keys

Copy `.env.example` to `.env` and fill in your own keys. Never commit `.env`.

```
GEMINI_API_KEY=
GROQ_API_KEY=
SERPAPI_API_KEY=
TAVILY_API_KEY=
```

All four services have free or trial tiers, but each has its own usage limits.

### 3. Run the backend

```bash
uvicorn app:app --port 8000
```

### 4. Open the frontend

Open `index.html` in your browser. It talks to `http://127.0.0.1:8000`, so the backend must be running on port 8000.

Open `index.html` directly in your browser (double-click the file). The link printed by Uvicorn is only the API, so opening it will not show the app.

### API

| Endpoint | Body | Purpose |
|---|---|---|
| `POST /analyze-image` | multipart `file` | Full pipeline on an image |
| `POST /search-text` | `{"query": "..."}` | Product search from text |
| `POST /translate` | `{"text": "...", "target_language": "..."}` | Translate a result |

You can also run the pipeline from the command line with `python main.py` and a local image path.

### Validation demo

`test_validation.py` is a small script that prints how the validation logic behaves on three hand-written cases (agreement, a number conflict, and totally different answers). It is a demonstration, not an automated test suite.

---

## Limitations

- **Crop box, not a circle.** Selection is rectangular.
- **Quality depends on the models and search results.** Classification, extraction and answers can be wrong. The source and confidence tags are signals, not guarantees.
- **Validation is heuristic.** The number-conflict check only fires when two answers share no numbers at all, and the similarity score is a text measure, not a fact check.
- **Prices are assumed to be in USD** and converted to INR using a live exchange rate, with a fixed fallback rate if the lookup fails. Real listing currency and availability may differ.
- **Third-party APIs.** The app needs four API keys and is subject to their rate limits, costs and availability.
- **Local demo setup.** The frontend uses a hardcoded local API address, and CORS is open to all origins. Both should be changed before any public deployment.
- **No automated test suite or evaluation set yet.**

## Possible next steps

- Freehand or circle selection on the canvas
- Detect the listing currency instead of assuming USD
- Automated tests and a small evaluation set for each branch
- Configurable API address and restricted CORS for deployment
- Caching of repeated searches

---

## Author

**Varnika** · [LinkedIn](https://www.linkedin.com/in/varnika-sharma-029a1539b/) · [GitHub](https://github.com/varnikasharma155-cell)
