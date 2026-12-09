from PIL import Image
import os , json, re , serpapi , requests
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field
from typing import Literal
from tavily import TavilyClient 
from groq import Groq
from concurrent.futures import ThreadPoolExecutor, as_completed
from rapidfuzz import fuzz
from sympy import Eq, solve, Symbol
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, convert_xor

transformations = standard_transformations + (implicit_multiplication_application, convert_xor)


load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
serpapi_api_key = os.getenv("SERPAPI_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")
groq_api_key = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=groq_api_key)


class ImageClassification(BaseModel):
    
    classification: Literal["product", "factual_query", "descriptive_text", "general_image_description", "unclear"] = Field(
        description=(
            "Classify the core intent of the image into exactly one of these five categories: "
            "'product' if the image shows an item/product, "
            "'factual_query' if the image contains a math calculation or a factual question with a definite, "
            "lookup-able answer (e.g., 'what is photosynthesis?', '2+2'), "
            "'descriptive_text' if the image contains general text, lists, or content that doesn't have a single "
            "definite answer (e.g., conversational questions, notes, paragraphs), "
            "'general_image_description' if the image is a scene, artwork, wallpaper, or visual content with no "
            "product, text, or question to extract — just describe what is visually in the image, "
            "'unclear' if the image doesn't clearly fit any of the above."
        )
    )
    
    extracted_content: str = Field(
        description=(
            "The relevant content extracted from the image, based on the classification. "
            "If 'product', extract the product name/brand. "
            "If 'factual_query': if the content is a pure mathematical expression or equation, extract ONLY the clean expression itself (e.g. '3^x+3^y+3^z=837'), excluding any surrounding words, labels, or 'find x=?' style text. If it is a conceptual/text-based question, extract the full question as written."
            "If 'descriptive_text', extract the full text found in the image. "
            "If 'general_image_description', provide a short visual description of what's in the image."
            "If 'unclear', leave this as an empty string."
        )
    )

class FormattedOutput(BaseModel):
    
    category: Literal["product", "factual_query", "descriptive_text", "general_image_description", "unclear"] = Field(
        description="The classification category this result belongs to."
    )
    
    summary: str = Field(
        description="A short, 1-2 sentence direct answer or summary that a user can read at a glance."
    )
    
    details: str = Field(
        description="A more detailed explanation, description, or context, expanded from the raw result."
    )
    
    confidence: Literal["high", "medium", "low"] = Field(
        description="How confident the system is in the accuracy of this result."
    )
#HELPER FUNCTIONS

def call_serp_api(extracted_content, total_pages=2):
    
    all_products = []
    
    for page in range(total_pages):
        start = page * 40
        
        results = serpapi.search(
            q=extracted_content,
            engine="google_shopping",
            api_key=serpapi_api_key,
            start=start
        )
        shopping_results = results.get("shopping_results", [])
        
        if not shopping_results:
            break 
        
        for item in shopping_results:
            product = {
                "title": item.get("title"),
                "price": item.get("price"),
                "source": item.get("source"),
                "rating": item.get("rating"),
                "link": item.get("product_link") or item.get("link"),
                "thumbnail": item.get("thumbnail"),
            }
            all_products.append(product)
    
    return all_products


def call_tavily_api(extracted_content):
      
    tavily_client = TavilyClient(api_key=tavily_api_key)
      
    response = tavily_client.search(
        query=extracted_content,
        limit=10
    )
      
    tavily_results = response.get("results", [])
      
    products = []
    for item in tavily_results:
        product = {
            "title": item.get("title"),
            "price": None,
            "source": item.get("source"),
            "rating": None,
            "link": item.get("url",),
            "thumbnail": None,
        }
        products.append(product)
        
    return products

def search_product_text(query):
    
    result, source = process_product_image(query)
    raw_json = build_raw_json("product", query, result, source)
    formatted_output = format_output(raw_json)
    
    return formatted_output

_cached_rate = {"value": 88, "fetched": False}

def get_usd_to_inr_rate():
    if _cached_rate["fetched"]:
        return _cached_rate["value"]
    
    try:
        response = requests.get("https://open.er-api.com/v6/latest/USD", timeout=5)
        data = response.json()
        rate = data["rates"]["INR"]
        _cached_rate["value"] = rate
        _cached_rate["fetched"] = True
        return rate
    except Exception as e:
        print(f"Exchange rate fetch failed: {e}, using fallback rate.")
        return _cached_rate["value"]


def convert_price_to_inr(price_str):
    if not price_str:
        return None
    try:
        cleaned = price_str.replace("$", "").replace(",", "").strip()
        usd_value = float(cleaned)
        rate = get_usd_to_inr_rate()
        inr_value = usd_value * rate
        return f"₹{inr_value:,.0f}"
    except (ValueError, AttributeError):
        return price_str
        return price_str
  
def _normalize_math(expression):
    expression = expression.replace("÷", "/").replace("×", "*").replace("−", "-")
    expression = re.sub(r"\\times|\\cdot", "*", expression)
    expression = expression.replace("\\div", "/")
    expression = re.sub(r"\\left|\\right", "", expression).replace("$", "")
    return expression.strip()


def try_calculate(expression):
    try:
        expression = _normalize_math(expression)
        
        if "=" in expression:
            left, right = expression.split("=", 1)
            symbols_found = sorted(set(re.findall(r'[a-zA-Z]', expression)))
            
            if symbols_found:
                syms = {s: Symbol(s) for s in symbols_found}
                eq = Eq(
                    parse_expr(left, local_dict=syms, transformations=transformations),
                    parse_expr(right, local_dict=syms, transformations=transformations)
                )
                solution = solve(eq)
                if len(symbols_found) == 1 and solution:
                    var = symbols_found[0]
                    values = ", ".join(str(s) for s in solution)
                    return f"{var} = {values}"
                return str(solution)
            else:
                left_val = parse_expr(left, transformations=transformations)
                right_val = parse_expr(right, transformations=transformations)
                return "True" if left_val == right_val else f"{left_val} (not {right_val})"
        else:
            result = parse_expr(expression, transformations=transformations)
            value = result.evalf()
            if abs(float(value) - round(float(value))) < 1e-9:
                return str(int(round(float(value))))
            return str(round(float(value), 4))
    
    except Exception as e:
        print(f"Sympy calculation failed: {e}")
        return None
      
ACTION_PATTERNS = {
    "email": re.compile(r'[\w\.-]+@[\w\.-]+\.\w+'),
    "url": re.compile(r'(?:https?://|www\.)[^\s]+'),
    "phone": re.compile(r'\+?\d[\d\-\s]{8,14}\d'),
}

def detect_actions(text):
    if not text:
        return []
    actions = []
    for action_type, pattern in ACTION_PATTERNS.items():
        for match in pattern.findall(text):
            actions.append({"type": action_type, "value": match.strip()})
    return actions


def get_price_range(products):
    prices = []
    for p in products:
        price_str = p.get("price")
        if not price_str:
            continue
        numeric = re.sub(r'[^\d.]', '', price_str)
        if numeric:
            try:
                prices.append(float(numeric))
            except ValueError:
                continue
    if not prices:
        return None
    return {
        "min": f"₹{min(prices):,.0f}",
        "max": f"₹{max(prices):,.0f}",
        "count": len(prices),
    }


def translate_text(text, target_language):
    prompt = (
        f"Translate the following text to {target_language}. "
        f"Respond with ONLY the translated text, nothing else.\n\nText: {text}"
    )
    try:
        groq_response = groq_client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[{"role": "user", "content": prompt}],
            reasoning_effort="none"
        )
        return groq_response.choices[0].message.content
    except Exception as e1:
        print(f"Groq translation failed: {e1}, trying Gemini...")
        try:
            response = client.models.generate_content(
                model="gemini-3.6-flash",
                contents=prompt
            )
            return response.text
        except Exception as e2:
            print(f"Gemini translation also failed: {e2}")
            return None
    
SIMILARITY_THRESHOLD = 50 

def judge_answers(extracted_content, grounded_answer, groq_answer):
    
    judge_prompt = f"""You are an impartial judge evaluating two answers to the same question.

Question: {extracted_content}

Answer A (search-grounded): {grounded_answer['details']}

Answer B (no search, plain LLM): {groq_answer['details']}

Evaluate both answers based on:
1. Factual accuracy (prefer the answer that seems more reliable/correct)
2. Clarity of explanation
3. If both seem equally good, prefer Answer A since it is backed by a live search.

Respond ONLY in this exact JSON format, nothing else:
{{"chosen": "A" or "B", "reasoning": "one short sentence explaining why"}}
"""

    try:
        groq_response = groq_client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[{"role": "user", "content": judge_prompt}],
            reasoning_effort="none"
        )
        
        judgment = json.loads(groq_response.choices[0].message.content)
        chosen = judgment.get("chosen")
        reasoning = judgment.get("reasoning")
        
        print(f"\nJudge decision (Groq): {chosen} — {reasoning}")
        
        if chosen == "A":
            return grounded_answer, "llm_grounded_judge"
        elif chosen == "B":
            return groq_answer, "llm_only_judge"
        else:
            print("Judge returned unexpected value, trying Gemini...")
            raise ValueError("Unexpected judge output")
    
    except Exception as e1:
        print(f"Groq judge failed: {e1}, trying Gemini...")
        
        try:
            response = client.models.generate_content(
                model="gemini-3.6-flash",
                contents=judge_prompt,
                config={'response_mime_type': 'application/json'}
            )
            
            judgment = json.loads(response.text)
            chosen = judgment.get("chosen")
            reasoning = judgment.get("reasoning")
            
            print(f"\nJudge decision (Gemini): {chosen} — {reasoning}")
            
            if chosen == "A":
                return grounded_answer, "llm_grounded_judge"
            elif chosen == "B":
                return groq_answer, "llm_only_judge"
            else:
                print("Judge returned unexpected value, defaulting to grounded answer.")
                return grounded_answer, "llm_grounded_judge"
        
        except Exception as e2:
            print(f"Gemini judge also failed: {e2}, defaulting to grounded answer.")
            return grounded_answer, "llm_grounded_judge"


def call_groq(extracted_content):
    prompt = f"Answer or explain the following clearly and concisely in 2-4 sentences.\n\nContent: {extracted_content}"
    
    groq_response = groq_client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort="none"
    )
    
    plain_text = groq_response.choices[0].message.content.strip()
    first_sentence = plain_text.split(". ")[0].strip()
    if not first_sentence.endswith((".", "!", "?")):
        first_sentence += "."
    return {"summary": first_sentence, "details": plain_text}


def extract_numbers(text):
    numbers = re.findall(r'\d+\.?\d*', text)
    return set(numbers)


def numbers_contradict(grounded_answer, groq_answer):
    grounded_numbers = extract_numbers(grounded_answer)
    groq_numbers = extract_numbers(groq_answer)
    
    if not grounded_numbers or not groq_numbers:
        return False
    
    if grounded_numbers.isdisjoint(groq_numbers):
        return True
    
    return False

def tavily_grounding_tool(extracted_content):
    
    tavily_client = TavilyClient(api_key=tavily_api_key)
    search_response = tavily_client.search(query=extracted_content, max_results=5, include_answer=False)
    search_results = search_response.get("results", [])
    
    if not search_results:
        raise Exception("No search results found from Tavily.")
    
    context = "\n\n".join([
        f"Source: {r.get('title', 'Unknown')}\n{r.get('content', '')}"
        for r in search_results
    ])
    
    prompt = f"""Based on the following web search results, answer this question clearly and concisely in 2-4 sentences.

Question: {extracted_content}

Search results:
{context}
"""
    
    groq_response = groq_client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort="none"
    )
    
    plain_text = groq_response.choices[0].message.content.strip()
    first_sentence = plain_text.split(". ")[0].strip()
    if not first_sentence.endswith((".", "!", "?")):
        first_sentence += "."
    return {"summary": first_sentence, "details": plain_text}
        

def get_validated_answer(extracted_content):
    
    grounded_answer = None
    groq_answer = None
    
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {
            executor.submit(tavily_grounding_tool, extracted_content): "grounded",
            executor.submit(call_groq, extracted_content): "groq"
        }
        
        for future in as_completed(futures):
            source = futures[future]
            try:
                result = future.result()
                if source == "grounded":
                    grounded_answer = result
                else:
                    groq_answer = result
            except Exception as e:
                print(f"{source} call failed: {e}")
    
    if grounded_answer is None and groq_answer is None:
        print("Both Tavily-grounding and Groq failed.")
        return None, "none"
    
    if grounded_answer is None:
        print("Only Groq succeeded, returning Groq answer.")
        return groq_answer, "llm_only"
    
    if groq_answer is None:
        print("Only Tavily-grounding succeeded, returning grounded answer.")
        return grounded_answer, "llm_grounded"
    
    similarity_score = fuzz.token_sort_ratio(grounded_answer["details"], groq_answer["details"])
    
    print(f"\nGrounded answer: {grounded_answer['details']}")
    print(f"Groq answer: {groq_answer['details']}")
    print(f"Similarity score: {similarity_score}")
    
    if similarity_score >= SIMILARITY_THRESHOLD:
        if numbers_contradict(grounded_answer["details"], groq_answer["details"]):
            print("High text similarity but numbers contradict — trusting grounded answer.")
            return grounded_answer, "llm_grounded_conflict"
        
        print("Answers agree, returning grounded answer.")
        return grounded_answer, "llm_grounded"
    else:
        print("Answers disagree significantly, invoking LLM-as-judge...")
        return judge_answers(extracted_content, grounded_answer, groq_answer)


def call_groq_for_formatting(raw_json):
    
    prompt = f"""You are formatting a raw result into a clean, structured output.

Raw data:
{json.dumps(raw_json, ensure_ascii=False)}

Based on this raw data, generate ONLY:
- summary: a short, 1-2 sentence direct answer or summary
- details: a more detailed explanation, description, or context

Respond ONLY in this exact JSON format, nothing else:
{{"summary": "...", "details": "..."}}
"""

    groq_response = groq_client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        reasoning_effort="none"
    )   
    
    return json.loads(groq_response.choices[0].message.content)

def call_groq_for_product_summary(product_name, products_list):
    
    sample_titles = [p.get("title", "") for p in products_list[:5]]
    
    prompt = f"""You are describing a product based on its name and a few sample listings found online.

Product searched: {product_name}

Sample listings found: {json.dumps(sample_titles, ensure_ascii=False)}

Generate a product description with these exact fields:
- quick_facts: a list of 3-4 short label-value pairs identifying the specific item (e.g. Brand & Model, Color, Design, Category). Keep values short (under 12 words each).
- summary: one short sentence naming what the product is
- details: a short paragraph covering general use, typical features, and who it's for — written as flowing text

Respond ONLY in this exact JSON format:
{{"quick_facts": [{{"label": "Brand & Model", "value": "..."}}, {{"label": "Color", "value": "..."}}], "summary": "...", "details": "..."}}
"""

    groq_response = groq_client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort="none"
    )
    
    return json.loads(groq_response.choices[0].message.content)

SOURCE_TYPE_MAP = {
    "calculation": "calculation",
    "web_search": "web_search",
    "llm_grounded": "llm_grounded",
    "llm_grounded_conflict": "llm_grounded",
    "llm_grounded_judge": "llm_grounded",
    "llm_only": "llm_only",
    "llm_only_judge": "llm_only",
    "none": "none",
}

CONFIDENCE_MAP = {
    "calculation": "high",
    "web_search": "high",
    "llm_grounded": "high",
    "llm_grounded_conflict": "medium",
    "llm_grounded_judge": "medium",
    "llm_only": "medium",
    "llm_only_judge": "medium",
    "none": "low",
}

def format_output(raw_json):
    
    classification = raw_json["classification"]
    
    if classification == "unclear" or raw_json["raw_result"] is None:
        return None
    
    try:
        if classification == "product":
            formatted = call_groq_for_product_summary(raw_json["extracted_content"], raw_json["raw_result"])
        elif classification in ("factual_query", "descriptive_text", "general_image_description"):
            formatted = dict(raw_json["raw_result"])
        else:
            formatted = call_groq_for_formatting(raw_json)
    
    except Exception as e1:
        print(f"Groq formatting failed: {e1}, trying Gemini...")
        
        try:
            prompt = f"""You are formatting a raw result into a clean, structured output.


Raw data:
{json.dumps(raw_json, ensure_ascii=False)}

Based on this raw data, generate ONLY a short summary and a more detailed explanation.
"""
            response = client.models.generate_content(
                model="gemini-3.6-flash",
                contents=prompt,
                config={
                    'response_mime_type': 'application/json',
                    'response_schema': FormattedOutput,
                },
            )
            formatted = json.loads(response.text)
        
        except Exception as e2:
            print(f"Gemini formatting also failed: {e2}, unable to format output.")
            return None
    
    detailed_source = raw_json["source"]
    
    formatted["category"] = classification
    formatted["source_type"] = SOURCE_TYPE_MAP.get(detailed_source, "none")
    formatted["confidence"] = CONFIDENCE_MAP.get(detailed_source, "low")
    
    if classification == "product":
        products_inr = []
        for p in raw_json["raw_result"]:
            p_copy = dict(p)
            p_copy["price"] = convert_price_to_inr(p.get("price"))
            products_inr.append(p_copy)
        formatted["products"] = products_inr      
        formatted["price_range"] = get_price_range(products_inr)

    if classification in ("descriptive_text", "general_image_description"):
        formatted["detected_actions"] = detect_actions(raw_json["extracted_content"])
        
    
    return formatted
    
def process_product_image(extracted_content):
    
    try:
        result = call_serp_api(extracted_content)
        return result, "web_search"
    
    except Exception as e1:
        print(f"Serpapi failed: {e1}, trying Tavily...")
        
        try:
            result = call_tavily_api(extracted_content)
            return result, "web_search"
        
        except Exception as e2:
            print(f"Tavily failed: {e2}, unable to process product image.")
            return None, "none"


def process_factual_query(extracted_content):
    
    calc_result = try_calculate(extracted_content)
    if calc_result is not None:
        return {
            "summary": f"The answer is {calc_result}.",
            "details": f"Calculated directly from the expression: {extracted_content} → {calc_result}"
        }, "calculation"
    
    result, source = get_validated_answer(extracted_content)
    return result, source
  
       
def process_descriptive_text(extracted_content):
    
    prompt = f"""Summarize or explain the following text.

Text: {extracted_content}

Respond ONLY in this exact JSON format, nothing else:
{{"summary": "a short, 1-2 sentence direct summary", "details": "a more detailed explanation"}}
"""
    
    try:
        groq_response = groq_client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[{"role": "user", "content": prompt}],
            reasoning_effort="none"
        )
        
        return json.loads(groq_response.choices[0].message.content), "llm_only"
    
    except Exception as e1:
        print(f"Groq failed: {e1}, trying Gemini...")
        
        try:
            response = client.models.generate_content(
                model="gemini-3.6-flash",
                contents=prompt,
                config={'response_mime_type': 'application/json'}
            )
            return json.loads(response.text), "llm_only"
        
        except Exception as e2:
            print(f"Gemini also failed: {e2}, unable to process descriptive text.")
            return None, "none"
    
def _text_to_summary_dict(text):
    text = (text or '').strip()
    first_sentence = text.split('. ')[0].strip()
    if first_sentence and not first_sentence.endswith(('.', '!', '?')):
        first_sentence += '.'
    return {'summary': first_sentence, 'details': text}


def process_general_image_description(extracted_content):
    
    prompt = f"""Summarize or explain the following text.

Text: {extracted_content}

Respond ONLY in this exact JSON format, nothing else:
{{"summary": "a short, 1-2 sentence direct summary", "details": "a more detailed explanation"}}
"""
    
    try:
        groq_response = groq_client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[
                {"role": "user", "content": f"Summarize or explain the following text: {extracted_content}"}
            ],
            reasoning_effort="none"
        )
        
        return _text_to_summary_dict(groq_response.choices[0].message.content), "llm_only"
    
    except Exception as e1:
        print(f"Groq failed: {e1}, trying Gemini...")
        
        try:
            response = client.models.generate_content(
                model="gemini-3.6-flash",
                contents=f"Provide a clear, concise summary of the following content in 2-3 sentences: {extracted_content}"
            )
            return _text_to_summary_dict(response.text), "llm_only"
        
        except Exception as e2:
            print(f"Gemini also failed: {e2}, unable to process general image description.")
            return None, "none"
        
SUPPORTED_FORMATS = ['JPEG', 'PNG', 'WEBP', 'JPG','AVIF']

def load_and_validate_image(image_path):
    try:
        img = Image.open(image_path)    
        img.verify()
        img = Image.open(image_path)
        
        if img.format not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported image format: {img.format}. supported: {SUPPORTED_FORMATS}")
        
        return img
    
    except FileNotFoundError:
        print("The system could not find the specified file path.")
        raise
    
    except ValueError as ve:
        print(f"Error: {ve}")
        raise
    
    except Exception as e:
        print(f"Error: The file is not a valid image or is corrupted. ({e}) ")
        raise
 
def image_manipulation(image_path):
    try:
        img = load_and_validate_image(image_path)
        
        max_size = (2000, 2000)
        img.thumbnail(max_size)
        print(f"Image resized to: {img.size}.")
        
        return img
    
    except Exception as e:
        print(f"Image could not be processed. {e}")
 
 
def branch_specific_processing(response):
    
    parsed_json = json.loads(response.text)
    classification = parsed_json["classification"]
    extracted_content = parsed_json["extracted_content"]
    
    if classification == "product":
        result, source = process_product_image(extracted_content)
    
    elif classification == "factual_query":
        result, source = process_factual_query(extracted_content)
    
    elif classification == "descriptive_text":
        result, source = process_descriptive_text(extracted_content)
    
    elif classification == "general_image_description":
        result, source = process_general_image_description(extracted_content)
    
    elif classification == "unclear":
        result, source = None, "none"
        print("Image classification was unclear.")
    
    else:
        print(f"Unexpected classification: {classification}.")
        result, source = None, "none"
    
    return result, source
 
def build_raw_json(classification, extracted_content, result, source):
    
    raw_json = {
        "classification": classification,
        "extracted_content": extracted_content,
        "raw_result": result,
        "source": source
    } 
    return raw_json

    
def process_image_pipeline(img):
    
    response = client.models.generate_content(
        model = "gemini-3.6-flash",
        contents=[img, "Analyze this image and extract the required information."],
        config = {
            'response_mime_type': 'application/json',
            'response_schema': ImageClassification,
        },
    )
    
    parsed_json = json.loads(response.text)
    classification = parsed_json["classification"]
    extracted_content = parsed_json["extracted_content"]
    
    result, source = branch_specific_processing(response)
    raw_json = build_raw_json(classification, extracted_content, result, source)
    formatted_output = format_output(raw_json)
    
    return formatted_output


def main():
    
    image_path = input("Enter the full to your image: ")
    img = image_manipulation(image_path)
    
    if not img:
        print("Image could not be processed.")
        return
    
    try:
        formatted_output = process_image_pipeline(img)
        
        print("\nFormatted Output:")
        print(json.dumps(formatted_output, indent=2, ensure_ascii=False))
    
    except Exception as e:
        print(f"API Error: {e}")


if __name__ == "__main__":
    main()