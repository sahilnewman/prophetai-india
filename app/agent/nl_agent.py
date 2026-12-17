import json
import re
from app.core.config import settings, SUPPORTED_CITIES

def _fallback_parse(question: str) -> dict:
    q = question.lower()
    city = next((c for c in SUPPORTED_CITIES if c.lower() in q), None)
    bhk_match = re.search(r"(\d+)\s*bhk", q)
    year_match = re.search(r"\b(20\d{2})\b", q)
    area_match = re.search(r"(\d{3,5})\s*(?:sq\.?\s*ft|sqft|square feet)", q)
    if not city or not bhk_match or not year_match:
        raise ValueError("Please specify a supported city, BHK count and target year (e.g. 2 BHK in Hyderabad in 2029).")
    return {
        "city": city, "bhk": int(bhk_match.group(1)),
        "target_year": int(year_match.group(1)),
        "area_sqft": float(area_match.group(1)) if area_match else 1000.0,
        "property_type": "apartment", "model": "ensemble"
    }

def parse_question(question: str) -> dict:
    if settings.enable_llm:
        try:
            from langchain_ollama import ChatOllama
            from langchain_core.messages import SystemMessage, HumanMessage
            llm = ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url,
                             temperature=0, format="json")
            prompt = (
                "Extract a real estate forecast request. Return ONLY JSON with keys "
                "city, bhk, target_year, area_sqft, property_type, model. "
                "Use property_type apartment unless explicit villa or independent house. "
                "Use model ensemble. Do not estimate prices. Supported cities: "
                + ", ".join(SUPPORTED_CITIES)
            )
            result = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=question)])
            data = json.loads(result.content)
            # Validate extracted values with the deterministic parser as a guardrail.
            if data.get("city") not in SUPPORTED_CITIES:
                raise ValueError("LLM returned unsupported city")
            if not all(k in data for k in ("bhk", "target_year")):
                raise ValueError("Missing required fields")
            data.setdefault("area_sqft", 1000)
            data.setdefault("property_type", "apartment")
            data.setdefault("model", "ensemble")
            return data
        except Exception:
            pass
    return _fallback_parse(question)
