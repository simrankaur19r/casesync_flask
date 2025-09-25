# quick_gemini_test.py
from services.ai_service import AIService

svc = AIService()
print("Gemini model object:", svc.gemini_model)            # should not be None
prompt = "Summarize UK landlord obligations for urgent repairs in one sentence."
res = svc._get_gemini_analysis(prompt)
print("Gemini result keys:", res.keys())
print("Status:", res.get("status"))
print("Confidence:", res.get("confidence"))
print("Sample output:", (res.get("raw_response") or "")[:300])
