from fastapi import FastAPI
from pydantic import BaseModel
import datetime

from ai_engine import scan_with_ai
from regex_engine import scan_with_regex
from logger import save_log   # ✅ import once at top

app = FastAPI()


# ---------------- INPUT MODEL ----------------
class TextRequest(BaseModel):
    text: str


# ---------------- MAIN API ----------------
@app.post("/scan")
def scan_pii(data: TextRequest):

    text = data.text

    
    regex_results = scan_with_regex(text)

    
    ai_results = scan_with_ai(text)

    
    log = {
        "timestamp": str(datetime.datetime.now()),
        "input_text": text,
        "regex_results": regex_results,
        "ner_results": ai_results
    }

    
    save_log(log)

    
    return {
        "regex_results": regex_results,
        "ai_results": ai_results
    }