"""
ai_engine.py  —  NER-based PII detection engine
=================================================
Uses spaCy en_core_web_md for named-entity recognition.
No external config files, no YAML — all rules live here.

Entities extracted
------------------
  PERSON         Full name (strict: Title-case Firstname Lastname)
  LOCATION       City, state, country (GPE + LOC), merged combos
  ORGANIZATION   Company / institution (spaCy ORG + regex org patterns)
  ADDRESS        Street-level addresses with Indian city/state/PIN
  JOB TITLE      Profession / designation inferred from context
  NATIONALITY    Nationality / ethnicity / religion (sensitive category)
  RELATIONSHIP   Co-occurrence pairs: "Name works at Org", "Name in City"

New over v1
-----------
  * NERHit dataclass  — mirrors ScanHit for unified display in app.py
  * Confidence scoring per entity type
  * scan_with_ai_metadata() → list[NERHit]  (used for context snippets)
  * mask_ner_text()  → applies NER-found masking inline to raw text
  * Expanded ignore-list covering Indian tech/domain terms
  * Nationality / religion / ethnicity as DPDPA sensitive-category PII
  * Job title extraction from dependency parse + title-word heuristics
  * Relationship graph: which names appear with which orgs/locations
  * Deduplication: sub-string entities collapsed to longest form
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import spacy



_nlp: spacy.language.Language | None = None

def _get_nlp() -> spacy.language.Language:
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_md")
    return _nlp



# Terms spaCy mis-tags as PERSON / ORG but are actually tech or domain words
_IGNORE: set[str] = {
    # Tech stack
    "Python", "Java", "JavaScript", "TypeScript", "Golang", "Rust",
    "React", "Angular", "Vue", "Django", "Flask", "FastAPI", "Spring",
    "Kubernetes", "Docker", "Terraform", "Ansible", "Jenkins",
    "AWS", "GCP", "Azure", "Linux", "Unix", "Windows", "Ubuntu",
    "Git", "GitHub", "GitLab", "Bitbucket", "Jira", "Confluence",
    "Machine Learning", "Deep Learning", "NLP", "AI", "ML", "LLM",
    "TensorFlow", "PyTorch", "Keras", "Scikit", "Pandas", "NumPy",

    # Generic role words that are not names
    "Software", "Engineer", "Developer", "Manager", "Director",
    "Analyst", "Consultant", "Architect", "Lead", "Head", "Chief",
    "Data", "Cloud", "Security", "Network", "System", "Backend",
    "Frontend", "Fullstack", "DevOps", "SRE", "QA", "Testing",

    # Indian corporate / educational suffixes that spaCy tags as PERSON
    "Pvt", "Ltd", "Inc", "Corp", "LLP",

    # Months / calendar — sometimes tagged as PERSON
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",

    # Common English words tagged as ORG
    "Internet", "Report", "Project", "Summary", "Document",
    "Email", "Phone", "Address", "Number", "Name",
}

# Job-title keywords used for extraction heuristic
_JOB_TITLE_WORDS: set[str] = {
    "engineer", "developer", "manager", "director", "analyst", "consultant",
    "architect", "lead", "head", "chief", "officer", "president", "vice",
    "associate", "senior", "junior", "principal", "staff", "intern",
    "executive", "specialist", "coordinator", "administrator", "supervisor",
    "technician", "scientist", "researcher", "professor", "doctor",
}

# Nationality / religion / ethnicity — DPDPA sensitive personal data
_NATIONALITY_WORDS: set[str] = {
    # Nationalities
    "indian", "american", "british", "chinese", "japanese", "german",
    "french", "australian", "canadian", "pakistani", "bangladeshi",
    "nepali", "sri lankan", "singaporean", "malaysian", "indonesian",
    # Religions
    "hindu", "muslim", "christian", "sikh", "jain", "buddhist",
    "parsi", "zoroastrian", "jewish", "catholic", "protestant",
    # Castes / communities (sensitive under DPDPA)
    "brahmin", "kshatriya", "vaishya", "shudra", "dalit", "obc",
    "sc", "st", "general category", "forward caste",
    # Ethnicity descriptors
    "dravidian", "aryan", "marathi", "gujarati", "punjabi", "tamil",
    "telugu", "kannada", "malayali", "bengali", "odia", "assamese",
}

# Regex patterns for org and address (supplement spaCy)
_ORG_PATTERN = re.compile(
    r'\b[A-Z][A-Za-z]+(?:\s[A-Z][A-Za-z]+)*\s'
    r'(?:Pvt\.?\s?Ltd\.?|Ltd\.?|Limited|Bank|Technologies|Tech|'
    r'Solutions|Services|Systems|Institute|University|Academy|'
    r'College|School|Hospital|Clinic|Foundation|Trust|Group|'
    r'Enterprises|Industries|Holdings|Consultancy|Analytics|Labs?)\b'
)

_ADDRESS_PATTERN = re.compile(
    r'\b\d{1,4}[A-Za-z]?,?\s[A-Za-z0-9\s\.\-]+,\s'
    r'(?:Mumbai|Delhi|Bangalore|Bengaluru|Pune|Chennai|Hyderabad|'
    r'Kolkata|Ahmedabad|Surat|Jaipur|Lucknow|Kanpur|Nagpur|Patna|'
    r'Indore|Bhopal|Visakhapatnam|Vadodara|Coimbatore|Thane|Noida|'
    r'Gurugram|Gurgaon|Chandigarh),\s'
    r'(?:Maharashtra|Karnataka|Delhi|Tamil Nadu|Telangana|West Bengal|'
    r'Gujarat|Rajasthan|Uttar Pradesh|Madhya Pradesh|Bihar|Punjab|'
    r'Haryana|Andhra Pradesh|Kerala|Odisha),\s\d{6}\b'
)

# Relationship trigger phrases
_REL_PATTERNS: list[tuple[str, str]] = [
    (r'(?P<name>[A-Z][a-z]+ [A-Z][a-z]+)\s+(?:works?|worked|working)\s+(?:at|for|with)\s+(?P<org>[A-Z][A-Za-z\s&]+)', "works at"),
    (r'(?P<name>[A-Z][a-z]+ [A-Z][a-z]+)\s+(?:is|was|serves?|served)\s+(?:as\s+)?(?P<title>[A-Z][a-z]+(?: [A-Za-z]+)?)\s+(?:at|of|in)\s+(?P<org>[A-Z][A-Za-z\s&]+)', "role at"),
    (r'(?P<name>[A-Z][a-z]+ [A-Z][a-z]+)\s+(?:lives?|lived|residing|resides?|stays?)\s+(?:at|in)\s+(?P<loc>[A-Z][A-Za-z\s,]+)', "lives in"),
    (r'(?P<name>[A-Z][a-z]+ [A-Z][a-z]+)\s+(?:from|of)\s+(?P<loc>[A-Z][A-Za-z\s]+)', "from"),
]



@dataclass
class NERHit:
    pii_type:   str          # "Person Name", "Organization", etc.
    raw_value:  str          # original text
    masked:     str          # redacted form
    confidence: str          # HIGH / MEDIUM / LOW
    start:      int          # char offset (–1 if from regex supplement)
    end:        int
    context:    str = ""     # ±40 char window around the match

    def to_dict(self) -> dict:
        return {
            "pii_type":   self.pii_type,
            "raw_value":  self.raw_value,
            "masked":     self.masked,
            "confidence": self.confidence,
            "start":      self.start,
            "end":        self.end,
            "context":    self.context,
        }



#  MASKING HELPERS
def _mask_ner_value(pii_type: str, value: str) -> str:
    """Return masked form of an NER-detected value."""
    if pii_type == "Person Name":
        parts = value.split()
        if len(parts) >= 2:
            return parts[0][0] + "****" + " " + parts[-1][0] + "****"
        return value[0] + "****"

    if pii_type == "Organization":
        words = value.split()
        return words[0][:2] + "****" if words else "****"

    if pii_type == "Address":
        return "[ADDRESS REDACTED]"

    if pii_type == "Location":
        return value[:2] + "***"

    if pii_type == "Job Title":
        return "[TITLE REDACTED]"

    if pii_type == "Nationality / Ethnicity / Religion":
        return "[SENSITIVE REDACTED]"

    if pii_type == "Relationship":
        return "[RELATIONSHIP REDACTED]"

    return "[NER REDACTED]"


def _make_context(text: str, start: int, end: int, window: int = 40) -> str:
    s = max(0, start - window)
    e = min(len(text), end + window)
    prefix = "…" if s > 0 else ""
    suffix = "…" if e < len(text) else ""
    return prefix + text[s:e] + suffix



#  DEDUPLICATION  
def deduplicate(items: set[str]) -> set[str]:
    """Remove any item that is a strict substring of another item."""
    items = sorted(items, key=len, reverse=True)
    result: list[str] = []
    for item in items:
        if not any(item in longer for longer in result):
            result.append(item)
    return set(result)


#  NAME VALIDATION
def _is_valid_name(text: str) -> bool:
    """
    Accept only strings that look like real human names:
      - Two or more Title-Case words
      - No digits
      - Not in the ignore list
      - Not a single common English word
    """
    if text in _IGNORE:
        return False
    if re.search(r'\d', text):
        return False
    if len(text) < 4:
        return False
    parts = text.split()
    if len(parts) < 2:
        return False
    # Every part must start with uppercase (Title Case)
    if not all(p[0].isupper() for p in parts if p):
        return False
    # Reject if any part is a known ignore word
    if any(p in _IGNORE for p in parts):
        return False
    return True



#  JOB TITLE EXTRACTION
def _extract_job_titles(doc) -> list[tuple[str, int, int]]:
    """
    Return list of (title_string, start_char, end_char) found in the doc.
    Strategy: find noun chunks containing a known job-title word.
    """
    titles = []
    for chunk in doc.noun_chunks:
        chunk_lower = chunk.text.lower()
        if any(word in chunk_lower for word in _JOB_TITLE_WORDS):
            # Only keep if it looks like a real title (not just the word "engineer")
            if len(chunk.text.split()) >= 2 or chunk.text[0].isupper():
                titles.append((chunk.text.strip(), chunk.start_char, chunk.end_char))
    return titles



#  NATIONALITY / SENSITIVE-CATEGORY EXTRACTION
def _extract_sensitive_categories(text: str) -> list[tuple[str, int, int]]:
    """
    Find nationality / religion / ethnicity mentions.
    Returns list of (match_string, start, end).
    """
    results = []
    text_lower = text.lower()
    for word in _NATIONALITY_WORDS:
        for m in re.finditer(r'\b' + re.escape(word) + r'\b', text_lower):
            original = text[m.start():m.end()]
            results.append((original, m.start(), m.end()))
    return results



#  RELATIONSHIP EXTRACTION
def _extract_relationships(text: str) -> list[tuple[str, int, int]]:
    """
    Find name + org / name + location co-occurrence patterns.
    Returns list of (full_match_string, start, end).
    """
    results = []
    for pattern, _ in _REL_PATTERNS:
        for m in re.finditer(pattern, text):
            results.append((m.group(), m.start(), m.end()))
    return results


#  LOCATION MERGING
def _merge_locations(locations: set[str], text: str) -> set[str]:
    """
    Detect "City, State" or "City, Country" combos that appear verbatim in text.
    """
    merged: set[str] = set()
    loc_list = sorted(locations)
    for i in range(len(loc_list)):
        for j in range(i + 1, len(loc_list)):
            for sep in (", ", " - ", " / "):
                combo = f"{loc_list[i]}{sep}{loc_list[j]}"
                if combo in text:
                    merged.add(combo)
    return locations | merged


#  CORE SCAN
def scan_with_ai_metadata(text: str) -> list[NERHit]:
    """
    Run full NER pipeline and return a list of NERHit objects sorted by offset.
    """
    nlp = _get_nlp()
    doc = nlp(text)
    hits: list[NERHit] = []

    persons:   set[str] = set()
    locations: set[str] = set()
    orgs:      set[str] = set()

    # ── spaCy entities ────────────────────────────────────────────────────────
    for ent in doc.ents:
        clean = ent.text.strip()

        if clean in _IGNORE or len(clean) < 3:
            continue
        if re.search(r'\d', clean) and ent.label_ == "PERSON":
            continue

        if ent.label_ == "PERSON" and _is_valid_name(clean):
            persons.add(clean)
            hits.append(NERHit(
                pii_type   = "Person Name",
                raw_value  = clean,
                masked     = _mask_ner_value("Person Name", clean),
                confidence = "HIGH",
                start      = ent.start_char,
                end        = ent.end_char,
                context    = _make_context(text, ent.start_char, ent.end_char),
            ))

        elif ent.label_ in ("GPE", "LOC"):
            if clean not in _IGNORE:
                locations.add(clean)
                hits.append(NERHit(
                    pii_type   = "Location",
                    raw_value  = clean,
                    masked     = _mask_ner_value("Location", clean),
                    confidence = "MEDIUM",
                    start      = ent.start_char,
                    end        = ent.end_char,
                    context    = _make_context(text, ent.start_char, ent.end_char),
                ))

        elif ent.label_ == "ORG":
            if clean not in _IGNORE and not clean.lower() in {w.lower() for w in _IGNORE}:
                orgs.add(clean)
                hits.append(NERHit(
                    pii_type   = "Organization",
                    raw_value  = clean,
                    masked     = _mask_ner_value("Organization", clean),
                    confidence = "MEDIUM",
                    start      = ent.start_char,
                    end        = ent.end_char,
                    context    = _make_context(text, ent.start_char, ent.end_char),
                ))

    # ── Regex org supplement ─────────────────────────────────────────────────
    for m in _ORG_PATTERN.finditer(text):
        val = m.group().strip()
        if val not in orgs and val not in _IGNORE:
            orgs.add(val)
            hits.append(NERHit(
                pii_type   = "Organization",
                raw_value  = val,
                masked     = _mask_ner_value("Organization", val),
                confidence = "HIGH",
                start      = m.start(),
                end        = m.end(),
                context    = _make_context(text, m.start(), m.end()),
            ))

    # ── Address extraction ────────────────────────────────────────────────────
    for m in _ADDRESS_PATTERN.finditer(text):
        hits.append(NERHit(
            pii_type   = "Address",
            raw_value  = m.group(),
            masked     = _mask_ner_value("Address", m.group()),
            confidence = "HIGH",
            start      = m.start(),
            end        = m.end(),
            context    = _make_context(text, m.start(), m.end()),
        ))

    # ── Merged location combos ────────────────────────────────────────────────
    merged = _merge_locations(locations, text)
    new_locs = merged - locations
    for combo in new_locs:
        idx = text.find(combo)
        if idx >= 0:
            hits.append(NERHit(
                pii_type   = "Location",
                raw_value  = combo,
                masked     = _mask_ner_value("Location", combo),
                confidence = "MEDIUM",
                start      = idx,
                end        = idx + len(combo),
                context    = _make_context(text, idx, idx + len(combo)),
            ))

    # ── Job titles ────────────────────────────────────────────────────────────
    for title, start, end in _extract_job_titles(doc):
        hits.append(NERHit(
            pii_type   = "Job Title",
            raw_value  = title,
            masked     = _mask_ner_value("Job Title", title),
            confidence = "MEDIUM",
            start      = start,
            end        = end,
            context    = _make_context(text, start, end),
        ))

    # ── Sensitive categories ──────────────────────────────────────────────────
    for val, start, end in _extract_sensitive_categories(text):
        hits.append(NERHit(
            pii_type   = "Nationality / Ethnicity / Religion",
            raw_value  = val,
            masked     = _mask_ner_value("Nationality / Ethnicity / Religion", val),
            confidence = "HIGH",
            start      = start,
            end        = end,
            context    = _make_context(text, start, end),
        ))

    # ── Relationships ─────────────────────────────────────────────────────────
    for val, start, end in _extract_relationships(text):
        hits.append(NERHit(
            pii_type   = "Relationship",
            raw_value  = val,
            masked     = _mask_ner_value("Relationship", val),
            confidence = "LOW",
            start      = start,
            end        = end,
            context    = _make_context(text, start, end),
        ))

    # ── Deduplicate: remove hits whose raw_value is a substring of another ──
    raw_vals = [h.raw_value for h in hits]
    keep: list[NERHit] = []
    for h in hits:
        if not any(
            h.raw_value != other and h.raw_value in other
            for other in raw_vals
        ):
            keep.append(h)

    keep.sort(key=lambda h: h.start)
    return keep


def scan_with_ai(text: str) -> dict[str, list[str]]:
    """
    Backward-compatible dict API.
    Returns {entity_type: [raw_value, …]}.
    """
    hits = scan_with_ai_metadata(text)
    result: dict[str, list[str]] = {
        "Person Name":                      [],
        "Location":                         [],
        "Organization":                     [],
        "Address":                          [],
        "Job Title":                        [],
        "Nationality / Ethnicity / Religion": [],
        "Relationship":                     [],
    }
    seen: set[str] = set()
    for h in hits:
        key = f"{h.pii_type}::{h.raw_value}"
        if key not in seen and h.pii_type in result:
            result[h.pii_type].append(h.raw_value)
            seen.add(key)
    return result


def mask_ner_text(text: str) -> str:
    """
    Replace NER-detected entities inline in text.
    Processes right-to-left to preserve offsets.
    Only masks Person Name, Address, Sensitive categories by default
    (Location / Org masking is optional and often too aggressive).
    """
    hits = scan_with_ai_metadata(text)
    # Only auto-mask high-sensitivity NER types
    mask_types = {"Person Name", "Address", "Nationality / Ethnicity / Religion"}
    hits_to_mask = [h for h in hits if h.pii_type in mask_types and h.start >= 0]
    hits_to_mask.sort(key=lambda h: h.start, reverse=True)

    for h in hits_to_mask:
        text = text[:h.start] + h.masked + text[h.end:]
    return text
