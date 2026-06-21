import re

def parse_resume_sections(text):

    sections = {
        "header": "",
        "education": "",
        "experience": "",
        "skills":"",
        "projects": "",
        "other": ""
    }

    # Normalize text
    text = text.replace("\r", "")
    lines = text.split("\n")

    current_section = "header"

    for line in lines:
        line_clean = line.strip()

        # 🔥 Detect section headings
        if re.search(r'education', line_clean, re.IGNORECASE):
            current_section = "education"
            continue

        elif re.search(r'experience|work experience', line_clean, re.IGNORECASE):
            current_section = "experience"
            continue

        elif re.search(r'projects', line_clean, re.IGNORECASE):
            current_section = "projects"
            continue

        elif re.search(r'skills|certifications|courses', line_clean, re.IGNORECASE):
            current_section = "other"
            continue

        # Append content
        sections[current_section] += line_clean + " "

    return sections