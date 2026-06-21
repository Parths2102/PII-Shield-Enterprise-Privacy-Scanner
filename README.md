# 🛡️ PII Shield — Enterprise-Grade PII Detection & Privacy Scanner

## 📌 Overview

With the introduction of India’s Digital Personal Data Protection Act (DPDPA) 2023, safeguarding sensitive user data is critical.

**PII Shield** is a scalable privacy-focused project built to detect, analyze, and protect Personally Identifiable Information (PII) across data sources such as logs, emails, and documents.

---

## 🚀 Key Features

### 🔍 Dual Detection Engine

* **Regex-Based Detection**
  Identifies structured PII like Aadhaar, PAN, emails, and phone numbers
* **AI-Powered Detection (spaCy NER)**
  Detects unstructured entities such as names, addresses, and organizations

---

### 🛡️ Data Protection Modes

* **Masking** – Partial hiding of sensitive data
* **Redaction** – Complete removal
* **Tokenization** – Secure replacements for sensitive values

---

### 📊 Risk Scoring System

* Dynamic score (0–100) based on sensitivity
* Categorized into Low / Medium / Critical

---

### 📂 Multi-Format & Batch Processing

Supports:

* TXT, PDF, DOCX
* CSV, JSON

Efficient bulk scanning with summarized outputs

---

### ⚡ FastAPI Integration (Backend Services)

* Exposes PII detection as **REST APIs** for real-time usage
* Enables integration with:

  * Logging systems
  * Data pipelines
  * Web applications
* Supports **on-the-fly scanning** of incoming requests/responses
* Scalable and lightweight backend for production deployment

---

### 📜 Audit Logs & Reporting

* Maintains scan history
* Downloadable compliance reports for audits and analysis

---

## 🌐 Real-World Use Cases

* Customer support chats
* Emails & communication logs
* API logs & system logs
* HR and internal enterprise data

---

## 🎯 Industry Impact

* Prevents accidental exposure of sensitive data
* Helps meet DPDPA 2023 compliance
* Reduces breach risks and penalties
* Enables privacy-by-design systems
* Easily integrates with APIs, pipelines, and SIEM tools

---

## 🧰 Tech Stack

* Python
* Streamlit (UI)
* FastAPI (Backend APIs)
* spaCy (en_core_web_md)
* Regex
* Pandas
* SQLite
* Plotly

---

## 🔮 Future Enhancements

* Real-time streaming data scanning
* Multi-language PII detection
* Cloud-native deployment (AWS/GCP/Azure)
* Advanced monitoring & alerting integrations

---

## 👨‍💻 Conclusion

PII Shield combines accuracy, scalability, and compliance readiness—making it a practical solution for organizations handling sensitive data in modern, distributed systems.

