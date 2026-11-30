import pandas as pd
import json
import re
import requests

# =========================
# ✅ CHOOSE YOUR FREE API
# =========================
# OPTION 1: Google Gemini (1500 req/day free) → https://aistudio.google.com
# OPTION 2: Groq (fast + free)                → https://console.groq.com

import os
from dotenv import load_dotenv

load_dotenv()

PROVIDER = "groq"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = "llama-3.1-8b-instant"

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data.csv")
df.columns = [col.strip().lower() for col in df.columns]
df["date"]    = pd.to_datetime(df["date"])
df["nav"]     = pd.to_numeric(df["nav"],     errors="coerce")
df["returns"] = pd.to_numeric(df["returns"], errors="coerce")

# =========================
# BUILD DATA SUMMARY
# =========================
def get_data_summary():
    funds       = df["fund_name"].unique().tolist()
    risk_levels = df["risk"].unique().tolist()
    date_range  = f"{df['date'].min().date()} to {df['date'].max().date()}"

    per_fund = df.groupby("fund_name").agg(
        avg_nav     =("nav",     "mean"),
        max_nav     =("nav",     "max"),
        min_nav     =("nav",     "min"),
        avg_returns =("returns", "mean"),
        max_returns =("returns", "max"),
        min_returns =("returns", "min"),
        records     =("nav",     "count"),
    ).reset_index().round(3)

    risk_dist  = df.groupby(["fund_name", "risk"]).size().reset_index(name="count")

    latest_nav = (
        df.sort_values("date")
        .groupby("fund_name").last()
        .reset_index()[["fund_name", "date", "nav", "returns"]]
    )

    return f"""
=== MUTUAL FUND DATASET SUMMARY ===
Date Range    : {date_range}
Total Records : {len(df)}
Funds         : {', '.join(funds)}
Risk Levels   : {', '.join(risk_levels)}

=== PER-FUND STATISTICS ===
{per_fund.to_string(index=False)}

=== RISK DISTRIBUTION PER FUND ===
{risk_dist.to_string(index=False)}

=== LATEST NAV PER FUND ===
{latest_nav.to_string(index=False)}

=== OVERALL STATS ===
Overall Avg Return : {df['returns'].mean():.3f}
Overall Max NAV    : {df['nav'].max()}
Overall Min NAV    : {df['nav'].min()}
Overall Max Return : {df['returns'].max()}
Overall Min Return : {df['returns'].min()}
"""

DATA_SUMMARY = get_data_summary()

SYSTEM_PROMPT = f"""You are FundVision AI, a smart mutual fund data analyst assistant.

You have access to a mutual fund dataset with these columns:
- fund_name : Name of the mutual fund
- date      : Date of the record (YYYY-MM-DD)
- nav       : Net Asset Value on that date
- returns   : Daily return (%) on that date
- risk      : Risk category (Low / Medium / High)

Here is the full statistical summary of the dataset:
{DATA_SUMMARY}

RULES:

1. Answer clearly and concisely in plain language.
2. Always include specific numbers/values when relevant.
3. Compare funds directly when asked.
4. Back any recommendation with data from the summary.
5. Never make up data. Only use what is in the summary above.

6. If the user asks to SEE DATA (like "show records", "top 5", "show SBI data"),
   return ONLY this JSON at the END of your response:

```json
{{"filter": {{"column": "<column_name>", "value": "<value>", "top_n": <number_or_null>}}}}
7. If the user asks for COMPARISON, TREND, or DISTRIBUTION,
    you MUST ALSO return this chart JSON at the end:

```json
{{
  "chart": {{
    "type": "line/bar/pie",
    "x": "<column_name>",
    "y": "<column_name>",
    "group_by": "<column_name or null>"
  }}
}}
```

   Chart Rules:
- line → x = date, y = nav or returns
- bar → x = fund_name, y = returns
- pie → x = risk, y = count (use frequency)

STRICT:
- Only use these columns: fund_name, date, nav, returns, risk
- Never use derived names like avg_returns
9. You may return BOTH filter and chart JSON if needed.
10. JSON must always be at the END of the response.
"""

# =========================
# API CALLERS
# =========================
def call_gemini(question: str) -> str:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    )
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": question}]}],
        "generationConfig": {"maxOutputTokens": 1000, "temperature": 0.3},
    }
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def call_groq(question: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": question},
        ],
        "max_tokens": 1000,
        "temperature": 0.3,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]

def detect_chart_type(text):
    import re
    if "chart:" in text.lower():
        match = re.search(r"chart:\s*(line|bar|pie)", text.lower())
        if match:
            return match.group(1)
    return None

# =========================
# MAIN QUERY FUNCTION
# =========================
def process_query(user_question: str):
    """Called by ui.py — returns (answer_text, filtered_df_or_None)"""
    try:
        if PROVIDER == "gemini":
            full_reply = call_gemini(user_question)
        elif PROVIDER == "groq":
            full_reply = call_groq(user_question)
        else:
            return "Unknown PROVIDER. Set it to 'gemini' or 'groq' in app.py.", None

    except requests.exceptions.HTTPError as e:
        return f"API Error {e.response.status_code}: {e.response.text}", None
    except Exception as e:
        return f"Error: {str(e)}", None

    # Parse optional JSON filter block
    filtered_df = None
    json_match  = re.search(r"```json\s*(\{.*?\})\s*```", full_reply, re.DOTALL)

    if json_match:
        try:
            f     = json.loads(json_match.group(1)).get("filter", {})
            col   = f.get("column", "").lower().strip()
            val   = f.get("value",  "").strip()
            top_n = f.get("top_n",  None)

            temp = df.copy()
            if col and val and col in temp.columns:
                temp = temp[temp[col].astype(str).str.lower() == val.lower()]
            if top_n and col in ["nav", "returns"]:
                temp = temp.nlargest(int(top_n), col)
            if not temp.empty:
                filtered_df = temp.reset_index(drop=True)
        except Exception:
            pass
    
    chart_info = None

    chart_match = re.search(r'\{\s*"chart"\s*:\s*\{.*?\}\s*\}', full_reply, re.DOTALL)

    if chart_match:
        try:
            chart_info = json.loads(chart_match.group(0))["chart"]
        except:
            pass

    clean_reply = re.sub(r"```json.*?```", "", full_reply, flags=re.DOTALL)
    clean_reply = re.sub(r"chart:\s*(line|bar|pie)", "", clean_reply, flags=re.IGNORECASE).strip()
    chart_type = detect_chart_type(full_reply)
    return clean_reply, filtered_df, chart_info