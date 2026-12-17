from dotenv import load_dotenv
load_dotenv()

import json
import numpy as np
import requests
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="NYC Safe Commuter Assistant", page_icon="🚇")
st.title("🚇 NYC Safe Commuter Assistant")
st.caption("Real-time MTA alerts + station safety & above-ground detour recommendations.")

@st.cache_resource
def init_resources():
    client = genai.Client()
    with open("vector_db.json", "r") as f:
        vector_db = json.load(f)
    return client, vector_db

client, VECTOR_DB = init_resources()

def get_transit_alerts(line: str) -> str:
    """Checks real-time NYC MTA service alerts, delays, or planned work for a subway or bus line."""
    line = line.upper().strip()
    url = "https://mta.info"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        active_alerts = []
        for entity in data.get("entity", []):
            alert = entity.get("alert", {})
            informed_entities = alert.get("informed_entity", [])
            if any(ie.get("route_id", "").upper() == line for ie in informed_entities):
                for t in alert.get("header_text", {}).get("translation", []):
                    if t.get("language") in ["en", "en-html"]:
                        headline = t.get("text", "").strip()
                        if headline and headline not in active_alerts:
                            active_alerts.append(headline)
        if not active_alerts:
            return f"GOOD SERVICE: No active MTA delays reported right now for line {line}."
        return f"ACTIVE MTA ALERTS for {line}:\n- " + "\n- ".join(active_alerts[:3])
    except Exception as e:
        return f"Could not reach live MTA feed right now ({e})."

def search_station_safety_kb(query: str) -> str:
    """Searches the NYC station safety vector database for station layouts, bus detours, and car boarding rules."""
    embed_response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query,
    )
    query_vec = np.array(embed_response.embeddings[0].values)

    scored_docs = []
    for item in VECTOR_DB:
        doc_vec = np.array(item["embedding"])
        similarity = np.dot(query_vec, doc_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(doc_vec))
        scored_docs.append((similarity, item["text"]))

    scored_docs.sort(key=lambda x: x[0], reverse=True)
    return "\n\n".join([doc for _, doc in scored_docs[:2]])

def get_transit_help_info() -> str:
    """Returns official NYC transit emergency and non-emergency assistance contacts."""
    return "Call 911 in an emergency, press any platform Help Point intercom, or text NYPD at 69292."

system_instruction = """
You are a calm, reassuring NYC commuter safety and transit assistant.
1. Always check live alerts first using get_transit_alerts.
2. Always use search_station_safety_kb to look up station details, bus alternatives, and car positioning rules.
3. Combine the live alert with the retrieved safety notes to give a clear, reassuring recommendation.
"""

if "chat" not in st.session_state:
    st.session_state.chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[get_transit_alerts, search_station_safety_kb, get_transit_help_info],
            temperature=0.2,
        ),
    )

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Tell me which station or train line you're taking, and I'll check live MTA alerts and share safer, calmer route options."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("e.g., Is the F train delayed at Jackson Heights? What's a safer alternative?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Checking live MTA feeds & station safety guides..."):
            response = st.session_state.chat.send_message(prompt)
            st.markdown(response.text)
            st.session_state.messages.append({"role": "assistant", "content": response.text})
