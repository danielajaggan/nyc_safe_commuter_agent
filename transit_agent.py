from dotenv import load_dotenv
load_dotenv()

import json
import requests
import numpy as np
from google import genai
from google.genai import types


client = genai.Client()

with open("vector_db.json", "r") as f:
    VECTOR_DB = json.load(f)

# Tool 1: Live MTA Subway & Bus Alerts (No API key needed!)
def get_transit_alerts(line: str) -> str:
    """Checks real-time NYC MTA service alerts, delays, or planned work for a subway or bus line.
    
    Args:
        line: The subway line or bus route (e.g., 'D', 'F', 'E', '7', 'B16').
    """
    line = line.upper().strip()
    print(f"  [TOOL CALL] Fetching live MTA alerts for line: {line}...")

    # Official MTA JSON endpoint for real-time alerts (subway + bus)
    url = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/camsys%2Fall-alerts.json"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        active_alerts = []
        # Loop through every alert in the MTA feed
        for entity in data.get("entity", []):
            alert = entity.get("alert", {})
            informed_entities = alert.get("informed_entity", [])

            # Check if this alert applies to the user's train/bus line
            matches_line = any(
                ie.get("route_id", "").upper() == line for ie in informed_entities
            )
            if matches_line:
                # Extract the English headline text
                translations = alert.get("header_text", {}).get("translation", [])
                for t in translations:
                    if t.get("language") in ["en", "en-html"]:
                        headline = t.get("text", "").strip()
                        if headline and headline not in active_alerts:
                            active_alerts.append(headline)

        if not active_alerts:
            return f"GOOD SERVICE: No active MTA delays or alerts reported right now for line {line}."

        # Return up to 3 active alerts so we don't overload the prompt
        formatted_alerts = "\n- ".join(active_alerts[:3])
        return f"ACTIVE MTA ALERTS for {line}:\n- {formatted_alerts}"

    except Exception as e:
        return f"Could not reach live MTA feed right now ({e}). Recommend checking the MYmta app."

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
        # Cosine similarity math
        similarity = np.dot(query_vec, doc_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(doc_vec))
        scored_docs.append((similarity, item["text"]))

    # Sort highest match first and return top 2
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

chat = client.chats.create(
    model="gemini-3.5-flash-lite",
    config=types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[get_transit_alerts, search_station_safety_kb, get_transit_help_info],
        temperature=0.2,
    ),
)

# Interactive Terminal Chat Loop
print("=" * 50)
print("NYC Safe Commuter Assistant is online!")
print("Ask about delays, safer bus routes, or station tips.")
print("Type 'exit' or 'quit' to stop.")
print("=" * 50 + "\n")

while True:
    user_prompt = input("You: ").strip()
    
    if not user_prompt:
        continue
        
    if user_prompt.lower() in ["exit", "quit"]:
        print("Agent: Stay safe out there! Have a smooth trip.")
        break

    print("Thinking...\n")
    try:
        response = chat.send_message(user_prompt)
        print(f"Agent: {response.text}\n")
        print("-" * 50 + "\n")
    except Exception as e:
        print(f"Error: {e}\n")