from dotenv import load_dotenv
load_dotenv()

import json
from google import genai

client = genai.Client()

safety_docs = [
    "Jackson Hts-Roosevelt Av (Queens): Major staffed transit hub with 24/7 station agents at the 74th St-Broadway mezzanine. High foot traffic. Safe above-ground alternatives include the Q32 and Q60 buses on Roosevelt Ave, or the elevated 7 train.",
    "Fort Hamilton Pkwy (Brooklyn - D Line): Underground station with quieter platforms late at night. For above-ground travel with a driver present, take the B16 bus along Fort Hamilton Pkwy or the B35 bus along 39th St.",
    "Atlantic Av-Barclays Ctr (Brooklyn): High-visibility major hub with frequent NYPD transit presence, bright lighting, and staffed customer service booths. Connects B, D, N, Q, R, 2, 3, 4, 5, and LIRR.",
    "Queens Plaza (Queens - E, M, R): Underground mezzanine has a staffed booth near the Queens Plaza North exit. If platforms feel empty late at night, walk 3 minutes above ground to Queensboro Plaza for the elevated 7, N, and W trains.",
    "General Subway Car Positioning Rule: Always board the middle car of any NYC subway train (look for the black-and-white zebra board on the platform edge). This is where the train conductor rides and operates the doors.",
    "Platform Waiting & Help Points: Every NYC subway station has blue-light or yellow Help Point intercoms on the platform. Press the green button for station information or the red button for immediate emergency assistance."
]

print("Generating embeddings with Gemini...")

database = []
for i, doc in enumerate(safety_docs):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=doc,
    )
    database.append({
        "id": f"doc_{i}",
        "text": doc,
        "embedding": response.embeddings[0].values
    })

with open("vector_db.json", "w") as f:
    json.dump(database, f)

print("Success! Saved 6 embedded safety guides to vector_db.json")
