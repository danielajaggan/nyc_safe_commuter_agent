
NYC Safe Commuter Assistant

- An AI-powered transit safety and routing agent designed to help New York City commuters navigate subway delays and travel with greater peace of mind. By combining real-time MTA GTFS-RT alerts with a custom vector RAG (Retrieval-Augmented Generation) knowledge base, the agent helps cautious riders avoid long, isolated platform waits by recommending staffed transit hubs, express lines, above-ground bus detours, and verified station safety practices.

Why I Built This:
- Many NYC commuters, especially late at night or during unexpected service disruptions—feel anxious waiting on quiet underground platforms. Standard transit apps focus strictly on estimated travel time, often ignoring rider comfort, station staffing, or above-ground alternatives.


This project demonstrates core production AI engineering patterns built from the ground up without heavy abstractions:
- Agentic Tool Calling (google-genai): Uses gemini-3.5-flash-lite with automatic function calling inside a stateful chat loop (client.chats.create). The model autonomously decides when to fetch live alerts, search station safety guides, or surface emergency contacts.
- Real-Time Data Ingestion (MTA GTFS-RT): Connects directly to the official NYC MTA real-time alerts JSON feed (camsys/all-alerts.json), filtering citywide transit payloads down to relevant subway and bus lines before passing context to the LLM.
- Custom Vector RAG Pipeline (gemini-embedding-001 + NumPy): Converts station layouts, staffed booth notes, above-ground bus detours, and subway car positioning rules into dense vector embeddings (vector_db.json). Performs cosine similarity search at runtime to retrieve the most relevant safety context.
- Interactive Web Interface (Streamlit): Provides a responsive, multi-turn chat interface with session memory (st.session_state) so commuters can ask follow-up questions seamlessly.

  
