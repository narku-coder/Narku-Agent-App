import os
import requests
import json
import litellm

from flask import Flask, render_template, request, jsonify
from flask_sqlalchemy import SQLAlchemy
from smolagents import ToolCallingAgent, LiteLLMModel, tool 
from sqlalchemy import text
from brain import AgentBrain
from pathlib import Path
from kb_tool import KnowledgeBaseTool

app = Flask(__name__)

# --- CONFIGURATION & API KEYS ---
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
STOCK_API_KEY = os.getenv("STOCK_API_KEY")  
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")
NEON_DATABASE_URL = os.getenv("NEON_DATABASE_URL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")  
KB_DIR = Path(__file__).resolve().parent / "knowledge_base"
kb_tool = KnowledgeBaseTool(kb_dir=KB_DIR)

database_url = os.getenv("NEON_DATABASE_URL")
print(f"DEBUG: NEON_DATABASE_URL found={bool(database_url)}, len={len(database_url) if database_url else 0}")

# Clean up quotes or whitespace if pasted with them
if database_url:
    database_url = database_url.strip().strip('"').strip("'")
    if database_url.startswith("postgres://"):
        database_url = database_url.replace("postgres://", "postgresql://", 1)

app.config['SQLALCHEMY_DATABASE_URI'] = database_url
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)
def save_message_to_db(role: str, content: str, thread_id: str = "default"):
    """Persists a single message to Neon PostgreSQL."""
    with app.app_context():
        db.session.execute(
            text(
                'INSERT INTO public."ChatHistory" (thread_id, role, content) '
                "VALUES (:thread_id, :role, :content)"
            ),
            {"thread_id": thread_id, "role": role, "content": content},
        )
        db.session.commit()

@tool
def search_chat_history(query: str, limit: int = 5) -> str:
    """
    Searches past conversation history stored in the PostgreSQL database.
    Use this when the user asks about something discussed previously.

    Args:
        query: Keywords or topic to search for in past chats.
        limit: Maximum number of matching messages to return (default 5).

    Returns:
        str: Matching past messages with timestamps and thread IDs.
    """
    try:
        with app.app_context():
            result = db.session.execute(
                text("""
                    SELECT thread_id, role, content, created_at,
                           ts_rank(search_vector, websearch_to_tsquery('english', :q)) AS rank
                    FROM public."ChatHistory"
                    WHERE search_vector @@ websearch_to_tsquery('english', :q)
                    ORDER BY rank DESC, created_at DESC
                    LIMIT :limit
                """),
                {"q": query, "limit": limit},
            )
            rows = result.fetchall()
            if not rows:
                return f"No past messages found matching '{query}'."

            matches = []
            for row in rows:
                ts = row.created_at.strftime("%Y-%m-%d %H:%M") if row.created_at else "unknown"
                matches.append(f"[{ts} | thread:{row.thread_id} | {row.role}]: {row.content}")
            return "\n\n".join(matches)

    except Exception as e:
        return f"Error searching chat history: {e}"

# --- TOOLS DEFINITION ---
@tool
def get_my_files(filename: str, search_path: str = "/") -> str:
    """
    Searches the local drive for a file and reads its contents.

    Args:
        filename: The name of the file to search for.
        search_path: The directory to start the search from (defaults to root).

    Returns:
        str: The contents of the file if found, or an error message.
    """
    found_path = None
    
    # Safety: Limit search to current directory for this demo if path is root
    # (Scanning the whole C:/ drive can be slow and cause permission errors)
    search_root = "." if search_path == "/" else search_path
    
    for root, dirs, files in os.walk(search_root):
        if filename in files:
            found_path = os.path.join(root, filename)
            break 

    if found_path:
        try:
            with open(found_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            return f"Error: Could not read file at {found_path}. {e}"
    
    return f"Error: The file '{filename}' was not found in {search_path}."

@tool
def tavily_search(query: str, max_results: int = 5) -> str:
    """
    Perform a web search
    Args:
        query: The search query
        max_results: The maximum number of results to return
    Returns:
        str: The search result
    """
    url = "https://api.tavily.com/search"
    headers = {"Authorization": f"Bearer {TAVILY_API_KEY}"}
    payload = {"query": query, "num_results": max_results}
    try:
        response = requests.post(url, json=payload, headers=headers)
        response.raise_for_status()
        return str(response.json())
    except Exception as e:
        return f"Error performing search: {e}"

@tool
def get_weather_info(city: str) -> str:
    """Retrieve the current weather information for a given city.
    Args:
        city: The name of the city to get the weather information for.
    Returns:
        str: A description of the current weather and temperature in the city.
    """
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric"
    try:
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            return f"The weather in {city} is {data['weather'][0]['description']} with a temperature of {data['main']['temp']}°C."
        else:
            return f"Could not retrieve weather information for {city}."
    except Exception as e:
        return f"Error getting weather: {e}"
    
@tool
def get_stock_price(symbol:str) -> str:
    """Retrieve the current stock price for a given stock symbol.
    Args:
        symbol: The symbol for the stock
    Returns:
        str: A string containing the price for the specified stock.
    """

    url = f"https://finnhub.io/api/v1/quote?symbol={symbol}&token={STOCK_API_KEY}"

    response = requests.get(url)
    data = response.json()    
    return (f"Current Price of {symbol}: {data['c']}")

@tool
def currency_exchange_tool(source_currency: str, target_currency: str, amount: float = 1.0) -> str:
    """
    Converts an amount from one currency to another using current exchange rates.

    Args:
        source_currency: The three-letter code of the currency to convert from (e.g., 'USD').
        target_currency: The three-letter code of the currency to convert to (e.g., 'EUR').
        amount: The amount of money to convert (defaults to 1.0).

    Returns:
        str: A string showing the conversion result or an error message.
    """
    # specific API endpoint allows changing the base currency
    url = f"https://api.exchangerate-api.com/v4/latest/{source_currency.upper()}"
    
    try:
        response = requests.get(url)
        response.raise_for_status() # Raises error for bad HTTP codes (404, 500)
        data = response.json()
        
        target = target_currency.upper()
        
        if "rates" in data and target in data["rates"]:
            rate = data["rates"][target]
            converted_amount = amount * rate
            return f"{amount} {source_currency.upper()} = {converted_amount:.2f} {target} (Rate: {rate})"
        else:
            return f"Error: Currency '{target}' not found in exchange rates."
            
    except Exception as e:
        return f"Error fetching exchange rate: {str(e)}"
    

@tool
def get_dnd_info(category: str, item_name: str = None) -> str:
    """
    Retrieves information from the D&D 5th Edition API (SRD content).

    Args:
        category: The category to search (e.g., 'monsters', 'spells', 'classes', 'races', 'equipment').
        item_name: (Optional) The specific name of the item to retrieve (e.g., 'fireball', 'adult-black-dragon').
                   If omitted, returns a list of all items in that category.

    Returns:
        str: The details of the requested D&D item or a list of items.
    """
    base_url = "https://www.dnd5eapi.co/api"
    clean_category = category.strip().lower()
    
    if item_name:
        # The API requires "slugified" indexes (e.g. "Mage Hand" -> "mage-hand")
        clean_name = item_name.strip().lower().replace(" ", "-")
        url = f"{base_url}/{clean_category}/{clean_name}"
    else:
        url = f"{base_url}/{clean_category}"

    try:
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            return str(data)
        elif response.status_code == 404:
            return f"Error: Could not find '{item_name}' in category '{clean_category}'. Check spelling or try listing the category first."
        else:
            return f"Error: API returned status code {response.status_code}"
    except Exception as e:
        return f"Error fetching D&D data: {str(e)}"
    
@tool
def query_database(sql_query: str) -> str:
    """
    Executes a read-only SQL SELECT query against the Neon PostgreSQL database (neondb).
    Use this FIRST for any question about chat history, D&D rules/features, board games, books, CDs, or video games.
    Do NOT waste a step running information_schema discovery queries—use these exact schema-qualified table names:

    - public schema (PascalCase — ALWAYS double-quote these table names):
      * public."ChatHistory"
      * public."ClassFeatures"
      * public."Feats"

    - sql3813577 schema (all lowercase):
      * sql3813577.boardgames
      * sql3813577.booktable
      * sql3813577.cdtable
      * sql3813577.videogames

    Args:
        sql_query: The SQL SELECT query to execute. Always use schema-qualified names and double-quote PascalCase tables (e.g., SELECT * FROM public."Feats" LIMIT 5; or SELECT * FROM sql3813577.booktable LIMIT 5;).

    Returns:
        str: The query results formatted as text.
    """
    try:
        cleaned_sql = sql_query.replace(
            "table_schema = 'public'",
            "table_schema NOT IN ('pg_catalog', 'information_schema')"
        ).replace(
            "table_schema='public'",
            "table_schema NOT IN ('pg_catalog', 'information_schema')"
        )

        print(f"[DB TOOL] Original: {sql_query}", flush=True)
        print(f"[DB TOOL] Executed: {cleaned_sql}", flush=True)
        # We need the app_context because SQLAlchemy requires it to execute queries outside of web routes
        with app.app_context():
            db.session.execute(text("SET search_path TO public, sql3813577;"))
            result = db.session.execute(text(cleaned_sql))
            
            # If the agent is asking for data (SELECT), fetch and return the rows
            if sql_query.strip().upper().startswith("SELECT"):
                rows = result.fetchall()
                # Convert the rows to a list of dictionaries so the AI can easily read it
                return str([dict(row._mapping) for row in rows])
            
            # If the agent is writing/updating data, commit the transaction
            db.session.commit()
            return "Database updated successfully."
            
    except Exception as e:
        return f"Error executing database query: {str(e)}"
    
     
# --- AGENT SETUP ---

tools_list = [
    get_my_files,
    kb_tool,
    tavily_search,
    get_weather_info,
    get_stock_price,
    currency_exchange_tool,
    get_dnd_info,
    query_database,
    search_chat_history,
]

primary_model = LiteLLMModel(
    model_id="gemini/gemini-4-hydrogen",
    api_key=os.getenv("GEMINI_API_KEY"),
    timeout=20,
    temperature=0.0,
)

fallback_model = LiteLLMModel(
    model_id="groq/openai/gpt-oss-20b",
    api_key=os.getenv("GROG_API_KEY"),
    timeout=20,
    temperature=0.0,
)
AGENT_INSTRUCTIONS = (
    "Use `query_database` first for catalog/inventory tables (books, CDs, board games, video games) "
    "and `search_chat_history` for past conversations. "
    "Use `search_knowledge_base` first for D&D character build guides, Avatar lore, and game walkthroughs. "
    "Always return your final response to the user by calling the `final_answer` tool. "
    "Never output plain text directly without calling a tool."
)
primary_agent = ToolCallingAgent(tools=tools_list, model=primary_model, add_base_tools=True, max_steps=8,instructions=AGENT_INSTRUCTIONS)
fallback_agent = ToolCallingAgent(tools=tools_list, model=fallback_model, add_base_tools=True, max_steps=8,instructions=AGENT_INSTRUCTIONS)

brain = AgentBrain(model=primary_model, memory_dir="memory", max_window=6)

# --- WEB ROUTES ---
@app.route('/')
def home():
    return render_template('index.html')

conversation_history = []

@app.route('/ask', methods=['POST'])
def ask_agent():
    user_input = request.form.get('query')
    thread_id = request.form.get('thread_id', 'default')
    if not user_input:
        return jsonify({"response": "Please enter a valid query."})

    try:
        full_prompt = brain.build_prompt(user_input)

        try:
            agent_response = primary_agent.run(full_prompt)
        except Exception as primary_err:
            print(f"[Fallback] Primary model failed ({primary_err}). Switching to Groq...")
            agent_response = fallback_agent.run(full_prompt)

        response_string = str(agent_response)
        brain.save_turn(user_input, response_string)

        save_message_to_db("user", user_input, thread_id)
        save_message_to_db("assistant", response_string, thread_id)
        
        return jsonify({"response": response_string})

    except Exception as e:
        return jsonify({"response": f"An error occurred on both models: {str(e)}"})

# Add a route to clear memory so you can start over
@app.route('/reset', methods=['POST'])
def reset_memory():
    brain.reset()
    return jsonify({"status": "Memory cleared"})

@app.route('/history/search', methods=['GET'])
def history_search():
    q = request.args.get('q', '').strip()
    if not q:
        return jsonify({"results": []})

    result = db.session.execute(
        text("""
            SELECT id, thread_id, role, content, created_at
            FROM public."ChatHistory"
            WHERE search_vector @@ websearch_to_tsquery('english', :q)
            ORDER BY created_at DESC
            LIMIT 20
        """),
        {"q": q},
    )
    rows = [
        {
            "id": r.id,
            "thread_id": r.thread_id,
            "role": r.role,
            "content": r.content,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in result.fetchall()
    ]
    return jsonify({"results": rows})

@app.route('/kb/reload', methods=['POST'])
def reload_kb():
    kb_tool.reload()
    return jsonify({"status": "Knowledge base reloaded", "chunks": len(kb_tool.chunks)})
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
