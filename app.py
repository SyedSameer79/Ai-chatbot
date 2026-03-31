from flask import Flask, render_template, request, jsonify
import os
from duckduckgo_search import DDGS
import json
import google.generativeai as genai
from dotenv import load_dotenv

# Load variables from .env file into environment
load_dotenv()

app = Flask(__name__)

# Securely load API keys
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

genai.configure(api_key=GEMINI_API_KEY)
# We will use the latest flash model
model = genai.GenerativeModel("gemini-2.5-flash")

def detect_query_type(query):
    """
    Intelligently handle query classification using Gemini.
    Returns 'realtime' or 'normal'.
    """
    prompt = f"""
    You are a query classifier. Analyze the following user query and determine if it requires real-time information to answer accurately.
    Real-time queries include topics like recent news, live sports scores, current weather, stock prices, or any event that happened very recently.
    Normal queries are general knowledge, coding questions, creative writing, or historical facts.
    
    Query: "{query}"
    
    Respond with EXACTLY ONE WORD: either "realtime" or "normal".
    """
    try:
        response = model.generate_content(prompt)
        result = response.text.strip().lower()
        if "realtime" in result:
            return "realtime"
        return "normal"
    except Exception as e:
        print(f"Error detecting query type: {e}")
        return "normal" # Fallback to normal if classification fails

def fetch_realtime_data(query):
    """
    Fetch live data from the internet using DuckDuckGo Search (Free, No API Key needed).
    """
    try:
        results = DDGS().text(query, max_results=3)
        
        if not results:
            return "No relevant recent information found on the internet."
            
        context = "Here are the most relevant search results from the internet:\n\n"
        for i, res in enumerate(results):
            context += f"{i+1}. Title: {res.get('title')}\n"
            context += f"   Source: {res.get('href')}\n"
            context += f"   Snippet: {res.get('body')}\n\n"
            
        return context
    except Exception as e:
        print(f"Error fetching real-time data: {e}")
        return f"Failed to fetch real-time data due to an error: {str(e)}"

def generate_response(query, context, query_type):
    """
    Send the user query (and context if realtime) to the Gemini model.
    """
    if query_type == "realtime":
        prompt = f"""
        You are an intelligent and helpful AI assistant.
        
        The user has asked a question that requires up-to-date information. 
        I have fetched the following real-time data from the internet to help you answer:
        
        --- REAL-TIME CONTEXT ---
        {context}
        -------------------------
        
        User Query: "{query}"
        
        Please provide a clean, accurate, and human-like response to the user's query based ONLY on the context provided above.
        If the context does not contain the answer, politely inform the user that you couldn't find the specific current information.
        """
    else:
        # For normal queries, directly send the user query to the Gemini model
        prompt = f"""
        You are an intelligent and helpful AI assistant.
        
        User Query: "{query}"
        
        Please provide a clean, accurate, and human-like response to the user's query.
        """
        
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error generating response: {str(e)}"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        user_message = data.get("message", "")
        
        if not user_message:
            return jsonify({"reply": "Error: Empty message received."})

        # 1. Detect query type
        query_type = detect_query_type(user_message)
        print(f"Query '{user_message}' classified as: {query_type}")
        
        context = ""
        # 2. Fetch real-time data if needed
        if query_type == "realtime":
            context = fetch_realtime_data(user_message)
            print(f"Fetched Context:\n{context}")
            
        # 3. Generate final response
        final_reply = generate_response(user_message, context, query_type)
        
        # 4. Return clean JSON response
        return jsonify({"reply": final_reply})

    except Exception as e:
        return jsonify({"reply": "An unexpected error occurred: " + str(e)})

if __name__ == "__main__":
    app.run(debug=True)