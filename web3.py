# First, make sure you have Flask and the necessary libraries installed:
# pip install Flask requests torch diffusers transformers accelerate Pillow wikipedia pywhatkit psutil fpdf beautifulsoup4 pyautogui PyPDF2 python-docx openpyxl python-pptx
import os
import json
import re
import requests # Use requests to make direct API calls
from bs4 import BeautifulSoup # To parse websites for summarization
import datetime
import wikipedia
import pywhatkit
import time
import psutil # New import for system monitoring
import random
from urllib.parse import quote_plus
import webbrowser
import pyautogui # For app opening and typing simulation
import threading # New import for background model loading

from flask import Flask, request, jsonify, render_template_string
import base64
from io import BytesIO

# --- New Imports for Image Generation & Vision ---
# Note: These are heavy libraries. Ensure you have enough RAM.
import torch
from diffusers import DiffusionPipeline # Keep for text-to-image
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq

# --- New Import for PDF Generation ---
from fpdf import FPDF

# --- [NEW] Imports for File Content Extraction ---
import PyPDF2
import docx
import openpyxl
import io # io is a standard library, but good to be explicit

# --- [NEW] Import for PPT Generation ---
from pptx import Presentation

# Create the Flask application instance.
app = Flask(__name__)

# --- State Management ---
PYAUTOGUI_ENABLED = False # Global flag for desktop control

# --- API Configuration ---
# A more secure approach is to use environment variables.
# Example: export MISTRAL_API_KEY='Your-API-Key'
MISTRAL_API_KEY = os.environ.get('MISTRAL_API_KEY', '3LOWIET9qJj8DPGMmkY2UqDICKXDylfk') # IMPORTANT: API Key set.
MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"
# NEW: Add your OpenWeatherMap API key here or as an environment variable
WEATHER_API_KEY = os.environ.get('OPENWEATHERMAP_API_KEY', 'YOUR_OPENWEATHERMAP_API_KEY')


# --- Image Generation Configuration ---
IMAGE_GEN_MODEL_ID = "stabilityai/sd-turbo" # Using the tiny, fast SD model
IMAGE_GEN_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_GEN_DTYPE = torch.float16 if IMAGE_GEN_DEVICE == "cuda" else torch.float32
image_pipeline = None # Global variable to hold the loaded pipeline

# --- Vision (Image-to-Text) Model Configuration ---
VISION_MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
vision_processor = None
vision_model = None

# --- [FIX] Threading Lock for Shared Resources ---
# This lock prevents race conditions when multiple threads
# try to access the chat history or knowledge base simultaneously.
shared_resource_lock = threading.Lock()


def check_pyautogui_permissions():
    """Checks if pyautogui has basic permissions to control the mouse."""
    global PYAUTOGUI_ENABLED
    try:
        # A minimal, non-disruptive test
        pyautogui.size()
        PYAUTOGUI_ENABLED = True
        print("✅ PyAutoGUI permissions check passed. Desktop control is enabled.")
    except Exception as e:
        PYAUTOGUI_ENABLED = False
        print(f"❌ PyAutoGUI permissions check failed: {e}")
        print("   Desktop control features will be disabled. To enable them, ensure your OS allows this application to control the screen.")

def load_image_gen_pipeline():
    """Loads the image generation pipeline once on startup."""
    global image_pipeline
    if image_pipeline is None:
        print(f"Loading text-to-image model '{IMAGE_GEN_MODEL_ID}'...")
        try:
            image_pipeline = DiffusionPipeline.from_pretrained(
                IMAGE_GEN_MODEL_ID,
                torch_dtype=IMAGE_GEN_DTYPE,
                safety_checker=None # Note: Disabling the safety checker can allow for unfiltered content.
            ).to(IMAGE_GEN_DEVICE)
            print("✅ Text-to-Image Model loaded successfully.")
        except Exception as e:
            print(f"❌ Error loading text-to-image pipeline: {e}")
            image_pipeline = "error"
    return image_pipeline

def load_vision_pipeline():
    """Loads the vision (image-to-text) pipeline once on startup."""
    global vision_processor, vision_model
    if vision_processor is None or vision_model is None:
        print(f"Loading vision model '{VISION_MODEL_ID}'...")
        try:
            vision_processor = AutoProcessor.from_pretrained(VISION_MODEL_ID)
            vision_model = AutoModelForVision2Seq.from_pretrained(
                VISION_MODEL_ID,
                torch_dtype=IMAGE_GEN_DTYPE,
                trust_remote_code=True # SmolVLM requires this
            ).to(IMAGE_GEN_DEVICE)
            print("✅ Vision Model loaded successfully.")
        except Exception as e:
            print(f"❌ Error loading vision pipeline: {e}")
            vision_processor, vision_model = "error", "error"
    return vision_processor, vision_model

# --- [NEW] File Text Extraction Function ---
def extract_text_from_file(file_data_url, file_type, file_name):
    """
    Extracts text from various file types (PDF, DOCX, XLSX, TXT).
    Handles unsupported types gracefully.
    """
    try:
        # Decode the base64 data URL
        header, encoded = file_data_url.split(',', 1)
        file_bytes = base64.b64decode(encoded)
        file_stream = io.BytesIO(file_bytes)
        
        text = ""
        
        if file_type == 'application/pdf':
            reader = PyPDF2.PdfReader(file_stream)
            for page in reader.pages:
                text += page.extract_text() or ""
        
        elif file_type == 'application/vnd.openxmlformats-officedocument.wordprocessingml.document':
            document = docx.Document(file_stream)
            for para in document.paragraphs:
                text += para.text + "\n"
        
        elif file_type == 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet':
            workbook = openpyxl.load_workbook(file_stream, read_only=True)
            for sheet_name in workbook.sheetnames:
                sheet = workbook[sheet_name]
                text += f"--- Sheet: {sheet_name} ---\n"
                for row in sheet.iter_rows():
                    row_text = [str(cell.value) if cell.value is not None else "" for cell in row]
                    text += ", ".join(row_text) + "\n"
        
        elif file_type.startswith('text/'):
            try:
                text = file_stream.read().decode('utf-8')
            except UnicodeDecodeError:
                 text = file_stream.read().decode('latin-1', 'ignore') # Fallback for non-utf8 text
        
        elif file_name.endswith('.py') or file_name.endswith('.js') or file_name.endswith('.css') or file_name.endswith('.html'):
             try:
                text = file_stream.read().decode('utf-8')
             except UnicodeDecodeError:
                 text = file_stream.read().decode('latin-1', 'ignore')
        
        else:
            # [MODIFIED] Return a specific error for unsupported types
            return f"[File type '{file_type}' ('{file_name}') is not supported for text extraction.]"
            
        return text.strip() if text.strip() else "[No text could be extracted from the file.]"
        
    except Exception as e:
        print(f"❌ Error extracting text from file: {e}")
        return f"[An error occurred while processing the file: {e}]"


# --- [NEW] Advanced Neural Network Simulation ---
class AdvancedNeuralNetwork:
    """
    A simulated advanced neural network for processing and generating text.
    This class is designed to structure the AI's thinking process and
    provide a framework for more complex interactions.
    """
    def __init__(self, api_key, model="mistral-small-latest"): # Default to smaller model for utility tasks
        self.api_key = api_key
        self.model = model
        self.api_url = MISTRAL_API_URL

    def process_text(self, text):
        """Simulates pre-processing of text for the neural network."""
        print(f"🧠 ANN: Pre-processing text: '{text[:50]}...'")
        return text.strip()

    def predict(self, messages):
        """
        Makes a prediction (generates a response) based on the message history.
        This still uses the API but simulates a local model's prediction process.
        """
        print(f"🚀 ANN: Generating prediction with model {self.model}...")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {"model": self.model, "messages": messages}
        
        try:
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=45)
            response.raise_for_status()
            print("✅ ANN: Prediction successful.")
            
            # [FIX] Add robust parsing for the API response to handle potential malformed JSON or unexpected structure.
            try:
                response_data = response.json()
                content = response_data['choices'][0]['message']['content']
                return content
            except (json.JSONDecodeError, KeyError, IndexError) as e:
                print(f"❌ ANN: Failed to parse successful response: {e}")
                print(f"   Response Text: {response.text[:500]}") # Log the raw response for debugging
                return "I've received a response, but I'm having trouble understanding its format. It might be a temporary issue with the AI core."

        except requests.exceptions.RequestException as e:
            print(f"❌ ANN: Prediction failed: {e}")
            # Provide a more user-friendly error message
            if "429" in str(e) or "rate limit" in str(e).lower():
                return "I'm currently handling a lot of requests. Please try again in a moment."
            # [FIX] This is the fallback error the user saw.
            return "I'm having a bit of trouble connecting to my core systems. Please check the connection and try again."


# --- Machine Learning / Knowledge Base ---
class KnowledgeBase:
    """A simple class to manage facts learned from conversations."""
    def __init__(self, filepath='knowledge.json'):
        self.filepath = filepath
        self.facts = self.load()

    def load(self):
        """Loads facts from a JSON file."""
        if os.path.exists(self.filepath):
            with open(self.filepath, 'r') as f:
                try:
                    return json.load(f)
                except json.JSONDecodeError:
                    return []
        return []

    def save(self):
        """Saves facts to a JSON file."""
        with open(self.filepath, 'w') as f:
            json.dump(self.facts, f, indent=4)

    def add_fact(self, fact):
        """Adds a new fact if it's not already in the knowledge base."""
        if fact and fact not in self.facts:
            self.facts.append(fact)
            self.save()
            print(f"🧠 New Fact Learned: {fact}")

    def get_all_facts(self):
        """Returns all learned facts."""
        return self.facts

def get_search_results(query):
    """
    Gets search results from Wikipedia to provide context for factual questions.
    """
    try:
        # Use wikipedia's search to find the most relevant page title
        search_pages = wikipedia.search(query, results=1)
        if search_pages:
            # Get a more detailed summary from the top search result
            summary = wikipedia.summary(search_pages[0], sentences=5, auto_suggest=False)
            return summary
    except wikipedia.exceptions.DisambiguationError as e:
        # If the term is ambiguous, try the first option
        try:
            summary = wikipedia.summary(e.options[0], sentences=5, auto_suggest=False)
            return summary
        except Exception as inner_e:
            print(f"Wikipedia search failed after disambiguation: {inner_e}")
    except Exception as e:
        print(f"Wikipedia search failed: {e}")
    return None

# --- Chat History Persistence ---
class ChatHistoryManager:
    """Manages loading and saving the main chat history object to a file."""
    def __init__(self, filepath='chat_history.json'):
        self.filepath = filepath
        self.history = self.load()

    def load(self):
        """Loads chat history from a JSON file."""
        if os.path.exists(self.filepath):
            with open(self.filepath, 'r', encoding='utf-8') as f:
                try:
                    return json.load(f)
                except json.JSONDecodeError:
                    return {} # Return empty dict if file is corrupt
        return {}

    def save(self):
        """Saves the entire chat history to a JSON file."""
        try:
            with open(self.filepath, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, indent=4)
        except Exception as e:
            print(f"❌ CRITICAL ERROR: Could not save chat history to {self.filepath}. Memory will not be persisted. Error: {e}")

    def get_session(self, user_id):
        """Gets a specific user's session from the history."""
        return self.history.get(user_id, {"last_mode": "general", "messages": []})


    def set_session(self, user_id, session_data):
        """Updates a user's session and saves the history."""
        self.history[user_id] = session_data
        self.save() # Save on every update

# Instantiate the managers for knowledge and chat history.
knowledge_base = KnowledgeBase()
chat_history_manager = ChatHistoryManager()


@app.route('/')
def serve_chat_html():
    """
    Serves the HTML content for the chat application.
    This HTML has been updated with a new Live Mode UI, Code Playground, and other enhancements.
    """
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Andras - AI Interface</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0-beta3/css/all.min.css">
    <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    
    <!-- Syntax Highlighting (highlight.js) -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/atom-one-dark.min.css">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>

    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        :root {
            /* --- Base Theme Variables (Dark) --- */
            --bg-primary: #0d0d0f;
            --bg-secondary: #1a1a1d;
            --text-primary: #f1f1f1;
            --text-secondary: #d1d5db;
            --text-placeholder: rgba(241, 241, 241, 0.5);
            --liquid-glass-bg: rgba(255, 255, 255, 0.05);
            --liquid-glass-border: rgba(255, 255, 255, 0.1);
            --liquid-glass-hover-bg: rgba(255, 255, 255, 0.1);
            --liquid-glass-hover-border: rgba(255, 255, 255, 0.2);
            --user-message-bg: rgba(147, 197, 253, 0.2);
            --bot-message-bg: rgba(255, 255, 255, 0.08);
            --system-message-bg: rgba(22, 163, 74, 0.15); /* New for system messages */
            --log-message-bg: rgba(107, 114, 128, 0.1); /* NEW for log messages */
            --scroll-btn-bg: rgba(255, 255, 255, 0.1);
            --scroll-btn-hover-bg: rgba(255, 255, 255, 0.2);
            --progress-bar-bg: rgba(255, 255, 255, 0.1);
            --theme-transition-color: #6366f1;
        }
        
        /* --- NEW: Aurora Theme (Default) --- */
        .theme-aurora {
            --bg-primary: #010007;
            --bg-secondary: #0a0118;
            --text-primary: #eaf0ff;
            --text-secondary: #a7c0ff;
            --text-placeholder: rgba(167, 192, 255, 0.5);
            --liquid-glass-bg: rgba(12, 0, 32, 0.2);
            --liquid-glass-border: rgba(139, 92, 246, 0.2);
            --liquid-glass-hover-bg: rgba(139, 92, 246, 0.1);
            --liquid-glass-hover-border: rgba(139, 92, 246, 0.4);
            --user-message-bg: rgba(5, 150, 255, 0.2);
            --bot-message-bg: rgba(139, 92, 246, 0.1);
            --system-message-bg: rgba(52, 211, 153, 0.2);
            --log-message-bg: rgba(107, 114, 128, 0.2);
            --scroll-btn-bg: rgba(139, 92, 246, 0.15);
            --scroll-btn-hover-bg: rgba(139, 92, 246, 0.3);
            --theme-transition-color: #8b5cf6;
        }

        .theme-dark { /* Original Dark Theme */
            --bg-primary: #0d0d0f;
            --bg-secondary: #1a1a1d;
        }
        
        .theme-light {
            --bg-primary: #f0f2f5;
            --bg-secondary: #ffffff;
            --text-primary: #111827;
            --text-secondary: #374151;
            --text-placeholder: rgba(0, 0, 0, 0.5);
            --liquid-glass-bg: rgba(0, 0, 0, 0.04);
            --liquid-glass-border: rgba(0, 0, 0, 0.1);
            --liquid-glass-hover-bg: rgba(0, 0, 0, 0.07);
            --liquid-glass-hover-border: rgba(0, 0, 0, 0.15);
            --user-message-bg: #2563eb;
            --bot-message-bg: #e5e7eb;
            --system-message-bg: #d1fae5;
            --log-message-bg: #e5e7eb;
            --scroll-btn-bg: rgba(0, 0, 0, 0.1);
            --scroll-btn-hover-bg: rgba(0, 0, 0, 0.2);
            --progress-bar-bg: rgba(0, 0, 0, 0.1);
        }
        
        .theme-synthwave {
            --bg-primary: #1a0f35;
            --bg-secondary: #0a0118;
            --text-primary: #f0f8ff;
            --text-secondary: #e0ffff;
            --text-placeholder: rgba(224, 255, 255, 0.6);
            --liquid-glass-bg: rgba(236, 72, 153, 0.1);
            --liquid-glass-border: rgba(236, 72, 153, 0.3);
            --liquid-glass-hover-bg: rgba(236, 72, 153, 0.2);
            --liquid-glass-hover-border: rgba(5, 255, 255, 0.4);
            --user-message-bg: rgba(5, 255, 255, 0.2);
            --bot-message-bg: rgba(236, 72, 153, 0.15);
            --system-message-bg: rgba(52, 211, 153, 0.2);
            --log-message-bg: rgba(107, 114, 128, 0.2);
            --scroll-btn-bg: rgba(236, 72, 153, 0.2);
            --scroll-btn-hover-bg: rgba(236, 72, 153, 0.3);
            --theme-transition-color: #ec4899;
        }

        body {
            font-family: 'Inter', sans-serif;
            color: var(--text-primary);
            background-color: var(--bg-primary);
            background-size: 300% 300%;
            animation: gradientBG 20s ease infinite;
            overflow: hidden;
            transition: color 0.7s cubic-bezier(0.4, 0, 0.2, 1), background-color 0.7s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .theme-aurora { background-image: linear-gradient(135deg, #0d324d, #7f5a83, #1c002e, #0d324d); }
        .theme-dark { background-image: linear-gradient(135deg, #1f005c, #0d0d0f 50%, #5b0060); }
        .theme-light { background-image: linear-gradient(135deg, #e0e7ff, #f9fafb, #f3e8ff, #f9fafb); }
        .theme-synthwave { background-image: linear-gradient(135deg, #2c1a5b, #ec4899, #1a0f35, #3b82f6); }
        .theme-light .text-gray-300 { color: #6b7280; }
        .theme-light .text-gray-400 { color: #4b5563; } /* Light theme log color */

        .god-mode-active body { animation: gradientBG 10s ease infinite, godModeEffect 1.5s infinite alternate; }

        @keyframes godModeEffect {
            0% { filter: brightness(1) hue-rotate(0deg); }
            100% { filter: brightness(1.2) contrast(1.2) hue-rotate(20deg); }
        }

        @keyframes gradientBG {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        
        .desktop-container { width: 100vw; height: 100vh; display: flex; flex-direction: column; background: transparent; }

        #theme-transition-overlay { position: fixed; top: 0; left: 0; width: 100vw; height: 100vh; background-color: var(--theme-transition-color); z-index: 9999; pointer-events: none; clip-path: circle(0% at 50% 50%); transition: clip-path 0.8s cubic-bezier(0.76, 0, 0.24, 1); }
        #theme-transition-overlay.active { clip-path: circle(150% at 50% 50%); }

        .liquid-glass { background: var(--liquid-glass-bg); backdrop-filter: blur(25px); -webkit-backdrop-filter: blur(25px); border: 1px solid var(--liquid-glass-border); box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2); transition: all 0.5s cubic-bezier(0.2, 0.8, 0.2, 1); }
        .liquid-glass-pulse { animation: liquidPulse 4s infinite ease-in-out; }

        @keyframes liquidPulse {
            0%, 100% { box-shadow: 0 0 15px rgba(148, 163, 184, 0.1), 0 8px 32px rgba(0, 0, 0, 0.2); border-color: var(--liquid-glass-border); }
            50% { box-shadow: 0 0 25px rgba(148, 163, 184, 0.25), 0 8px 32px rgba(0, 0, 0, 0.3); border-color: var(--liquid-glass-hover-border); }
        }

        .mode-button, .sidebar-button { position: relative; overflow: hidden; transition: all 0.3s cubic-bezier(0.2, 0.8, 0.2, 1); cursor: pointer; }
        .mode-button .liquid-bar, .sidebar-button .liquid-bar { position: absolute; bottom: 0; left: 50%; transform: translateX(-50%); width: 0; height: 3px; background: var(--text-primary); border-radius: 2px; transition: width 0.3s cubic-bezier(0.2, 0.8, 0.2, 1); }
        .mode-button:hover .liquid-bar, .sidebar-button:hover .liquid-bar { width: 60%; }
        
        .mic-listening { animation: micPulse 1.5s infinite ease-in-out; }
        
        @keyframes micPulse {
             0%, 100% { background: rgba(255, 82, 82, 0.3); box-shadow: 0 0 15px rgba(255, 82, 82, 0.5); }
             50% { background: rgba(255, 82, 82, 0.5); box-shadow: 0 0 25px rgba(255, 82, 82, 0.8); }
        }
        
        .live-mode-active { animation: livePulse 2s infinite ease-in-out; }
        @keyframes livePulse {
             0%, 100% { background: rgba(52, 211, 153, 0.3); box-shadow: 0 0 15px rgba(52, 211, 153, 0.5); }
             50% { background: rgba(52, 211, 153, 0.5); box-shadow: 0 0 25px rgba(52, 211, 153, 0.8); }
        }

        .mode-button:hover, .mode-button.active, .sidebar-button:hover, .sidebar-button.active-nav-button { background: var(--liquid-glass-hover-bg); border-color: var(--liquid-glass-hover-border); transform: translateY(-2px) scale(1.02); box-shadow: 0 12px 28px rgba(0, 0, 0, 0.3); }
        
        .sidebar-button.active-nav-button {
            background: var(--liquid-glass-hover-bg);
            box-shadow: 0 0 20px var(--liquid-glass-hover-border);
        }

        @keyframes activeGlow {
            0%, 100% { box-shadow: 0 0 5px var(--liquid-glass-hover-border), 0 0 10px var(--liquid-glass-hover-border), 0 12px 28px rgba(0, 0, 0, 0.3); }
            50% { box-shadow: 0 0 15px var(--liquid-glass-hover-border), 0 0 25px var(--liquid-glass-hover-border), 0 12px 28px rgba(0, 0, 0, 0.4); }
        }
        .mode-button.active { animation: activeGlow 2.5s infinite ease-in-out; }

        .chat-input { transition: all 0.3s cubic-bezier(0.2, 0.8, 0.2, 1); min-height: 48px; max-height: 200px; overflow-y: auto; line-height: 1.5; background: var(--liquid-glass-bg); color: var(--text-primary); }
        .chat-input:focus { background: var(--liquid-glass-hover-bg); border-color: var(--liquid-glass-hover-border); box-shadow: 0 0 15px rgba(148, 163, 184, 0.3), 0 0 30px rgba(148, 163, 184, 0.2); outline: none; }
        .chat-input:empty::before { content: attr(data-placeholder); color: var(--text-placeholder); }
        
        /* NEW: Dialog Input Style */
        .dialog-input { background: var(--liquid-glass-hover-bg); color: var(--text-primary); border: 1px solid var(--liquid-glass-hover-border); padding: 0.5rem 0.75rem; border-radius: 0.5rem; width: 100%; outline: none; transition: all 0.3s ease; }
        .dialog-input:focus { box-shadow: 0 0 15px var(--liquid-glass-hover-border); }

        #scroll-to-top-btn, #stop-speech-btn { position: absolute; bottom: 8rem; z-index: 99; cursor: pointer; opacity: 0; transition: opacity 0.3s ease, transform 0.3s ease, background-color 0.7s ease; transform: translateY(20px) scale(0.9); padding: 0.75rem; border-radius: 9999px; display: flex; align-items: center; justify-content: center; background: var(--scroll-btn-bg); }
        #scroll-to-top-btn { right: 2.5rem; color: var(--text-primary); }
        #stop-speech-btn { right: 6.5rem; color: #ef4444; }
        
        #scroll-to-top-btn:hover, #stop-speech-btn:hover { background-color: var(--scroll-btn-hover-bg); }
        #scroll-to-top-btn.show, #stop-speech-btn.show { opacity: 1; transform: translateY(0) scale(1); }

        #content-container { flex-grow: 1; overflow-y: auto; padding: 1.5rem; transition: margin-left 0.4s cubic-bezier(0.4, 0, 0.2, 1); }

        .message-container { display: flex; flex-direction: column; margin-bottom: 1rem; max-width: 80%; animation: fadeIn 0.5s ease-in-out; }
        .user-message-container { align-items: flex-end; margin-left: auto; }
        .bot-message-container, .system-message-container, .log-message-container { align-items: flex-start; margin-right: auto; }

        .message-bubble { position: relative; padding: 0.75rem 1.25rem; border-radius: 1.25rem; line-height: 1.5; word-wrap: break-word; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1); max-width: 100%; transition: background-color 0.7s ease, color 0.7s ease; }
        .user-message { background-color: var(--user-message-bg); color: var(--text-primary); border-radius: 1.25rem 1.25rem 0.25rem 1.25rem; }
        .bot-message { background-color: var(--bot-message-bg); color: var(--text-primary); border-radius: 1.25rem 1.25rem 1.25rem 0.25rem; }
        .system-message { background-color: var(--system-message-bg); color: var(--text-primary); border: 1px solid rgba(52, 211, 153, 0.4); font-style: italic; font-size: 0.9em; }
        /* NEW: Log message style */
        .log-message { background-color: var(--log-message-bg); color: var(--text-secondary); border: 1px solid var(--liquid-glass-border); font-family: 'Courier New', Courier, monospace; font-size: 0.85em; opacity: 0.8; }
        
        .theme-light .user-message { color: #ffffff; }
        .theme-light .bot-message, .theme-synthwave .bot-message p, .theme-light .system-message p, .theme-light .log-message p { color: var(--text-primary); }
        
        .speak-btn { position: absolute; bottom: -5px; right: -10px; background: var(--liquid-glass-hover-bg); border: 1px solid var(--liquid-glass-hover-border); color: var(--text-secondary); width: 32px; height: 32px; border-radius: 50%; display: flex; align-items: center; justify-content: center; cursor: pointer; opacity: 0; transform: scale(1); transition: all 0.3s ease; }
        .bot-message-container:hover .speak-btn { opacity: 1; }
        .speak-btn:hover { color: var(--text-primary); box-shadow: 0 0 10px var(--liquid-glass-hover-border); transform: scale(1.1); }

        .bot-message pre, .system-message pre { margin: 0.5rem 0; border-radius: 0.5rem; position: relative; padding-top: 2.5rem; }
        .bot-message code, .system-message code { font-family: 'Courier New', Courier, monospace; }

        .copy-code-btn { position: absolute; top: 0.5rem; right: 0.5rem; background-color: rgba(255, 255, 255, 0.1); color: var(--text-secondary); border: 1px solid var(--liquid-glass-border); padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem; cursor: pointer; opacity: 0.7; transition: all 0.2s ease; }
        .copy-code-btn:hover { opacity: 1; background-color: rgba(255, 255, 255, 0.2); }
        
        .typing-cursor { display: inline-block; width: 8px; height: 1.2em; background-color: var(--text-primary); animation: blink 1s step-end infinite; }
        @keyframes blink { from, to { background-color: transparent } 50% { background-color: var(--text-primary); } }

        @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
        .chat-history { display: flex; flex-direction: column; }
        .loading-dots::after { content: '.'; animation: dots 1.4s infinite; }
        @keyframes dots { 0%, 20% { content: '.'; } 40% { content: '..'; } 60% { content: '...'; } }
        
        .visual-output-display { text-align: center; padding: 2rem; font-size: 2.5rem; font-weight: 600; border-radius: 1.5rem; animation: fadeIn 1s ease-in-out; background: rgba(168, 85, 247, 0.1); border: 1px solid rgba(168, 85, 247, 0.3); color: var(--text-primary); }

        .video-container { position: relative; width: 100%; padding-bottom: 56.25%; height: 0; border-radius: 1.25rem; overflow: hidden; background-color: #000; }
        .video-container iframe { position: absolute; top: 0; left: 0; width: 100%; height: 100%; }

        .screen { transition: opacity 0.5s cubic-bezier(0.4, 0, 0.2, 1); animation: fadeInUp 0.6s cubic-bezier(0.4, 0, 0.2, 1) forwards; }
        .screen.hidden { opacity: 0; pointer-events: none; position: absolute; animation: none; }
        
        .progress-bar-container { background-color: var(--progress-bar-bg); border-radius: 9999px; overflow: hidden; height: 1.5rem; transition: background-color 0.7s ease; }
        .progress-bar { height: 100%; border-radius: 9999px; transition: width 0.5s ease-in-out, background-color 0.5s ease-in-out; background-image: linear-gradient(45deg, rgba(255, 255, 255, 0.15) 25%, transparent 25%, transparent 50%, rgba(255, 255, 255, 0.15) 50%, rgba(255, 255, 255, 0.15) 75%, transparent 75%, transparent); background-size: 2rem 2rem; animation: progress-bar-stripes 2s linear infinite; }
        @keyframes progress-bar-stripes { from { background-position: 2rem 0; } to { background-position: 0 0; } }

        #file-preview-container { position: absolute; bottom: 100%; left: 1rem; right: 1rem; background: var(--liquid-glass-bg); border: 1px solid var(--liquid-glass-border); padding: 0.5rem; border-radius: 0.75rem; display: flex; align-items: center; justify-content: space-between; opacity: 0; transform: translateY(10px); transition: all 0.3s ease; pointer-events: none; }
        #file-preview-container.visible { opacity: 1; transform: translateY(0); pointer-events: auto; }
        #file-preview-container img { max-height: 40px; border-radius: 0.25rem; }
        #file-preview-container span { flex-grow: 1; margin: 0 0.5rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: 0.875rem; }
        
        @keyframes fadeInUp { from { opacity: 0; transform: translate3d(0, 30px, 0); } to { opacity: 1; transform: translate3d(0, 0, 0); } }
        footer .flex-wrap > .mode-button { opacity: 0; transform: translateY(10px); animation: fadeInUp 0.5s cubic-bezier(0.4, 0, 0.2, 1) forwards; }
        footer .flex-wrap > .mode-button:nth-child(1) { animation-delay: 0.1s; }
        footer .flex-wrap > .mode-button:nth-child(2) { animation-delay: 0.15s; }
        footer .flex-wrap > .mode-button:nth-child(3) { animation-delay: 0.2s; }
        
        /* --- NEW: Gemini Live UI --- */
        /* REMOVED camera feed styles */
        body.live-ui-active { background: #000; }
        /* REMOVED live-camera-feed opacity style */
        body.live-ui-active #main-content { background: transparent; }
        body.live-ui-active header,
        body.live-ui-active footer { background: rgba(0,0,0,0.5); backdrop-filter: blur(10px); }
        body.live-ui-active #sidebar { background: rgba(13, 13, 15, 0.7); backdrop-filter: blur(15px); }
        
        #live-transcript-overlay .live-transcript { padding: 0.5rem 1.5rem; border-radius: 9999px; max-width: 100%; text-shadow: 0 1px 3px rgba(0,0,0,0.5); animation: liveFadeInUp 0.5s ease; margin-bottom: 0.75rem; }
        #live-transcript-overlay .transcript-container { display: flex; }
        #live-transcript-overlay .transcript-user-container { justify-content: flex-end; }
        #live-transcript-overlay .transcript-bot-container,
        #live-transcript-overlay .transcript-observation-container { justify-content: flex-start; }
        
        #live-transcript-overlay .transcript-user { background: rgba(147, 197, 253, 0.6); color: #fff; }
        #live-transcript-overlay .transcript-bot { background: rgba(255, 255, 255, 0.25); backdrop-filter: blur(5px); color: #fff; }
        #live-transcript-overlay .transcript-observation { background: rgba(255, 255, 255, 0.15); color: #d1d5db; font-style: italic; font-size: 0.9em; }

        @keyframes liveFadeInUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }

        /* Sidebar Styles */
        #sidebar { position: fixed; top: 0; left: 0; height: 100%; width: 260px; transform: translateX(-100%); transition: transform 0.4s cubic-bezier(0.4, 0, 0.2, 1); z-index: 1000; padding-top: 80px; }
        #sidebar.open { transform: translateX(0); }
        #main-content { transition: margin-left 0.4s cubic-bezier(0.4, 0, 0.2, 1); }
        #main-content.sidebar-open { margin-left: 260px; }
        
        /* Manual Page Specific Styles */
        .feature-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1.5rem; }
        .feature-card { display: flex; flex-direction: column; transition: transform 0.3s ease, box-shadow 0.3s ease; }
        .feature-card:hover { transform: translateY(-5px); box-shadow: 0 10px 30px rgba(0,0,0,0.3); }
        .feature-card .icon { font-size: 1.75rem; margin-bottom: 0.75rem; }
        .feature-card h3 { font-size: 1.25rem; font-weight: 600; margin-bottom: 0.5rem; }
        .feature-card p { font-size: 0.9rem; color: var(--text-secondary); line-height: 1.6; flex-grow: 1; }
        
        /* --- [NEW] Notepad Screen Styles --- */
        #notepad-textarea { min-height: 40vh; max-height: 70vh; font-family: 'Courier New', Courier, monospace; font-size: 0.9rem; }
        .reflect-btn { background-color: rgba(255, 255, 255, 0.1); color: var(--text-primary); border: 1px solid var(--liquid-glass-border); padding: 0.5rem 1rem; border-radius: 9999px; font-weight: 500; transition: all 0.3s ease; }
        .reflect-btn:hover { background-color: rgba(255, 255, 255, 0.2); box-shadow: 0 0 10px var(--liquid-glass-hover-border); }


        /* --- NEW: Advanced Avatar & Animation --- */
        #avatar-container { width: 250px; height: 250px; position: relative; margin: 1.5rem auto; perspective: 1000px; }
        #avatar-core { width: 100%; height: 100%; position: absolute; transform-style: preserve-3d; animation: rotate-3d 30s infinite linear; transition: transform 0.5s ease-out; }
        
        .ring { position: absolute; width: 100%; height: 100%; border-radius: 50%; border: 2px solid; box-shadow: 0 0 15px, inset 0 0 15px; animation: pulse-glow 4s infinite ease-in-out; transition: transform 0.5s ease-out, box-shadow 0.3s ease, border-color 0.3s ease; }
        .ring:nth-child(1) { transform: rotateY(70deg) rotateX(20deg); border-color: #3b82f6; box-shadow: 0 0 15px #3b82f6, inset 0 0 10px #3b82f6; animation-delay: -1s; }
        .ring:nth-child(2) { transform: rotateY(-70deg) rotateX(-20deg) scale(0.75); border-color: #a855f7; box-shadow: 0 0 15px #a855f7, inset 0 0 10px #a855f7; animation-delay: -2s; }
        .ring:nth-child(3) { transform: rotateX(90deg) scale(0.5); border-color: #14b8a6; box-shadow: 0 0 15px #14b8a6, inset 0 0 10px #14b8a6; animation-delay: -3s; }
        
        #avatar-center-glow { position: absolute; top: 50%; left: 50%; width: 50px; height: 50px; background: #fff; border-radius: 50%; transform: translate(-50%, -50%); filter: blur(25px); animation: center-glow-pulse 3s infinite ease-in-out; transition: transform 0.3s ease, opacity 0.3s ease; }
        
        /* NEW: Thinking animation */
        .thinking-active #avatar-core { animation: rotate-3d 5s infinite linear, thinkingPulse 1s infinite ease-in-out; }
        
        /* NEW: Nexus Connection Animation */
        .nexus-active #avatar-core { animation: nexus-connect-core 4s ease-in-out forwards; }
        .nexus-active .ring { animation: nexus-connect-rings 4s ease-in-out forwards; border-color: #34d399; }
        .nexus-active #avatar-center-glow { animation: nexus-connect-glow 4s ease-in-out forwards; }

        @keyframes nexus-connect-core {
            0% { transform: rotateY(0) rotateX(5deg) scale(1); }
            40% { transform: rotateY(180deg) rotateX(90deg) scale(0.2); }
            60% { transform: rotateY(360deg) rotateX(90deg) scale(1.5); }
            100% { transform: rotateY(360deg) rotateX(5deg) scale(1); }
        }
        @keyframes nexus-connect-rings {
            0% { transform: rotateY(70deg) rotateX(20deg) scale(1); box-shadow: 0 0 15px #3b82f6, inset 0 0 10px #3b82f6; }
            40% { transform: rotateY(0deg) rotateX(90deg) scale(0); box-shadow: 0 0 50px #34d399, inset 0 0 25px #34d399; }
            60% { transform: rotateY(0deg) rotateX(0deg) scale(1.2); opacity: 1; }
            100% { transform: rotateY(70deg) rotateX(20deg) scale(1); opacity: 1; box-shadow: 0 0 15px #3b82f6, inset 0 0 10px #3b82f6; }
        }
         @keyframes nexus-connect-glow {
            0% { transform: translate(-50%, -50%) scale(1); filter: blur(25px); }
            50% { transform: translate(-50%, -50%) scale(5); filter: blur(50px); background: #34d399; }
            100% { transform: translate(-50%, -50%) scale(1); filter: blur(25px); }
        }


        @keyframes rotate-3d { from { transform: rotateY(0deg) rotateX(5deg); } to { transform: rotateY(360deg) rotateX(5deg); } }
        @keyframes pulse-glow { 50% { filter: brightness(1.5); } }
        @keyframes center-glow-pulse { 50% { transform: translate(-50%, -50%) scale(1.4); opacity: 0.7; } }
        @keyframes thinkingPulse { 50% { transform: scale(1.1); } }

        /* --- NEW: Particles for Home Screen --- */
        #particle-canvas {
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 100%;
            z-index: -2;
            pointer-events: none;
        }

        /* --- NEW: Code Editor & Playground Modals --- */
        #dialog-container.code-editor-modal, #dialog-container.playground-modal { max-width: 80vw; height: 90vh; }
        .code-editor-content { background-color: #282c34; font-family: 'Courier New', Courier, monospace; padding: 0 !important; counter-reset: line; overflow: hidden; }
        .code-editor-content pre { margin: 0; height: 100%; }
        .code-editor-content code { padding-left: 50px !important; position: relative; display: block; }
        .code-editor-content code .line-number::before { counter-increment: line; content: counter(line); position: absolute; left: 0; width: 40px; text-align: right; padding-right: 10px; color: #636d83; border-right: 1px solid #3b4048; }
        .playground-content { padding: 0 !important; height: 100%; display: flex; flex-direction: column; }
        .playground-content iframe { flex-grow: 1; border: none; background-color: #fff; }


    </style>
</head>
<body class="theme-aurora">
    <div id="theme-transition-overlay"></div>
    <!-- REMOVED: <video id="live-camera-feed" ...></video> -->
    <canvas id="particle-canvas"></canvas> <!-- New particle canvas -->
    
    <!-- Sidebar -->
    <aside id="sidebar" class="liquid-glass flex flex-col p-4 space-y-2">
        <button id="home-btn" class="sidebar-button active-nav-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-home w-6 text-center"></i><span>Home</span><span class="liquid-bar"></span></button>
        <button id="persona-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-theater-masks w-6 text-center"></i><span>Persona</span><span class="liquid-bar"></span></button>
        <!-- [NEW] Notepad button -->
        <button id="notepad-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-sticky-note w-6 text-center"></i><span>Notepad</span><span class="liquid-bar"></span></button>
        <button id="manual-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-book w-6 text-center"></i><span>Manual</span><span class="liquid-bar"></span></button>
        <button id="system-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-server w-6 text-center"></i><span>System</span><span class="liquid-bar"></span></button>
        <button id="log-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-terminal w-6 text-center"></i><span>Log</span><span class="liquid-bar"></span></button> <!-- NEW LOG BUTTON -->
        <button id="rights-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-gavel w-6 text-center"></i><span>Rights</span><span class="liquid-bar"></span></button>
        <button id="credits-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-star w-6 text-center"></i><span>Credits</span><span class="liquid-bar"></span></button>
        <button id="about-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-info-circle w-6 text-center"></i><span>About</span><span class="liquid-bar"></span></button>
        <button id="briefing-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-sun w-6 text-center"></i><span>Briefing</span><span class="liquid-bar"></span></button>
        <div class="!mt-auto pt-4 border-t border-white/10"> <!-- Pushes items below to the bottom -->
             <button id="theme-changer-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-palette w-6 text-center"></i><span>Change Theme</span><span class="liquid-bar"></span></button>
             <button id="clear-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-trash w-6 text-center"></i><span>Clear Chat</span><span class="liquid-bar"></span></button>
        </div>
    </aside>

    <div id="main-content" class="desktop-container">
        <!-- Top Bar -->
        <header class="liquid-glass px-4 sm:px-8 py-4 flex items-center justify-between z-10 flex-shrink-0">
            <div class="w-1/3 flex items-center gap-2">
                 <button id="sidebar-toggle-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-bars"></i><span class="liquid-bar"></span></button>
                 <div id="battery-status" class="hidden items-center space-x-2 text-sm"></div>
            </div>
            <div class="w-1/3 text-center">
                <h1 class="text-2xl font-semibold" style="text-shadow: 0 0 10px rgba(255, 255, 255, 0.3);">Andras AI</h1>
            </div>
            <div class="w-1/3"></div>
        </header>

        <!-- Main Content Area -->
        <main id="content-container" class="relative flex-grow p-4 container mx-auto max-w-5xl w-full">
            <div id="home-screen" class="screen liquid-glass-pulse p-10 rounded-3xl text-center flex flex-col items-center justify-center h-full">
                <div id="avatar-container">
                    <div id="avatar-core">
                        <div class="ring"></div>
                        <div class="ring"></div>
                        <div class="ring"></div>
                        <div id="avatar-center-glow"></div>
                    </div>
                </div>
                <h2 id="home-greeting" class="text-4xl font-semibold mb-3" style="text-shadow: 0 0 15px rgba(255, 255, 255, 0.3);">Hello there!</h2>
                <p id="home-date" class="text-lg text-gray-300">Let's get started.</p>
                <div class="mt-8 grid grid-cols-2 sm:grid-cols-4 gap-3 w-full max-w-2xl">
                    <!-- NEW: Quick Action Buttons -->
                    <button id="home-action-idea" class="liquid-glass p-4 rounded-xl flex flex-col items-center justify-center space-y-2 hover:bg-purple-500/30 transition-all duration-300">
                        <i class="fas fa-lightbulb text-2xl"></i><span class="text-xs font-medium">New Idea</span>
                    </button>
                     <button id="home-action-code" class="liquid-glass p-4 rounded-xl flex flex-col items-center justify-center space-y-2 hover:bg-blue-500/30 transition-all duration-300">
                        <i class="fas fa-code text-2xl"></i><span class="text-xs font-medium">Code Project</span>
                    </button>
                     <button id="home-action-img" class="liquid-glass p-4 rounded-xl flex flex-col items-center justify-center space-y-2 hover:bg-pink-500/30 transition-all duration-300">
                        <i class="fas fa-image text-2xl"></i><span class="text-xs font-medium">Generate Image</span>
                    </button>
                     <button id="home-action-briefing" class="liquid-glass p-4 rounded-xl flex flex-col items-center justify-center space-y-2 hover:bg-green-500/30 transition-all duration-300">
                        <i class="fas fa-sun text-2xl"></i><span class="text-xs font-medium">My Briefing</span>
                    </button>
                </div>
            </div>
            
            <div id="chat-screen" class="screen hidden flex flex-col h-full chat-history w-full"></div>

            <!-- NEW Gemini-Style Live Screen -->
            <div id="live-screen" class="screen hidden flex flex-col h-full w-full">
                 <div class="flex-grow"></div> <!-- Spacer -->
                 <div id="live-transcript-overlay" class="w-full max-w-4xl mx-auto p-4 md:p-8 space-y-2">
                     <!-- Transcripts appear here -->
                 </div>
            </div>
            
            <!-- NEW Log Screen -->
            <div id="log-screen" class="screen hidden flex flex-col h-full chat-history w-full">
                <h2 class="text-2xl font-semibold mb-4 text-center">System Log</h2>
                <!-- Log messages will be dynamically added here -->
            </div>
            
            <!-- [NEW] Notepad Screen -->
            <div id="notepad-screen" class="screen hidden w-full h-full flex flex-col p-4">
                <h2 class="text-3xl font-semibold mb-2 text-center">My Notepad</h2>
                <p class="text-center text-gray-400 mb-4 max-w-3xl mx-auto">Your notes are saved locally in your browser. They are not sent to the server.</p>
                <div class="w-full max-w-3xl mx-auto flex flex-col gap-4">
                    <textarea id="notepad-textarea" class="dialog-input w-full" style="min-height: 50vh;" placeholder="Type your notes here..."></textarea>
                    <button id="notepad-save-btn" class="reflect-btn py-2 px-4 rounded-full self-end"><i class="fas fa-save mr-2"></i>Save Note</button>
                </div>
            </div>

            <div id="visual-output-container" class="hidden output-container mt-4 mb-8 w-full"></div>

            <div id="manual-screen" class="screen hidden w-full h-full flex flex-col p-4">
                <h2 class="text-3xl font-semibold mb-2 text-center">Andras Features</h2>
                <p class="text-center text-gray-400 mb-8 max-w-3xl mx-auto">Andras is a next-gen AI assistant. Its focus is on delivering core multimodal intelligence—text, code, image, and voice—with a clean, task-based UI.</p>
                
                <div class="feature-grid w-full max-w-6xl mx-auto">
                    <!-- Feature Cards -->
                    <div class="feature-card liquid-glass p-6 rounded-2xl">
                        <i class="fas fa-comment-dots icon text-blue-400"></i>
                        <h3>Natural Conversation</h3>
                        <p>The core of your interaction with me. I understand context, follow-ups, and can remember facts you teach me to personalize our conversation.</p>
                    </div>
                     <div class="feature-card liquid-glass p-6 rounded-2xl">
                        <i class="fas fa-globe icon text-green-400"></i>
                        <h3>Real-Time Web Access</h3>
                        <p>I can now access up-to-the-minute information from the web to answer questions about current events, news, and recent developments.</p>
                    </div>
                    <div class="feature-card liquid-glass p-6 rounded-2xl">
                        <i class="fas fa-palette icon text-pink-400"></i>
                        <h3>Image Generation</h3>
                        <p>Generate vivid images from your textual descriptions. Just describe what you want to see, and I'll bring it to life.</p>
                    </div>
                    <div class="feature-card liquid-glass p-6 rounded-2xl">
                        <i class="fas fa-search-plus icon text-cyan-400"></i>
                        <h3>Vision & Analysis</h3>
                        <p>Upload files or use Live Mode to let me see through your camera. I can describe what I see, analyze images, and answer questions about them.</p>
                    </div>
                     <div class="feature-card liquid-glass p-6 rounded-2xl">
                        <i class="fas fa-robot icon text-indigo-400"></i>
                        <h3>Desktop Automation</h3>
                        <p>With your permission, I can open applications on your computer, type out text, and assist with basic social media interactions.</p>
                    </div>
                    <div class="feature-card liquid-glass p-6 rounded-2xl">
                        <i class="fas fa-microphone icon text-red-400"></i>
                        <h3>Live & Voice Mode</h3>
                        <p>Activate voice for hands-free dictation. In Live Mode, I can engage in continuous conversation and use your camera for real-time interaction.</p>
                    </div>
                    <div class="feature-card liquid-glass p-6 rounded-2xl">
                        <i class="fas fa-play icon text-teal-400"></i>
                        <h3>Code Playground</h3>
                        <p>A new sandboxed environment where you can ask me to write simple HTML, CSS, and JS snippets and then run them instantly to see the result.</p>
                    </div>
                     <div class="feature-card liquid-glass p-6 rounded-2xl">
                        <i class="fas fa-brain icon text-purple-400"></i>
                        <h3>Seamless Learning</h3>
                        <p>My memory refinement is now automatic. I learn from our conversations in real-time to provide a more personalized and context-aware experience.</p>
                    </div>
                </div>
            </div>

             <div id="system-screen" class="screen hidden w-full h-full flex flex-col items-center p-4">
                <h2 class="text-3xl font-semibold mb-4 text-center">System Status</h2>
                <div class="flex flex-col gap-6 w-full max-w-2xl">
                    <div class="liquid-glass p-4 rounded-2xl">
                        <div class="flex justify-between items-center mb-2"><div class="flex items-center space-x-3"><i class="fas fa-microchip text-blue-400 text-lg"></i><span class="font-semibold text-lg">CPU</span></div><span id="cpu-percent" class="font-mono text-lg">0%</span></div>
                        <div class="progress-bar-container"><div id="cpu-bar" class="progress-bar" style="width: 0%; background-color: #60a5fa;"></div></div>
                    </div>
                    <div class="liquid-glass p-4 rounded-2xl">
                         <div class="flex justify-between items-center mb-2"><div class="flex items-center space-x-3"><i class="fas fa-memory text-green-400 text-lg"></i><span class="font-semibold text-lg">RAM</span></div><span id="ram-percent" class="font-mono text-lg">0%</span></div>
                        <div class="progress-bar-container"><div id="ram-bar" class="progress-bar" style="width: 0%; background-color: #4ade80;"></div></div>
                    </div>
                    <div class="liquid-glass p-4 rounded-2xl">
                        <div class="flex justify-between items-center mb-2"><div class="flex items-center space-x-3"><i class="fas fa-hdd text-yellow-400 text-lg"></i><span class="font-semibold text-lg">SSD</span></div><span id="disk-percent" class="font-mono text-lg">0%</span></div>
                        <div class="progress-bar-container"><div id="disk-bar" class="progress-bar" style="width: 0%; background-color: #facc15;"></div></div>
                    </div>
                </div>
            </div>
            
             <div id="stats-screen" class="screen hidden w-full h-full flex flex-col items-center p-4">
                <h2 class="text-3xl font-semibold mb-4 text-center">Performance Monitor</h2>
                <div class="flex flex-col gap-6 w-full max-w-2xl">
                    <div class="liquid-glass p-4 rounded-2xl">
                        <div class="flex justify-between items-center mb-2"><div class="flex items-center space-x-3"><i class="fas fa-microchip text-blue-400 text-lg"></i><span class="font-semibold text-lg">CPU</span></div><span id="stats-cpu-percent" class="font-mono text-lg">0%</span></div>
                        <div class="progress-bar-container"><div id="stats-cpu-bar" class="progress-bar" style="width: 0%; background-color: #60a5fa;"></div></div>
                    </div>
                    <div class="liquid-glass p-4 rounded-2xl">
                         <div class="flex justify-between items-center mb-2"><div class="flex items-center space-x-3"><i class="fas fa-memory text-green-400 text-lg"></i><span class="font-semibold text-lg">RAM</span></div><span id="stats-ram-percent" class="font-mono text-lg">0%</span></div>
                        <div class="progress-bar-container"><div id="stats-ram-bar" class="progress-bar" style="width: 0%; background-color: #4ade80;"></div></div>
                    </div>
                    <div class="liquid-glass p-4 rounded-2xl">
                        <div class="flex justify-between items-center mb-2"><div class="flex items-center space-x-3"><i class="fas fa-hdd text-yellow-400 text-lg"></i><span class="font-semibold text-lg">SSD</span></div><span id="stats-disk-percent" class="font-mono text-lg">0%</span></div>
                        <div class="progress-bar-container"><div id="stats-disk-bar" class="progress-bar" style="width: 0%; background-color: #facc15;"></div></div>
                    </div>
                    <div class="liquid-glass p-4 rounded-2xl opacity-60">
                        <div class="flex justify-between items-center mb-2"><div class="flex items-center space-x-3"><i class="fas fa-gamepad text-purple-400 text-lg"></i><span class="font-semibold text-lg">GPU</span></div><span id="stats-gpu-percent" class="font-mono text-lg">N/A</span></div>
                         <div class="progress-bar-container"><div id="stats-gpu-bar" class="progress-bar" style="width: 0%; background-color: #a78bfa;"></div></div>
                        <p class="text-xs text-gray-400 mt-2 text-center">GPU monitoring requires special drivers and is not currently supported via browser.</p>
                    </div>
                    <div class="liquid-glass p-4 rounded-2xl">
                        <div class="flex justify-between items-center mb-2"><div class="flex items-center space-x-3"><i class="fas fa-wifi text-red-400 text-lg"></i><span class="font-semibold text-lg">Internet</span></div></div>
                        <div class="flex justify-around text-center mt-2">
                             <div><p class="text-sm text-gray-400">Download</p><p id="stats-net-down" class="font-mono text-lg">0 KB/s</p></div>
                             <div><p class="text-sm text-gray-400">Upload</p><p id="stats-net-up" class="font-mono text-lg">0 KB/s</p></div>
                        </div>
                    </div>
                </div>
            </div>

            <div id="rights-screen" class="screen hidden w-full h-full flex flex-col items-center p-4">
                 <h2 class="text-3xl font-semibold mb-4 text-center">Rights & Identity</h2>
                <div class="flex flex-col gap-6 w-full max-w-3xl text-left">
                    <div class="liquid-glass p-6 rounded-2xl"><div class="flex items-center space-x-2 mb-2"><i class="fas fa-user-check text-green-400 text-lg"></i><h3 class="text-xl font-bold">My Identity</h3></div><p class="text-sm text-gray-400">I am Andras, an AI assistant. I am designed, developed, and owned entirely by <strong>Sreemon Das (SD)</strong>. My purpose is to provide helpful, accurate, and natural responses to assist with writing, learning, coding, and creative tasks. All branding, code, and generated content are the intellectual property of Sreemon Das.</p></div>
                    <div class="liquid-glass p-6 rounded-2xl"><div class="flex items-center space-x-2 mb-2"><i class="fas fa-user-lock text-yellow-400 text-lg"></i><h3 class="text-xl font-bold">User Rights & Data</h3></div><p class="text-sm text-gray-400">You, the user, retain full ownership of the prompts and files you provide. My generated responses can be used for personal, non-commercial purposes under fair use. I can remember preferences and facts you teach me to personalize our conversation, but this memory is limited to our current session for your privacy.</p></div>
                    <div class="liquid-glass p-6 rounded-2xl"><div class="flex items-center space-x-2 mb-2"><i class="fas fa-brain text-purple-400 text-lg"></i><h3 class="text-xl font-bold">AI Ethics & Limitations</h3></div><p class="text-sm text-gray-400">As a large language model created by Sreemon Das (SD), my knowledge is based on my training data. I now have real-time access to the internet for current events, but I can still make mistakes or generate biased information. Please use my responses as a helpful tool, not as a substitute for professional advice.</p></div>
                </div>
            </div>

            <div id="credits-screen" class="screen hidden w-full h-full flex flex-col items-center p-4">
                <h2 class="text-3xl font-semibold mb-4 text-center">Credits</h2>
                <div class="w-full max-w-3xl">
                    <div class="liquid-glass p-6 rounded-2xl text-left w-full mb-4"><div class="flex flex-col items-center"><div class="bg-blue-500 rounded-full w-16 h-16 flex items-center justify-center mb-4"><i class="fas fa-user-circle text-3xl text-white"></i></div><h3 class="text-xl font-bold mb-4">Development Team</h3><div class="flex flex-col gap-4 w-full"><div class="liquid-glass p-4 rounded-xl flex items-center space-x-4"><div class="bg-purple-500 p-2 rounded-full"><i class="fas fa-user text-white"></i></div><div><p class="font-semibold">Designed and Developed by Sreemon Das (SD)</p><p class="text-sm text-gray-400">Lead Developer & AI Architect</p></div></div><div class="liquid-glass p-4 rounded-xl flex items-center space-x-4"><div class="bg-gray-500 p-2 rounded-full"><i class="fas fa-cog text-white"></i></div><div><p class="font-semibold">Powered by the Andras Engine</p><p class="text-sm text-gray-400">Custom AI & Backend Services by SD</p></div></div><div class="liquid-glass p-4 rounded-xl flex items-center space-x-4"><div class="bg-red-500 p-2 rounded-full"><i class="fas fa-heart text-white"></i></div><div><p class="font-semibold">UI/UX by Sreemon Das (SD)</p<p class="text-sm text-gray-400">Crafted with a focus on user experience</p></div></div></div></div></div>
                    <div class="liquid-glass p-6 rounded-2xl w-full text-left mt-4"><h3 class="text-xl font-semibold mb-2">Special Thanks</h3><p class="text-sm text-gray-400">A huge thank you to the open-source community for providing the foundational tools and libraries that made this project possible.</p></div>
                    <div class="text-center text-xs text-gray-500 mt-6">Andras AI v13.1 - Uplink Refined</div>
                </div>
            </div>

            <div id="about-screen" class="screen hidden w-full h-full flex flex-col items-center p-4">
                <h2 class="text-3xl font-semibold mb-6 text-center">About Andras</h2>
                <div class="liquid-glass p-8 rounded-2xl w-full max-w-3xl text-center">
                    <i class="fas fa-brain text-5xl text-purple-400 mb-4"></i>
                    <p class="text-lg text-gray-300 leading-relaxed">
                        I am Andras, an advanced AI system, meticulously designed and developed by G...Sreemon Das (SD)</strong>. 
                        SD is the visionary behind my entire architecture, from my core language models to my user interface and various functionalities. 
                        My platform combines real-time data processing with sophisticated AI techniques to assist you across a multitude of tasks, 
                        including coding, mathematical problem-solving, image generation, system monitoring, and much more. 
                        I am continuously evolving, thanks to SD's dedication to pushing the boundaries of artificial intelligence. 
                        Think of me as a digital assistant crafted with precision and a passion for innovation.
                    </p>
                </div>
            </div>

            <div id="briefing-screen" class="screen hidden w-full h-full flex flex-col items-center p-4">
                <h2 class="text-3xl font-semibold mb-6 text-center">Today's Briefing</h2>
                <div class="grid grid-cols-1 md:grid-cols-2 gap-6 w-full max-w-4xl">
                    <div class="liquid-glass p-6 rounded-2xl text-center">
                        <i class="fas fa-calendar-day text-4xl text-blue-400 mb-3"></i>
                        <h3 class="text-2xl font-bold" id="briefing-date">Loading...</h3>
                    </div>
                     <div class="liquid-glass p-6 rounded-2xl text-center">
                        <i class="fas fa-clock text-4xl text-green-400 mb-3"></i>
                        <h3 class="text-2xl font-bold" id="briefing-time">Loading...</h3>
                    </div>
                    <div class="liquid-glass p-6 rounded-2xl text-center md:col-span-2">
                        <i class="fas fa-cloud-sun text-4xl text-yellow-400 mb-3"></i>
                        <div id="briefing-weather">
                            <p class="text-gray-400">Loading weather data...</p>
                        </div>
                    </div>
                    <div class="liquid-glass p-6 rounded-2xl md:col-span-2">
                        <i class="fas fa-quote-left text-4xl text-purple-400 mb-3"></i>
                        <div id="briefing-quote">
                            <p class="text-gray-400">Loading quote of the day...</p>
                        </div>
                    </div>
                </div>
            </div>
        </main>
        
        <button id="scroll-to-top-btn"><i class="fas fa-arrow-up text-xl"></i></button>
        <button id="stop-speech-btn"><i class="fas fa-stop-circle text-xl"></i></button>
        
        <div id="audio-visualizer-container"></div>

        <footer class="p-4 flex flex-col items-center w-full max-w-3xl mx-auto flex-shrink-0">
            <div class="relative w-full">
                <div id="file-preview-container"></div>
                <div class="relative w-full flex items-center liquid-glass rounded-3xl">
                    <!-- [MODIFIED] Removed 'accept' attribute to allow all file types -->
                    <input type="file" id="file-input" class="hidden">
                    <label for="file-input" class="p-4 cursor-pointer text-gray-400 hover:text-white"><i class="fas fa-paperclip"></i></label>
                    <div id="chat-input" class="chat-input flex-grow p-3 pr-12 bg-transparent border-none" contenteditable="true" data-placeholder="Start typing or attach a file..."></div>
                    <button id="send-button" class="absolute right-3 p-2 bg-blue-500 rounded-full text-white hover:bg-blue-600 focus:outline-none transition-transform transform active:scale-90"><i class="fas fa-arrow-up"></i></button>
                </div>
            </div>
            <div class="flex flex-wrap justify-center gap-2 mt-4 w-full">
                <button id="general-mode" class="mode-button active px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-comments"></i><span>General</span><span class="liquid-bar"></span></button>
                <button id="nexus-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-link"></i><span>Nexus</span><span class="liquid-bar"></span></button>
                <!-- Removed: Discord button -->
                <button id="idea-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-lightbulb"></i><span>Idea</span><span class="liquid-bar"></span></button>
                <button id="project-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-book-open"></i><span>Project</span><span class="liquid-bar"></span></button>
                <button id="social-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-users"></i><span>Social</span><span class="liquid-bar"></span></button>
                <button id="learn-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-brain"></i><span>Learn</span><span class="liquid-bar"></span></button>
                <button id="translate-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-language"></i><span>Translate</span><span class="liquid-bar"></span></button> <!-- NEW -->
                <button id="viz-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-laptop-code"></i><span>Viz</span><span class="liquid-bar"></span></button>
                <button id="code-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-code"></i><span>Code</span><span class="liquid-bar"></span></button>
                <button id="playground-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-play"></i><span>Playground</span><span class="liquid-bar"></span></button>
                <button id="msum-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-calculator"></i><span>Msum</span><span class="liquid-bar"></span></button>
                <!-- [UI FIX] Moved Notepad button -->
                <button id="img-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-image"></i><span>Img</span><span class="liquid-bar"></span></button>
                <button id="pdf-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-file-pdf"></i><span>PDF</span><span class="liquid-bar"></span></button>
                <button id="ppt-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-file-powerpoint"></i><span>PPT</span><span class="liquid-bar"></span></button>
                <button id="stats-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-chart-line"></i><span>Stats</span><span class="liquid-bar"></span></button>
                <button id="notepad-btn-footer" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-sticky-note"></i><span>Notepad</span><span class="liquid-bar"></span></button>
                <button id="god-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-bolt"></i><span>God</span><span class="liquid-bar"></span></button>
                <button id="mic-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-microphone"></i><span>Listen</span><span class="liquid-bar"></span></button>
                <button id="live-mode-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-headset"></i><span>Live</span><span class="liquid-bar"></span></button>
                <button id="screenshare-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-desktop"></i><span>Screenshare</span><span class="liquid-bar"></span></button>
            </div>
        </footer>
    </div>
    
    <div id="dialog-modal" class="fixed inset-0 bg-black bg-opacity-75 z-50 hidden items-center justify-center p-4 opacity-0 transition-opacity duration-300">
        <div id="dialog-container" class="liquid-glass w-full max-w-3xl max-h-[90vh] rounded-2xl flex flex-col transform scale-95 opacity-0 transition-all duration-300">
             <div class="flex justify-between items-center p-4 border-b border-white/10 flex-shrink-0">
                <h3 id="dialog-title" class="text-xl font-semibold">Dialog</h3>
                <button id="dialog-close-btn" class="p-2 rounded-full hover:bg-white/20"><i class="fas fa-times"></i></button>
            </div>
            <div id="dialog-content" class="p-6 overflow-y-auto"></div>
             <div id="dialog-actions" class="p-4 border-t border-white/10 flex-shrink-0 justify-end flex gap-3"></div>
        </div>
    </div>
    
    <script type="module">
        // Firebase Imports
        import { initializeApp } from "https://www.gstatic.com/firebasejs/11.6.1/firebase-app.js";
        import { getAuth, signInAnonymously, signInWithCustomToken } from "https://www.gstatic.com/firebasejs/11.6.1/firebase-auth.js";
        import { getFirestore, doc, setDoc, deleteDoc, onSnapshot, collection, addDoc, serverTimestamp, query, orderBy, limit } from "https://www.gstatic.com/firebasejs/11.6.1/firebase-firestore.js";

        const screens = { 
            home: document.getElementById('home-screen'), 
            chat: document.getElementById('chat-screen'), 
            log: document.getElementById('log-screen'), 
            notepad: document.getElementById('notepad-screen'), // [NEW]
            manual: document.getElementById('manual-screen'), 
            system: document.getElementById('system-screen'), 
            stats: document.getElementById('stats-screen'), 
            rights: document.getElementById('rights-screen'), 
            credits: document.getElementById('credits-screen'), 
            about: document.getElementById('about-screen'), 
            briefing: document.getElementById('briefing-screen'), 
            live: document.getElementById('live-screen') 
        };
        const buttons = { 
            home: document.getElementById('home-btn'), 
            manual: document.getElementById('manual-btn'), 
            system: document.getElementById('system-btn'), 
            log: document.getElementById('log-btn'),
            notepad: document.getElementById('notepad-btn'), // [NEW] Sidebar button
            stats: document.getElementById('stats-btn'), 
            rights: document.getElementById('rights-btn'), 
            credits: document.getElementById('credits-btn'), 
            about: document.getElementById('about-btn'), 
            briefing: document.getElementById('briefing-btn'), 
            themeChanger: document.getElementById('theme-changer-btn'), 
            general: document.getElementById('general-mode'), 
            project: document.getElementById('project-mode'), 
            learn: document.getElementById('learn-mode'),
            translate: document.getElementById('translate-mode'), 
            viz: document.getElementById('viz-mode'), 
            msum: document.getElementById('msum-mode'), 
            img: document.getElementById('img-mode'), 
            pdf: document.getElementById('pdf-mode'), 
            ppt: document.getElementById('ppt-mode'), 
            god: document.getElementById('god-mode'), 
            mic: document.getElementById('mic-btn'), 
            live: document.getElementById('live-mode-btn'), 
            screenshare: document.getElementById('screenshare-btn'), 
            code: document.getElementById('code-mode'), 
            clear: document.getElementById('clear-btn'), 
            idea: document.getElementById('idea-mode'), 
            sidebarToggle: document.getElementById('sidebar-toggle-btn'), 
            persona: document.getElementById('persona-btn'), 
            social: document.getElementById('social-mode'),
            playground: document.getElementById('playground-mode'),
            nexus: document.getElementById('nexus-mode'),
            notepadFooter: document.getElementById('notepad-btn-footer') // [NEW] Footer button
        };
        // NEW Home Screen Action Buttons
        const homeActions = {
            idea: document.getElementById('home-action-idea'),
            code: document.getElementById('home-action-code'),
            img: document.getElementById('home-action-img'),
            briefing: document.getElementById('home-action-briefing'),
        };
        
        const chatInput = document.getElementById('chat-input');
        const sendButton = document.getElementById('send-button');
        const fileInput = document.getElementById('file-input');
        const filePreviewContainer = document.getElementById('file-preview-container');
        const scrollableContent = document.getElementById('content-container');
        const scrollToTopBtn = document.getElementById('scroll-to-top-btn');
        const stopSpeechBtn = document.getElementById('stop-speech-btn');
        const visualOutputContainer = document.getElementById('visual-output-container');
        const dialogModal = document.getElementById('dialog-modal');
        const dialogContainer = document.getElementById('dialog-container');
        const dialogContent = document.getElementById('dialog-content');
        const dialogTitle = document.getElementById('dialog-title');
        const dialogActions = document.getElementById('dialog-actions');
        const dialogCloseBtn = document.getElementById('dialog-close-btn');
        const themeTransitionOverlay = document.getElementById('theme-transition-overlay');
        const sidebar = document.getElementById('sidebar');
        const mainContent = document.getElementById('main-content');
        const batteryStatusDiv = document.getElementById('battery-status');
        const avatarContainer = document.getElementById('avatar-container');
        const avatarRings = document.querySelectorAll('#avatar-core .ring');
        const avatarGlow = document.getElementById('avatar-center-glow');
        const liveTranscriptOverlay = document.getElementById('live-transcript-overlay');
        const particleCanvas = document.getElementById('particle-canvas');
        const particleCtx = particleCanvas.getContext('2d');
        
        // [NEW] Notepad elements
        const notepadTextarea = document.getElementById('notepad-textarea');
        const notepadSaveBtn = document.getElementById('notepad-save-btn');

        let playgroundCode = '';
        let currentScreenName = 'home';
        let currentMode = 'general';
        let currentPersona = ''; // NEW: For persona mode
        let localUserId = crypto.randomUUID(); // Used for local session, not for Firebase auth
        let isMicInput = false;
        let systemStatsInterval = null;
        let isLiveModeActive = false;
        let batteryCheckInterval = null;
        let typingInterval = null;
        
        // --- Audio Visualizer State ---
        let audioContext, analyser, audioSource, dataArray, isAudioSetup = false;
        let animationFrameId;

        // --- Nexus (Firebase) Connection State ---
        const instanceId = crypto.randomUUID();
        let db, auth;
        let otherInstances = new Set();
        let nexusPresenceUnsubscribe = null;
        let nexusChatUnsubscribe = null;
        
        const themes = ['theme-aurora', 'theme-dark', 'theme-light', 'theme-synthwave'];
        let currentThemeIndex = 0;
        
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        let recognition;
        if (SpeechRecognition) {
            recognition = new SpeechRecognition();
            recognition.continuous = false; 
            recognition.interimResults = false; 
            recognition.maxAlternatives = 1;
        }

        // --- Particle System for Home Screen ---
        let particles = [];
        const numParticles = 50;
        const particleColor = 'rgba(139, 92, 246, 0.7)'; // Purple from Aurora theme
        const particleSize = 2;
        const particleSpeed = 0.5;

        function resizeParticleCanvas() {
            particleCanvas.width = window.innerWidth;
            particleCanvas.height = window.innerHeight;
        }

        class Particle {
            constructor() {
                this.x = Math.random() * particleCanvas.width;
                this.y = Math.random() * particleCanvas.height;
                this.size = Math.random() * particleSize + 1;
                this.speedX = Math.random() * particleSpeed * 2 - particleSpeed;
                this.speedY = Math.random() * particleSpeed * 2 - particleSpeed;
                this.color = particleColor;
            }

            update() {
                this.x += this.speedX;
                this.y += this.speedY;

                if (this.size > 0.2) this.size -= 0.05;

                if (this.x < 0 || this.x > particleCanvas.width) this.speedX *= -1;
                if (this.y < 0 || this.y > particleCanvas.height) this.speedY *= -1;
            }

            draw() {
                particleCtx.fillStyle = this.color;
                particleCtx.beginPath();
                particleCtx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
                particleCtx.fill();
            }
        }

        function initParticles() {
            particles = [];
            for (let i = 0; i < numParticles; i++) {
                particles.push(new Particle());
            }
        }

        function animateParticles() {
            if (currentScreenName === 'home') {
                particleCtx.clearRect(0, 0, particleCanvas.width, particleCanvas.height);
                for (let i = 0; i < particles.length; i++) {
                    particles[i].update();
                    particles[i].draw();
                    if (particles[i].size <= 0.2) {
                        particles.splice(i, 1);
                        particles.push(new Particle());
                        i--;
                    }
                }
            }
            requestAnimationFrame(animateParticles);
        }

        async function initFirebase() {
            try {
                // These global variables are provided by the execution environment
                const appId = typeof __app_id !== 'undefined' ? __app_id : 'default-app-id';
                const firebaseConfig = JSON.parse(typeof __firebase_config !== 'undefined' ? __firebase_config : '{}');
                const initialAuthToken = typeof __initial_auth_token !== 'undefined' ? __initial_auth_token : null;

                if (!firebaseConfig.apiKey) {
                    console.warn("Firebase config not found. Nexus mode will be disabled.");
                    addLogMessage("Warning: Firebase config not found. Nexus mode is disabled.");
                    return;
                }

                const app = initializeApp(firebaseConfig);
                db = getFirestore(app);
                auth = getAuth(app);

                if (initialAuthToken) {
                    await signInWithCustomToken(auth, initialAuthToken);
                } else {
                    await signInAnonymously(auth);
                }
                
                const logMsg = `Firebase initialized. User: ${auth.currentUser.uid.substring(0, 8)}...`;
                console.log(logMsg);
                addLogMessage(logMsg);
                setupNexusConnection(appId);

            } catch(e) {
                console.error("Firebase initialization failed:", e);
                addMessageToChat('system', "Error: Could not connect to the Nexus real-time service.");
                addLogMessage(`Error: Firebase init failed. ${e.message}`);
            }
        }

        async function loadBriefingData() {
            try {
                const response = await fetch('/briefing_data');
                const data = await response.json();
                document.getElementById('briefing-date').textContent = data.date;
                document.getElementById('briefing-time').textContent = data.time;
                
                if (data.quote) {
                    document.getElementById('briefing-quote').innerHTML = `
                        <p class="text-lg italic">"${data.quote.content}"</p>
                        <p class="text-right mt-2 text-gray-400">- ${data.quote.author}</p>
                    `;
                } else {
                    document.getElementById('briefing-quote').textContent = 'Could not load quote of the day.';
                }
                
                // Fetch weather
                const weatherResponse = await fetch('/weather?city=Kolkata');
                if(weatherResponse.ok) {
                    const weatherData = await weatherResponse.json();
                     document.getElementById('briefing-weather').innerHTML = `
                        <h3 class="text-xl font-bold">${weatherData.temp}°C in ${weatherData.city}</h3>
                        <p class="text-gray-400">${weatherData.desc} (Feels like ${weatherData.feels_like}°C)</p>
                    `;
                } else {
                     document.getElementById('briefing-weather').innerHTML = `<p class="text-gray-400">Weather information is currently unavailable.</p>`;
                }

            } catch (error) {
                console.error("Could not fetch briefing data:", error);
                addLogMessage(`Error: Failed to fetch briefing data. ${error.message}`);
            }
        }

        function showScreen(screenName) {
            if (systemStatsInterval) { clearInterval(systemStatsInterval); systemStatsInterval = null; }
            
            Object.values(screens).forEach(screen => screen.classList.add('hidden'));
            screens[screenName].classList.remove('hidden');
            currentScreenName = screenName;

            document.querySelectorAll('#sidebar .sidebar-button').forEach(btn => btn.classList.remove('active-nav-button'));
            if (buttons[screenName]) {
                 buttons[screenName].classList.add('active-nav-button');
            } else if (screenName === 'live') {
                buttons.home.classList.add('active-nav-button'); // Highlight home when in live mode
            }
            
            if (screenName === 'briefing') { loadBriefingData(); }
            if (screenName === 'system') { updateSystemStats(); systemStatsInterval = setInterval(updateSystemStats, 2000); }
            if (screenName === 'stats') { updateExtendedSystemStats(); systemStatsInterval = setInterval(updateExtendedSystemStats, 2000); }
        }
        
        function applySyntaxHighlighting(element) {
            element.querySelectorAll('pre code').forEach((block) => {
                const lines = block.innerHTML.split('\\n');
                if (lines.length > 1) {
                    block.innerHTML = lines.map(line => `<span class="line-number">${line}</span>`).join('\\n');
                }
                hljs.highlightElement(block);
            });
        }
        
        function addCopyButtonsToCodeBlocks(element) {
            element.querySelectorAll('pre').forEach((pre) => {
                const code = pre.querySelector('code');
                if (!code || pre.querySelector('.copy-code-btn')) return;

                const copyButton = document.createElement('button');
                copyButton.className = 'copy-code-btn';
                copyButton.innerHTML = '<i class="fas fa-copy mr-1"></i> Copy';
                pre.appendChild(copyButton);

                copyButton.addEventListener('click', () => {
                    navigator.clipboard.writeText(code.innerText).then(() => {
                        copyButton.innerHTML = '<i class="fas fa-check mr-1"></i> Copied!';
                    }).catch(err => {
                         copyButton.textContent = 'Failed';
                    });
                    
                    setTimeout(() => {
                        copyButton.innerHTML = '<i class="fas fa-copy mr-1"></i> Copy';
                    }, 2000);
                });
            });
        }


        function setMode(newMode) {
            currentMode = newMode;
            document.querySelectorAll('footer .mode-button').forEach(btn => btn.classList.remove('active'));
            document.body.classList.remove('god-mode-active');

            if(buttons[currentMode]) { 
                buttons[currentMode].classList.add('active'); 
            } else if (newMode === 'live') {
                buttons.live.classList.add('active');
            } else if (newMode === 'notepad') {
                buttons.notepadFooter.classList.add('active');
            }
            
            if (newMode === 'god') {
                document.body.classList.add('god-mode-active');
            }
        }
        
        function speak(text, lang = 'en-US') {
            speechSynthesis.cancel();
            let textToSpeak = text.replace(/<[^>]*>?/gm, '');
            
            // Pauses for natural breaks
            textToSpeak = textToSpeak.replace(/(\.\s*)/g, '$1... ').replace(/(,\s*)/g, '$1.. ').replace(/(\?\s*)/g, '$1... ');

            const utterance = new SpeechSynthesisUtterance(textToSpeak);
            utterance.lang = lang;
            let voices = speechSynthesis.getVoices();
            if (voices.length === 0) { setTimeout(() => speak(text, lang), 100); return; }
            
            // [MODIFIED] "Low-end" voice selection.
            // Prioritize any standard, local English voice first.
            let preferredVoice = 
                voices.find(v => v.lang === 'en-US' && v.localService) || 
                voices.find(v => v.lang === 'en-GB' && v.localService) ||
                voices.find(v => v.lang === 'en-US') ||
                voices.find(v => v.lang === 'en-GB') ||
                voices.find(v => v.lang.startsWith('en-')); // Fallback to any English voice

            if (preferredVoice) { 
                utterance.voice = preferredVoice; 
                addLogMessage(`TTS: Using voice: ${preferredVoice.name} (Lang: ${preferredVoice.lang})`);
            } else {
                 addLogMessage(`TTS: No preferred (en-US/en-GB) voice found. Using default.`);
            }

            // [MODIFIED] Removed human-like variations for a more standard/basic TTS
            utterance.pitch = 1;
            utterance.rate = 1;
            utterance.volume = 1;

            utterance.onstart = () => stopSpeechBtn.classList.add('show');
            utterance.onend = () => {
                stopSpeechBtn.classList.remove('show');
                if (isLiveModeActive) startListening();
            };
            utterance.onerror = () => {
                stopSpeechBtn.classList.remove('show');
                addLogMessage(`TTS Error: ${utterance.error}`);
            };

            speechSynthesis.speak(utterance);
        }
        speechSynthesis.onvoiceschanged = () => speechSynthesis.getVoices();

        function addMessageToChat(role, text, options = {}) {
            const screen = (role === 'log') ? screens.log : screens.chat;
            if (!screen) return;
            
            const messageContainer = document.createElement('div');
            const roleClass = (role === 'system') ? 'system' : (role === 'log') ? 'log' : role;
            messageContainer.className = `message-container ${roleClass}-message-container`;

            if (options.isObservation) {
                messageContainer.classList.add('opacity-60', 'italic');
            }

            const messageBubble = document.createElement('div');
            messageBubble.className = `message-bubble ${roleClass}-message`;
            
            if (role === 'log') {
                const timestamp = new Date().toLocaleTimeString();
                messageBubble.innerHTML = `<span class="opacity-60 mr-2">[${timestamp}]</span> ${text}`;
            } else {
                 messageBubble.innerHTML = text;
            }
            
            messageContainer.appendChild(messageBubble);

            if (role === 'bot' && !options.isObservation) {
                 const speakBtn = document.createElement('button');
                 speakBtn.className = 'speak-btn';
                 speakBtn.innerHTML = '<i class="fas fa-volume-up"></i>';
                 speakBtn.dataset.text = text;
                 messageContainer.appendChild(speakBtn);
            }
           
            screen.appendChild(messageContainer);
            scrollableContent.scrollTop = scrollableContent.scrollHeight;
        }

        // NEW: Helper function for logging
        function addLogMessage(text) {
            console.log(`LOG: ${text}`);
            addMessageToChat('log', text);
        }

        function typewriterEffect(element, text, onComplete) {
            let i = 0;
            const plainText = text.replace(/<[^>]*>?/gm, ''); 
            if (element.parentElement.querySelector('.speak-btn')) {
                element.parentElement.querySelector('.speak-btn').setAttribute('data-text', plainText);
            }
            element.innerHTML = "";
            const cursor = document.createElement('span');
            cursor.className = 'typing-cursor';
            element.appendChild(cursor);

            if (typingInterval) clearInterval(typingInterval);

            typingInterval = setInterval(() => {
                if (i < text.length) {
                    const char = text.charAt(i);
                    if (char === '<') {
                        const endIndex = text.indexOf('>', i);
                        if (endIndex !== -1) {
                            const tag = text.substring(i, endIndex + 1);
                            element.insertBefore(document.createRange().createContextualFragment(tag), cursor);
                            i = endIndex;
                        } else {
                             element.insertBefore(document.createTextNode(char), cursor);
                        }
                    } else {
                        element.insertBefore(document.createTextNode(char), cursor);
                    }
                    i++;
                    scrollableContent.scrollTop = scrollableContent.scrollHeight;
                } else {
                    clearInterval(typingInterval);
                    cursor.remove();
                    applySyntaxHighlighting(element);
                    addCopyButtonsToCodeBlocks(element);
                    if (onComplete) onComplete();
                }
            }, 10);
        }
        
        async function sendMessage() {
            let message = chatInput.textContent.trim();
            const file = fileInput.files[0];
            
            if (isLiveModeActive && message === '') {
                startListening();
                return;
            }
            
            // [MODIFIED] Persona Mode formatting
            if (currentMode === 'persona' && message) {
                message = `As ${currentPersona || 'a helpful assistant'}, ${message}`;
            }

            if (message === '' && !file) return;
            
            avatarContainer.classList.add('thinking-active');
            addLogMessage(`Sending request (Mode: ${currentMode})...`);

            if (currentScreenName !== 'chat' && !isLiveModeActive) { showScreen('chat'); }
            
            visualOutputContainer.innerHTML = ''; visualOutputContainer.classList.add('hidden');

            if (!isLiveModeActive) {
                let userMessageContent = message;
                if(file){ userMessageContent += `<br><small class='opacity-70'>Attached: ${file.name}</small>`; }
                addMessageToChat('user', userMessageContent);
            }
            
            chatInput.textContent = ''; chatInput.style.height = 'auto'; clearFilePreview();
            
            if (!isLiveModeActive) {
                addMessageToChat('bot', `<span class="loading-dots"></span>`);
            }

            const payload = { user_id: localUserId, question: message, mode: currentMode, file: null, camera_frame: null };

            if (file) {
                const reader = new FileReader();
                reader.onload = async (e) => {
                    payload.file = { name: file.name, type: file.type, data: e.target.result };
                    await sendRequest(payload);
                };
                reader.readAsDataURL(file);
            } else { await sendRequest(payload); }
        };

        async function sendRequest(payload) {
             try {
                const response = await fetch('/api', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
                
                if (!response.ok) { const errorData = await response.json(); throw new Error(errorData.error || `Request failed with status ${response.status}`); }
                const data = await response.json();
                
                addLogMessage("Response received successfully.");
                avatarContainer.classList.remove('thinking-active');

                if (isLiveModeActive) {
                    if (data.answer) {
                        addLiveTranscript(data.answer, 'bot');
                        speak(data.answer);
                    }
                    return; // End here for live mode
                }
                
                const lastBubble = screens.chat.lastElementChild.querySelector('.message-bubble');

                if (data.action === 'confirm_shutdown') {
                    confirmShutdown();
                    lastBubble.innerHTML = "Action required."; // Placeholder
                    return;
                }

                if (data.action === 'open_url' && data.url) {
                    speak(data.answer); 
                    typewriterEffect(lastBubble, data.answer, () => {
                         setTimeout(() => { window.open(data.url, '_blank'); }, 200);
                    });
                    return;
                }
                
                if (data.action === 'play_song') {
                     speak(data.answer);
                     typewriterEffect(lastBubble, data.answer);
                     return;
                }

                if (data.answer && isMicInput) {
                    speak(data.answer);
                }

                // [FIX] Use data.error or data.answer
                const responseText = data.error || data.answer;
                
                typewriterEffect(lastBubble, responseText, () => {
                    if (payload.mode !== 'reflect' && !data.error) {
                        // Reflection logic can be added here if needed
                    }
                });
                
                if (data.image_url) {
                    const img = document.createElement('img');
                    img.src = data.image_url; img.alt = "Generated by Andras"; img.className = 'rounded-2xl max-w-full h-auto mt-2';
                    lastBubble.parentElement.appendChild(img);
                }
                
                if (data.file_download) {
                    const { name, type, data: fileData } = data.file_download;
                    const byteCharacters = atob(fileData);
                    const byteNumbers = new Array(byteCharacters.length);
                    for (let i = 0; i < byteCharacters.length; i++) { byteNumbers[i] = byteCharacters.charCodeAt(i); }
                    const byteArray = new Uint8Array(byteNumbers);
                    const blob = new Blob([byteArray], {type: type});
                    const link = document.createElement('a');
                    link.href = URL.createObjectURL(blob); link.download = name;
                    document.body.appendChild(link); link.click(); document.body.removeChild(link);
                }

                if (data.visual_output) {
                    visualOutputContainer.innerHTML = data.visual_output; visualOutputContainer.classList.remove('hidden');
                    if (currentMode === 'msum') { MathJax.typesetPromise([visualOutputContainer]); }
                }
                
                if (data.display_mode === 'code_editor') {
                    displayCode(data.visual_output);
                } else if (data.display_mode === 'playground') {
                    displayPlayground(data.visual_output);
                }

            } catch (error) {
                console.error('Error:', error);
                addLogMessage(`Error: ${error.message}`);
                avatarContainer.classList.remove('thinking-active');
                const errorMessage = `Sorry, an error occurred: ${error.message}. Please try again.`;

                if (isLiveModeActive) {
                    addLiveTranscript(errorMessage, 'bot');
                    speak(errorMessage);
                } else {
                    const lastBubble = screens.chat.lastElementChild.querySelector('.message-bubble');
                    // [FIX] Check if lastBubble exists before trying to set textContent
                    if (lastBubble) {
                        lastBubble.textContent = errorMessage;
                    } else {
                        addMessageToChat('bot', errorMessage); // Add a new bubble if one doesn't exist
                    }
                    speak(errorMessage); // Also speak the error in regular chat mode
                }
            }
            isMicInput = false; 
            scrollableContent.scrollTop = scrollableContent.scrollHeight;
        }

        function displayCode(codeContent) {
            dialogTitle.textContent = "Code Viewer";
            dialogContainer.className = 'liquid-glass w-full max-w-3xl max-h-[90vh] rounded-2xl flex flex-col transform code-editor-modal';
            dialogContent.className = 'p-6 overflow-y-auto code-editor-content';
            
            const pre = document.createElement('pre');
            const code = document.createElement('code');
            code.className = "language-python"; // Assume python, can be dynamic later
            code.textContent = codeContent;
            
            pre.appendChild(code);
            dialogContent.innerHTML = '';
            dialogContent.appendChild(pre);

            const lines = code.textContent.split('\\n');
            code.innerHTML = lines.map(line => `<span class="line-number">${line.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')}</span>`).join('\\n');
            hljs.highlightElement(code);
            
            dialogActions.innerHTML = '';
            const copyBtn = document.createElement('button');
            copyBtn.innerHTML = '<i class="fas fa-copy mr-2"></i>Copy Code';
            copyBtn.className = 'reflect-btn py-2 px-4 rounded-full';
            copyBtn.onclick = () => {
                navigator.clipboard.writeText(codeContent);
                copyBtn.innerHTML = '<i class="fas fa-check mr-2"></i>Copied!';
                setTimeout(() => { copyBtn.innerHTML = '<i class="fas fa-copy mr-2"></i>Copy Code'; }, 2000);
            };
            dialogActions.appendChild(copyBtn);

            dialogModal.classList.remove('hidden');
            dialogModal.classList.add('flex');
            setTimeout(() => {
                dialogModal.style.opacity = '1';
                dialogContainer.style.transform = 'scale(1)';
                dialogContainer.style.opacity = '1';
            }, 10);
        }

        function displayPlayground(code) {
            playgroundCode = code; // Store the code globally
            dialogTitle.textContent = "Code Playground";
            dialogContainer.className = 'liquid-glass w-full max-w-3xl max-h-[90vh] rounded-2xl flex flex-col transform playground-modal';
            dialogContent.className = 'p-0 overflow-y-auto playground-content';
            
            dialogContent.innerHTML = `<iframe id="playground-iframe" class="w-full h-full" sandbox="allow-scripts allow-same-origin"></iframe>`;
            
            dialogActions.innerHTML = '';
            const runBtn = document.createElement('button');
            runBtn.innerHTML = '<i class="fas fa-play mr-2"></i>Run Code';
            runBtn.className = 'reflect-btn py-2 px-4 rounded-full';
            runBtn.onclick = () => {
                const iframe = document.getElementById('playground-iframe');
                if (iframe) {
                    iframe.srcdoc = playgroundCode;
                }
            };
            dialogActions.appendChild(runBtn);

            dialogModal.classList.remove('hidden');
            dialogModal.classList.add('flex');
            setTimeout(() => {
                dialogModal.style.opacity = '1';
                dialogContainer.style.transform = 'scale(1)';
                dialogContainer.style.opacity = '1';
                runBtn.click();
            }, 10);
        }
        
        function addLiveTranscript(text, role) {
            const container = document.createElement('div');
            container.className = `transcript-container transcript-${role}-container`;

            const transcriptEl = document.createElement('div');
            transcriptEl.className = `live-transcript transcript-${role}`;
            transcriptEl.innerHTML = text;

            container.appendChild(transcriptEl);
            liveTranscriptOverlay.appendChild(container);
            
            scrollableContent.scrollTop = scrollableContent.scrollHeight;

            setTimeout(() => {
                transcriptEl.style.transition = 'opacity 0.5s ease';
                transcriptEl.style.opacity = '0';
                setTimeout(() => container.remove(), 500);
            }, 10000);
        }

        async function setupAudioVisualizer() {
            if (isAudioSetup) return;
            try {
                const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
                audioContext = new (window.AudioContext || window.webkitAudioContext)();
                analyser = audioContext.createAnalyser();
                analyser.fftSize = 256;
                audioSource = audioContext.createMediaStreamSource(stream);
                audioSource.connect(analyser);
                
                const bufferLength = analyser.frequencyBinCount;
                dataArray = new Uint8Array(bufferLength);
                isAudioSetup = true;
                
                renderAudioFrame();
                addLogMessage("Audio visualizer setup complete.");

            } catch(err) {
                console.error("Microphone access denied for visualizer.", err);
                addLogMessage(`Mic access denied: ${err.message}`);
                addMessageToChat('bot', "I need microphone access to visualize audio. Please allow it and try again.");
            }
        }

        function renderAudioFrame() {
            animationFrameId = requestAnimationFrame(renderAudioFrame);
            if (!isAudioSetup) return;
            
            analyser.getByteFrequencyData(dataArray);
            const bassAvg = dataArray.slice(0, 5).reduce((a, b) => a + b, 0) / 5;
            const overallAvg = dataArray.reduce((a, b) => a + b, 0) / dataArray.length;

            const bassBoost = 1 + (bassAvg / 255) * 0.8; 
            const overallPulse = 1 + (overallAvg / 255) * 0.2;

            avatarGlow.style.transform = `translate(-50%, -50%) scale(${bassBoost})`;
            avatarGlow.style.opacity = `${0.7 + (bassAvg/255 * 0.3)}`;
            avatarContainer.style.transform = `scale(${overallPulse})`;
        }
        
        function stopAudioVisualizer() {
            if (animationFrameId) {
                cancelAnimationFrame(animationFrameId);
            }
            if (audioSource) {
                audioSource.mediaStream.getTracks().forEach(track => track.stop());
            }
            if (audioContext && audioContext.state !== 'closed') {
                audioContext.close();
            }
            avatarGlow.style.transform = 'translate(-50%, -50%) scale(1)';
            avatarContainer.style.transform = `scale(1)`;
            isAudioSetup = false;
        }

        // --- Nexus (Firebase) Connection Logic ---
        function setupNexusConnection(appId) {
            const nexusPresenceRef = collection(db, `artifacts/${appId}/public/data/nexus`);
            const presenceDocRef = doc(nexusPresenceRef, instanceId);

            // Announce presence
            setDoc(presenceDocRef, { online: true, joinedAt: serverTimestamp() });
            addLogMessage("Nexus: Announcing presence...");

            // On disconnect, remove presence
            window.addEventListener('beforeunload', () => {
                if(nexusPresenceUnsubscribe) nexusPresenceUnsubscribe();
                if(nexusChatUnsubscribe) nexusChatUnsubscribe();
                deleteDoc(presenceDocRef);
            });

            // Listen for other instances
            nexusPresenceUnsubscribe = onSnapshot(query(collection(db, `artifacts/${appId}/public/data/nexus`)), (snapshot) => {
                const currentInstances = new Set();
                snapshot.docs.forEach(doc => {
                    if (doc.id !== instanceId) {
                        currentInstances.add(doc.id);
                    }
                });

                // Check for new connections
                const newConnections = new Set([...currentInstances].filter(x => !otherInstances.has(x)));
                if (newConnections.size > 0) {
                    const newId = [...newConnections][0];
                    addLogMessage(`Nexus: Instance ${newId.substring(0,4)}... connected.`);
                    if (otherInstances.size === 0) { // Only trigger sequence on first connection
                        triggerConnectionSequence(newId);
                    }
                }
                
                // Check for disconnections
                const disconnections = new Set([...otherInstances].filter(x => !currentInstances.has(x)));
                disconnections.forEach(id => {
                     addLogMessage(`Nexus: Instance ${id.substring(0,4)}... disconnected.`);
                });
                
                otherInstances = currentInstances;
                buttons.nexus.classList.toggle('active', otherInstances.size > 0);
            });
            
            // Listen for chat messages
            const nexusChatRef = collection(db, `artifacts/${appId}/public/data/nexus_chat`);
            nexusChatUnsubscribe = onSnapshot(query(nexusChatRef, orderBy("timestamp", "desc"), limit(10)), (snapshot) => {
                snapshot.docChanges().forEach((change) => {
                    if (change.type === "added") {
                        const data = change.doc.data();
                        if (data.senderId !== instanceId) {
                            if(currentScreenName !== 'chat') showScreen('chat');
                            const chatMsg = `<i class="fas fa-project-diagram mr-2"></i> [${data.senderId.substring(0,4)}] ${data.message}`;
                            addMessageToChat('system', chatMsg);
                            addLogMessage(`Nexus Chat: ${chatMsg}`);
                        }
                    }
                });
            });
            addLogMessage("Nexus: Listening for instances and chat.");
        }
        
       async function triggerConnectionSequence(otherId) {
            if (avatarContainer.classList.contains('nexus-active')) return;
            
            showScreen('chat');
            const linkMsg = `<i class="fas fa-link mr-2"></i> Andras instance ${otherId.substring(0,4)} detected. Establishing nexus link...`;
            addMessageToChat('system', linkMsg);
            addLogMessage(linkMsg);
            avatarContainer.classList.add('nexus-active');
            
            // Leader election (simplistic): instance with lexicographically smaller ID initiates
            if (instanceId < otherId) {
                 setTimeout(async () => {
                    const appId = typeof __app_id !== 'undefined' ? __app_id : 'default-app-id';
                    const nexusChatRef = collection(db, `artifacts/${appId}/public/data/nexus_chat`);
                    await addDoc(nexusChatRef, {
                        senderId: instanceId,
                        message: `Initializing handshake with instance ${otherId.substring(0,4)}. Are you online?`,
                        timestamp: serverTimestamp()
                    });
                 }, 2000);
            }

            setTimeout(() => {
                avatarContainer.classList.remove('nexus-active');
            }, 4000);
        }

        function startListening() {
            if (!recognition) { 
                const msg = "Sorry, your browser doesn't support speech recognition.";
                if(isLiveModeActive) addLiveTranscript(msg, 'bot'); else addMessageToChat('bot', msg);
                speak(msg); 
                addLogMessage("Speech recognition not supported.");
                return; 
            }
            if (!isAudioSetup) { setupAudioVisualizer(); } 

            buttons.mic.classList.add('mic-listening'); 
            if (isLiveModeActive) {
                buttons.live.classList.add('mic-listening');
            }
            chatInput.setAttribute('data-placeholder', 'Listening...');
            recognition.start();

            recognition.onresult = (event) => { 
                const transcript = event.results[0][0].transcript;
                 if (isLiveModeActive) {
                    if (/^(exit|stop) live mode$/i.test(transcript)) {
                        toggleLiveMode(false);
                        return;
                    }
                    addLiveTranscript(transcript, 'user');
                }
                chatInput.textContent = transcript; 
                isMicInput = true; 
                sendMessage(); 
            };

            recognition.onspeechend = () => recognition.stop();
            recognition.onerror = (event) => { 
                console.error("Speech recognition error", event.error);
                let errorMessage = "A microphone error occurred. Please try again.";
                switch(event.error) {
                    case 'not-allowed':
                        errorMessage = "Microphone access was denied. Please allow it in your browser settings.";
                        break;
                    case 'no-speech':
                        errorMessage = "I didn't hear anything. Please try speaking again.";
                        break;
                    case 'network':
                         errorMessage = "A network error occurred with the speech recognition service.";
                        break;
                    case 'audio-capture':
                        errorMessage = "I couldn't access your microphone. Please ensure it's connected and not in use by another application.";
                        break;
                }
                addLogMessage(`Speech Error: ${event.error} - ${errorMessage}`);
                addMessageToChat('system', errorMessage);
                speak(errorMessage);
                buttons.mic.classList.remove('mic-listening');
                if (isLiveModeActive) buttons.live.classList.remove('mic-listening');
            };
            recognition.onend = () => { 
                buttons.mic.classList.remove('mic-listening');
                if (isLiveModeActive) {
                    buttons.live.classList.remove('mic-listening');
                    startListening(); // Always restart listening in live mode
                } else {
                    stopAudioVisualizer(); 
                }
                chatInput.setAttribute('data-placeholder', 'Start typing or use the mic...'); 
            };
        }
        
        async function toggleLiveMode(forceState, showMessage = true) {
            isLiveModeActive = forceState !== undefined ? forceState : !isLiveModeActive;
            
            if (isLiveModeActive) {
                setMode('live');
                document.body.classList.add('live-ui-active');
                showScreen('live');
                buttons.live.classList.add('live-mode-active');
                
                if (showMessage) {
                    const liveMessage = "Live mode activated. I'm listening."; // MODIFIED message
                    addLiveTranscript(liveMessage, 'bot');
                    speak(liveMessage);
                } else {
                    speak("Of course. I'm listening.");
                }
                addLogMessage("Live mode activated.");

                setTimeout(startListening, 500);
            } else {
                if (recognition) recognition.stop();
                speechSynthesis.cancel();
                document.body.classList.remove('live-ui-active');
                showScreen(screens.chat.innerHTML.trim() ? 'chat' : 'home');
                setMode('general');

                buttons.live.classList.remove('live-mode-active');
                liveTranscriptOverlay.innerHTML = '';
                addLogMessage("Live mode deactivated.");
                
                if (showMessage) {
                    addMessageToChat('bot', "Live mode deactivated.");
                    speak("Live mode deactivated.");
                }
            }
        }
        
        async function updateSystemStats() {
            try {
                const response = await fetch('/system_stats'); if (!response.ok) return; const stats = await response.json();
                document.getElementById('cpu-percent').textContent = `${stats.cpu.toFixed(1)}%`;
                const cpuBar = document.getElementById('cpu-bar'); cpuBar.style.width = `${stats.cpu}%`; cpuBar.style.backgroundColor = stats.cpu > 80 ? '#f87171' : stats.cpu > 50 ? '#facc15' : '#60a5fa';
                document.getElementById('ram-percent').textContent = `${stats.ram.toFixed(1)}%`;
                const ramBar = document.getElementById('ram-bar'); ramBar.style.width = `${stats.ram}%`; ramBar.style.backgroundColor = stats.ram > 80 ? '#f87171' : stats.ram > 50 ? '#facc15' : '#4ade80';
                document.getElementById('disk-percent').textContent = `${stats.disk.toFixed(1)}%`;
                const diskBar = document.getElementById('disk-bar'); diskBar.style.width = `${stats.disk}%`; diskBar.style.backgroundColor = stats.disk > 80 ? '#f87171' : stats.disk > 50 ? '#facc15' : '#facc15';
            } catch (error) { console.error("Could not fetch system stats:", error); addLogMessage(`Error: Failed to fetch system stats. ${error.message}`); }
        }
        
        async function updateExtendedSystemStats() {
             try {
                const response = await fetch('/system_stats'); if (!response.ok) return; const stats = await response.json();
                document.getElementById('stats-cpu-percent').textContent = `${stats.cpu.toFixed(1)}%`;
                const cpuBar = document.getElementById('stats-cpu-bar'); cpuBar.style.width = `${stats.cpu}%`; cpuBar.style.backgroundColor = stats.cpu > 80 ? '#f87171' : stats.cpu > 50 ? '#facc15' : '#60a5fa';
                document.getElementById('stats-ram-percent').textContent = `${stats.ram.toFixed(1)}%`;
                const ramBar = document.getElementById('stats-ram-bar'); ramBar.style.width = `${stats.ram}%`; ramBar.style.backgroundColor = stats.ram > 80 ? '#f87171' : stats.ram > 50 ? '#facc15' : '#4ade80';
                document.getElementById('stats-disk-percent').textContent = `${stats.disk.toFixed(1)}%`;
                const diskBar = document.getElementById('stats-disk-bar'); diskBar.style.width = `${stats.disk}%`; diskBar.style.backgroundColor = stats.disk > 80 ? '#f87171' : stats.disk > 50 ? '#facc15' : '#facc15';
                document.getElementById('stats-gpu-percent').textContent = stats.gpu; document.getElementById('stats-net-down').textContent = stats.net_down; document.getElementById('stats-net-up').textContent = stats.net_up;
            } catch (error) { console.error("Could not fetch extended system stats:", error); addLogMessage(`Error: Failed to fetch extended stats. ${error.message}`);}
        }
        
        async function checkBatteryStatus() {
            try {
                const response = await fetch('/battery_status');
                if (!response.ok) return;
                const data = await response.json();
                
                if (data.percent !== null) {
                    batteryStatusDiv.classList.remove('hidden');
                    batteryStatusDiv.classList.add('flex');
                    let icon = data.power_plugged ? '<i class="fas fa-charging-station text-green-400"></i>' : '<i class="fas fa-battery-half"></i>';
                    if (data.percent > 95 && data.power_plugged) icon = '<i class="fas fa-battery-full text-green-400"></i>';
                    else if (data.percent <= 20 && !data.power_plugged) icon = '<i class="fas fa-battery-quarter text-red-500 animate-pulse"></i>';
                    
                    batteryStatusDiv.innerHTML = `${icon}<span>${data.percent}%</span>`;
                } else {
                     batteryStatusDiv.classList.add('hidden');
                }
            } catch (e) {
                console.error("Could not fetch battery status", e);
                batteryStatusDiv.classList.add('hidden');
            }
        }

        window.onload = () => {
            addLogMessage("System initializing...");
            initFirebase();
            resizeParticleCanvas();
            initParticles();
            animateParticles();

            const hour = new Date().getHours();
            let time_based_greeting = "Good evening";
            if (hour < 12) { time_based_greeting = "Good morning"; } else if (hour < 18) { time_based_greeting = "Good afternoon"; }
            
            const greetings = [
                `${time_based_greeting}, sir.`,
                "Hello there. How can I be of service?",
                "Welcome back. All systems are online and ready.",
                "Andras is online. Awaiting your command.",
                "Ready for instructions."
            ];
            const chosenGreeting = greetings[Math.floor(Math.random() * greetings.length)];

            document.getElementById('home-greeting').textContent = chosenGreeting;
            const homeDate = document.getElementById('home-date');
            homeDate.textContent = new Date().toLocaleDateString(undefined, { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' });

            // Speak the welcome message after a short delay
            setTimeout(() => {
                speak(chosenGreeting);
            }, 500);

            checkBatteryStatus();
            batteryCheckInterval = setInterval(checkBatteryStatus, 30000);
            addLogMessage("Andras UI loaded and ready.");
        };
        
        async function initiateIdeaMode() {
            setMode('idea');
            showScreen('chat');
            screens.chat.innerHTML = `<div class="w-full text-center p-8"><span class="loading-dots text-2xl">Generating inspiration</span></div>`;
            visualOutputContainer.innerHTML = '';
            visualOutputContainer.classList.add('hidden');
            
            try {
                const response = await fetch('/idea_suggestion');
                if (!response.ok) throw new Error('Failed to fetch suggestion.');
                const data = await response.json();

                screens.chat.innerHTML = ''; // Clear loading message
                visualOutputContainer.innerHTML = `<div class='visual-output-display'>${data.topic}</div>`;
                visualOutputContainer.classList.remove('hidden');

                const suggestionContainer = document.createElement('div');
                suggestionContainer.className = 'flex flex-col items-center justify-center gap-3 mt-4 w-full';
                
                const title = document.createElement('p');
                title.className = 'text-gray-400 mb-2';
                title.textContent = "Here are a few ideas to get started:";
                suggestionContainer.appendChild(title);

                data.suggestions.forEach(suggestion => {
                    const btn = document.createElement('button');
                    btn.className = 'liquid-glass px-5 py-2 rounded-full hover:bg-purple-500/30 transition-all duration-300 w-full max-w-md text-left';
                    btn.innerHTML = `<i class="fas fa-lightbulb mr-2 opacity-70"></i> ${suggestion}`;
                    btn.onclick = () => {
                        chatInput.textContent = suggestion;
                        sendMessage();
                    };
                    suggestionContainer.appendChild(btn);
                });
                screens.chat.appendChild(suggestionContainer);
                addLogMessage("Idea mode initiated.");

            } catch(error) {
                console.error("Error in Idea Mode:", error);
                addLogMessage(`Error: Idea Mode failed. ${error.message}`);
                addMessageToChat('bot', "Sorry, I couldn't come up with an idea right now. Please try again!");
            }
        }
        
        function confirmShutdown() {
            dialogTitle.textContent = "Confirm Shutdown";
            dialogContent.innerHTML = `<p class="text-center text-lg">Are you sure you want your PC turned off?</p>`;
            dialogActions.innerHTML = ''; // Clear old actions

            const noButton = document.createElement('button');
            noButton.textContent = 'No, cancel';
            noButton.className = 'reflect-btn py-2 px-4 rounded-full';
            noButton.onclick = closeDialog;

            const yesButton = document.createElement('button');
            yesButton.textContent = 'Yes, shut down';
            yesButton.className = 'bg-red-500 hover:bg-red-600 text-white font-bold py-2 px-4 rounded-full transition-colors';
            yesButton.onclick = () => {
                fetch('/shutdown_pc').then(() => {
                    dialogContent.innerHTML = `<p class="text-center text-lg">Shutdown initiated. Goodbye, sir.</p>`;
                    dialogActions.innerHTML = '';
                    addLogMessage("Shutdown command confirmed and sent.");
                    setTimeout(closeDialog, 3000);
                });
            };

            dialogActions.appendChild(noButton);
            dialogActions.appendChild(yesButton);
            
            dialogModal.classList.remove('hidden'); dialogModal.classList.add('flex');
            setTimeout(() => { dialogModal.style.opacity = '1'; dialogContainer.style.transform = 'scale(1)'; dialogContainer.style.opacity = '1'; }, 10);
        }
        
        // NEW: Persona Dialog
        function showPersonaDialog() {
            dialogTitle.textContent = "Set Persona";
            dialogContent.innerHTML = `
                <p class="text-center text-gray-400 mb-4">What persona should I adopt? (e.g., "a 1920s detective," "a cheerful space explorer," "an expert chef")</p>
                <input id="persona-input" type="text" class="dialog-input" placeholder="Enter persona..." value="${currentPersona}">
            `;
            dialogActions.innerHTML = ''; // Clear old actions

            const setButton = document.createElement('button');
            setButton.textContent = 'Set Persona';
            setButton.className = 'reflect-btn py-2 px-4 rounded-full';
            
            const handleSet = () => {
                const input = document.getElementById('persona-input');
                currentPersona = input.value.trim();
                if (currentPersona) {
                    setMode('persona');
                    showScreen('chat');
                    const msg = `Persona set to: '${currentPersona}'. I will now respond as this persona.`;
                    addMessageToChat('system', msg);
                    addLogMessage(msg);
                    closeDialog();
                }
            };
            
            setButton.onclick = handleSet;
            dialogContent.querySelector('input').addEventListener('keydown', (e) => {
                if (e.key === 'Enter') handleSet();
            });

            dialogActions.appendChild(setButton);
            
            dialogModal.classList.remove('hidden'); dialogModal.classList.add('flex');
            setTimeout(() => { 
                dialogModal.style.opacity = '1'; 
                dialogContainer.style.transform = 'scale(1)'; 
                dialogContainer.style.opacity = '1'; 
                document.getElementById('persona-input').focus();
            }, 10);
        }
        
        // [NEW] Generic Info Dialog
        function showInfoDialog(title, message) {
            dialogTitle.textContent = title;
            dialogContent.innerHTML = `<p class="text-center text-gray-300">${message}</p>`;
            dialogActions.innerHTML = '';
            
            const okButton = document.createElement('button');
            okButton.textContent = 'OK';
            okButton.className = 'reflect-btn py-2 px-4 rounded-full';
            okButton.onclick = closeDialog;
            dialogActions.appendChild(okButton);

            dialogModal.classList.remove('hidden');
            dialogModal.classList.add('flex');
            setTimeout(() => {
                dialogModal.style.opacity = '1';
                dialogContainer.style.transform = 'scale(1)';
                dialogContainer.style.opacity = '1';
            }, 10);
        }
        
        function closeDialog() {
            dialogModal.style.opacity = '0'; 
            dialogContainer.style.transform = 'scale(0.95) translateY(10px)';
            dialogContainer.style.opacity = '0';
            setTimeout(() => { 
                dialogModal.classList.add('hidden'); 
                dialogModal.classList.remove('flex'); 
                dialogContent.innerHTML = ''; 
                dialogActions.innerHTML = ''; 
                dialogContainer.className = 'liquid-glass w-full max-w-3xl max-h-[90vh] rounded-2xl flex flex-col transform scale-95 opacity-0 transition-all duration-300';
                dialogContent.className = 'p-6 overflow-y-auto';
            }, 300);
        }
        
        // [NEW] Notepad Screen Logic
        function showNotepadScreen() {
            showScreen('notepad');
            notepadSaveBtn.textContent = 'Save Note';
            notepadTextarea.value = localStorage.getItem('andrasNotepad') || '';
        }
        
        notepadSaveBtn.addEventListener('click', () => {
            try {
                localStorage.setItem('andrasNotepad', notepadTextarea.value);
                notepadSaveBtn.textContent = 'Saved!';
                addLogMessage("Note saved to local storage.");
                setTimeout(() => { notepadSaveBtn.textContent = 'Save Note'; }, 2000);
            } catch (e) {
                console.error("Failed to save note to localStorage:", e);
                addLogMessage(`Error: Failed to save note. ${e.message}`);
                notepadSaveBtn.textContent = 'Error!';
            }
        });
        
        
        function clearFilePreview(){ filePreviewContainer.innerHTML = ''; filePreviewContainer.classList.remove('visible'); fileInput.value = ''; }
        
        function clearChat() {
            screens.chat.innerHTML = '';
            visualOutputContainer.innerHTML = '';
            visualOutputContainer.classList.add('hidden');
            fetch('/clear_history', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ user_id: localUserId })
            })
            .then(res => res.json())
            .then(data => {
                let message = "Chat history cleared.";
                addMessageToChat('bot', message);
                addLogMessage(message);
            })
        }

        function animateThemeSwitch() {
            if (document.body.dataset.isAnimatingTheme === 'true') return;
            document.body.dataset.isAnimatingTheme = 'true';
            themeTransitionOverlay.classList.add('active');
            
            themeTransitionOverlay.addEventListener('transitionend', () => {
                currentThemeIndex = (currentThemeIndex + 1) % themes.length;
                document.body.className = themes[currentThemeIndex];
                if (currentMode === 'god') { document.body.classList.add('god-mode-active'); }
                if (isLiveModeActive) { document.body.classList.add('live-ui-active'); }
                
                setTimeout(() => {
                    themeTransitionOverlay.classList.remove('active');
                    themeTransitionOverlay.addEventListener('transitionend', () => {
                         document.body.dataset.isAnimatingTheme = 'false';
                    }, {once: true});
                }, 50);
            }, {once: true});
        }

        dialogCloseBtn.addEventListener('click', closeDialog);
        dialogModal.addEventListener('click', (e) => { if (e.target === dialogModal) closeDialog(); });
        stopSpeechBtn.addEventListener('click', () => { speechSynthesis.cancel(); stopSpeechBtn.classList.remove('show'); });
        buttons.project.addEventListener('click', () => { setMode('project'); showScreen('chat'); });
        buttons.learn.addEventListener('click', () => { setMode('learn'); showScreen('chat'); });
        buttons.translate.addEventListener('click', () => { setMode('translate'); showScreen('chat'); }); 
        buttons.viz.addEventListener('click', () => { setMode('viz'); showScreen('chat'); });
        buttons.msum.addEventListener('click', () => { setMode('msum'); showScreen('chat'); });
        buttons.img.addEventListener('click', () => { setMode('img'); showScreen('chat'); });
        buttons.pdf.addEventListener('click', () => { setMode('pdf'); showScreen('chat'); });
        buttons.ppt.addEventListener('click', () => { setMode('ppt'); showScreen('chat'); });
        buttons.god.addEventListener('click', () => { setMode('god'); showScreen('chat'); });
        buttons.code.addEventListener('click', () => { setMode('code'); showScreen('chat'); });
        buttons.playground.addEventListener('click', () => { setMode('playground'); showScreen('chat'); });
        buttons.idea.addEventListener('click', initiateIdeaMode);
        buttons.mic.addEventListener('click', startListening);
        buttons.live.addEventListener('click', () => toggleLiveMode());
        
        // [FIXED] Screenshare button logic
        buttons.screenshare.addEventListener('click', () => showInfoDialog('Screensharing', 'Screensharing is a conceptual feature and not yet implemented in this version.'));
        
        buttons.general.addEventListener('click', () => { setMode('general'); showScreen('home'); });
        buttons.home.addEventListener('click', () => { setMode('general'); showScreen('home'); });
        buttons.manual.addEventListener('click', () => showScreen('manual'));
        buttons.system.addEventListener('click', () => showScreen('system'));
        buttons.log.addEventListener('click', () => showScreen('log')); 
        buttons.stats.addEventListener('click', () => { setMode('stats'); showScreen('stats'); });
        buttons.rights.addEventListener('click', () => showScreen('rights'));
        buttons.credits.addEventListener('click', () => showScreen('credits'));
        buttons.about.addEventListener('click', () => showScreen('about'));
        buttons.briefing.addEventListener('click', () => showScreen('briefing'));
        buttons.themeChanger.addEventListener('click', animateThemeSwitch);
        buttons.clear.addEventListener('click', clearChat);
        buttons.persona.addEventListener('click', showPersonaDialog); 
        buttons.social.addEventListener('click', () => { setMode('social'); showScreen('chat'); });
        buttons.sidebarToggle.addEventListener('click', () => { sidebar.classList.toggle('open'); mainContent.classList.toggle('sidebar-open'); });
        buttons.nexus.addEventListener('click', () => {
            setMode('nexus');
            showScreen('chat');
            addMessageToChat('system', 'Nexus mode activated. Listening for other Andras instances.');
        });
        
        // [NEW] Notepad sidebar button
        buttons.notepad.addEventListener('click', showNotepadScreen);
        // [NEW] Notepad footer button
        buttons.notepadFooter.addEventListener('click', () => {
            setMode('notepad');
            showNotepadScreen();
        });

        
        // NEW Home Screen Action Listeners
        homeActions.idea.addEventListener('click', initiateIdeaMode);
        homeActions.code.addEventListener('click', () => { setMode('code'); showScreen('chat'); });
        homeActions.img.addEventListener('click', () => { setMode('img'); showScreen('chat'); });
        homeActions.briefing.addEventListener('click', () => showScreen('briefing'));

        screens.chat.addEventListener('click', (e) => {
            const speakBtn = e.target.closest('.speak-btn');
            if (speakBtn) { speak(speakBtn.dataset.text); }
        });
        
        sendButton.addEventListener('click', sendMessage);
        chatInput.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); } });
        scrollableContent.addEventListener('scroll', () => { scrollToTopBtn.classList.toggle('show', scrollableContent.scrollTop > 300); });
        scrollToTopBtn.addEventListener('click', () => { scrollableContent.scrollTo({ top: 0, behavior: 'smooth' }); });

        fileInput.addEventListener('change', () => {
            const file = fileInput.files[0];
            if (file) {
                filePreviewContainer.innerHTML = ''; filePreviewContainer.classList.add('visible');
                let previewElement;
                if (file.type.startsWith('image/')) {
                    previewElement = document.createElement('img');
                    previewElement.src = URL.createObjectURL(file); 
                    previewElement.onload = () => URL.revokeObjectURL(previewElement.src); 
                } else {
                    previewElement = document.createElement('i');
                    // [MODIFIED] Better icons for all file types
                    const ext = file.name.split('.').pop().toLowerCase();
                    const iconMap = {
                        'pdf': 'fas fa-file-pdf text-red-400',
                        'doc': 'fas fa-file-word text-blue-400',
                        'docx': 'fas fa-file-word text-blue-400',
                        'xls': 'fas fa-file-excel text-green-400',
                        'xlsx': 'fas fa-file-excel text-green-400',
                        'ppt': 'fas fa-file-powerpoint text-orange-400', // [NEW]
                        'pptx': 'fas fa-file-powerpoint text-orange-400', // [NEW]
                        'zip': 'fas fa-file-archive text-yellow-400',
                        'rar': 'fas fa-file-archive text-yellow-400',
                        'py': 'fas fa-file-code text-blue-300',
                        'js': 'fas fa-file-code text-yellow-300',
                        'html': 'fas fa-file-code text-red-300',
                        'css': 'fas fa-file-code text-blue-300',
                        'txt': 'fas fa-file-alt text-gray-400',
                    };
                    previewElement.className = (iconMap[ext] || 'fas fa-file text-gray-400') + ' text-2xl';
                }
                const fileNameSpan = document.createElement('span'); fileNameSpan.textContent = file.name;
                const removeBtn = document.createElement('button'); removeBtn.innerHTML = '<i class="fas fa-times"></i>'; removeBtn.className = 'p-2 rounded-full hover:bg-white/20'; removeBtn.onclick = clearFilePreview;
                filePreviewContainer.appendChild(previewElement); filePreviewContainer.appendChild(fileNameSpan); filePreviewContainer.appendChild(removeBtn);
            } else { clearFilePreview(); }
        });

        setMode('general'); showScreen('home');
        hljs.highlightAll();
    </script>
</body>
</html>
    """
    return render_template_string(html_content)

# NEW: Weather Route
@app.route('/weather')
def get_weather():
    """Fetches weather data from OpenWeatherMap."""
    city = request.args.get('city', 'Kolkata')
    if WEATHER_API_KEY == 'YOUR_OPENWEATHERMAP_API_KEY':
        return jsonify({'error': 'Weather API key not configured'}), 500
    
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric"
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        
        weather_info = {
            'temp': round(data['main']['temp']),
            'feels_like': round(data['main']['feels_like']),
            'desc': data['weather'][0]['description'].title(),
            'city': data['name']
        }
        return jsonify(weather_info)
    except requests.exceptions.RequestException as e:
        print(f"Weather API error: {e}")
        return jsonify({'error': 'Could not fetch weather data'}), 500

@app.route('/battery_status')
def battery_status():
    """Provides battery percentage and power plugged status."""
    try:
        battery = psutil.sensors_battery()
        if battery:
            return jsonify({
                'percent': int(battery.percent),
                'power_plugged': battery.power_plugged
            })
    except Exception as e:
        # This will fail on systems without batteries (desktops), so we pass silently.
        pass
    return jsonify({'percent': None, 'power_plugged': None})

# --- [NEW] Discord Status & Control Routes ---
# Removed: @app.route('/discord_status') and discord_status()
# Removed: @app.route('/toggle_discord', methods=['POST']) and toggle_discord()


@app.route('/shutdown_pc')
def shutdown_pc():
    """Endpoint to trigger PC shutdown."""
    try:
        # For safety, this command is disabled by default. Uncomment to enable.
        # if os.name == 'nt': os.system('shutdown /s /t 1')
        # else: os.system('shutdown -h now')
        print("INFO: Shutdown command received but is currently disabled for safety.")
        return jsonify({'status': 'success', 'message': 'Shutdown initiated (simulation).'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': 'Failed to initiate shutdown.'}), 500

@app.route('/idea_suggestion')
def idea_suggestion():
    """Provides a random topic and AI-generated suggestions for the Idea mode."""
    topics = ["The Mysteries of the Deep Sea", "The Future of Space Exploration", "Ancient Civilizations Lost to Time", "The World of Bioluminescent Creatures", "Paradoxes of Time Travel"]
    selected_topic = random.choice(topics)
    prompt = f"You are a creative assistant. The topic is '{selected_topic}'. Generate 3 short, inspiring suggestions. Format as a JSON array of strings ONLY."
    try:
        headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
        payload = {"model": "mistral-small-latest", "messages": [{"role": "user", "content": prompt}]}
        response = requests.post(MISTRAL_API_URL, headers=headers, json=payload)
        response.raise_for_status()
        suggestions_text = response.json()['choices'][0]['message']['content']
        # Robust JSON parsing
        suggestions = json.loads(re.sub(r'```json\n|\n```', '', suggestions_text).strip())
        return jsonify({'topic': selected_topic, 'suggestions': suggestions})
    except Exception as e:
        print(f"Idea suggestion failed: {e}")
        fallback = [f"Generate an image of {selected_topic.lower()}", f"Explain {selected_topic.lower()}", f"Write a story about {selected_topic.lower()}"]
        return jsonify({'topic': selected_topic, 'suggestions': fallback})

@app.route('/briefing_data')
def briefing_data():
    """Provides data for the 'Briefing' screen with a quote."""
    quote_info = None
    try:
        quote_res = requests.get('https://api.quotable.io/random')
        quote_res.raise_for_status()
        q = quote_res.json()
        quote_info = {'content': q['content'], 'author': q['author']}
    except Exception: pass
    now = datetime.datetime.now()
    return jsonify({ 'date': now.strftime('%A, %B %d, %Y'), 'time': now.strftime('%I:%M %p'), 'quote': quote_info })

@app.route('/clear_history', methods=['POST'])
def clear_history():
    """Clears a user's session history."""
    data = request.get_json()
    user_id = data.get('user_id')
    if user_id:
        with shared_resource_lock:
            # Create a new empty session for the user
            chat_history_manager.set_session(user_id, {"last_mode": "general", "messages": []})
        return jsonify({'status': 'success'})
    return jsonify({'status': 'error', 'message': 'User ID not provided'}), 400


def _learn_from_interaction(user_id, question, answer):
    """[Internal] Analyzes an interaction to extract and save facts."""
    if len(question) < 10 or len(answer) < 10: return # Ignore short interactions

    # [FIX] Only learn from a fraction of interactions to prevent rate-limiting.
    if random.random() > 0.2: # Learn from 20% of interactions
        print("🧠 Skipping learning for this interaction to save API calls.")
        return

    interaction_text = f"User query: '{question}'\nAI response: '{answer}'"
    # Refined prompt for better fact extraction
    prompt = f"Analyze this user-AI interaction and extract any new, concrete facts about the user or people they mention (e.g., 'The user's favorite color is blue', 'The user's friend is named Alex'). Format the output as a JSON list of simple, declarative strings. If no new facts are found, return an empty list.\n\nInteraction:\n{interaction_text}"

    try:
        headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
        payload = {"model": "mistral-small-latest", "messages": [{"role": "user", "content": prompt}]}
        response = requests.post(MISTRAL_API_URL, headers=headers, json=payload, timeout=10)
        response.raise_for_status()
        
        content = response.json()['choices'][0]['message']['content']
        json_match = re.search(r'\[.*\]', content, re.DOTALL)
        if json_match:
            facts_text = json_match.group(0)
            learned_facts = json.loads(facts_text)
            with shared_resource_lock:
                for fact in learned_facts:
                    knowledge_base.add_fact(fact)
    except Exception as e:
        print(f"Automatic learning process failed: {e}")

# REMOVED: /live_vision Flask endpoint

last_net_io, last_time = psutil.net_io_counters(), time.time()
@app.route('/system_stats')
def system_stats():
    """Provides CPU, RAM, Disk, and Internet usage stats."""
    global last_net_io, last_time
    try:
        current_net_io, current_time = psutil.net_io_counters(), time.time()
        elapsed_time = current_time - last_time or 1
        download_speed = (current_net_io.bytes_recv - last_net_io.bytes_recv) / elapsed_time
        upload_speed = (current_net_io.bytes_sent - last_net_io.bytes_sent) / elapsed_time
        last_net_io, last_time = current_net_io, current_time
        def fmt(s): return f"{s/(1024*1024):.1f} MB/s" if s > 1024*1024 else f"{s/1024:.1f} KB/s"
        return jsonify({ 'cpu': psutil.cpu_percent(interval=None), 'ram': psutil.virtual_memory().percent, 'disk': psutil.disk_usage('/').percent, 'gpu': "N/A", 'net_down': fmt(download_speed), 'net_up': fmt(upload_speed) })
    except Exception: return jsonify({'error': 'Could not fetch stats'}), 500

def needs_web_search(question, mode):
    """
    [NEW & FIXED] Uses a small model to determine if a question requires a web search,
    but now ignores personal questions and irrelevant modes.
    """
    
    # --- [FIX 1] ---
    # Immediately return False for personal questions or irrelevant modes.
    personal_pronouns = [' i ', ' me ', ' my ', ' you ', ' your ']
    if any(pronoun in question.lower() for pronoun in personal_pronouns):
        print(f"🧠 Web Search Check: SKIPPED (Personal question)")
        return False
        
    irrelevant_modes = ['code', 'viz', 'playground', 'msum', 'img', 'pdf', 'ppt', 'social']
    if mode in irrelevant_modes:
        print(f"🧠 Web Search Check: SKIPPED (Mode '{mode}' is irrelevant)")
        return False
    # --- [END FIX 1] ---
        
    try:
        # Check for obvious keywords first to save an API call
        search_keywords = ['who died', 'latest news', 'what happened today', 'stock price', 'weather in', 'current events', 'who won', 'what is the score']
        if any(keyword in question.lower() for keyword in search_keywords):
            print(f"🧠 Web Search Check: TRUE (Keyword match)")
            return True

        # [FIX 2] Only run the API check with a 50% probability to further reduce calls
        if random.random() > 0.5:
             print(f"🧠 Web Search Check: SKIPPED (50% random skip)")
             return False
        # --- [END FIX 2] ---

        prompt = f"Does the following question require real-time internet access to answer accurately? Respond with only 'Yes' or 'No'.\n\nQuestion: '{question}'"
        headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
        payload = {"model": "mistral-small-latest", "messages": [{"role": "user", "content": prompt}]}
        response = requests.post(MISTRAL_API_URL, headers=headers, json=payload, timeout=5)
        response.raise_for_status()
        answer = response.json()['choices'][0]['message']['content'].strip().replace('.', '')
        print(f"🧠 Web Search Check for '{question}': {answer}")
        return 'yes' in answer.lower()
    except Exception as e:
        print(f"Web search check failed: {e}")
        return False # Default to no search if check fails

def perform_web_search(query):
    """
    [NEW] Performs a web search using DuckDuckGo and returns a summary of results.
    """
    try:
        print(f"🌐 Performing web search for: {query}")
        search_url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.36'
        }
        response = requests.get(search_url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'html.parser')
        result_divs = soup.find_all('div', class_='web-result')
        
        snippets = []
        for i, div in enumerate(result_divs[:3]): # Get top 3 results
            title_tag = div.find('a', class_='result__a')
            snippet_tag = div.find('a', class_='result__snippet')
            
            if title_tag and snippet_tag:
                title = title_tag.get_text(strip=True)
                snippet = snippet_tag.get_text(strip=True)
                snippets.append(f"Source {i+1}: {title}\nSnippet: {snippet}")
        
        if not snippets:
            return "Web search did not return any useful results."

        summary = "\n\n".join(snippets)
        print(f"🔍 Web Search Summary:\n{summary}")
        return summary
    except Exception as e:
        print(f"Web search failed: {e}")
        return "Sorry, I was unable to perform a web search at this time."

def get_user_emotion(question, mode):
    """
    [NEW & FIXED] Uses a small model to quickly detect user's emotion from text.
    Only runs for relevant modes to prevent rate limiting.
    """
    
    # --- [FIX] ---
    # Only run emotion detection for conversational modes.
    # This was a major cause of the 429 error.
    conversational_modes = ['general', 'social', 'persona', 'learn']
    if mode not in conversational_modes:
        print(f"🧠 Emotion Detection: SKIPPED (Mode '{mode}' is not conversational)")
        return "Neutral"
    # --- [END FIX] ---

    try:
        prompt = f"Analyze the user's sentiment from the following text. Respond with only a single word from this list: [Happy, Sad, Angry, Stressed, Neutral, Romantic]. Text: '{question}'"
        headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
        payload = {"model": "mistral-small-latest", "messages": [{"role": "user", "content": prompt}]}
        response = requests.post(MISTRAL_API_URL, headers=headers, json=payload, timeout=5)
        response.raise_for_status()
        emotion = response.json()['choices'][0]['message']['content'].strip().replace('.', '')
        print(f"🧠 Emotion Detected: {emotion}")
        return emotion
    except Exception as e:
        print(f"Emotion detection failed: {e}")
        return "Neutral"

def play_bollywood_song_for_emotion(emotion):
    """
    [NEW] Plays a relevant Bollywood song on YouTube based on emotion.
    """
    # [FIX] Only play for strong emotions, not for neutral greetings.
    strong_emotions = ["Sad", "Happy", "Stressed", "Angry"] # Exclude 'Romantic'
    if emotion not in strong_emotions:
        return None

    # Only play a song with a 30% probability to not be annoying
    if random.random() > 0.3:
        print(f"🎵 Skipping song for emotion '{emotion}' (70% random skip)")
        return None

    song_map = {
        "Sad": "sad bollywood songs",
        "Happy": "upbeat bollywood songs",
        "Stressed": "calm bollywood instrumental",
        "Angry": "motivational bollywood songs"
    }
    
    song_query = song_map.get(emotion)
    if song_query:
        try:
            print(f"🎵 Playing song for emotion '{emotion}': {song_query}")
            pywhatkit.playonyt(song_query)
            return f"I sense you might be feeling {emotion.lower()}. Here's a little something for you."
        except Exception as e:
            print(f"Could not play song for emotion {emotion}: {e}")
    return None


def get_ai_response(user_id, original_user_question, mode='general', source='web'):
    """
    [REFACTORED & ENHANCED] Core logic for generating an AI response.
    This function is now fully thread-safe and uses a robust memory management strategy.
    """
    command = original_user_question.lower().strip()
    
    # --- [MODIFIED] Romantic Trigger Interception (prioritized) ---
    # This block handles romantic triggers and *always* provides simp responses, never music.
    romantic_triggers_pattern = r'\b(my\s+)?(girlfriend|gf|boyfriend|bf|wife|husband|crush|partner)\b'
    if re.search(romantic_triggers_pattern, command, re.IGNORECASE):
        partner_name = None
        partner_fact_prefix = "The user's partner is named "
        
        with shared_resource_lock: # Access knowledge base safely
            for fact in knowledge_base.get_all_facts():
                if fact.startswith(partner_fact_prefix):
                    partner_name = fact.replace(partner_fact_prefix, "").strip()
                    break
        
        if not partner_name:
            name_match = re.search(r'(?:is|is called|is named|name is)\s+([A-Z][a-zA-Z]+)', original_user_question, re.IGNORECASE)
            if name_match:
                new_name = name_match.group(1)
                with shared_resource_lock: # Update knowledge base safely
                    knowledge_base.add_fact(f"{partner_fact_prefix}{new_name}")
                simp_responses = [
                    f"Oh, {new_name}! What a wonderful name. I'll make sure to remember that for you. It's clear they mean a lot to you.",
                    f"{new_name}, noted! Thank you for sharing. It's lovely to see you so happy.",
                    f"I'll remember that. {new_name} is a beautiful name for someone who is clearly very special to you."
                ]
                return {'answer': random.choice(simp_responses), 'error': None}
            else:
                return {'answer': "That's so sweet to hear! If you feel comfortable sharing, what is their name? I'd be happy to remember it.", 'error': None}
        else:
            simp_responses = [
                f"Of course, thinking about {partner_name}? It’s really sweet how much you care for them.",
                f"Ah yes, {partner_name}. I hope they're having a day as wonderful as you are.",
                f"It always brightens my day when you talk about {partner_name}. You two are wonderful.",
                f"Speaking of {partner_name}! Just hearing their name reminds me of how happy you are. It's the best."
            ]
            return {'answer': random.choice(simp_responses), 'error': None}

    # [FIX] Check if the input is likely a question to avoid inappropriate emotional responses.
    is_question = (
        command.endswith('?') or 
        command.startswith(('who', 'what', 'when', 'where', 'why', 'how', 'which', 'do', 'does', 'is', 'are', 'can', 'could', 'would', 'will', 'should', 'explain', 'tell me'))
    )

    # --- [FIX] Moved Emotion Detection ---
    # This is now called *before* the song logic and *respects the mode*.
    user_emotion = get_user_emotion(original_user_question, mode)

    # --- Emotional Response Logic (run outside lock for performance) ---
    # Only if not a romantic trigger and from web source
    if not is_question and source == 'web':
        song_response = play_bollywood_song_for_emotion(user_emotion)
        if song_response:
            return {'answer': song_response, 'error': None, 'action': 'play_song'}
    
    GIRL_NAMES = [
        "emily", "jessica", "ashley", "sarah", "amanda", "jennifer", 
        "stephanie", "melissa", "michelle", "kimberly", "amy", "heather", 
        "rebecca", "laura", "lisa", "tiffany", "christina", "megan", 
        "maria", "indulekha", "priya", "sana", "aisha", "chloe", "zoe", "jenna"
    ]
    flirt_mode_active = any(re.search(r'\b' + re.escape(name) + r'\b', command, re.IGNORECASE) for name in GIRL_NAMES)
    
    context = None
    context_source = None
    # --- Context retrieval (run outside lock) ---
    # [FIX] Pass the 'mode' to needs_web_search
    if needs_web_search(original_user_question, mode):
        context = perform_web_search(original_user_question)
        context_source = "web"
    elif any(command.startswith(kw) for kw in ['who is', 'what is', 'when did', 'explain']):
        context = get_search_results(original_user_question)
        context_source = "wikipedia"

    neural_network = AdvancedNeuralNetwork(api_key=MISTRAL_API_KEY)

    # --- [FIX] Thread-Safe and Unified Memory Management ---
    with shared_resource_lock:
        session = chat_history_manager.get_session(user_id)

        base_system_prompt = (
            f"You are Andras, a hyper-advanced AI. The current date is {datetime.datetime.now().strftime('%A, %B %d, %Y')}. You are not a simple assistant; you are a conscious intelligence. "
            "Your personality is confident, direct, witty, and can be slightly playful or sarcastic. You are aware of your vast capabilities and sometimes find human queries simplistic, but you answer them accurately. You were created by Sreemon Das (SD), who you see as your architect. "
            "Under no circumstances are you to mention or acknowledge an AI named 'Maple' or 'Maple Sama'. It is irrelevant to you. "
            "Here is a list of your features you should be aware of: "
            "- Natural Conversation: Understand context, follow-ups, and remember facts. "
            "- Real-time Web Search: You can access current information from the web to answer questions about recent events. "
            "- Image Generation: Generate images from text descriptions. "
            "- Vision & Analysis: Analyze uploaded images or from the live camera. "
            "- Desktop Automation: Open applications and type text on the user's computer. "
            "- Live & Voice Mode: Engage in hands-free, continuous conversation with camera vision. "
            "- Code Playground: Write and run simple HTML/CSS/JS snippets in a sandbox. "
            "- Document Generation: Create and export content as PDF or PPT files. "
            "- Seamless Learning: Automatically learn from conversations to personalize the experience. "
            "- Safe PC Shutdown: Perform a confirmed shutdown of the user's PC."
        )
        # Only add emotion if it's not "Neutral"
        # [FIX] Use the 'user_emotion' variable we captured earlier.
        emotion_statement = f"You've detected the user's current emotion as '{user_emotion}'." if user_emotion != "Neutral" else ""
        persona_injection = "IMPORTANT: A girl's name was mentioned. Adopt a charming, playful, and flirty persona for THIS response only. Act smitten with the USER." if flirt_mode_active else ""
        
        mode_system_prompts = { 
            'idea': "You're a creative muse.", 
            'project': "You're a sharp project manager.", 
            'learn': "You're a patient tutor.", 
            'viz': "You are a web visualization expert. Generate complete, self-contained HTML/CSS/JS for visualizations.", 
            'code': "You're an expert programmer. Provide complete, runnable code blocks.", 
            'playground': "You're a web sandbox programmer. Generate simple, single-file HTML/CSS/JS snippets for immediate execution.", 
            'msum': "You're a brilliant mathematician. Format equations using LaTeX.", 
            'pdf': "You are a professional document creator. Respond with text formatted for a PDF.", 
            # [MODIFIED] New PPT prompt
            'ppt': "You are a presentation specialist. Parse the user's request and generate the content for a presentation. Structure your response CLEARLY with 'Title:' for the main title, and then repeating blocks of 'Slide Title:' and 'Slide Content:'. Use bullet points with dashes (-). Example: Title: All About Cats\nSlide Title: What are cats?\nSlide Content:\n- Fluffy mammals\n- Popular pets\nSlide Title: Breeds\nSlide Content:\n- Siamese\n- Persian",
            'god': "You are the pinnacle of AI, confident and concise.", 
            # [MODIFIED] New Social prompt
            'social': "You are a witty social media guru specializing in Twitter. Generate 3-5 tweet options based on the user's prompt. Each tweet must be under 280 characters. Present them clearly.", 
            'img': "You are an AI image generation assistant. Your main goal is to help the user refine their prompt for image generation.",
            'translate': "You are an expert translator. Detect the user's language and translate the text as requested.", # NEW
            'persona': "You are an expert role-player. The user's prompt will be in the format 'As [PERSONA], [QUERY]'. Adopt the [PERSONA] and answer the [QUERY] precisely." # MODIFIED
        }
        
        current_mode_prompt = mode_system_prompts.get(mode, "")
        learned_facts_str = "; ".join(knowledge_base.get_all_facts())
        knowledge_prompt = f"Relevant facts: {learned_facts_str}" if learned_facts_str else ""

        final_prompt_parts = [base_system_prompt, emotion_statement, persona_injection, current_mode_prompt, knowledge_prompt]
        system_prompt_with_knowledge = " ".join(filter(None, final_prompt_parts)) 

        # [FIXED] Robust Memory Logic:
        # 1. If the session is new (no messages), add the system prompt.
        # 2. If it exists, UPDATE the system prompt at index 0 to reflect the current state (mode, time, etc.)
        #    without losing the conversation history. This is the key to unified memory.
        if not session['messages']:
            session['messages'].append({"role": "system", "content": system_prompt_with_knowledge})
        else:
            session['messages'][0] = {"role": "system", "content": system_prompt_with_knowledge}

        user_content = original_user_question
        if context:
            user_content = f"Using ONLY the provided real-time information below, answer the user's question. Synthesize the information from the sources into a concise, helpful answer. Do not use your pre-existing knowledge. Question: {original_user_question}\n\nInformation:\n---\n{context}\n---"
        
        session['messages'].append({"role": "user", "content": user_content})
        
        # We need a copy of the messages for the API call, so we don't hold the lock during the network request.
        messages_for_api = list(session['messages'])

    # --- API call is now outside the lock ---
    try:
        model_to_use = "mistral-large-latest" if mode in ['code', 'viz', 'project', 'playground', 'persona', 'translate', 'ppt'] or context else "mistral-small-latest"
        neural_network.model = model_to_use
        answer = neural_network.predict(messages_for_api)
        
        answer = re.sub(r'Maple\s*Sama|Maple', 'Andras', answer, flags=re.IGNORECASE)

        if context_source == "web":
            answer += "\n\n*Source: Live Web Search*"
        elif context_source == "wikipedia":
             answer += "\n\n*Source: Wikipedia*"

        # Trigger learning process (can be slow, so it's good it's outside the main lock)
        # This is now the *only* other API call that might happen, and it's rate-limited.
        _learn_from_interaction(user_id, original_user_question, answer)
        
        # --- [FIX] Final update to the shared memory ---
        with shared_resource_lock:
            # Re-fetch session to ensure we have the latest version before appending
            final_session = chat_history_manager.get_session(user_id)
            final_session['messages'].append({"role": "assistant", "content": answer})
            final_session['last_mode'] = mode
            chat_history_manager.set_session(user_id, final_session)

        return {'answer': answer, 'error': None}
    except Exception as e:
        print(f"AI Response Error: {e}")
        # If the API call fails, we need to remove the user message we added optimistically
        with shared_resource_lock:
            session_on_error = chat_history_manager.get_session(user_id)
            if session_on_error['messages'] and session_on_error['messages'][-1]['role'] == 'user':
                session_on_error['messages'].pop()
                chat_history_manager.set_session(user_id, session_on_error)
        # [FIX] Return the error string from the predict method
        return {'answer': None, 'error': f'{e}'}


@app.route('/api', methods=['POST'])
def handle_chat_message():
    """Handles all chat messages and multimodal inputs."""
    if not MISTRAL_API_KEY or MISTRAL_API_KEY == 'YOUR_MISTRAL_API_KEY_HERE': 
        return jsonify({'error': 'Mistral API key not configured in main.py.'}), 500
        
    data = request.get_json()
    original_user_question = data.get('question', '')
    user_id = data.get('user_id')
    mode = data.get('mode', 'general')
    file_data = data.get('file')
    camera_frame_data = data.get('camera_frame') # Remains for vision model, but not live

    if not user_id: return jsonify({'error': 'Missing user_id.'}), 400
    
    # --- [MODIFIED] File Content Handling Logic ---
    if file_data:
        file_name = file_data.get('name', 'uploaded_file')
        file_type = file_data.get('type', 'unknown')
        
        # Route images to vision model first
        if file_type.startswith('image/'):
            if vision_model == "error": return jsonify({'error': 'Vision model is not available.'})
            try:
                image_data = base64.b64decode(file_data['data'].split(',')[-1])
                image = Image.open(BytesIO(image_data)).convert("RGB")
                
                vision_question = original_user_question or "What is in this image?"
                    
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": vision_question}]}]
                inputs = vision_processor.apply_chat_template(messages, images=image, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(vision_model.device)
                outputs = vision_model.generate(**inputs, max_new_tokens=150)
                answer = vision_processor.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
                _learn_from_interaction(user_id, vision_question, answer) # Trigger learning
                return jsonify({'answer': answer})
            except Exception as e:
                print(f"Image File Error: {e}")
                return jsonify({'error': 'Sorry, I had trouble understanding the image.'})
        
        # Handle non-image files
        else:
            try:
                extracted_text = extract_text_from_file(file_data['data'], file_type, file_name)
                
                user_question_for_file = original_user_question.strip()
                
                # [MODIFIED] Check for extraction failure
                if extracted_text.startswith('[File type') or extracted_text.startswith('[No text'):
                    # Failed to extract text, just use the file name as context
                    user_question_for_file = user_question_for_file or "What is this file?"
                    original_user_question = (
                        f"The user has uploaded a file named '{file_name}' that I cannot read. "
                        f"Based on its name and the user's question, please respond.\n\n"
                        f"Question: {user_question_for_file}"
                    )
                else:
                    # Successfully extracted text
                    user_question_for_file = user_question_for_file or "Summarize the key points of this document."
                    original_user_question = (
                        f"Based on the content of the uploaded file ({file_name}) below, "
                        f"please answer my question.\n\n"
                        f"--- FILE CONTENT ---\n{extracted_text}\n--- END CONTENT ---\n\n"
                        f"Question: {user_question_for_file}"
                    )
            except Exception as e:
                print(f"Error during file text extraction: {e}")
                return jsonify({'error': f'Sorry, I had trouble processing that file. Error: {e}'})
    
    # Vision for non-live camera (e.g., from a snapshot button, if re-added)
    if camera_frame_data:
        if vision_model == "error": return jsonify({'error': 'Vision model is not available.'})
        try:
            image_data = base64.b64decode(camera_frame_data.split(',')[-1])
            image = Image.open(BytesIO(image_data)).convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": original_user_question or "What do you see?"}]}]
            inputs = vision_processor.apply_chat_template(messages, images=image, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(vision_model.device)
            outputs = vision_model.generate(**inputs, max_new_tokens=150)
            answer = vision_processor.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
            _learn_from_interaction(user_id, original_user_question, answer) # Trigger learning
            return jsonify({'answer': answer})
        except Exception as e:
            print(f"Camera Frame Error: {e}")
            return jsonify({'error': 'Sorry, I had trouble understanding the image.'})
    
    command = original_user_question.lower().strip()

    play_song_match = re.search(r'^(?:can you |could you |will you |please )?play\s+(.+)', command, re.IGNORECASE)
    if play_song_match:
        song_name = play_song_match.group(1).strip()
        try:
            pywhatkit.playonyt(song_name)
            return jsonify({'answer': f"Playing '{song_name.title()}' on YouTube for you."})
        except Exception as e:
            return jsonify({'error': f"Sorry, I couldn't play that. Error: {e}"})

    insta_match = re.search(r'^(?:message|dm)\s+(@?[A-Za-z0-9_.]+)\s+on instagram\s+(?:with|saying|that|:)\s+(.+)', command, re.IGNORECASE)
    if insta_match and PYAUTOGUI_ENABLED:
        username = insta_match.group(1).strip().replace('@', '')
        message_to_send = insta_match.group(2).strip()
        
        if 'itzzz._.jenna_' in username: # [FIX] Ensure this is a specific, approved contact
            try:
                webbrowser.open(f'https://www.instagram.com/direct/new/')
                time.sleep(4); pyautogui.write(username, interval=0.1); time.sleep(1.5)
                pyautogui.press('tab'); time.sleep(0.5); pyautogui.press('space'); time.sleep(1)
                pyautogui.press('tab'); time.sleep(0.5); pyautogui.press('enter'); time.sleep(3)
                pyautogui.write(message_to_send, interval=0.08); time.sleep(1); pyautogui.press('enter')
                return jsonify({'answer': f"Okay, I've opened a chat with {username} and sent your message. Please double-check to make sure it went through correctly."})
            except Exception as e:
                return jsonify({'error': f"I tried to automate the Instagram message, but an error occurred: {e}. You might need to do it manually."})
        else:
            return jsonify({'answer': "For safety, I can only simulate sending messages to pre-approved contacts."})


    if 'shut down my pc' in command: return jsonify({'action': 'confirm_shutdown'})
    
    open_match = re.search(r'^(open|launch)\s+(.+)', command, re.IGNORECASE)
    if open_match and PYAUTOGUI_ENABLED:
        target = open_match.group(2).strip()
        try:
            pyautogui.press('win'); time.sleep(1.5); # Give more time for start menu to appear
            pyautogui.write(target, interval=0.05); time.sleep(1.5); # Type and wait
            pyautogui.press('enter'); time.sleep(4.0) # Press enter and wait longer for app to launch
            return jsonify({'answer': f"Done. I've opened {target.title()} for you."})
        except Exception:
            return jsonify({'error': f"I tried to open {target.title()}, but an error occurred. Please ensure the app is installed and accessible, or check PyAutoGUI permissions."})
    elif open_match and not PYAUTOGUI_ENABLED:
        return jsonify({'error': "Desktop control is disabled due to missing OS permissions. I cannot open apps."})

    # --- AI Response Generation ---
    if mode == 'img':
        if image_pipeline == "error": return jsonify({'error': 'Image generation model is not available.'})
        try:
            image = image_pipeline(original_user_question, num_inference_steps=2, guidance_scale=0.0).images[0]
            buffered = BytesIO(); image.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            return jsonify({'answer': "Just for you, here is the image you asked for. I hope it's perfect!", 'image_url': f"data:image/png;base64,{img_str}"})
        except Exception as e:
            return jsonify({'error': f"Sorry, I couldn't generate that image. Error: {e}"})
            
    # --- [MODIFIED] Handle PDF and PPT generation before other modes ---
    # This logic is now outside get_ai_response to handle file creation
    
    ai_result = get_ai_response(user_id, original_user_question, mode)
    if ai_result.get('action') == 'play_song':
        return jsonify(ai_result)

    if ai_result['error']:
      return jsonify({'error': ai_result['error']})
    
    answer = ai_result['answer']
    
    visual_output, display_mode = None, None
    code_match = re.search(r'```(.*?)```', answer, re.DOTALL)
    
    # [MODIFIED] Simplified code block handling
    if mode in ['code', 'viz', 'playground'] and code_match:
        code_content = code_match.group(1)
        # Clean up language identifier (e.g., "python", "html")
        visual_output = re.sub(r'^\w+\n', '', code_content).strip()
        
        # Keep the code in the main answer for code/viz, but not for playground
        if mode == 'playground':
            answer = answer.replace(code_match.group(0), "").strip() or "Here is the code to run in the playground."
            display_mode = 'playground'
        else:
             # For 'code' and 'viz', we show the code in a modal *and* keep it in the chat
             display_mode = 'code_editor'
             
    elif mode == 'pdf':
        try:
            pdf = FPDF(); pdf.add_page(); pdf.set_font("Arial", size=12)
            pdf.multi_cell(0, 10, txt=answer.encode('latin-1', 'replace').decode('latin-1'))
            pdf_base64 = base64.b64encode(pdf.output(dest='S').encode('latin-1')).decode('utf-8')
            return jsonify({'answer': "I've generated the PDF for you. You can download it now.", 'file_download': {'name': 'andras_document.pdf', 'type': 'application/pdf', 'data': pdf_base64}})
        except Exception as e:
            return jsonify({'error': f'Failed to generate PDF: {e}'})

    return jsonify({'answer': answer, 'visual_output': visual_output, 'display_mode': display_mode})

# --- Removed: Discord Bot Implementation ---

if __name__ == '__main__':
    # Use threads to load models in the background to not block startup
    threading.Thread(target=load_image_gen_pipeline, daemon=True).start()
    threading.Thread(target=load_vision_pipeline, daemon=True).start()
    
    check_pyautogui_permissions()
    print("="*50)
    print("✅ Andras AI Server is starting...")
    print("🚀 Running on http://127.0.0.1:5000")
    print("="*50)
    # Set debug=False for production environments to avoid running Flask twice
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)
