# First, make sure you have Flask and the necessary libraries installed:
# pip install Flask requests torch diffusers transformers accelerate Pillow wikipedia pywhatkit psutil fpdf beautifulsoup4 pyautogui
import os
import json
import re
import requests
from bs4 import BeautifulSoup
import datetime
import wikipedia
import pywhatkit
import time
import psutil
import random
from urllib.parse import quote_plus
import webbrowser
import pyautogui
import threading
import subprocess
import platform

from flask import Flask, request, jsonify, render_template_string
import base64
from io import BytesIO

# --- New Imports for Image Generation & Vision ---
import torch
from diffusers import DiffusionPipeline
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq

# --- New Import for PDF Generation ---
from fpdf import FPDF

# Create the Flask application instance.
app = Flask(__name__)

# --- State Management ---
PYAUTOGUI_ENABLED = False

# --- API Configuration ---
MISTRAL_API_KEY = os.environ.get('MISTRAL_API_KEY', 'ZuHqu6VgXFC7nOpWjF58tXULy9yNYjRf')
MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"

# --- Image Generation Configuration ---
IMAGE_GEN_MODEL_ID = "stabilityai/sd-turbo"
IMAGE_GEN_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_GEN_DTYPE = torch.float16 if IMAGE_GEN_DEVICE == "cuda" else torch.float32
image_pipeline = None

# --- Vision (Image-to-Text) Model Configuration ---
VISION_MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
vision_processor = None
vision_model = None

# --- Smart App/Website Database ---
class SmartApplicationDatabase:
    """Enhanced database for intelligent app and website recognition"""
    def __init__(self):
        self.applications = {
            # Code Editors & IDEs
            'vscode': {'names': ['vscode', 'vs code', 'visual studio code', 'code'], 'type': 'app', 'os_specific': {'windows': 'code.exe', 'darwin': 'Visual Studio Code', 'linux': 'code'}},
            'notepad': {'names': ['notepad', 'note pad'], 'type': 'app', 'os_specific': {'windows': 'notepad.exe', 'darwin': 'TextEdit', 'linux': 'gedit'}},
            'notepadpp': {'names': ['notepad++', 'notepad plus plus', 'npp'], 'type': 'app', 'os_specific': {'windows': 'notepad++.exe'}},
            'pycharm': {'names': ['pycharm', 'py charm'], 'type': 'app', 'os_specific': {'windows': 'pycharm64.exe', 'darwin': 'PyCharm', 'linux': 'pycharm'}},
            'sublime': {'names': ['sublime', 'sublime text'], 'type': 'app', 'os_specific': {'windows': 'sublime_text.exe', 'darwin': 'Sublime Text', 'linux': 'subl'}},
            
            # Browsers
            'chrome': {'names': ['chrome', 'google chrome'], 'type': 'app', 'os_specific': {'windows': 'chrome.exe', 'darwin': 'Google Chrome', 'linux': 'google-chrome'}},
            'firefox': {'names': ['firefox', 'mozilla firefox'], 'type': 'app', 'os_specific': {'windows': 'firefox.exe', 'darwin': 'Firefox', 'linux': 'firefox'}},
            'edge': {'names': ['edge', 'microsoft edge'], 'type': 'app', 'os_specific': {'windows': 'msedge.exe', 'darwin': 'Microsoft Edge', 'linux': 'microsoft-edge'}},
            'brave': {'names': ['brave', 'brave browser'], 'type': 'app', 'os_specific': {'windows': 'brave.exe', 'darwin': 'Brave Browser', 'linux': 'brave-browser'}},
            
            # Media & Entertainment
            'spotify': {'names': ['spotify'], 'type': 'app', 'os_specific': {'windows': 'Spotify.exe', 'darwin': 'Spotify', 'linux': 'spotify'}},
            'vlc': {'names': ['vlc', 'vlc media player', 'vlc player'], 'type': 'app', 'os_specific': {'windows': 'vlc.exe', 'darwin': 'VLC', 'linux': 'vlc'}},
            'itunes': {'names': ['itunes', 'apple music'], 'type': 'app', 'os_specific': {'windows': 'iTunes.exe', 'darwin': 'Music'}},
            
            # Communication
            'discord': {'names': ['discord'], 'type': 'app', 'os_specific': {'windows': 'Discord.exe', 'darwin': 'Discord', 'linux': 'discord'}},
            'slack': {'names': ['slack'], 'type': 'app', 'os_specific': {'windows': 'slack.exe', 'darwin': 'Slack', 'linux': 'slack'}},
            'zoom': {'names': ['zoom'], 'type': 'app', 'os_specific': {'windows': 'Zoom.exe', 'darwin': 'zoom.us', 'linux': 'zoom'}},
            'teams': {'names': ['teams', 'microsoft teams'], 'type': 'app', 'os_specific': {'windows': 'Teams.exe', 'darwin': 'Microsoft Teams', 'linux': 'teams'}},
            'skype': {'names': ['skype'], 'type': 'app', 'os_specific': {'windows': 'Skype.exe', 'darwin': 'Skype', 'linux': 'skype'}},
            
            # Utilities
            'calculator': {'names': ['calculator', 'calc'], 'type': 'app', 'os_specific': {'windows': 'calc.exe', 'darwin': 'Calculator', 'linux': 'gnome-calculator'}},
            'terminal': {'names': ['terminal', 'cmd', 'command prompt', 'powershell'], 'type': 'app', 'os_specific': {'windows': 'cmd.exe', 'darwin': 'Terminal', 'linux': 'gnome-terminal'}},
            'explorer': {'names': ['explorer', 'file explorer', 'files', 'finder'], 'type': 'app', 'os_specific': {'windows': 'explorer.exe', 'darwin': 'Finder', 'linux': 'nautilus'}},
            'paint': {'names': ['paint', 'mspaint'], 'type': 'app', 'os_specific': {'windows': 'mspaint.exe', 'darwin': 'Preview'}},
            'task_manager': {'names': ['task manager', 'taskmanager'], 'type': 'app', 'os_specific': {'windows': 'taskmgr.exe', 'darwin': 'Activity Monitor', 'linux': 'gnome-system-monitor'}},
            
            # Office
            'word': {'names': ['word', 'microsoft word', 'ms word'], 'type': 'app', 'os_specific': {'windows': 'WINWORD.EXE', 'darwin': 'Microsoft Word'}},
            'excel': {'names': ['excel', 'microsoft excel', 'ms excel'], 'type': 'app', 'os_specific': {'windows': 'EXCEL.EXE', 'darwin': 'Microsoft Excel'}},
            'powerpoint': {'names': ['powerpoint', 'microsoft powerpoint', 'ms powerpoint', 'ppt'], 'type': 'app', 'os_specific': {'windows': 'POWERPNT.EXE', 'darwin': 'Microsoft PowerPoint'}},
        }
        
        # Enhanced website database with common variations
        self.websites = {
            'google': {'url': 'google.com', 'variations': ['google', 'google search']},
            'youtube': {'url': 'youtube.com', 'variations': ['youtube', 'yt']},
            'facebook': {'url': 'facebook.com', 'variations': ['facebook', 'fb']},
            'twitter': {'url': 'x.com', 'variations': ['twitter', 'x']},
            'instagram': {'url': 'instagram.com', 'variations': ['instagram', 'insta', 'ig']},
            'linkedin': {'url': 'linkedin.com', 'variations': ['linkedin']},
            'reddit': {'url': 'reddit.com', 'variations': ['reddit']},
            'github': {'url': 'github.com', 'variations': ['github']},
            'stackoverflow': {'url': 'stackoverflow.com', 'variations': ['stackoverflow', 'stack overflow']},
            'amazon': {'url': 'amazon.com', 'variations': ['amazon']},
            'netflix': {'url': 'netflix.com', 'variations': ['netflix']},
            'wikipedia': {'url': 'wikipedia.org', 'variations': ['wikipedia', 'wiki']},
            'gmail': {'url': 'mail.google.com', 'variations': ['gmail', 'google mail']},
            'outlook': {'url': 'outlook.com', 'variations': ['outlook', 'outlook mail']},
            'drive': {'url': 'drive.google.com', 'variations': ['google drive', 'drive']},
            'docs': {'url': 'docs.google.com', 'variations': ['google docs', 'docs']},
            'sheets': {'url': 'sheets.google.com', 'variations': ['google sheets', 'sheets']},
            'twitch': {'url': 'twitch.tv', 'variations': ['twitch']},
            'discord_web': {'url': 'discord.com/app', 'variations': ['discord web']},
            'whatsapp': {'url': 'web.whatsapp.com', 'variations': ['whatsapp', 'whatsapp web']},
            'nasa': {'url': 'nasa.gov', 'variations': ['nasa']},
        }
    
    def get_os(self):
        """Returns the current OS: windows, darwin (macOS), or linux"""
        return platform.system().lower()
    
    def find_application(self, query):
        """Smart search for applications"""
        query_lower = query.lower().strip()
        current_os = self.get_os()
        
        for app_key, app_data in self.applications.items():
            if query_lower in app_data['names']:
                os_specific = app_data.get('os_specific', {})
                app_name = os_specific.get(current_os)
                if app_name:
                    return {'found': True, 'type': 'app', 'name': app_name, 'display_name': app_key}
        return {'found': False}
    
    def find_website(self, query):
        """Smart search for websites"""
        query_lower = query.lower().strip()
        
        for site_key, site_data in self.websites.items():
            if query_lower in site_data['variations']:
                return {'found': True, 'type': 'website', 'url': site_data['url'], 'display_name': site_key}
        return {'found': False}
    
    def intelligent_parse(self, user_input):
        """
        Intelligently parse user input to determine if it's an app, website, or search query
        """
        user_input_lower = user_input.lower().strip()
        
        # Check for apps first
        app_result = self.find_application(user_input_lower)
        if app_result['found']:
            return app_result
        
        # Check for known websites
        website_result = self.find_website(user_input_lower)
        if website_result['found']:
            return website_result
        
        # Check if it looks like a URL
        if '.' in user_input and ' ' not in user_input:
            return {'found': True, 'type': 'url', 'url': user_input}
        
        # Default to search
        return {'found': True, 'type': 'search', 'query': user_input}

app_database = SmartApplicationDatabase()

def check_pyautogui_permissions():
    """Checks if pyautogui has basic permissions to control the mouse."""
    global PYAUTOGUI_ENABLED
    try:
        pyautogui.size()
        PYAUTOGUI_ENABLED = True
        print("✅ PyAutoGUI permissions check passed. Desktop control is enabled.")
    except Exception as e:
        PYAUTOGUI_ENABLED = False
        print(f"❌ PyAutoGUI permissions check failed: {e}")

def load_image_gen_pipeline():
    """Loads the image generation pipeline once on startup."""
    global image_pipeline
    if image_pipeline is None:
        print(f"Loading text-to-image model '{IMAGE_GEN_MODEL_ID}'...")
        try:
            image_pipeline = DiffusionPipeline.from_pretrained(
                IMAGE_GEN_MODEL_ID,
                torch_dtype=IMAGE_GEN_DTYPE,
                safety_checker=None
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
                trust_remote_code=True
            ).to(IMAGE_GEN_DEVICE)
            print("✅ Vision Model loaded successfully.")
        except Exception as e:
            print(f"❌ Error loading vision pipeline: {e}")
            vision_processor, vision_model = "error", "error"
    return vision_processor, vision_model

class AdvancedNeuralNetwork:
    """A simulated advanced neural network for processing and generating text."""
    def __init__(self, api_key, model="mistral-large-latest"):
        self.api_key = api_key
        self.model = model
        self.api_url = MISTRAL_API_URL

    def process_text(self, text):
        """Simulates pre-processing of text for the neural network."""
        print(f"🧠 ANN: Pre-processing text: '{text[:50]}...'")
        return text.strip()

    def predict(self, messages):
        """Makes a prediction based on the message history."""
        print(f"🚀 ANN: Generating prediction with model {self.model}...")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {"model": self.model, "messages": messages}
        
        try:
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            print("✅ ANN: Prediction successful.")
            return response.json()['choices'][0]['message']['content']
        except requests.exceptions.RequestException as e:
            print(f"❌ ANN: Prediction failed: {e}")
            raise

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

class ChatHistoryManager:
    """Manages loading and saving the main chat history object to a file."""
    def __init__(self, filepath='chat_history.json'):
        self.filepath = filepath
        self.history = self.load()

    def load(self):
        """Loads chat history from a JSON file."""
        if os.path.exists(self.filepath):
            with open(self.filepath, 'r') as f:
                try:
                    return json.load(f)
                except json.JSONDecodeError:
                    return {}
        return {}

    def save(self):
        """Saves the entire chat history to a JSON file."""
        with open(self.filepath, 'w') as f:
            json.dump(self.history, f, indent=4)

    def get_session(self, user_id):
        """Gets a specific user's session from the history."""
        return self.history.get(user_id)

    def set_session(self, user_id, session_data):
        """Updates a user's session and saves the history."""
        self.history[user_id] = session_data
        self.save()

knowledge_base = KnowledgeBase()
chat_history_manager = ChatHistoryManager()

def smart_open_application(target, text_to_type=None):
    """
    Intelligently opens applications using multiple methods
    """
    if not PYAUTOGUI_ENABLED:
        return {'success': False, 'message': 'Desktop control is disabled due to missing permissions.'}
    
    result = app_database.intelligent_parse(target)
    
    try:
        if result['type'] == 'app':
            app_name = result['name']
            current_os = app_database.get_os()
            
            # Try different methods based on OS
            if current_os == 'windows':
                # Method 1: Direct execution
                try:
                    subprocess.Popen(app_name)
                    time.sleep(2)
                    if text_to_type:
                        pyautogui.write(text_to_type, interval=0.02)
                    return {'success': True, 'message': f"Opened {result['display_name']}"}
                except:
                    # Method 2: Start menu
                    pyautogui.press('win')
                    time.sleep(1)
                    pyautogui.write(result['display_name'], interval=0.05)
                    time.sleep(1)
                    pyautogui.press('enter')
                    time.sleep(2)
                    if text_to_type:
                        pyautogui.write(text_to_type, interval=0.02)
                    return {'success': True, 'message': f"Opened {result['display_name']}"}
            
            elif current_os == 'darwin':  # macOS
                subprocess.Popen(['open', '-a', app_name])
                time.sleep(2)
                if text_to_type:
                    pyautogui.write(text_to_type, interval=0.02)
                return {'success': True, 'message': f"Opened {result['display_name']}"}
            
            elif current_os == 'linux':
                subprocess.Popen([app_name])
                time.sleep(2)
                if text_to_type:
                    pyautogui.write(text_to_type, interval=0.02)
                return {'success': True, 'message': f"Opened {result['display_name']}"}
        
        return {'success': False, 'message': f"Could not open {target}"}
        
    except Exception as e:
        print(f"Error opening application: {e}")
        return {'success': False, 'message': f"Failed to open {target}: {str(e)}"}

def smart_open_website(target):
    """
    Intelligently opens websites or performs searches
    """
    result = app_database.intelligent_parse(target)
    
    if result['type'] == 'website':
        url = f"https://www.{result['url']}"
        return {'success': True, 'url': url, 'message': f"Opening {result['display_name']}"}
    
    elif result['type'] == 'url':
        url = result['url']
        if not url.startswith(('http://', 'https://')):
            url = f"https://{url}"
        return {'success': True, 'url': url, 'message': f"Opening {url}"}
    
    elif result['type'] == 'search':
        search_url = f"https://www.google.com/search?q={quote_plus(result['query'])}"
        return {'success': True, 'url': search_url, 'message': f"Searching for '{result['query']}'"}
    
    return {'success': False, 'message': 'Could not determine what to open'}

# Keep your existing route handlers...
# (I'll include the key updated route below)

@app.route('/')
def serve_chat_html():
    """Serves the HTML content - keeping your existing HTML"""
    # Your existing HTML code here - it's fine as is
    pass  # Replace with your HTML

@app.route('/api', methods=['POST'])
def handle_chat_message():
    """
    Enhanced chat handler with improved app/website opening
    """
    if not MISTRAL_API_KEY or MISTRAL_API_KEY == 'YOUR_MISTRAL_API_KEY_HERE':
        return jsonify({'error': 'Mistral API key not configured on the server.'}), 500

    data = request.get_json()
    if not data:
        return jsonify({'error': 'Invalid request format.'}), 400
        
    original_user_question = data.get('question', '')
    user_question = original_user_question
    user_id = data.get('user_id')
    mode = data.get('mode', 'general')
    file_data = data.get('file')
    screenshot_data = data.get('screenshot')
    camera_frame_data = data.get('camera_frame')

    if not user_id:
        return jsonify({'error': 'Missing user_id.'}), 400
    
    command = user_question.lower().strip()
    
    # Enhanced open command handling
    open_match = re.search(r'^(?:open|launch|go to|start)\s+(.+)', command, re.IGNORECASE)
    if open_match:
        target = open_match.group(1).strip()
        text_to_type = None

        # Check if user wants to type something
        if ' and type ' in target.lower():
            parts = target.split(re.compile(r' and type ', re.IGNORECASE), 1)
            target = parts[0].strip()
            text_to_type = parts[1].strip()

        # Try to open as application first
        app_result = smart_open_application(target, text_to_type)
        if app_result['success']:
            return jsonify({'answer': app_result['message']})
        
        # Try as website/URL/search
        web_result = smart_open_website(target)
        if web_result['success']:
            return jsonify({
                'action': 'open_url',
                'url': web_result['url'],
                'answer': web_result['message']
            })
        
        # Fallback
        return jsonify({'answer': f"I'm not sure how to open '{target}'. Could you be more specific?"})

    # Music playback - enhanced
    play_match = re.search(r'play\s+(.+)', command, re.IGNORECASE)
    if play_match:
        song_name = play_match.group(1).strip()
        try:
            pywhatkit.playonyt(song_name)
            return jsonify({'answer': f"Playing '{song_name}' on YouTube."})
        except Exception as e:
            return jsonify({'error': f"Couldn't play that: {e}"})

    # Your existing handlers for other commands...
    # (Keep all your other code for vision, image generation, etc.)
    
    # Continue with LLM processing for other queries...
    neural_network = AdvancedNeuralNetwork(api_key=MISTRAL_API_KEY)
    session = chat_history_manager.get_session(user_id) or {"last_mode": "general", "messages": []}
    
    # Your existing LLM logic here...
    
    return jsonify({'answer': 'Response'})  # Placeholder

# Keep all your other existing routes...

if __name__ == '__main__':
    threading.Thread(target=load_image_gen_pipeline).start()
    threading.Thread(target=load_vision_pipeline).start()
    
    check_pyautogui_permissions()
    print("="*50)
    print("✅ Andras AI Server is starting...")
    print("🚀 Running on http://127.0.0.1:5000")
    print("="*50)
    app.run(host='127.0.0.1', port=5000, debug=True)