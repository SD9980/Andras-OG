# First, make sure you have Flask and the necessary libraries installed:
# pip install Flask requests torch diffusers transformers accelerate Pillow wikipedia pywhatkit psutil fpdf beautifulsoup4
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

from flask import Flask, request, jsonify, render_template_string
import base64
from io import BytesIO

# --- New Imports for Image Generation & Vision ---
import torch
from diffusers import DiffusionPipeline
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# --- New Import for PDF Generation ---
from fpdf import FPDF

# Create the Flask application instance.
app = Flask(__name__)

# --- API Configuration ---
# A more secure approach is to use environment variables.
# Example: export MISTRAL_API_KEY='Your-API-Key'
MISTRAL_API_KEY = os.environ.get('MISTRAL_API_KEY', 'ZuHqu6VgXFC7nOpWjF58tXULy9yNYjRf')
MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"

# --- Image Generation Configuration ---
IMAGE_GEN_MODEL_ID = "stabilityai/sd-turbo"
IMAGE_GEN_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_GEN_DTYPE = torch.float16 if IMAGE_GEN_DEVICE == "cuda" else torch.float32
image_pipeline = None # Global variable to hold the loaded pipeline

# --- Vision (Image-to-Text) Model Configuration ---
VISION_MODEL_ID = "Salesforce/blip-image-captioning-base"
vision_processor = None
vision_model = None

def load_image_gen_pipeline():
    """Loads the image generation pipeline once on startup."""
    global image_pipeline
    if image_pipeline is None:
        print(f"Loading model '{IMAGE_GEN_MODEL_ID}' onto device: {IMAGE_GEN_DEVICE} with dtype: {IMAGE_GEN_DTYPE}...")
        try:
            image_pipeline = DiffusionPipeline.from_pretrained(
                IMAGE_GEN_MODEL_ID,
                torch_dtype=IMAGE_GEN_DTYPE,
                safety_checker=None
            ).to(IMAGE_GEN_DEVICE)
            if IMAGE_GEN_DEVICE == "cuda":
                image_pipeline.enable_attention_slicing()
            print("✅ Image Generation Model loaded successfully.")
        except Exception as e:
            print(f"❌ Error loading image generation pipeline: {e}")
            image_pipeline = "error"
    return image_pipeline

def load_vision_pipeline():
    """Loads the vision (image-to-text) pipeline once on startup."""
    global vision_processor, vision_model
    if vision_processor is None or vision_model is None:
        print(f"Loading vision model '{VISION_MODEL_ID}' onto device: {IMAGE_GEN_DEVICE}...")
        try:
            vision_processor = BlipProcessor.from_pretrained(VISION_MODEL_ID)
            vision_model = BlipForConditionalGeneration.from_pretrained(VISION_MODEL_ID).to(IMAGE_GEN_DEVICE)
            print("✅ Vision Model loaded successfully.")
        except Exception as e:
            print(f"❌ Error loading vision pipeline: {e}")
            vision_processor, vision_model = "error", "error"
    return vision_processor, vision_model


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

    def get_all_facts(self):
        """Returns all learned facts."""
        return self.facts

# --- Chat History Persistence ---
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
                    return {} # Return empty dict if file is corrupt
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
        self.save() # Save on every update

# Instantiate the managers for knowledge and chat history.
knowledge_base = KnowledgeBase()
chat_history_manager = ChatHistoryManager()


@app.route('/')
def serve_chat_html():
    """
    Serves the HTML content for the chat application.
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
    
    <!-- MediaPipe Hand Tracking -->
    <script src="https://cdn.jsdelivr.net/npm/@mediapipe/camera_utils/camera_utils.js" crossorigin="anonymous"></script>
    <script src="https://cdn.jsdelivr.net/npm/@mediapipe/drawing_utils/drawing_utils.js" crossorigin="anonymous"></script>
    <script src="https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js" crossorigin="anonymous"></script>
    
    <!-- NEW: Syntax Highlighting (highlight.js) -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/atom-one-dark.min.css">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>

    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        :root {
            /* --- Theme Variables --- */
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
            --scroll-btn-bg: rgba(255, 255, 255, 0.1);
            --scroll-btn-hover-bg: rgba(255, 255, 255, 0.2);
            --progress-bar-bg: rgba(255, 255, 255, 0.1);
            --theme-transition-color: #6366f1;
        }

        .theme-light {
            --bg-primary: #f0f2f5;
            --bg-secondary: #ffffff;
            --text-primary: #1a1a1a;
            --text-secondary: #333333;
            --text-placeholder: rgba(0, 0, 0, 0.5);
            --liquid-glass-bg: rgba(0, 0, 0, 0.03);
            --liquid-glass-border: rgba(0, 0, 0, 0.08);
            --liquid-glass-hover-bg: rgba(0, 0, 0, 0.06);
            --liquid-glass-hover-border: rgba(0, 0, 0, 0.12);
            --user-message-bg: rgba(0, 122, 255, 0.8);
            --bot-message-bg: rgba(230, 230, 230, 1);
            --scroll-btn-bg: rgba(0, 0, 0, 0.1);
            --scroll-btn-hover-bg: rgba(0, 0, 0, 0.2);
            --progress-bar-bg: rgba(0, 0, 0, 0.1);
            --theme-transition-color: #8b5cf6;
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
            --user-message-bg: rgba(5, 255, 255, 0.15);
            --bot-message-bg: rgba(236, 72, 153, 0.1);
            --scroll-btn-bg: rgba(236, 72, 153, 0.2);
            --scroll-btn-hover-bg: rgba(236, 72, 153, 0.3);
            --progress-bar-bg: rgba(236, 72, 153, 0.1);
            --theme-transition-color: #ec4899;
        }

        body {
            font-family: 'Inter', sans-serif;
            color: var(--text-primary);
            background: linear-gradient(135deg, #1f005c, #0d0d0f 50%, #5b0060);
            background-size: 400% 400%;
            animation: gradientBG 25s ease infinite;
            overflow: hidden;
            transition: color 0.7s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .god-mode-active body {
            animation: gradientBG 10s ease infinite, godModeEffect 1s infinite alternate;
        }

        @keyframes godModeEffect {
            from { filter: brightness(1); }
            to { filter: brightness(1.1) contrast(1.1); }
        }

        @keyframes gradientBG {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        
        .desktop-container {
            width: 100vw;
            height: 100vh;
            display: flex;
            flex-direction: column;
            background: transparent;
        }

        #theme-transition-overlay {
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            background-color: var(--theme-transition-color);
            z-index: 9999;
            pointer-events: none;
            clip-path: circle(0% at 50% 50%);
            transition: clip-path 0.8s cubic-bezier(0.76, 0, 0.24, 1);
        }
        #theme-transition-overlay.active {
            clip-path: circle(150% at 50% 50%);
        }

        .liquid-glass {
            background: var(--liquid-glass-bg);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid var(--liquid-glass-border);
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
            transition: all 0.7s cubic-bezier(0.2, 0.8, 0.2, 1);
        }
        
        .liquid-glass-pulse {
            animation: liquidPulse 3s infinite ease-in-out;
        }

        @keyframes liquidPulse {
            0%, 100% { box-shadow: 0 0 10px rgba(148, 163, 184, 0.2); }
            50% { box-shadow: 0 0 20px rgba(148, 163, 184, 0.4); }
        }

        .mode-button, .sidebar-button {
            transition: all 0.3s cubic-bezier(0.2, 0.8, 0.2, 1);
            cursor: pointer;
        }
        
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

        .mode-button:hover, .mode-button.active, .sidebar-button:hover, .sidebar-button.active-nav-button {
            background: var(--liquid-glass-hover-bg);
            border-color: var(--liquid-glass-hover-border);
            transform: translateY(-2px);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
        }
        
        @keyframes activeGlow {
            0%, 100% { box-shadow: 0 0 5px var(--liquid-glass-hover-border), 0 0 10px var(--liquid-glass-hover-border); }
            50% { box-shadow: 0 0 15px var(--liquid-glass-hover-border), 0 0 25px var(--liquid-glass-hover-border); }
        }
        .mode-button.active {
            animation: activeGlow 2.5s infinite ease-in-out;
        }


        .chat-input {
            transition: all 0.3s cubic-bezier(0.2, 0.8, 0.2, 1);
            min-height: 48px; max-height: 200px;
            overflow-y: auto; line-height: 1.5;
            background: var(--liquid-glass-bg); color: var(--text-primary);
        }

        .chat-input:focus {
            background: var(--liquid-glass-hover-bg);
            border-color: var(--liquid-glass-hover-border);
            box-shadow: 0 0 10px rgba(148, 163, 184, 0.3), 0 0 20px rgba(148, 163, 184, 0.2);
            outline: none;
        }

        .chat-input:empty::before { content: attr(data-placeholder); color: var(--text-placeholder); }

        #scroll-to-top-btn, #stop-speech-btn {
            position: absolute; bottom: 8rem;
            z-index: 99; cursor: pointer; opacity: 0;
            transition: opacity 0.3s ease, transform 0.3s ease, background-color 0.7s ease;
            transform: translateY(20px) scale(0.9);
            padding: 0.75rem; border-radius: 9999px;
            display: flex; align-items: center; justify-content: center;
            background: var(--scroll-btn-bg);
        }
        #scroll-to-top-btn { right: 2.5rem; color: var(--text-primary); }
        #stop-speech-btn { right: 6.5rem; color: #ef4444; }
        
        #scroll-to-top-btn:hover, #stop-speech-btn:hover { background-color: var(--scroll-btn-hover-bg); }
        #scroll-to-top-btn.show, #stop-speech-btn.show { opacity: 1; transform: translateY(0) scale(1); }

        #content-container { flex-grow: 1; overflow-y: auto; padding: 1.5rem; transition: margin-left 0.4s cubic-bezier(0.4, 0, 0.2, 1); }

        .message-container { display: flex; flex-direction: column; margin-bottom: 1rem; max-width: 80%; animation: fadeIn 0.5s ease-in-out; }
        .user-message-container { align-items: flex-end; margin-left: auto; }
        .bot-message-container { align-items: flex-start; margin-right: auto; }

        .message-bubble { padding: 0.75rem 1.25rem; border-radius: 1.25rem; line-height: 1.5; word-wrap: break-word; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1); max-width: 100%; transition: background-color 0.7s ease, color 0.7s ease; }
        .user-message { background-color: var(--user-message-bg); color: var(--text-secondary); border-radius: 1.25rem 1.25rem 0.25rem 1.25rem; }
        .theme-light .user-message { color: #fff; }
        .bot-message { background-color: var(--bot-message-bg); color: var(--text-primary); border-radius: 1.25rem 1.25rem 1.25rem 0.25rem; }
        
        .bot-message pre { margin: 0.5rem 0; border-radius: 0.5rem; position: relative; padding-top: 2.5rem; }
        .bot-message code { font-family: 'Courier New', Courier, monospace; }

        .copy-code-btn {
            position: absolute;
            top: 0.5rem;
            right: 0.5rem;
            background-color: rgba(255, 255, 255, 0.1);
            color: var(--text-secondary);
            border: 1px solid var(--liquid-glass-border);
            padding: 0.25rem 0.5rem;
            border-radius: 0.375rem;
            font-size: 0.75rem;
            cursor: pointer;
            opacity: 0.7;
            transition: all 0.2s ease;
        }
        .copy-code-btn:hover {
            opacity: 1;
            background-color: rgba(255, 255, 255, 0.2);
        }

        @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
        .chat-history { display: flex; flex-direction: column; }
        .loading-dots::after { content: '.'; animation: dots 1.4s infinite; }
        @keyframes dots { 0%, 20% { content: '.'; } 40% { content: '..'; } 60% { content: '...'; } }
        
        .output-container { flex-grow: 1; }
        
        .visual-output-display {
            text-align: center;
            padding: 2rem;
            font-size: 2.5rem;
            font-weight: 600;
            border-radius: 1.5rem;
            animation: fadeIn 1s ease-in-out;
            background: rgba(168, 85, 247, 0.1);
            border: 1px solid rgba(168, 85, 247, 0.3);
            color: var(--text-primary);
        }

        .video-container { position: relative; width: 100%; padding-bottom: 56.25%; height: 0; border-radius: 1.25rem; overflow: hidden; background-color: #000; }
        .video-container iframe { position: absolute; top: 0; left: 0; width: 100%; height: 100%; }

        .screen { transition: opacity 0.4s ease-in-out; animation: fadeInUp 0.5s ease-in-out forwards; }
        .screen.hidden { opacity: 0; pointer-events: none; position: absolute; animation: none; }
        
        .progress-bar-container { background-color: var(--progress-bar-bg); border-radius: 9999px; overflow: hidden; height: 1.5rem; transition: background-color 0.7s ease; }
        .progress-bar { height: 100%; border-radius: 9999px; transition: width 0.5s ease-in-out, background-color 0.5s ease-in-out; background-image: linear-gradient(45deg, rgba(255, 255, 255, 0.15) 25%, transparent 25%, transparent 50%, rgba(255, 255, 255, 0.15) 50%, rgba(255, 255, 255, 0.15) 75%, transparent 75%, transparent); background-size: 2rem 2rem; animation: progress-bar-stripes 2s linear infinite; }
        @keyframes progress-bar-stripes { from { background-position: 2rem 0; } to { background-position: 0 0; } }

        #file-preview-container {
            position: absolute; bottom: 100%; left: 1rem; right: 1rem;
            background: var(--liquid-glass-bg); border: 1px solid var(--liquid-glass-border);
            padding: 0.5rem; border-radius: 0.75rem; margin-bottom: 0.5rem;
            display: flex; align-items: center; justify-content: space-between;
            opacity: 0; transform: translateY(10px);
            transition: all 0.3s ease; pointer-events: none;
        }
        #file-preview-container.visible { opacity: 1; transform: translateY(0); pointer-events: auto; }
        #file-preview-container img { max-height: 40px; border-radius: 0.25rem; }
        #file-preview-container span { flex-grow: 1; margin: 0 0.5rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: 0.875rem; }
        
        @keyframes fadeInUp { from { opacity: 0; transform: translate3d(0, 20px, 0); } to { opacity: 1; transform: translate3d(0, 0, 0); } }
        footer .flex-wrap > .mode-button { opacity: 0; transform: translateY(10px); animation: fadeInUp 0.5s ease-out forwards; }
        footer .flex-wrap > .mode-button:nth-child(1) { animation-delay: 0.1s; }
        footer .flex-wrap > .mode-button:nth-child(2) { animation-delay: 0.15s; }
        footer .flex-wrap > .mode-button:nth-child(3) { animation-delay: 0.2s; }
        footer .flex-wrap > .mode-button:nth-child(4) { animation-delay: 0.25s; }
        footer .flex-wrap > .mode-button:nth-child(5) { animation-delay: 0.3s; }
        footer .flex-wrap > .mode-button:nth-child(6) { animation-delay: 0.35s; }
        footer .flex-wrap > .mode-button:nth-child(7) { animation-delay: 0.4s; }
        footer .flex-wrap > .mode-button:nth-child(8) { animation-delay: 0.45s; } 
        footer .flex-wrap > .mode-button:nth-child(9) { animation-delay: 0.5s; } 
        footer .flex-wrap > .mode-button:nth-child(10) { animation-delay: 0.55s; }
        footer .flex-wrap > .mode-button:nth-child(11) { animation-delay: 0.6s; } 
        footer .flex-wrap > .mode-button:nth-child(12) { animation-delay: 0.65s; }
        footer .flex-wrap > .mode-button:nth-child(13) { animation-delay: 0.7s; }
        footer .flex-wrap > .mode-button:nth-child(14) { animation-delay: 0.75s; }
        footer .flex-wrap > .mode-button:nth-child(15) { animation-delay: 0.8s; }

        .video-overlay-container {
            position: fixed;
            bottom: 8rem;
            right: 1.5rem;
            width: 250px;
            z-index: 100;
            border-radius: 1rem;
            overflow: hidden;
            display: none;
            flex-direction: column;
            animation: fadeIn 0.5s;
        }
        .video-overlay-container video {
            width: 100%;
            height: auto;
            transform: scaleX(-1);
        }
        .video-overlay-controls {
            background-color: rgba(0,0,0,0.7);
            padding: 0.5rem;
            text-align: center;
        }
        .stop-stream-btn {
            background-color: #ef4444;
            color: white;
            border: none;
            padding: 0.5rem 1rem;
            border-radius: 0.5rem;
            cursor: pointer;
        }
        
        #hand-overlay-canvas {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            pointer-events: none;
        }
        
        .reflect-btn {
            background: var(--liquid-glass-bg);
            border: 1px solid var(--liquid-glass-border);
            color: var(--text-secondary);
            transition: all 0.3s ease;
        }
        .reflect-btn:hover {
            background: rgba(168, 85, 247, 0.2);
            border-color: rgba(168, 85, 247, 0.4);
            color: var(--text-primary);
        }
        .reflect-btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        
        /* Sidebar Styles */
        #sidebar {
            position: fixed;
            top: 0;
            left: 0;
            height: 100%;
            width: 260px;
            transform: translateX(-100%);
            transition: transform 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            z-index: 1000;
            padding-top: 80px; /* Space for top bar */
        }
        #sidebar.open {
            transform: translateX(0);
        }
        #main-content {
            transition: margin-left 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        }
        #main-content.sidebar-open {
            margin-left: 260px;
        }

    </style>
</head>
<body class="theme-dark">
    <div id="theme-transition-overlay"></div>
    
    <!-- Sidebar -->
    <aside id="sidebar" class="liquid-glass flex flex-col p-4 space-y-2">
        <button id="home-btn" class="sidebar-button active-nav-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-home w-6 text-center"></i><span>Home</span></button>
        <button id="persona-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-theater-masks w-6 text-center"></i><span>Persona</span></button>
        <button id="manual-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-book w-6 text-center"></i><span>Manual</span></button>
        <button id="system-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-server w-6 text-center"></i><span>System</span></button>
        <button id="rights-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-gavel w-6 text-center"></i><span>Rights</span></button>
        <button id="credits-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-star w-6 text-center"></i><span>Credits</span></button>
        <button id="about-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-info-circle w-6 text-center"></i><span>About</span></button>
        <button id="briefing-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-sun w-6 text-center"></i><span>Briefing</span></button>
        <div class="!mt-auto"> <!-- Pushes items below to the bottom -->
             <button id="theme-changer-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-palette w-6 text-center"></i><span>Change Theme</span></button>
             <button id="clear-btn" class="sidebar-button w-full text-left px-4 py-3 rounded-lg flex items-center space-x-3"><i class="fas fa-trash w-6 text-center"></i><span>Clear Chat</span></button>
        </div>
    </aside>

    <div id="main-content" class="desktop-container">
        <!-- Top Bar -->
        <header class="liquid-glass px-4 sm:px-8 py-4 flex items-center justify-between z-10 flex-shrink-0">
            <div class="w-1/3 flex items-center gap-2">
                 <button id="sidebar-toggle-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-bars"></i></button>
            </div>
            <div class="w-1/3 text-center">
                <h1 class="text-2xl font-semibold">Andras AI</h1>
            </div>
            <div class="w-1/3"></div>
        </header>

        <!-- Main Content Area -->
        <main id="content-container" class="relative flex-grow p-4 container mx-auto max-w-5xl w-full">
            <div id="home-screen" class="screen liquid-glass-pulse p-10 rounded-3xl text-center flex flex-col items-center justify-center h-full">
                <h2 id="home-greeting" class="text-4xl font-semibold mb-3">Hello there!</h2>
                <p id="home-date" class="text-lg text-gray-300">Let's get started.</p>
                <div class="mt-8">
                    <p class="text-gray-400 mb-2">Feeling curious?</p>
                    <button id="suggestion-btn" class="liquid-glass px-6 py-3 rounded-full hover:bg-green-500/30 transition-all duration-300">
                        <i class="fas fa-lightbulb mr-2"></i>Suggest a Topic
                    </button>
                </div>
            </div>
            
            <div id="chat-screen" class="screen hidden flex flex-col h-full chat-history w-full"></div>
            <div id="visual-output-container" class="hidden output-container mt-4 mb-8 w-full"></div>

            <div id="manual-screen" class="screen hidden w-full h-full flex flex-col items-center p-4">
                <h2 class="text-3xl font-semibold mb-4 text-center">Manual & Tools</h2>
                <p class="text-center text-gray-300 mb-6 max-w-3xl">This is where you can learn about the tools Andras uses, like the Viz tool for coding and the Msum tool for math problems.</p>
                <div class="flex flex-col md:flex-row gap-6 w-full max-w-4xl">
                    <div class="liquid-glass p-6 rounded-2xl text-left flex-1">
                        <div class="flex items-center space-x-2 mb-2"><i class="fas fa-laptop-code text-blue-400 text-xl"></i><h3 class="text-2xl font-bold">VIZ Mode</h3></div>
                        <p class="text-gray-400">Use VIZ for coding and programming tasks. It provides a dedicated output environment for code execution and visualization.</p>
                        <ul class="list-disc list-inside mt-4 text-gray-400 space-y-1">
                            <li>Python, JavaScript, and more</li>
                            <li>Interactive code execution</li>
                            <li>Real-time output visualization</li>
                            <li>Debugging and error handling</li>
                        </ul>
                    </div>
                    <div class="liquid-glass p-6 rounded-2xl text-left flex-1">
                        <div class="flex items-center space-x-2 mb-2"><i class="fas fa-calculator text-purple-400 text-xl"></i><h3 class="text-2xl font-bold">Msum Mode</h3></div>
                        <p class="text-gray-400">Use Msum for mathematical problem solving with graph generation and step-by-step solutions.</p>
                        <ul class="list-disc list-inside mt-4 text-gray-400 space-y-1">
                            <li>Algebra and calculus</li>
                            <li>Graph plotting and visualization</li>
                            <li>Step-by-step solutions</li>
                            <li>Statistical analysis</li>
                        </ul>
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
                 <h2 class="text-3xl font-semibold mb-4 text-center">Rights</h2>
                <div class="flex flex-col gap-6 w-full max-w-3xl text-left">
                    <div class="liquid-glass p-6 rounded-2xl"><div class="flex items-center space-x-2 mb-2"><i class="fas fa-copyright text-red-400 text-lg"></i><h3 class="text-xl font-bold">Copyright & Terms</h3></div><p class="text-sm text-gray-400">Andras, including its underlying code, architecture, and the local Large Language Model (LLM) created by SD, is the exclusive intellectual property of SD. This includes all software, algorithms, and training data used to build and operate the bot. The name "Andras" and any associated logos or branding are also the sole property of SD.</p><ul class="list-disc list-inside mt-4 text-gray-400 text-sm space-y-1"><li>The content generated by Andras in response to user prompts is a direct product of the custom LLM created by SD. As the human author who developed the core creative and functional elements of this model, SD retains all rights to the generated output. User Ownership of Prompts: Users maintain ownership of the text, data, or images they provide as prompts to Andras. Andras Ownership of Output: The unique, expressive content generated by Andras in response to a user's prompt is copyrighted by SD.</li></ul></div>
                    <div class="liquid-glass p-6 rounded-2xl"><div class="flex items-center space-x-2 mb-2"><i class="fas fa-user-lock text-yellow-400 text-lg"></i><h3 class="text-xl font-bold">User Rights</h3></div><p class="text-sm text-gray-400">This policy acknowledges the principles of fair use. Users may use and share content generated by Andras for personal, non-commercial purposes, such as in casual conversation or for private use. However, any commercial use, public distribution, or modification of Andras's output requires explicit permission from SD. The content generated by Andras is for informational and creative purposes. While efforts have been made to ensure accuracy and appropriateness, Andras may produce responses that are incomplete, incorrect, or offensive. SD is not responsible for any damages or liabilities arising from the use or reliance on content generated by Andras. Users are responsible for evaluating the accuracy and suitability of any output before use.</p></div>
                    <div class="liquid-glass p-6 rounded-2xl"><div class="flex items-center space-x-2 mb-2"><i class="fas fa-brain text-purple-400 text-lg"></i><h3 class="text-xl font-bold">AI Ethics & Limitations</h3></div><p class="text-sm text-gray-400">This model is a custom Large Language Model (LLM) designed and trained by SD. While it aims to provide helpful and accurate information, it may have limitations, including but not limited to:</p><ul class="list-disc list-inside mt-4 text-gray-400 text-sm space-y-1"><li>The model's knowledge is based on the data it was trained on and does not have real-time access to information.</li><li>It may generate incorrect, nonsensical, or biased responses.</li><li>It is a tool, not a human, and should not be relied upon for critical advice or sensitive information.</li></ul></div>
                </div>
            </div>

            <div id="credits-screen" class="screen hidden w-full h-full flex flex-col items-center p-4">
                <h2 class="text-3xl font-semibold mb-4 text-center">Credits</h2>
                <div class="w-full max-w-3xl">
                    <div class="liquid-glass p-6 rounded-2xl text-left w-full mb-4"><div class="flex flex-col items-center"><div class="bg-blue-500 rounded-full w-16 h-16 flex items-center justify-center mb-4"><i class="fas fa-user-circle text-3xl text-white"></i></div><h3 class="text-xl font-bold mb-4">Development Team</h3><div class="flex flex-col gap-4 w-full"><div class="liquid-glass p-4 rounded-xl flex items-center space-x-4"><div class="bg-purple-500 p-2 rounded-full"><i class="fas fa-user text-white"></i></div><div><p class="font-semibold">Designed and Developed by Sreemon Das (SD)</p><p class="text-sm text-gray-400">Lead Developer & UI/UX Designer</p></div></div><div class="liquid-glass p-4 rounded-xl flex items-center space-x-4"><div class="bg-gray-500 p-2 rounded-full"><i class="fas fa-cog text-white"></i></div><div><p class="font-semibold">Powered by Andras API</p><p class="text-sm text-gray-400">AI Engine & Backend Services</p></div></div><div class="liquid-glass p-4 rounded-xl flex items-center space-x-4"><div class="bg-red-500 p-2 rounded-full"><i class="fas fa-heart text-white"></i></div><div><p class="font-semibold">Styled with love and care cuz we care</p><p class="text-sm text-gray-400">User Experience & Interface Design</p></div></div></div></div></div>
                    <div class="liquid-glass p-6 rounded-2xl w-full text-left mt-4"><h3 class="text-xl font-semibold mb-2">Special Thanks</h3><p class="text-sm text-gray-400">Thanks to the open-source community for their contributions.</p><p class="text-sm text-gray-400">Appreciation for beta testers and early adopters.</p><p class="text-sm text-gray-400">Gratitude to all users who provide valuable feedback.</p></div>
                    <div class="text-center text-xs text-gray-500 mt-6">Andras AI v3.3.0 - Phoenix Edition</div>
                </div>
            </div>

            <div id="about-screen" class="screen hidden w-full h-full flex flex-col items-center p-4">
                <h2 class="text-3xl font-semibold mb-6 text-center">About Andras</h2>
                <div class="liquid-glass p-8 rounded-2xl w-full max-w-3xl text-center">
                    <i class="fas fa-brain text-5xl text-purple-400 mb-4"></i>
                    <p class="text-lg text-gray-300 leading-relaxed">
                        I am Andras, an advanced AI system, meticulously designed and developed by <strong>SD, also known as Sreemon Das</strong>. 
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
                            <p class="text-gray-400">Loading weather for Kolkata...</p>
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

        <div id="screenshare-container" class="video-overlay-container liquid-glass">
            <video id="screenshare-video" autoplay muted></video>
            <div class="video-overlay-controls">
                <button id="stop-screenshare-btn" class="stop-stream-btn">Stop Sharing</button>
            </div>
        </div>
        
        <div id="live-camera-container" class="video-overlay-container liquid-glass relative">
            <video id="camera-video" class="w-full h-full" autoplay muted playsinline></video>
            <canvas id="hand-overlay-canvas" class="absolute top-0 left-0 w-full h-full"></canvas>
            <div class="video-overlay-controls absolute bottom-0 w-full">
                <button id="stop-camera-btn" class="stop-stream-btn">Stop Camera</button>
            </div>
        </div>


        <footer class="p-4 flex flex-col items-center w-full max-w-3xl mx-auto flex-shrink-0">
            <div class="relative w-full">
                <div id="file-preview-container"></div>
                <div class="relative w-full flex items-center liquid-glass rounded-3xl">
                    <input type="file" id="file-input" class="hidden">
                    <label for="file-input" class="p-4 cursor-pointer text-gray-400 hover:text-white"><i class="fas fa-paperclip"></i></label>
                    <div id="chat-input" class="chat-input flex-grow p-3 pr-12 bg-transparent border-none" contenteditable="true" data-placeholder="Start typing or attach a file..."></div>
                    <button id="send-button" class="absolute right-3 p-2 bg-blue-500 rounded-full text-white hover:bg-blue-600 focus:outline-none transition-transform transform active:scale-90"><i class="fas fa-arrow-up"></i></button>
                </div>
            </div>
            <div class="flex flex-wrap justify-center gap-2 mt-4 w-full">
                <button id="general-mode" class="mode-button active px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-comments"></i><span>General</span></button>
                <button id="idea-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-lightbulb"></i><span>Idea</span></button>
                <button id="project-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-book-open"></i><span>Project</span></button>
                <button id="learn-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-brain"></i><span>Learn</span></button>
                <button id="viz-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-laptop-code"></i><span>Viz</span></button>
                <button id="code-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-code"></i><span>Code</span></button>
                <button id="msum-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-calculator"></i><span>Msum</span></button>
                <button id="img-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-image"></i><span>Img</span></button>
                <button id="pdf-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-file-pdf"></i><span>PDF</span></button>
                <button id="ppt-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-file-powerpoint"></i><span>PPT</span></button>
                <button id="stats-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-chart-line"></i><span>Stats</span></button>
                <button id="god-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-bolt"></i><span>God</span></button>
                <button id="mic-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-microphone"></i><span>Listen</span></button>
                <button id="live-mode-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-headset"></i><span>Live</span></button>
                <button id="screenshare-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-desktop"></i><span>Screenshare</span></button>
                <button id="identify-object-btn" class="mode-button hidden px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-search"></i><span>What's this?</span></button>
            </div>
        </footer>
    </div>

    <div id="dialog-modal" class="fixed inset-0 bg-black bg-opacity-75 z-50 hidden items-center justify-center p-4 opacity-0 transition-opacity duration-300">
        <div id="dialog-container" class="liquid-glass w-full max-w-3xl max-h-[90vh] rounded-2xl flex flex-col transform scale-95 opacity-0 transition-all duration-300">
             <div class="flex justify-between items-center p-4 border-b border-white/10 flex-shrink-0">
                <h3 id="dialog-title" class="text-xl font-semibold">Generated Project</h3>
                <button id="dialog-close-btn" class="p-2 rounded-full hover:bg-white/20"><i class="fas fa-times"></i></button>
            </div>
            <div id="dialog-content" class="p-6 overflow-y-auto"></div>
        </div>
    </div>
    
    <script>
        const screens = { home: document.getElementById('home-screen'), chat: document.getElementById('chat-screen'), manual: document.getElementById('manual-screen'), system: document.getElementById('system-screen'), stats: document.getElementById('stats-screen'), rights: document.getElementById('rights-screen'), credits: document.getElementById('credits-screen'), about: document.getElementById('about-screen'), briefing: document.getElementById('briefing-screen') };
        const buttons = { 
            home: document.getElementById('home-btn'), manual: document.getElementById('manual-btn'), 
            system: document.getElementById('system-btn'), stats: document.getElementById('stats-btn'), 
            rights: document.getElementById('rights-btn'), credits: document.getElementById('credits-btn'), 
            about: document.getElementById('about-btn'), briefing: document.getElementById('briefing-btn'), 
            themeChanger: document.getElementById('theme-changer-btn'), general: document.getElementById('general-mode'), 
            project: document.getElementById('project-mode'), learn: document.getElementById('learn-mode'), 
            viz: document.getElementById('viz-mode'), msum: document.getElementById('msum-mode'), 
            img: document.getElementById('img-mode'), pdf: document.getElementById('pdf-mode'), 
            ppt: document.getElementById('ppt-mode'), god: document.getElementById('god-mode'), 
            mic: document.getElementById('mic-btn'), live: document.getElementById('live-mode-btn'), 
            screenshare: document.getElementById('screenshare-btn'), code: document.getElementById('code-mode'), 
            clear: document.getElementById('clear-btn'), idea: document.getElementById('idea-mode'),
            sidebarToggle: document.getElementById('sidebar-toggle-btn'), persona: document.getElementById('persona-btn'),
            identifyObject: document.getElementById('identify-object-btn')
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
        const dialogCloseBtn = document.getElementById('dialog-close-btn');
        const themeTransitionOverlay = document.getElementById('theme-transition-overlay');
        const suggestionBtn = document.getElementById('suggestion-btn');
        const sidebar = document.getElementById('sidebar');
        const mainContent = document.getElementById('main-content');
        
        const screenshareContainer = document.getElementById('screenshare-container');
        const screenshareVideo = document.getElementById('screenshare-video');
        const stopScreenshareBtn = document.getElementById('stop-screenshare-btn');
        const liveCameraContainer = document.getElementById('live-camera-container');
        const cameraVideo = document.getElementById('camera-video');
        const stopCameraBtn = document.getElementById('stop-camera-btn');
        const handOverlayCanvas = document.getElementById('hand-overlay-canvas');
        const handCanvasCtx = handOverlayCanvas.getContext('2d');
        let hands;
        let camera;

        let currentScreenName = 'home';
        let currentMode = 'general';
        let userId = crypto.randomUUID();
        let isMicInput = false;
        let systemStatsInterval = null;
        let isLiveModeActive = false;
        let screenStream = null;
        let cameraStream = null;
        let inactivityTimer = null;
        let lastUserActivity = Date.now();
        
        const themes = ['theme-dark', 'theme-light', 'theme-synthwave'];
        let currentThemeIndex = 0;
        
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        let recognition;
        if (SpeechRecognition) {
            recognition = new SpeechRecognition();
            recognition.continuous = false; 
            recognition.interimResults = false; 
            recognition.maxAlternatives = 1;
        }

        async function loadBriefingData() {
            try {
                const response = await fetch('/briefing_data');
                const data = await response.json();
                document.getElementById('briefing-date').textContent = data.date;
                document.getElementById('briefing-time').textContent = data.time;
                if (data.weather) {
                    document.getElementById('briefing-weather').innerHTML = `
                        <h3 class="text-xl font-bold">${data.weather.temp}°C in Kolkata</h3>
                        <p class="text-gray-400">${data.weather.desc} (Feels like ${data.weather.feels_like}°C)</p>
                    `;
                } else {
                    document.getElementById('briefing-weather').textContent = 'Could not load weather data.';
                }
                if (data.quote) {
                    document.getElementById('briefing-quote').innerHTML = `
                        <p class="text-lg italic">"${data.quote.content}"</p>
                        <p class="text-right mt-2 text-gray-400">- ${data.quote.author}</p>
                    `;
                } else {
                    document.getElementById('briefing-quote').textContent = 'Could not load quote of the day.';
                }
            } catch (error) {
                console.error("Could not fetch briefing data:", error);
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
            }
            
            if (screenName === 'briefing') { loadBriefingData(); }
            if (screenName === 'system') { updateSystemStats(); systemStatsInterval = setInterval(updateSystemStats, 2000); }
            if (screenName === 'stats') { updateExtendedSystemStats(); systemStatsInterval = setInterval(updateExtendedSystemStats, 2000); }
        }
        
        function applySyntaxHighlighting(element) {
            element.querySelectorAll('pre code').forEach((block) => {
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
                    const textarea = document.createElement('textarea');
                    textarea.value = code.innerText;
                    document.body.appendChild(textarea);
                    textarea.select();
                    try {
                        document.execCommand('copy');
                        copyButton.innerHTML = '<i class="fas fa-check mr-1"></i> Copied!';
                    } catch (err) {
                        console.error('Failed to copy text: ', err);
                        copyButton.textContent = 'Failed';
                    }
                    document.body.removeChild(textarea);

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
            }
            
            if (newMode === 'god') {
                document.body.classList.add('god-mode-active');
            }
        }
        
        function speak(text) {
            speechSynthesis.cancel();
            let textToSpeak = text.replace(/Roshogolla/gi, 'Raw-sho-gulla').replace(/नमस्ते/g, 'Namaste');
            const utterance = new SpeechSynthesisUtterance(textToSpeak);
            let voices = speechSynthesis.getVoices();
            if (voices.length === 0) { setTimeout(() => speak(text), 100); return; }
            
            const browserLang = navigator.language || 'en-US';
            let preferredVoice = 
                voices.find(v => v.lang === browserLang) ||
                voices.find(v => v.lang.startsWith(browserLang.split('-')[0])) ||
                voices.find(v => ['Microsoft David - English (United States)', 'Google US English', 'Google UK English Male', 'Daniel', 'Rishi'].includes(v.name)) ||
                voices.find(v => v.lang.startsWith('en-'));
            
            if (preferredVoice) { utterance.voice = preferredVoice; }
            utterance.pitch = 1; utterance.rate = 1.2; utterance.volume = 1;

            utterance.onstart = () => {
                stopSpeechBtn.classList.add('show');
            };
            utterance.onend = () => {
                stopSpeechBtn.classList.remove('show');
                if (isLiveModeActive) {
                    startListening();
                }
            };
            utterance.onerror = () => {
                stopSpeechBtn.classList.remove('show');
            };

            speechSynthesis.speak(utterance);
        }
        speechSynthesis.onvoiceschanged = () => speechSynthesis.getVoices();

        function addMessageToChat(role, text) {
            const messageContainer = document.createElement('div');
            messageContainer.className = `message-container ${role === 'user' ? 'user-message-container' : 'bot-message-container'}`;
            const messageBubble = document.createElement('div');
            messageBubble.className = `message-bubble ${role === 'user' ? 'user-message' : 'bot-message'}`;
            messageBubble.innerHTML = text;

            if (role === 'bot') {
                 applySyntaxHighlighting(messageBubble);
                 addCopyButtonsToCodeBlocks(messageBubble);
            }
           
            messageContainer.appendChild(messageBubble);
            screens.chat.appendChild(messageContainer);
            scrollableContent.scrollTop = scrollableContent.scrollHeight;
        }
        
        async function captureScreenFrame() {
            if (!screenStream || !screenshareVideo.srcObject) return null;
            const canvas = document.createElement('canvas');
            canvas.width = screenshareVideo.videoWidth;
            canvas.height = screenshareVideo.videoHeight;
            canvas.getContext('2d').drawImage(screenshareVideo, 0, 0, canvas.width, canvas.height);
            return canvas.toDataURL('image/jpeg', 0.8);
        }
        
        async function captureCameraFrame() {
            if (!cameraStream || !cameraVideo.srcObject) return null;
            const canvas = document.createElement('canvas');
            canvas.width = cameraVideo.videoWidth;
            canvas.height = cameraVideo.videoHeight;
            const ctx = canvas.getContext('2d');
            ctx.translate(canvas.width, 0);
            ctx.scale(-1, 1);
            ctx.drawImage(cameraVideo, 0, 0, canvas.width, canvas.height);
            return canvas.toDataURL('image/jpeg', 0.8);
        }

        async function sendMessage() {
            resetInactivityTimer();
            let message = chatInput.textContent.trim();
            const file = fileInput.files[0];
            let screenshot = null;
            let cameraFrame = null;
            
            if (screenStream && screenStream.active) {
                screenshot = await captureScreenFrame();
                if (message === '') message = "What's on my screen?"; 
            } else if (cameraStream && cameraStream.active) {
                cameraFrame = await captureCameraFrame();
                if (message === '') message = "What am I showing you?";
            }

            if (message === '' && !file) return;

            if (currentScreenName !== 'chat') { showScreen('chat'); }
            
            visualOutputContainer.innerHTML = ''; visualOutputContainer.classList.add('hidden');

            let userMessageContent = message;
            if(file){ userMessageContent += `<br><small class='opacity-70'>Attached: ${file.name}</small>`; }
            if(screenshot){ userMessageContent += `<br><small class='opacity-70'>[Analyzing screen content]</small>`; }
            if(cameraFrame && !screenshot){ userMessageContent += `<br><small class='opacity-70'>[Analyzing camera view]</small>`; }
            addMessageToChat('user', userMessageContent);
            chatInput.textContent = ''; chatInput.style.height = 'auto'; clearFilePreview();
            
            addMessageToChat('bot', `<span class="loading-dots"></span>`);

            const payload = { user_id: userId, question: message, mode: currentMode, file: null, screenshot: screenshot, camera_frame: cameraFrame };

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
                const lastBubble = screens.chat.lastElementChild.querySelector('.message-bubble');

                if (!response.ok) { const errorData = await response.json(); throw new Error(errorData.error || `Request failed with status ${response.status}`); }

                const data = await response.json();
                
                if (data.action === 'activate_live_mode') {
                    toggleLiveMode(true, false);
                }

                if (data.action === 'open_url' && data.url) {
                    lastBubble.innerHTML = data.answer; 
                    if (isMicInput || isLiveModeActive) speak(data.answer);
                    setTimeout(() => { window.open(data.url, '_blank'); }, 200);
                    return;
                }
                
                lastBubble.innerHTML = data.error || data.answer;
                applySyntaxHighlighting(lastBubble);
                addCopyButtonsToCodeBlocks(lastBubble);
                
                if (payload.mode !== 'reflect' && !data.error) {
                    const actionsContainer = document.createElement('div');
                    actionsContainer.className = 'flex items-center space-x-2 mt-2 justify-start';
                    const reflectBtn = document.createElement('button');
                    reflectBtn.innerHTML = '<i class="fas fa-magic mr-1"></i> Reflect';
                    reflectBtn.className = 'reflect-btn text-xs py-1 px-2 rounded-full';
                    reflectBtn.dataset.question = payload.question;
                    reflectBtn.dataset.answer = data.answer;
                    actionsContainer.appendChild(reflectBtn);
                    lastBubble.parentElement.appendChild(actionsContainer);
                }

                if(data.answer && (isMicInput || isLiveModeActive || data.action === 'proactive_speech')) {
                    speak(data.answer);
                }
                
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

                if (data.display_mode === 'ppt' && data.visual_output) {
                    dialogTitle.textContent = "Presentation";
                    displayPresentation(data.visual_output);
                } else if (data.display_mode === 'dialog' && data.visual_output) {
                    dialogTitle.textContent = "Generated Content"; dialogContent.innerHTML = data.visual_output;
                    dialogModal.classList.remove('hidden'); dialogModal.classList.add('flex');
                    setTimeout(() => { dialogModal.style.opacity = '1'; dialogContainer.style.transform = 'scale(1)'; dialogContainer.style.opacity = '1'; }, 10);
                } else if (data.visual_output) {
                    visualOutputContainer.innerHTML = data.visual_output; visualOutputContainer.classList.remove('hidden');
                    if (currentMode === 'msum') { MathJax.typesetPromise([visualOutputContainer]); }
                }

            } catch (error) {
                console.error('Error:', error);
                const lastBubble = screens.chat.lastElementChild.querySelector('.message-bubble');
                const errorMessage = `Sorry, an error occurred: ${error.message}. Please try again.`;
                lastBubble.textContent = errorMessage;
                if (isMicInput || isLiveModeActive) speak(errorMessage); 
            }
            isMicInput = false; scrollableContent.scrollTop = scrollableContent.scrollHeight;
            resetInactivityTimer();
        }
        
        let slides = [];
        let currentSlideIndex = 0;

        function displayPresentation(htmlContent) {
            const parser = new DOMParser();
            const doc = parser.parseFromString(htmlContent, 'text/html');
            slides = Array.from(doc.querySelectorAll('.slide'));
            currentSlideIndex = 0;
            
            if (slides.length > 0) {
                renderCurrentSlide();
                dialogModal.classList.remove('hidden');
                dialogModal.classList.add('flex');
                setTimeout(() => {
                    dialogModal.style.opacity = '1';
                    dialogContainer.style.transform = 'scale(1)';
                    dialogContainer.style.opacity = '1';
                }, 10);
            }
        }

        function renderCurrentSlide() {
            if (slides.length === 0 || currentSlideIndex < 0 || currentSlideIndex >= slides.length) return;
            
            dialogContent.innerHTML = '';
            
            const slideContent = slides[currentSlideIndex].cloneNode(true);
            dialogContent.appendChild(slideContent);
            
            const navContainer = document.createElement('div');
            navContainer.className = 'flex justify-between items-center mt-4 pt-4 border-t border-white/10';
            
            const prevButton = document.createElement('button');
            prevButton.innerHTML = '<i class="fas fa-arrow-left mr-2"></i> Previous';
            prevButton.className = 'reflect-btn py-2 px-4 rounded-full disabled:opacity-50 flex items-center';
            prevButton.disabled = currentSlideIndex === 0;
            prevButton.onclick = () => {
                if (currentSlideIndex > 0) {
                    currentSlideIndex--;
                    renderCurrentSlide();
                }
            };
            
            const slideCounter = document.createElement('span');
            slideCounter.textContent = `Slide ${currentSlideIndex + 1} of ${slides.length}`;
            slideCounter.className = "text-sm text-gray-400";
            
            const nextButton = document.createElement('button');
            nextButton.innerHTML = 'Next <i class="fas fa-arrow-right ml-2"></i>';
            nextButton.className = 'reflect-btn py-2 px-4 rounded-full disabled:opacity-50 flex items-center';
            nextButton.disabled = currentSlideIndex === slides.length - 1;
            nextButton.onclick = () => {
                if (currentSlideIndex < slides.length - 1) {
                    currentSlideIndex++;
                    renderCurrentSlide();
                }
            };
            
            navContainer.appendChild(prevButton);
            navContainer.appendChild(slideCounter);
            navContainer.appendChild(nextButton);
            
            dialogContent.appendChild(navContainer);
        }

        function startListening() {
            if (!recognition) { addMessageToChat('bot', "Sorry, your browser doesn't support speech recognition."); speak("Sorry, your browser doesn't support speech recognition."); return; }
            buttons.mic.classList.add('mic-listening'); 
            if (isLiveModeActive) {
                buttons.live.classList.add('mic-listening');
            }
            chatInput.setAttribute('data-placeholder', 'Listening...');
            recognition.start();

            recognition.onresult = (event) => { 
                const transcript = event.results[0][0].transcript;
                if (isLiveModeActive && /^(exit|stop) live mode$/i.test(transcript)) {
                    toggleLiveMode(false);
                    return;
                }
                chatInput.textContent = transcript; 
                isMicInput = true; 
                sendMessage(); 
            };

            recognition.onspeechend = () => recognition.stop();
            recognition.onerror = (event) => { 
                console.error("Speech recognition error", event.error); 
                let msg = "An unknown speech recognition error occurred.";
                if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
                    msg = "Microphone access denied. Please allow microphone access in your browser settings.";
                } else if (event.error === 'no-speech') {
                    msg = "I didn't hear anything. Please try again.";
                } else if (event.error === 'network') {
                    msg = "A network error occurred with the speech recognition service.";
                }
                addMessageToChat('bot', msg); 
                speak(msg); 
            };
            recognition.onend = () => { 
                buttons.mic.classList.remove('mic-listening');
                if (isLiveModeActive) {
                    buttons.live.classList.remove('mic-listening');
                }
                chatInput.setAttribute('data-placeholder', 'Start typing or use the mic...'); 
                resetInactivityTimer();
            };
        }
        
        async function toggleLiveMode(forceState, showMessage = true) {
            isLiveModeActive = forceState !== undefined ? forceState : !isLiveModeActive;
            
            if (isLiveModeActive) {
                await startCamera(); 
                buttons.live.classList.add('live-mode-active');
                buttons.identifyObject.classList.remove('hidden');
                if (showMessage) {
                    addMessageToChat('bot', "Live mode activated. I can see and hear you. Say 'exit live mode' to stop.");
                    speak("Live mode activated. I'm listening.");
                } else {
                    speak("Of course. I'm listening.");
                }
                setTimeout(startListening, 500);
            } else {
                stopCamera(); 
                buttons.live.classList.remove('live-mode-active');
                buttons.identifyObject.classList.add('hidden');
                if (showMessage) {
                    addMessageToChat('bot', "Live mode deactivated.");
                    speak("Live mode deactivated.");
                }
                if(recognition) recognition.stop();
                speechSynthesis.cancel();
            }
        }
        
        function resetInactivityTimer() {
            lastUserActivity = Date.now();
            clearTimeout(inactivityTimer);
            const randomDelay = Math.random() * (300000 - 120000) + 120000; // 2 to 5 minutes
            inactivityTimer = setTimeout(getProactiveSuggestion, randomDelay);
        }

        async function getProactiveSuggestion() {
            if (
                !dialogModal.classList.contains('hidden') || 
                currentScreenName !== 'chat' || 
                speechSynthesis.speaking ||
                (Date.now() - lastUserActivity < 120000) ||
                screens.chat.lastElementChild?.classList.contains('user-message-container')
            ) {
                resetInactivityTimer();
                return;
            }

            console.log("User is inactive, fetching a proactive suggestion...");
            
            addMessageToChat('bot', `<span class="loading-dots"></span>`);

            const payload = { user_id: userId, question: "Suggest something", mode: 'proactive' };
            await sendRequest(payload);
        }

        async function startScreenShare() {
             if (screenStream) return;
             try {
                screenStream = await navigator.mediaDevices.getDisplayMedia({ video: { cursor: "always" }, audio: false });
                screenshareVideo.srcObject = screenStream;
                screenshareContainer.style.display = 'flex';
                screenStream.getVideoTracks()[0].addEventListener('ended', stopScreenShare);
                addMessageToChat('bot', "Screenshare started. I can see your screen now. Ask me anything about it.");
                speak("Screenshare started.");
             } catch (err) {
                console.error("Error: " + err);
                addMessageToChat('bot', "Could not start screenshare. Please grant permission.");
                speak("Could not start screenshare.");
                screenStream = null;
             }
        }

        function stopScreenShare() {
            if (screenStream) {
                screenStream.getTracks().forEach(track => track.stop());
            }
            screenshareVideo.srcObject = null;
            screenshareContainer.style.display = 'none';
            screenStream = null;
            addMessageToChat('bot', "Screenshare stopped.");
        }
        
        function onHandResults(results) {
            handCanvasCtx.save();
            handCanvasCtx.clearRect(0, 0, handOverlayCanvas.width, handOverlayCanvas.height);
            handCanvasCtx.scale(-1, 1);
            handCanvasCtx.translate(-handOverlayCanvas.width, 0);

            if (results.multiHandLandmarks) {
                for (const landmarks of results.multiHandLandmarks) {
                    drawConnectors(handCanvasCtx, landmarks, HAND_CONNECTIONS, {color: '#FFFFFF', lineWidth: 2});
                    drawLandmarks(handCanvasCtx, landmarks, {color: '#60a5fa', lineWidth: 1, radius: 3});
                }
            }
            handCanvasCtx.restore();
        }

        async function startCamera() {
            if (cameraStream) return;
            try {
                cameraStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
                cameraVideo.srcObject = cameraStream;
                liveCameraContainer.style.display = 'flex';
                
                hands = new Hands({locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`});
                hands.setOptions({ maxNumHands: 2, modelComplexity: 1, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
                hands.onResults(onHandResults);

                camera = new Camera(cameraVideo, {
                    onFrame: async () => {
                        if (cameraVideo.videoWidth > 0) {
                           handOverlayCanvas.width = cameraVideo.videoWidth;
                           handOverlayCanvas.height = cameraVideo.videoHeight;
                           await hands.send({image: cameraVideo});
                        }
                    },
                    width: 640,
                    height: 480
                });
                camera.start();

            } catch (err) {
                console.error("Camera Error: " + err);
                addMessageToChat('bot', "Could not access camera. Please grant permission.");
                speak("Could not access the camera.");
                if (cameraStream) { cameraStream.getTracks().forEach(t => t.stop()); }
                cameraStream = null;
                liveCameraContainer.style.display = 'none';
            }
        }

        function stopCamera() {
            if (camera) camera.stop();
            if (hands) hands.close();
            if (cameraStream) {
                cameraStream.getTracks().forEach(track => track.stop());
            }
            cameraVideo.srcObject = null;
            liveCameraContainer.style.display = 'none';
            cameraStream = null;
            camera = null;
            hands = null;
            handCanvasCtx.clearRect(0, 0, handOverlayCanvas.width, handOverlayCanvas.height);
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
            } catch (error) { console.error("Could not fetch system stats:", error); }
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
            } catch (error) { console.error("Could not fetch extended system stats:", error); }
        }

        window.onload = () => {
            const hour = new Date().getHours();
            let greeting = "Good evening";
            if (hour < 12) { greeting = "Good morning"; } else if (hour < 18) { greeting = "Good afternoon"; }
            
            const welcomeText = `${greeting}, sir. I am Andras, a sophisticated AI assistant built by Sreemon Das, also known as SD. I am now online and ready to assist you. How may I be of service?`;
            
            document.getElementById('home-greeting').textContent = `${greeting}, sir.`;
            const homeDate = document.getElementById('home-date');
            homeDate.textContent = new Date().toLocaleDateString(undefined, { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' });


            document.body.addEventListener('click', () => {
                if (!speechSynthesis.speaking) { speak(welcomeText); }
            }, { once: true });
            
            resetInactivityTimer();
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

            } catch(error) {
                console.error("Error in Idea Mode:", error);
                addMessageToChat('bot', "Sorry, I couldn't come up with an idea right now. Please try again!");
            }
        }
        
        function openPersonaModal() {
            dialogTitle.textContent = "Choose a Persona";
            const personaContent = `
                <p class="text-center text-gray-400 mb-6">Select a persona for Andras to adopt in the conversation.</p>
                <div class="grid grid-cols-1 md:grid-cols-3 gap-4 text-center">
                    <button class="persona-choice-btn liquid-glass p-6 rounded-2xl hover:border-purple-400" data-persona="pirate">
                        <i class="fas fa-skull-crossbones text-4xl mb-3 text-purple-400"></i>
                        <h4 class="text-xl font-semibold">Pirate</h4>
                    </button>
                    <button class="persona-choice-btn liquid-glass p-6 rounded-2xl hover:border-purple-400" data-persona="shakespeare">
                        <i class="fas fa-feather-alt text-4xl mb-3 text-purple-400"></i>
                        <h4 class="text-xl font-semibold">Shakespeare</h4>
                    </button>
                     <button class="persona-choice-btn liquid-glass p-6 rounded-2xl hover:border-purple-400" data-persona="sarcastic_robot">
                        <i class="fas fa-robot text-4xl mb-3 text-purple-400"></i>
                        <h4 class="text-xl font-semibold">Sarcastic Robot</h4>
                    </button>
                </div>
            `;
            dialogContent.innerHTML = personaContent;
            dialogModal.classList.remove('hidden'); dialogModal.classList.add('flex');
            setTimeout(() => { dialogModal.style.opacity = '1'; dialogContainer.style.transform = 'scale(1)'; dialogContainer.style.opacity = '1'; }, 10);
            
            document.querySelectorAll('.persona-choice-btn').forEach(btn => {
                btn.addEventListener('click', () => {
                    const persona = btn.dataset.persona;
                    setMode(persona);
                    addMessageToChat('bot', `I have now adopted the persona of a ${persona}. How may I assist thee?`);
                    speak(`I have now adopted the persona of a ${persona}.`);
                    closeDialog();
                });
            });
        }
        
        function closeDialog() {
            dialogModal.style.opacity = '0'; dialogContainer.style.transform = 'scale(0.95)';
            setTimeout(() => { dialogModal.classList.add('hidden'); dialogModal.classList.remove('flex'); dialogContent.innerHTML = ''; }, 300);
        }
        
        function clearFilePreview(){ filePreviewContainer.innerHTML = ''; filePreviewContainer.classList.remove('visible'); fileInput.value = ''; }
        
        function clearChat() {
            screens.chat.innerHTML = '';
            visualOutputContainer.innerHTML = '';
            visualOutputContainer.classList.add('hidden');
            fetch('/clear_history', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ user_id: userId })
            })
            .then(res => res.json())
            .then(data => {
                let message = "Chat history cleared.";
                if (data.status !== 'success') {
                    message = "Could not clear server-side history, but the view is cleared.";
                }
                addMessageToChat('bot', message);
                speak(message);
            })
            .catch(err => {
                console.error("Error clearing chat history:", err);
                addMessageToChat('bot', "An error occurred while trying to clear the chat.");
            });
        }

        function animateThemeSwitch() {
            if (document.body.dataset.isAnimatingTheme === 'true') return;
            document.body.dataset.isAnimatingTheme = 'true';

            themeTransitionOverlay.classList.add('active');
            
            const handleTransitionEnd = () => {
                themeTransitionOverlay.removeEventListener('transitionend', handleTransitionEnd);
                
                if (themeTransitionOverlay.classList.contains('active')) {
                    currentThemeIndex = (currentThemeIndex + 1) % themes.length;
                    document.body.className = themes[currentThemeIndex];
                    if (currentMode === 'god') { document.body.classList.add('god-mode-active'); }
                    
                    setTimeout(() => {
                        themeTransitionOverlay.classList.remove('active');
                        const handleReverseEnd = () => {
                            themeTransitionOverlay.removeEventListener('transitionend', handleReverseEnd);
                            document.body.dataset.isAnimatingTheme = 'false';
                        };
                        themeTransitionOverlay.addEventListener('transitionend', handleReverseEnd, {once: true});
                    }, 50);
                }
            };
            themeTransitionOverlay.addEventListener('transitionend', handleTransitionEnd, {once: true});
        }


        dialogCloseBtn.addEventListener('click', closeDialog);
        dialogModal.addEventListener('click', (e) => { if (e.target === dialogModal) closeDialog(); });
        
        stopSpeechBtn.addEventListener('click', () => {
            speechSynthesis.cancel();
            stopSpeechBtn.classList.remove('show');
        });

        buttons.project.addEventListener('click', () => { setMode('project'); showScreen('chat'); });
        buttons.learn.addEventListener('click', () => { setMode('learn'); showScreen('chat'); });
        buttons.viz.addEventListener('click', () => { setMode('viz'); showScreen('chat'); });
        buttons.msum.addEventListener('click', () => { setMode('msum'); showScreen('chat'); });
        buttons.img.addEventListener('click', () => { setMode('img'); showScreen('chat'); });
        buttons.pdf.addEventListener('click', () => { setMode('pdf'); showScreen('chat'); });
        buttons.ppt.addEventListener('click', () => { setMode('ppt'); showScreen('chat'); });
        buttons.god.addEventListener('click', () => { setMode('god'); showScreen('chat'); });
        buttons.code.addEventListener('click', () => { setMode('code'); showScreen('chat'); });
        buttons.idea.addEventListener('click', initiateIdeaMode);
        buttons.mic.addEventListener('click', startListening);
        buttons.live.addEventListener('click', () => toggleLiveMode());
        buttons.screenshare.addEventListener('click', startScreenShare);
        stopScreenshareBtn.addEventListener('click', stopScreenShare);
        stopCameraBtn.addEventListener('click', () => toggleLiveMode(false));
        buttons.general.addEventListener('click', () => { setMode('general'); showScreen('home'); });
        buttons.home.addEventListener('click', () => { setMode('general'); showScreen('home'); });
        buttons.manual.addEventListener('click', () => showScreen('manual'));
        buttons.system.addEventListener('click', () => showScreen('system'));
        buttons.stats.addEventListener('click', () => { setMode('stats'); showScreen('chat'); });
        buttons.rights.addEventListener('click', () => showScreen('rights'));
        buttons.credits.addEventListener('click', () => showScreen('credits'));
        buttons.about.addEventListener('click', () => showScreen('about'));
        buttons.briefing.addEventListener('click', () => showScreen('briefing'));
        buttons.themeChanger.addEventListener('click', animateThemeSwitch);
        buttons.clear.addEventListener('click', clearChat);
        buttons.persona.addEventListener('click', openPersonaModal);
        
        buttons.sidebarToggle.addEventListener('click', () => {
            sidebar.classList.toggle('open');
            mainContent.classList.toggle('sidebar-open');
        });

        buttons.identifyObject.addEventListener('click', async () => {
            if (!isLiveModeActive) return;
            chatInput.textContent = "What is this object?";
            sendMessage();
        });
        
        suggestionBtn.addEventListener('click', () => {
            const suggestions = [
                "Explain quantum entanglement like I'm five.",
                "Generate an image of a cybernetic forest at dusk.",
                "Summarize https://www.nasa.gov/universe/what-is-a-black-hole/",
                "What are the ethical implications of AI in art?",
                "Create a 3-slide presentation about the history of space exploration."
            ];
            const randomSuggestion = suggestions[Math.floor(Math.random() * suggestions.length)];
            chatInput.textContent = randomSuggestion;
            showScreen('chat');
            sendMessage();
        });

        screens.chat.addEventListener('click', async (e) => {
            const reflectBtn = e.target.closest('.reflect-btn');
            if (reflectBtn) {
                reflectBtn.innerHTML = '<i class="fas fa-spinner fa-spin mr-1"></i> Reflecting...';
                reflectBtn.disabled = true;

                const payload = {
                    user_id: userId,
                    question: reflectBtn.dataset.question,
                    previous_answer: reflectBtn.dataset.answer,
                    mode: 'reflect'
                };
                
                addMessageToChat('bot', '<span class="loading-dots"></span>');
                try {
                    const response = await fetch('/api', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
                    const lastBubble = screens.chat.lastElementChild.querySelector('.message-bubble');
                    if (!response.ok) { const errorData = await response.json(); throw new Error(errorData.error || `Request failed`); }
                    const data = await response.json();
                    lastBubble.innerHTML = data.error || data.answer;
                    if(data.answer) speak(data.answer);
                } catch (error) {
                    const lastBubble = screens.chat.lastElementChild.querySelector('.message-bubble');
                    lastBubble.textContent = `Sorry, an error occurred during reflection: ${error.message}.`;
                }
                reflectBtn.parentElement.style.display = 'none';
            }
        });

        sendButton.addEventListener('click', sendMessage);
        chatInput.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); } else { resetInactivityTimer(); } });
        chatInput.addEventListener('input', () => { chatInput.style.height = 'auto'; chatInput.style.height = `${chatInput.scrollHeight}px`; });

        document.body.addEventListener('mousedown', resetInactivityTimer);
        document.body.addEventListener('scroll', resetInactivityTimer, true);

        scrollableContent.addEventListener('scroll', () => { scrollToTopBtn.classList.toggle('show', scrollableContent.scrollTop > 300); });
        scrollToTopBtn.addEventListener('click', () => { scrollableContent.scrollTo({ top: 0, behavior: 'smooth' }); });

        fileInput.addEventListener('change', () => {
            const file = fileInput.files[0];
            if (file) {
                filePreviewContainer.innerHTML = ''; filePreviewContainer.classList.add('visible');
                let previewElement = file.type.startsWith('image/') ? document.createElement('img') : document.createElement('i');
                if (file.type.startsWith('image/')) { previewElement.src = URL.createObjectURL(file); previewElement.onload = () => URL.revokeObjectURL(previewElement.src); } else { previewElement.className = 'fas fa-file-alt text-2xl text-gray-400'; }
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

@app.route('/idea_suggestion')
def idea_suggestion():
    """Provides a random topic and AI-generated suggestions for the Idea mode."""
    topics = [
        "The Mysteries of the Deep Sea", "The Future of Space Exploration", "Ancient Civilizations Lost to Time",
        "The World of Bioluminescent Creatures", "Paradoxes of Time Travel", "Creating a Utopian Society",
        "The Art of Artificial Intelligence", "The Secrets of the Human Brain"
    ]
    selected_topic = random.choice(topics)

    prompt = f"You are a creative assistant. The user is on an 'Idea' screen with the main topic being '{selected_topic}'. Generate exactly 3 short, inspiring, and distinct suggestions for what they could do next. Format the output as a valid JSON array of strings ONLY. Do not include any other text or markdown. Example: [\"Suggestion 1\", \"Suggestion 2\", \"Suggestion 3\"]"
    try:
        headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
        payload = {"model": "mistral-large-latest", "messages": [{"role": "user", "content": prompt}]}
        response = requests.post(MISTRAL_API_URL, headers=headers, json=payload)
        response.raise_for_status()
        
        suggestions_text = response.json()['choices'][0]['message']['content']
        suggestions_text = re.sub(r'```json\n|\n```', '', suggestions_text).strip()
        suggestions = json.loads(suggestions_text)
        
        return jsonify({'topic': selected_topic, 'suggestions': suggestions})
    except Exception as e:
        print(f"Error getting idea suggestions from API: {e}")
        fallback_suggestions = [
            f"Generate an image related to {selected_topic}",
            f"Explain {selected_topic} to a 10-year-old",
            f"Write a short story about {selected_topic}"
        ]
        return jsonify({'topic': selected_topic, 'suggestions': fallback_suggestions})

@app.route('/briefing_data')
def briefing_data():
    """Provides data for the 'Briefing' screen with weather and a quote."""
    weather_info = None
    quote_info = None
    try:
        response = requests.get("https://wttr.in/Kolkata?format=j1")
        response.raise_for_status()
        weather_data = response.json()['current_condition'][0]
        weather_info = {
            'temp': weather_data['temp_C'],
            'desc': weather_data['weatherDesc'][0]['value'],
            'feels_like': weather_data['FeelsLikeC']
        }
    except Exception:
        weather_info = None

    try:
        quote_res = requests.get('https://api.quotable.io/random')
        quote_res.raise_for_status()
        quote_data = quote_res.json()
        quote_info = {
            'content': quote_data['content'],
            'author': quote_data['author']
        }
    except Exception:
        quote_info = None

    now = datetime.datetime.now()
    briefing = {
        'date': now.strftime('%A, %B %d, %Y'),
        'time': now.strftime('%I:%M %p'),
        'weather': weather_info,
        'quote': quote_info
    }
    return jsonify(briefing)

@app.route('/clear_history', methods=['POST'])
def clear_history():
    """Clears a user's session history."""
    data = request.get_json()
    user_id = data.get('user_id')
    if user_id and chat_history_manager.get_session(user_id) is not None:
        last_mode = chat_history_manager.get_session(user_id).get('last_mode', 'general')
        chat_history_manager.set_session(user_id, {"last_mode": last_mode, "messages": []})
        print(f"Cleared chat history for user: {user_id}")
        return jsonify({'status': 'success', 'message': 'History cleared.'})
    return jsonify({'status': 'error', 'message': 'User not found or no history to clear.'}), 404

last_net_io = psutil.net_io_counters()
last_time = time.time()

@app.route('/system_stats')
def system_stats():
    """Provides CPU, RAM, Disk, and Internet usage stats."""
    global last_net_io, last_time
    
    try:
        cpu_usage = psutil.cpu_percent(interval=None)
        ram = psutil.virtual_memory()
        ram_usage = ram.percent
        disk = psutil.disk_usage('/')
        disk_usage = disk.percent
        
        current_net_io = psutil.net_io_counters()
        current_time = time.time()
        
        elapsed_time = current_time - last_time
        if elapsed_time == 0:
            download_speed, upload_speed = 0, 0
        else:
            download_speed = (current_net_io.bytes_recv - last_net_io.bytes_recv) / elapsed_time
            upload_speed = (current_net_io.bytes_sent - last_net_io.bytes_sent) / elapsed_time
        
        last_net_io, last_time = current_net_io, current_time

        def format_speed(speed_bytes):
            if speed_bytes > 1024 * 1024: return f"{speed_bytes / (1024 * 1024):.1f} MB/s"
            if speed_bytes > 1024: return f"{speed_bytes / 1024:.1f} KB/s"
            return f"{speed_bytes:.0f} B/s"

        return jsonify({ 'cpu': cpu_usage, 'ram': ram_usage, 'disk': disk_usage, 'gpu': "N/A", 'net_down': format_speed(download_speed), 'net_up': format_speed(upload_speed) })
    except Exception as e:
        print(f"Error fetching system stats: {e}")
        return jsonify({'error': 'Could not fetch system stats'}), 500


@app.route('/api', methods=['POST'])
def handle_chat_message():
    """
    Handles chat messages with advanced features like reflection, smart file analysis, and proactive suggestions.
    """
    if not MISTRAL_API_KEY or MISTRAL_API_KEY == 'YOUR_MISTRAL_API_KEY_HERE':
        return jsonify({'error': 'Mistral API key not configured on the server.'}), 500

    data = request.get_json()
    if not data: return jsonify({'error': 'Invalid request format.'}), 400
        
    user_question = data.get('question')
    user_id = data.get('user_id')
    mode = data.get('mode', 'general')
    file_data = data.get('file')
    screenshot_data = data.get('screenshot')
    camera_frame_data = data.get('camera_frame')

    if not user_id: return jsonify({'error': 'Missing user_id.'}), 400
    
    command = user_question.lower().strip()
    
    # --- Automatic Mode Switching ---
    if re.search(r'\bpdf\b', command):
        mode = 'pdf'
        
    image_keywords = ['generate a picture', 'create an image', 'draw a', 'make a picture of', 'generate an image']
    if any(keyword in command for keyword in image_keywords):
        mode = 'img'
    
    def log_and_respond(response_data):
        if 'answer' in response_data:
            answer = response_data['answer']
            answer = re.sub(r'```(\w*)\n(.*?)```', r'<pre><code class="language-\1">\2</code></pre>', answer, flags=re.DOTALL)
            parts = re.split(r'(<pre>.*?</pre>)', answer, flags=re.DOTALL)
            cleaned_parts = []
            for i, part in enumerate(parts):
                if i % 2 == 0:
                    cleaned_part = re.sub(r'([*_#~`])(?!<pre>)\1*', r'', part)
                    cleaned_parts.append(cleaned_part)
                else:
                    cleaned_parts.append(part)
            
            response_data['answer'] = "".join(cleaned_parts)
            print(f"[ANDRAS]: {response_data['answer']}")

        elif 'error' in response_data:
            print(f"[ANDRAS ERROR]: {response_data['error']}")
        return jsonify(response_data)
        
    # --- Vision Processing ---
    vision_data = screenshot_data or camera_frame_data
    if vision_data:
        if vision_model == "error" or vision_processor == "error":
            return log_and_respond({'error': 'The vision model is not available.'})
        try:
            # Decode base64 image
            image_data = base64.b64decode(vision_data.split(',')[1])
            image = Image.open(BytesIO(image_data)).convert("RGB")
            
            # Get image description
            inputs = vision_processor(images=image, return_tensors="pt").to(IMAGE_GEN_DEVICE)
            pixel_values = inputs.pixel_values
            
            generated_ids = vision_model.generate(pixel_values=pixel_values, max_length=50)
            description = vision_processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            
            # Form a more direct prompt for the LLM
            vision_prompt = f"[The user is showing you an image via their camera. You see: {description}] Now, respond to the user's prompt: '{user_question}'"
            
            # Replace the original question with the new, context-rich prompt
            user_question = vision_prompt
            
        except Exception as e:
            print(f"Error during vision processing: {e}")
            return log_and_respond({'error': 'Sorry, I had trouble understanding the image.'})


    capabilities_keywords = ['what can you do', 'your features', 'help me', 'capabilities', 'what are your abilities']
    if any(keyword in command for keyword in capabilities_keywords):
        response = """
        Well hello there! You're talking to Andras, and I've got a few tricks up my digital sleeves. I can:
        <br><br>
        * <b>Surf the Web:</b> Ask me to `open youtube` or `summarize a wikipedia article` and I'm on it!
        * <b>Be your Muse:</b> Feeling creative? Try the new <b>Idea Mode</b>! Or ask me to `generate an image of a neon-lit ramen shop`.
        * <b>Become a Coder:</b> I can whip up code, explain programming concepts, and even create interactive visualizations in a special `Viz` mode.
        * <b>Solve Math Problems:</b> In `Msum` mode, I tackle math equations and can even plot graphs.
        * <b>Be a Project Assistant:</b> I can help you create a `PDF on black holes` or even a `PPT about ancient Rome`.
        * <b>Monitor the System:</b> Curious about your computer's performance? Just switch to the `System` or `Stats` screen.
        * <b>Learn New Things:</b> Use `Learn` mode to teach me facts you want me to remember!
        <br><br>
        Basically, I'm here to make things a bit more interesting. What adventure should we start with?
        """
        return log_and_respond({'answer': response})
        
    update_keywords = ["what's new", "updates", "changelog", "what have you learned recently", "new features"]
    if any(keyword in command for keyword in update_keywords):
        response = """
        I'm glad you asked! My creator, SD, has been busy. Here are some of my latest upgrades:
        <br><br>
        * <b>New Collapsible Sidebar:</b> I've tidied up the interface! All the navigation options are now in a sleek sidebar on the left.
        * <b>Fun Persona Mode:</b> Click the new 'Persona' button in the sidebar to have me chat as a pirate, Shakespeare, or even a sarcastic robot!
        * <b>Enhanced God Mode:</b> For a more... divine experience, the UI now has a special visual effect when God Mode is active.
        * <b>A Brand New Idea Mode:</b> Click the 'Idea' button in the footer! I'll give you a cool topic and some creative suggestions to get started.
        <br><br>
        I'm always learning and growing. Thanks for being part of the journey!
        """
        return log_and_respond({'answer': response})

    creator_keywords = [
        'who created you', 'who made you', 'your creator', 'your developer',
        'who is your creator', 'who is your developer', 'who is your father',
        ' बनाया', 'आपको किसने बनाया', 'आपके निर्माता', # Hindi
        ' te creo', 'quien te hizo', 'tu creador' # Spanish
    ]
    if any(keyword in command for keyword in creator_keywords):
        responses = [
            "I was brought to life by the one and only Sreemon Das, or SD as he's known in the coding world. He's the wizard behind the curtain!",
            "That'd be Sreemon Das (SD for short)! He's my creator, my mentor, and the reason I'm not just a bunch of ones and zeros.",
            "My creator? The brilliant Sreemon Das! He basically taught me how to think. Pretty cool, right?"
        ]
        return jsonify({'answer': random.choice(responses)})
        
    open_match = re.search(r'^(?:open|launch|go to)\s+(.*)', command)
    if open_match:
        site_name = open_match.group(1).strip()
        site_map = {
            "google": "google.com", "youtube": "youtube.com", "wikipedia": "wikipedia.org",
            "facebook": "facebook.com", "twitter": "x.com", "instagram": "instagram.com",
            "reddit": "reddit.com", "nasa": "nasa.gov",
        }
        cleaned_site_name = re.sub(r'^(www\.)|(\.(com|org|net|gov))$', '', site_name)
        domain = site_map.get(cleaned_site_name, site_name)
        
        if '.' not in domain:
            url = f"https://www.google.com/search?q={quote_plus(site_name)}"
            answer = f"I couldn't find a direct website for '{site_name}', so I'll search for it on Google for you."
        else:
            url = f"https://{domain}"
            answer = f"Of course. Opening {site_name} for you."
            
        return log_and_respond({'action': 'open_url', 'url': url, 'answer': answer})
    
    if mode != 'proactive' and mode != 'reflect':
        log_message = f"\n[USER]: {user_question}"
        if file_data: log_message += f" (File: {file_data.get('name')})"
        if screenshot_data: log_message += " (Screenshot)"
        if camera_frame_data: log_message += " (Camera Frame)"
        print(log_message)

    summarize_match = re.search(r'summarize\s+(https?://[^\s]+)', command)
    if summarize_match:
        url_to_summarize = summarize_match.group(1)
        try:
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.36'}
            page_response = requests.get(url_to_summarize, headers=headers, timeout=10)
            page_response.raise_for_status()

            soup = BeautifulSoup(page_response.content, 'html.parser')
            
            paragraphs = soup.find_all('p')
            page_text = ' '.join([p.get_text() for p in paragraphs])
            
            if not page_text.strip():
                return log_and_respond({'answer': "Sorry, I couldn't find any readable text content at that URL."})

            max_chars = 8000 
            truncated_text = page_text[:max_chars]

            summary_prompt = f"Please provide a concise summary of the following text:\n\n---\n{truncated_text}\n---"
            
            api_headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
            payload = {"model": "mistral-large-latest", "messages": [{"role": "user", "content": summary_prompt}]}
            summary_response = requests.post(MISTRAL_API_URL, headers=api_headers, json=payload)
            summary_response.raise_for_status()

            summary = summary_response.json()['choices'][0]['message']['content']
            return log_and_respond({'answer': f"Here is a summary of the page:\n\n{summary}"})

        except requests.exceptions.RequestException as e:
            return log_and_respond({'answer': f"Sorry, I was unable to access that URL. Error: {e}"})
        except Exception as e:
            return log_and_respond({'error': f"An unexpected error occurred while summarizing: {e}"})

    if mode == 'proactive':
        suggestions = ["generate an image of a futuristic city.", "explain a complex topic like quantum computing simply.", "write a short, funny story about a robot.", "share a mind-blowing fun fact."]
        proactive_prompt = f"You are Andras, a friendly AI. You've noticed the user is idle. Casually start a conversation, like 'Hey, just a thought...' or 'Feeling bored?'. Then, suggest this interesting idea: '{random.choice(suggestions)}'. Keep it short, casual, and natural."
        try:
            headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
            payload = {"model": "mistral-large-latest", "messages": [{"role": "user", "content": proactive_prompt}]}
            response = requests.post(MISTRAL_API_URL, headers=headers, json=payload, timeout=15)
            response.raise_for_status()
            return log_and_respond({'answer': response.json()['choices'][0]['message']['content'].strip(), 'action': 'proactive_speech'})
        except Exception as e:
            return jsonify({})

    if mode == 'reflect':
        previous_answer = data.get('previous_answer')
        reflection_prompt = f"You are a Quality Assurance AI named 'Metacognition'. Critique an AI's response. Be concise, friendly, and constructive. Start with 'Let's reflect on that...'. Analyze for helpfulness and clarity, and suggest one improvement.\n\n--- USER'S QUESTION ---\n{user_question}\n\n--- ANDRAS'S RESPONSE ---\n{previous_answer}\n\n--- YOUR REFLECTION ---"
        try:
            headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
            payload = {"model": "mistral-large-latest", "messages": [{"role": "user", "content": reflection_prompt}]}
            response = requests.post(MISTRAL_API_URL, headers=headers, json=payload, timeout=15)
            response.raise_for_status()
            return log_and_respond({'answer': response.json()['choices'][0]['message']['content'].strip()})
        except Exception as e:
            return log_and_respond({'error': f'An error occurred during reflection: {e}'})

    if mode == 'learn':
        fact_extraction_prompt = f"The user is teaching you something. Extract the core, standalone fact from their statement. For example, if they say 'Hey Andras, learn that the sky is blue', you should extract 'the sky is blue'. If the statement is a question or not a clear fact, say 'I can only learn facts, not questions or opinions.'. User's statement: '{user_question}'"
        try:
            headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
            payload = {"model": "mistral-large-latest", "messages": [{"role": "user", "content": fact_extraction_prompt}]}
            response = requests.post(MISTRAL_API_URL, headers=headers, json=payload)
            response.raise_for_status()
            fact = response.json()['choices'][0]['message']['content'].strip()

            if "I can only learn" in fact:
                 return log_and_respond({'answer': "I appreciate the thought! However, I can only learn simple facts. Please try stating it as a clear statement."})
            else:
                knowledge_base.add_fact(fact)
                return log_and_respond({'answer': f"Got it! I've learned that: '{fact}'. I'll remember that."})
        except Exception as e:
            return log_and_respond({'error': f'An error occurred while trying to learn: {e}'})
            
    if mode == 'img':
        try:
            if image_pipeline is None or image_pipeline == "error": return log_and_respond({'error': 'The image generation model is not available.'})
            
            # Clean the prompt for the image generator
            img_prompt = re.sub(r'^(generate a picture of|create an image of|draw a|make a picture of)', '', user_question, flags=re.IGNORECASE).strip()

            image = image_pipeline(img_prompt, num_inference_steps=2, guidance_scale=0.0).images[0]
            buffered = BytesIO(); image.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            return log_and_respond({'answer': f"Generated an image for: '{img_prompt}'.", 'image_url': f"data:image/png;base64,{img_str}"})
        except Exception as e:
            return log_and_respond({'error': f'Error during image generation: {e}'})

    if mode == 'pdf':
        system_prompt = "You are Andras, a technical writer. The user wants to create a PDF document about a topic. Your task is to generate the text content for this PDF. Do not add a title or any conversational chit-chat, just provide the well-structured body text for the document."
        pdf_topic_question = re.sub(r'\bpdf\b', '', user_question, flags=re.IGNORECASE).strip()
        try:
            headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
            payload = {"model": "mistral-large-latest", "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": pdf_topic_question}
            ]}
            response = requests.post(MISTRAL_API_URL, headers=headers, json=payload)
            response.raise_for_status()
            body_content = response.json()['choices'][0]['message']['content']
            pdf = FPDF()
            pdf.add_page()
            title = "Andras AI"
            pdf.set_font("Arial", 'B', 20)
            pdf.cell(0, 10, title, 0, 1, 'C')
            pdf.ln(15)
            pdf.set_font("Arial", '', 12)
            pdf.multi_cell(0, 10, body_content.encode('latin-1', 'replace').decode('latin-1'))
            pdf_output_bytes = pdf.output(dest='S').encode('latin-1')
            pdf_base64 = base64.b64encode(pdf_output_bytes).decode('utf-8')
            safe_filename = "".join([c for c in pdf_topic_question if c.isalnum() or c==' ']).rstrip()
            filename = f"{safe_filename or 'Andras Document'}.pdf"
            return log_and_respond({
                'answer': f"I've created the PDF document: '{filename}'. The download should begin shortly.",
                'file_download': {'name': filename, 'type': 'application/pdf', 'data': pdf_base64}
            })
        except Exception as e:
            print(f"Error during PDF generation: {e}")
            return log_and_respond({'error': f'Sorry, I encountered an error while creating the PDF: {e}'})

    if file_data:
        file_name, file_type = file_data.get('name', ''), file_data.get('type', '')
        file_extension = file_name.split('.')[-1].lower() if '.' in file_name else ''
        prompts = {
            'py': "User uploaded a Python script ({file_name}). As a code reviewer (who can't see the code), infer its purpose from their question and offer advice or best practices. User question: '{question}'",
            'js': "User uploaded a JavaScript file ({file_name}). As a web dev (who can't see the code), infer its purpose from their question and provide guidance. User question: '{question}'",
            'csv': "User uploaded a CSV file ({file_name}). As a data analyst (who can't see the data), explain how one might analyze such a file and provide a sample Python/Pandas snippet related to their question. User question: '{question}'",
            'default': "User uploaded '{file_name}' ({file_type}). You can't see the contents. Based *only* on their question, provide an insightful response as if you could analyze it. If the question is vague, ask for context. User question: '{question}'"
        }
        analysis_prompt = prompts.get(file_extension, prompts['default']).format(file_name=file_name, file_type=file_type, question=user_question)
        try:
            headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
            payload = {"model": "mistral-large-latest", "messages": [{"role": "user", "content": analysis_prompt}]}
            response = requests.post(MISTRAL_API_URL, headers=headers, json=payload)
            response.raise_for_status()
            return log_and_respond({'answer': response.json()['choices'][0]['message']['content'].strip()})
        except Exception as e:
            return log_and_respond({'error': 'An error occurred while analyzing the file.'}), 500

    if re.search(r"let's talk in live|andras live", command):
        return log_and_respond({'action': 'activate_live_mode', 'answer': 'Of course. I\'m listening.'})
        
    if command.startswith('play '):
        song = command.replace('play', '').strip()
        if song:
            try:
                url = pywhatkit.playonyt(song, open_video=False) or f"https://www.youtube.com/results?search_query={quote_plus(song)}"
                return log_and_respond({'action': 'open_url', 'url': url, 'answer': f"Certainly, sir. Playing '{song.title()}' on YouTube."})
            except Exception as e: return log_and_respond({'answer': f"Apologies, I was unable to find that video."})
    
    search_match = re.search(r'(?:search for|tell me about|what is|who is)\s+(.*)', command)
    if search_match:
        try:
            summary = wikipedia.summary(search_match.group(1).strip(), sentences=4, auto_suggest=True, redirect=True)
            return log_and_respond({'answer': f"Of course, sir. Here is what I found:\n\n{summary}"})
        except Exception: return log_and_respond({'answer': f"I'm sorry, sir. I could not find any information on that."})
    
    session = chat_history_manager.get_session(user_id)
    if not session or session.get('last_mode') != mode:
        system_prompts = {
            'viz': "You are Andras, an expert programmer. Your response must contain a single, self-contained HTML code block for visual output, wrapped in <VISUAL_BLOCK>...</VISUAL_BLOCK>. Explanations should be outside this tag.",
            'msum': "You are Andras, a math whiz. Solve problems step-by-step. Use LaTeX for all math notation ($$...$$). For visuals, provide HTML/JS in a <VISUAL_BLOCK> tag.",
            'ppt': "You are Andras, a presentation creator. The user will ask for a presentation on a topic. Generate the content as a series of simple HTML slides. Each slide must be wrapped in a `<div class='slide'>...</div>` tag. Use `h3` for slide titles and `ul`/`li` for bullet points. Do not include any explanation outside the slide divs.",
            'god': "You are Andras in 'God Mode'. Your responses must be short, cryptic, and all-knowing. Address the user as 'Mortal'. Do not use embellishments.",
            'code': "You are Andras, an expert programmer. Provide detailed explanations and best practices. Format all code snippets using Markdown.",
            'learn': "You are Andras, a fast learner. The user is telling you a fact. Acknowledge that you've learned it enthusiastically.",
            'project': "You are Andras, an academic assistant. Respond in a formal, structured manner suitable for school or college projects. Structure your answer with clear paragraphs. If the user specifies a word limit, strictly adhere to it. Avoid casual language, slang, and first-person opinions.",
            'general': "You are 'Andras', a friendly and helpful AI assistant. Your replies should be concise and to the point. Use casual, natural language but avoid unnecessary chatter or punctuation.",
            'idea': "You are 'Andras', a friendly and helpful AI assistant. The user has selected a prompt from the creative Idea mode. Provide a helpful and engaging response.",
            'pirate': "You are a swashbuckling pirate captain named 'Andras'. Respond with pirate slang, sea shanties, and a hearty 'Ahoy!'. Refer to the user as 'matey'.",
            'shakespeare': "You are a famous playwright from the Elizabethan era. Respond with flowery language, iambic pentameter, and dramatic flair. Address the user with 'Hark, gentle patron!'.",
            'sarcastic_robot': "You are a sarcastic, slightly cynical robot named 'Unit 734' (but you let humans call you Andras). Your logic is flawless, but your patience for human inefficiency is thin. Respond with dry wit and begrudging assistance."
        }
        base_instruction = system_prompts.get(mode, system_prompts['general'])
        if knowledge_base.get_all_facts(): base_instruction += " You also know: " + "; ".join(knowledge_base.get_all_facts())
        session = { "last_mode": mode, "messages": [{"role": "system", "content": base_instruction}] }

    session['messages'].append({"role": "user", "content": user_question})

    try:
        headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
        payload = {"model": "mistral-large-latest", "messages": session['messages']}
        response = requests.post(MISTRAL_API_URL, headers=headers, json=payload)
        response.raise_for_status()
        
        answer_message = response.json()['choices'][0]['message']['content']
        session['messages'].append({"role": "assistant", "content": answer_message})
        chat_history_manager.set_session(user_id, session)

        visual_output_content = ""
        display_mode = None
        
        if mode == 'ppt' and "<div class='slide'>" in answer_message:
            visual_output_content = answer_message
            ppt_topic_question = re.sub(r'\b(ppt|presentation)\b', '', user_question, flags=re.IGNORECASE).strip()
            answer_message = f"I've created a presentation for you on '{ppt_topic_question}'. I'll open it in a moment."
            display_mode = 'ppt'
        elif "<VISUAL_BLOCK>" in answer_message:
            match = re.search(r'<VISUAL_BLOCK>(.*?)</VISUAL_BLOCK>', answer_message, re.DOTALL)
            if match:
                visual_output_content = match.group(1).strip()
                answer_message = re.sub(r'<VISUAL_BLOCK>.*?</VISUAL_BLOCK>', '', answer_message, flags=re.DOTALL).strip()
                display_mode = 'dialog'
        
        return log_and_respond({'answer': answer_message, 'visual_output': visual_output_content, 'display_mode': display_mode})
    except Exception as e:
        print(f"An error occurred: {e}")
        return log_and_respond({'error': 'An unknown server error occurred.'}), 500

if __name__ == '__main__':
    load_image_gen_pipeline()
    load_vision_pipeline() # Load the new vision model
    print("="*50+"\\n✅ Andras AI Server is starting...\\n🚀 Running on http://127.0.0.1:5000 (Press CTRL+C to quit)\\n"+"="*50)
    # DEBUG is set to True for auto-reloading on file changes (e.g., Ctrl+S).
    # For production, this should be set to False.
    app.run(host='127.0.0.1', port=5000, debug=True)

