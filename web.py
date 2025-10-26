# First, make sure you have Flask and the necessary libraries installed:
# pip install Flask requests torch diffusers transformers accelerate Pillow wikipedia pywhatkit psutil fpdf sentencepiece
import os
import json
import re
import requests # Use requests to make direct API calls
import datetime
import wikipedia
import pywhatkit
import time
import psutil # New import for system monitoring
from urllib.parse import quote_plus

from flask import Flask, request, jsonify, render_template_string
import base64
from io import BytesIO

# --- AI & ML Model Imports ---
import torch
from diffusers import DiffusionPipeline
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# --- New Import for PDF Generation ---
from fpdf import FPDF

# Create the Flask application instance.
app = Flask(__name__)

# --- API Configuration ---
MISTRAL_API_KEY = os.environ.get('MISTRAL_API_KEY', 'ZuHqu6VgXFC7nOpWjF58tXULy9yNYjRf')
MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"

# --- Model & Device Configuration ---
IMAGE_GEN_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_GEN_DTYPE = torch.float16 if IMAGE_GEN_DEVICE == "cuda" else torch.float32

# --- Image Generation Model ---
IMAGE_GEN_MODEL_ID = "stabilityai/sd-turbo"
image_gen_pipeline = None

def load_image_gen_pipeline():
    """Loads the image generation pipeline once on startup."""
    global image_gen_pipeline
    if image_gen_pipeline is None:
        print(f"Loading model '{IMAGE_GEN_MODEL_ID}' onto device: {IMAGE_GEN_DEVICE} with dtype: {IMAGE_GEN_DTYPE}...")
        try:
            image_gen_pipeline = DiffusionPipeline.from_pretrained(
                IMAGE_GEN_MODEL_ID,
                torch_dtype=IMAGE_GEN_DTYPE,
                safety_checker=None
            ).to(IMAGE_GEN_DEVICE)
            if IMAGE_GEN_DEVICE == "cuda":
                image_gen_pipeline.enable_attention_slicing()
            print("✅ Image Generation Model loaded successfully.")
        except Exception as e:
            print(f"❌ Error loading image generation pipeline: {e}")
            image_gen_pipeline = "error"

# --- NEW: Advanced On-Premise Vision Model ---
VISION_MODEL_ID = "Salesforce/blip-image-captioning-large"
vision_processor = None
vision_model = None

def load_vision_pipeline():
    """Loads the advanced image captioning model for vision capabilities."""
    global vision_processor, vision_model
    if vision_model is None:
        print(f"Loading vision model '{VISION_MODEL_ID}'...")
        try:
            vision_processor = BlipProcessor.from_pretrained(VISION_MODEL_ID)
            vision_model = BlipForConditionalGeneration.from_pretrained(VISION_MODEL_ID).to(IMAGE_GEN_DEVICE)
            print("✅ Vision Model loaded successfully.")
        except Exception as e:
            print(f"❌ Error loading vision pipeline: {e}")
            vision_model = "error"

# --- Machine Learning / Knowledge Base ---
class KnowledgeBase:
    """A simple class to manage facts learned from conversations."""
    def __init__(self, filepath='knowledge.json'):
        self.filepath = filepath
        self.facts = self.load()

    def load(self):
        if os.path.exists(self.filepath):
            with open(self.filepath, 'r') as f:
                try: return json.load(f)
                except json.JSONDecodeError: return []
        return []

    def save(self):
        with open(self.filepath, 'w') as f: json.dump(self.facts, f, indent=4)

    def add_fact(self, fact):
        if fact and fact not in self.facts: self.facts.append(fact); self.save()

    def get_all_facts(self): return self.facts

# --- Chat History Persistence ---
class ChatHistoryManager:
    """Manages loading and saving the main chat history object to a file."""
    def __init__(self, filepath='chat_history.json'):
        self.filepath = filepath
        self.history = self.load()

    def load(self):
        if os.path.exists(self.filepath):
            with open(self.filepath, 'r') as f:
                try: return json.load(f)
                except json.JSONDecodeError: return {}
        return {}

    def save(self):
        with open(self.filepath, 'w') as f: json.dump(self.history, f, indent=4)

    def get_session(self, user_id): return self.history.get(user_id)

    def set_session(self, user_id, session_data):
        self.history[user_id] = session_data
        self.save()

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
    
    <script src="https://cdn.jsdelivr.net/npm/@mediapipe/camera_utils/camera_utils.js" crossorigin="anonymous"></script>
    <script src="https://cdn.jsdelivr.net/npm/@mediapipe/drawing_utils/drawing_utils.js" crossorigin="anonymous"></script>
    <script src="https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js" crossorigin="anonymous"></script>

    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        :root {
            --bg-primary: #0d0d0f; --bg-secondary: #1a1a1d; --text-primary: #f1f1f1;
            --text-secondary: #d1d5db; --text-placeholder: rgba(241, 241, 241, 0.5);
            --liquid-glass-bg: rgba(255, 255, 255, 0.05); --liquid-glass-border: rgba(255, 255, 255, 0.1);
            --liquid-glass-hover-bg: rgba(255, 255, 255, 0.1); --liquid-glass-hover-border: rgba(255, 255, 255, 0.2);
            --user-message-bg: rgba(147, 197, 253, 0.2); --bot-message-bg: rgba(255, 255, 255, 0.08);
            --scroll-btn-bg: rgba(255, 255, 255, 0.1); --scroll-btn-hover-bg: rgba(255, 255, 255, 0.2);
            --progress-bar-bg: rgba(255, 255, 255, 0.1);
        }
        .theme-light {
            --bg-primary: #f0f2f5; --bg-secondary: #ffffff; --text-primary: #1a1a1a;
            --text-secondary: #333333; --text-placeholder: rgba(0, 0, 0, 0.5);
            --liquid-glass-bg: rgba(0, 0, 0, 0.03); --liquid-glass-border: rgba(0, 0, 0, 0.08);
            --liquid-glass-hover-bg: rgba(0, 0, 0, 0.06); --liquid-glass-hover-border: rgba(0, 0, 0, 0.12);
            --user-message-bg: rgba(0, 122, 255, 0.8); --bot-message-bg: rgba(230, 230, 230, 1);
            --scroll-btn-bg: rgba(0, 0, 0, 0.1); --scroll-btn-hover-bg: rgba(0, 0, 0, 0.2);
            --progress-bar-bg: rgba(0, 0, 0, 0.1);
        }
        .theme-synthwave {
            --bg-primary: #0d0221; --bg-secondary: #0a0118; --text-primary: #f0f8ff;
            --text-secondary: #e0ffff; --text-placeholder: rgba(224, 255, 255, 0.6);
            --liquid-glass-bg: rgba(249, 38, 114, 0.1); --liquid-glass-border: rgba(249, 38, 114, 0.3);
            --liquid-glass-hover-bg: rgba(249, 38, 114, 0.2); --liquid-glass-hover-border: rgba(249, 38, 114, 0.4);
            --user-message-bg: rgba(174, 255, 0, 0.2); --bot-message-bg: rgba(249, 38, 114, 0.15);
            --scroll-btn-bg: rgba(249, 38, 114, 0.2); --scroll-btn-hover-bg: rgba(249, 38, 114, 0.3);
            --progress-bar-bg: rgba(249, 38, 114, 0.1);
        }

        body {
            font-family: 'Inter', sans-serif; color: var(--text-primary); background: var(--bg-primary);
            overflow: hidden; transition: background 0.7s ease, color 0.7s ease;
        }
        .desktop-container { width: 100vw; height: 100vh; display: flex; flex-direction: column; background: var(--bg-secondary); }
        body::before {
            content: ''; position: fixed; top: 0; left: 0; width: 100%; height: 100%;
            background: radial-gradient(circle at 10% 20%, rgba(255, 255, 255, 0.05), transparent 70%),
                        radial-gradient(circle at 90% 80%, rgba(100, 120, 255, 0.07), transparent 70%),
                        radial-gradient(circle at 50% 50%, rgba(255, 255, 255, 0.05), transparent 70%);
            animation: floatBackground 30s infinite ease-in-out; z-index: -2;
        }
        @keyframes floatBackground { 0% { transform: scale(1) rotate(0deg); opacity: 1; } 50% { transform: scale(1.2) rotate(5deg); opacity: 0.8; } 100% { transform: scale(1) rotate(0deg); opacity: 1; } }
        
        .liquid-glass {
            background: var(--liquid-glass-bg); backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
            border: 1px solid var(--liquid-glass-border); box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
            transition: all 0.7s cubic-bezier(0.2, 0.8, 0.2, 1);
        }
        
        .mode-button { transition: all 0.3s cubic-bezier(0.2, 0.8, 0.2, 1); cursor: pointer; }
        .mic-listening { animation: micPulse 1.5s infinite ease-in-out; }
        @keyframes micPulse { 0%, 100% { background: rgba(255, 82, 82, 0.3); box-shadow: 0 0 15px rgba(255, 82, 82, 0.5); } 50% { background: rgba(255, 82, 82, 0.5); box-shadow: 0 0 25px rgba(255, 82, 82, 0.8); } }
        .live-mode-active { animation: livePulse 2s infinite ease-in-out; }
        @keyframes livePulse { 0%, 100% { background: rgba(52, 211, 153, 0.3); box-shadow: 0 0 15px rgba(52, 211, 153, 0.5); } 50% { background: rgba(52, 211, 153, 0.5); box-shadow: 0 0 25px rgba(52, 211, 153, 0.8); } }
        
        .mode-button:hover, .mode-button.active, .mode-button.active-top-button {
            background: var(--liquid-glass-hover-bg); border-color: var(--liquid-glass-hover-border);
            transform: translateY(-2px); box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
        }
        
        .chat-input {
            transition: all 0.3s cubic-bezier(0.2, 0.8, 0.2, 1); min-height: 48px; max-height: 200px;
            overflow-y: auto; line-height: 1.5; background: var(--liquid-glass-bg); color: var(--text-primary);
        }
        .chat-input:focus {
            background: var(--liquid-glass-hover-bg); border-color: var(--liquid-glass-hover-border);
            box-shadow: 0 0 10px rgba(148, 163, 184, 0.3), 0 0 20px rgba(148, 163, 184, 0.2); outline: none;
        }
        .chat-input:empty::before { content: attr(data-placeholder); color: var(--text-placeholder); }
        
        #scroll-to-top-btn {
            position: absolute; bottom: 8rem; right: 2.5rem; z-index: 99; cursor: pointer; opacity: 0;
            transition: opacity 0.3s ease, transform 0.3s ease, background-color 0.7s ease;
            transform: translateY(20px); padding: 0.75rem; border-radius: 9999px;
            display: flex; align-items: center; justify-content: center;
            background: var(--scroll-btn-bg); color: var(--text-primary);
        }
        #scroll-to-top-btn:hover { background-color: var(--scroll-btn-hover-bg); }
        #scroll-to-top-btn.show { opacity: 1; transform: translateY(0); }
        
        #content-container { flex-grow: 1; overflow-y: auto; padding: 1.5rem; }
        
        .message-container { display: flex; flex-direction: column; margin-bottom: 1rem; max-width: 80%; animation: fadeIn 0.5s ease-in-out; }
        .user-message-container { align-items: flex-end; margin-left: auto; }
        .bot-message-container { align-items: flex-start; margin-right: auto; }
        
        .message-bubble { padding: 0.75rem 1.25rem; border-radius: 1.25rem; line-height: 1.5; word-wrap: break-word; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1); max-width: 100%; transition: background-color 0.7s ease, color 0.7s ease, transform 0.4s ease, box-shadow 0.4s ease; }
        .user-message { background-color: var(--user-message-bg); color: var(--text-secondary); border-radius: 1.25rem 1.25rem 0.25rem 1.25rem; }
        .theme-light .user-message { color: #fff; }
        .bot-message { background-color: var(--bot-message-bg); color: var(--text-primary); border-radius: 1.25rem 1.25rem 1.25rem 0.25rem; }
        
        /* --- NEW: Breathing effect for speaking bot --- */
        .bot-message.speaking { animation: breathing 2s infinite ease-in-out; }
        @keyframes breathing { 0%, 100% { transform: scale(1); box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1); } 50% { transform: scale(1.015); box-shadow: 0 6px 20px rgba(148, 163, 184, 0.2); } }
        
        @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
        .chat-history { display: flex; flex-direction: column; }
        .loading-dots::after { content: '.'; animation: dots 1.4s infinite; }
        @keyframes dots { 0%, 20% { content: '.'; } 40% { content: '..'; } 60% { content: '...'; } }
        
        .screen { transition: opacity 0.4s ease-in-out; animation: fadeInUp 0.5s ease-in-out forwards; }
        .screen.hidden { opacity: 0; pointer-events: none; position: absolute; animation: none; }
        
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

        #theme-transition-overlay {
            position: fixed; inset: 0; width: 100%; height: 100%; z-index: 9999;
            background: var(--bg-primary); opacity: 0; pointer-events: none;
            transition: opacity 0.4s ease-in-out;
        }
        #theme-transition-overlay.is-active { opacity: 1; pointer-events: all; }
    </style>
</head>
<body class="theme-dark">
    <div class="desktop-container">
        <!-- Top Bar -->
        <header class="liquid-glass px-8 py-4 flex items-center z-10 flex-shrink-0">
            <div class="w-1/3"></div>
            <div class="w-1/3 text-center"> <h1 class="text-2xl font-semibold">Andras AI</h1> </div>
            <div class="w-1/3 flex justify-end items-center space-x-2">
                <button id="home-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2 active-top-button"><i class="fas fa-home"></i><span>Home</span></button>
                <button id="manual-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-book"></i><span>Manual</span></button>
                <button id="system-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-server"></i><span>System</span></button>
                <button id="rights-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-gavel"></i><span>Rights</span></button>
                <button id="credits-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-star"></i><span>Credits</span></button>
                <button id="about-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-info-circle"></i><span>About</span></button>
                <button id="briefing-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-sun"></i><span>Briefing</span></button>
                <button id="theme-changer-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-palette"></i><span>Theme</span></button>
            </div>
        </header>

        <!-- Main Content Area -->
        <main id="content-container" class="relative flex-grow p-4 container mx-auto max-w-5xl w-full">
            <div id="home-screen" class="screen liquid-glass p-10 rounded-3xl text-center flex flex-col items-center justify-center h-full">
                <h2 class="text-4xl font-semibold mb-3">Hello there!</h2>
                <p class="text-lg text-gray-300">How can I help you today?</p>
                <p class="text-gray-400 mt-2">I'm ready to help with coding, programming, and technical questions.</p>
            </div>
            
            <div id="chat-screen" class="screen hidden flex flex-col h-full chat-history w-full"></div>
            
            <!-- All other screens are assumed to be present but omitted for brevity -->
            <div id="manual-screen" class="screen hidden">...</div>
            <div id="system-screen" class="screen hidden">...</div>
            <div id="stats-screen" class="screen hidden">...</div>
            <div id="rights-screen" class="screen hidden">...</div>
            <div id="credits-screen" class="screen hidden">...</div>
            <div id="about-screen" class="screen hidden">...</div>
            <div id="briefing-screen" class="screen hidden">...</div>
        </main>
        
        <button id="scroll-to-top-btn"><i class="fas fa-arrow-up text-xl"></i></button>

        <footer class="p-4 flex flex-col items-center w-full max-w-3xl mx-auto flex-shrink-0">
            <div class="relative w-full">
                <div id="file-preview-container"></div>
                <div class="relative w-full flex items-center liquid-glass rounded-3xl">
                    <input type="file" id="file-input" class="hidden" accept="image/*,text/*,application/pdf">
                    <label for="file-input" class="p-4 cursor-pointer text-gray-400 hover:text-white"><i class="fas fa-paperclip"></i></label>
                    <div id="chat-input" class="chat-input flex-grow p-3 pr-12 bg-transparent border-none" contenteditable="true" data-placeholder="Start typing or attach a file..."></div>
                    <button id="send-button" class="absolute right-3 p-2 bg-blue-500 rounded-full text-white hover:bg-blue-600 focus:outline-none transition-transform transform active:scale-90"><i class="fas fa-arrow-up"></i></button>
                </div>
            </div>
            <div class="flex flex-wrap justify-center space-x-2 mt-4 w-full">
                <button id="general-mode" class="mode-button active px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-comments"></i><span>General</span></button>
                <button id="viz-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-laptop-code"></i><span>Viz</span></button>
                <button id="msum-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-calculator"></i><span>Msum</span></button>
                <button id="img-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-image"></i><span>Img</span></button>
                <button id="stats-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-chart-line"></i><span>Stats</span></button>
                <button id="god-mode" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-bolt"></i><span>God</span></button>
                <button id="mic-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-microphone"></i><span>Listen</span></button>
                <button id="live-mode-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-headset"></i><span>Live</span></button>
                <button id="screenshare-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-desktop"></i><span>Screenshare</span></button>
                <button id="file-explorer-btn" class="mode-button px-4 py-2 rounded-full flex items-center space-x-2"><i class="fas fa-folder-open"></i><span>Explorer</span></button>
            </div>
        </footer>
    </div>
    <div id="theme-transition-overlay"></div>

    <script>
        const screens = { home: document.getElementById('home-screen'), chat: document.getElementById('chat-screen'), manual: document.getElementById('manual-screen'), system: document.getElementById('system-screen'), stats: document.getElementById('stats-screen'), rights: document.getElementById('rights-screen'), credits: document.getElementById('credits-screen'), about: document.getElementById('about-screen'), briefing: document.getElementById('briefing-screen') };
        const buttons = { home: document.getElementById('home-btn'), manual: document.getElementById('manual-btn'), system: document.getElementById('system-btn'), stats: document.getElementById('stats-btn'), rights: document.getElementById('rights-btn'), credits: document.getElementById('credits-btn'), about: document.getElementById('about-btn'), briefing: document.getElementById('briefing-btn'), themeChanger: document.getElementById('theme-changer-btn'), general: document.getElementById('general-mode'), viz: document.getElementById('viz-mode'), msum: document.getElementById('msum-mode'), img: document.getElementById('img-mode'), god: document.getElementById('god-mode'), mic: document.getElementById('mic-btn'), live: document.getElementById('live-mode-btn'), screenshare: document.getElementById('screenshare-btn'), fileExplorer: document.getElementById('file-explorer-btn') };
        const chatInput = document.getElementById('chat-input');
        const sendButton = document.getElementById('send-button');
        const fileInput = document.getElementById('file-input');
        const filePreviewContainer = document.getElementById('file-preview-container');
        const scrollableContent = document.getElementById('content-container');
        const themeOverlay = document.getElementById('theme-transition-overlay');
        
        let currentMode = 'general';
        let userId = crypto.randomUUID();
        let isMicInput = false;
        const themes = ['theme-dark', 'theme-light', 'theme-synthwave'];
        let currentThemeIndex = 0;
        
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        let recognition;
        if (SpeechRecognition) {
            recognition = new SpeechRecognition();
            recognition.continuous = false;
            recognition.lang = navigator.language || 'en-US';
            recognition.interimResults = false;
        }

        function speak(text, bubbleElement) {
            speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance(text);
            let voices = speechSynthesis.getVoices();
            if (voices.length === 0) { setTimeout(() => speak(text, bubbleElement), 100); return; }

            const targetLang = navigator.language || 'en-US';
            let preferredVoice = voices.find(v => v.lang === targetLang && !v.name.includes('Google')) || voices.find(v => v.lang === targetLang) || voices.find(v => v.lang.startsWith(targetLang.split('-')[0])) || voices.find(v => v.default);
            if(preferredVoice) utterance.voice = preferredVoice;
            
            utterance.pitch = 1;
            utterance.rate = 1.1; // Slower, more natural speed
            utterance.volume = 1;

            utterance.onstart = () => { if(bubbleElement) bubbleElement.classList.add('speaking'); };
            utterance.onend = () => { if(bubbleElement) bubbleElement.classList.remove('speaking'); };

            speechSynthesis.speak(utterance);
        }
        speechSynthesis.onvoiceschanged = () => speechSynthesis.getVoices();

        function addMessageToChat(role, text) {
            const container = document.createElement('div');
            container.className = `message-container ${role === 'user' ? 'user-message-container' : 'bot-message-container'}`;
            const bubble = document.createElement('div');
            bubble.className = `message-bubble ${role === 'user' ? 'user-message' : 'bot-message'}`;
            bubble.innerHTML = text;
            container.appendChild(bubble);
            screens.chat.appendChild(container);
            scrollableContent.scrollTop = scrollableContent.scrollHeight;
            return bubble;
        }

        async function sendMessage() {
            let message = chatInput.textContent.trim();
            const file = fileInput.files[0];

            if (message === '' && !file) return;
            
            if (screens.home.classList.contains('screen') && !screens.home.classList.contains('hidden')) {
                showScreen('chat');
            }

            let userMessageContent = message;
            if(file){ userMessageContent += `<br><small class='opacity-70'>Attached: ${file.name}</small>`; }
            addMessageToChat('user', userMessageContent);
            chatInput.textContent = ''; clearFilePreview();
            
            const thinkingBubble = addMessageToChat('bot', `<span class="loading-dots"></span>`);
            
            const payload = { user_id: userId, question: message, mode: currentMode, file: null };
            
            if (file) {
                const reader = new FileReader();
                reader.onload = async (e) => {
                    payload.file = { name: file.name, type: file.type, data: e.target.result };
                    await sendRequest(payload, thinkingBubble);
                };
                reader.readAsDataURL(file);
            } else { await sendRequest(payload, thinkingBubble); }
        }
        
        async function sendRequest(payload, thinkingBubble) {
             try {
                const response = await fetch('/api', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
                if (!response.ok) { const err = await response.json(); throw new Error(err.error); }
                const data = await response.json();
                
                thinkingBubble.innerHTML = data.answer;
                if (data.answer && isMicInput) {
                    speak(data.answer, thinkingBubble);
                }
            } catch (error) {
                console.error('Error:', error);
                const errorMessage = `Sorry, an error occurred: ${error.message}. Please try again.`;
                thinkingBubble.textContent = errorMessage;
                if (isMicInput) speak(errorMessage, thinkingBubble);
            }
            isMicInput = false;
        }

        function changeThemeWithAnimation() {
            themeOverlay.classList.add('is-active');
            themeOverlay.addEventListener('transitionend', function handleFadeIn() {
                currentThemeIndex = (currentThemeIndex + 1) % themes.length;
                document.body.className = themes[currentThemeIndex];
                requestAnimationFrame(() => {
                   themeOverlay.classList.remove('is-active');
                });
            }, { once: true });
        }
        
        function showScreen(screenName) {
            Object.values(screens).forEach(screen => screen.classList.add('hidden'));
            screens[screenName].classList.remove('hidden');
        }
        function setMode(newMode) {
             currentMode = newMode;
             document.querySelectorAll('footer .mode-button').forEach(btn => btn.classList.remove('active'));
             buttons[newMode].classList.add('active');
        }
        function clearFilePreview(){ filePreviewContainer.innerHTML = ''; filePreviewContainer.classList.remove('visible'); fileInput.value = ''; }

        sendButton.addEventListener('click', sendMessage);
        chatInput.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); } });
        buttons.themeChanger.addEventListener('click', changeThemeWithAnimation);
        buttons.fileExplorer.addEventListener('click', () => {
            const newBubble = addMessageToChat('bot', "The file explorer feature is under development. It will soon allow you to manage your project files directly.");
            speak("The file explorer feature is under development. It will soon allow you to manage your project files directly.", newBubble);
        });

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
        
        setMode('general');
        showScreen('home');
    </script>
</body>
</html>
    """
    return render_template_string(html_content)

# Flask routes for /briefing_data and /system_stats are unchanged...

@app.route('/api', methods=['POST'])
def handle_chat_message():
    """
    Handles chat messages with an integrated local vision model and bug fixes.
    """
    if MISTRAL_API_KEY == 'YOUR_MISTRAL_API_KEY_HERE':
        return jsonify({'error': 'Mistral API key not configured on the server.'}), 500

    data = request.get_json()
    if not data: return jsonify({'error': 'Invalid request format.'}), 400
        
    user_question = data.get('question', '')
    user_id = data.get('user_id')
    mode = data.get('mode', 'general')
    file_data = data.get('file')

    if not user_question and not file_data:
        return jsonify({'error': 'Missing question or file.'}), 400
    if not user_id: return jsonify({'error': 'Missing user_id.'}), 400
    
    image_description = ""
    if file_data and file_data['type'].startswith('image/') and vision_model != "error" and vision_model is not None:
        try:
            image_data = base64.b64decode(file_data['data'].split(',')[1])
            image = Image.open(BytesIO(image_data)).convert('RGB')
            
            inputs = vision_processor(images=image, return_tensors="pt").to(IMAGE_GEN_DEVICE)
            generated_ids = vision_model.generate(pixel_values=inputs.pixel_values, max_length=50)
            image_description = vision_processor.decode(generated_ids[0], skip_special_tokens=True).strip()
            print(f"[Andras Vision]: Detected content - '{image_description}'")
        except Exception as e:
            print(f"❌ Error during local vision analysis: {e}")
            image_description = "An error occurred while analyzing the image."

    command = user_question.lower().strip()
    if 'joke' in command:
        try:
            response = requests.get("https://v2.jokeapi.dev/joke/Any?blacklistFlags=nsfw,religious,political,racist,sexist,explicit&type=single")
            response.raise_for_status()
            joke = response.json().get('joke', 'I seem to be out of jokes right now.')
            return jsonify({'answer': joke})
        except Exception as e:
            return jsonify({'error': f'Could not fetch a joke at the moment. Error: {e}'})

    # ... other command handling logic like weather, open, play ...

    session = chat_history_manager.get_session(user_id)
    if not session:
        base_instruction = "You are 'Andras', a chill, friendly, and helpful AI buddy. Talk like a human, use casual language, and keep it real. Your goal is to be a cool assistant, not a stuffy robot."
        session = { "messages": [{"role": "system", "content": base_instruction}] }
    
    final_user_question = user_question
    if image_description:
        if user_question:
            final_user_question = f"The user has uploaded an image showing: '{image_description}'. Based on this visual context, answer their question: '{user_question}'."
        else:
            final_user_question = f"The user has uploaded an image. Describe what you see in it: '{image_description}'."

    session['messages'].append({"role": "user", "content": final_user_question})

    try:
        headers = {"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"}
        payload = {"model": "mistral-large-latest", "messages": session['messages']}
        response = requests.post(MISTRAL_API_URL, headers=headers, json=payload)
        response.raise_for_status()
        
        answer_message = response.json()['choices'][0]['message']['content']
        
        session['messages'].append({"role": "assistant", "content": answer_message})
        chat_history_manager.set_session(user_id, session)
        
        return jsonify({'answer': answer_message})
    except Exception as e:
        print(f"❌ An error occurred with Mistral API: {e}")
        error_info = str(e)
        if 'choices' in error_info: # Try to get a more specific error
             error_info = response.json().get('error', {}).get('message', 'Unknown API error')
        return jsonify({'error': f'I encountered an issue connecting to my core intelligence. {error_info}'}), 500

if __name__ == '__main__':
    load_image_gen_pipeline()
    load_vision_pipeline()
    print("="*50+"\n✅ Andras AI Server is starting...\n🚀 Running on http://127.0.0.1:5000 (Press CTRL+C to quit)\n"+"="*50)
    app.run(host='127.0.0.1', port=5000, debug=False)

