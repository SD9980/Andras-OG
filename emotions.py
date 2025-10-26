import google.generativeai as genai
import json

# This class uses a powerful LLM to analyze and interpret the emotional tone
# of user input in any language.
class EmotionAnalyzer:
    """
    An advanced class to analyze the emotional tone of a user's message,
    regardless of the language.
    """

    def __init__(self):
        # Using a powerful, multilingual model for accurate and nuanced emotional detection.
        self.emotion_model = genai.GenerativeModel('gemini-1.5-flash')

    def analyze_emotion(self, text):
        """
        Analyzes the emotional tone of the provided text, returning the
        primary emotion and a confidence score in both the original language
        and English.

        Args:
            text (str): The user's message.

        Returns:
            dict: A dictionary with 'emotion_original' (str), 'emotion_english' (str),
                  and 'confidence' (float, 0-1) keys. Returns a default neutral
                  dictionary on failure.
        """
        # The prompt is designed to work in any language. It asks the model to
        # first identify the emotion, then provide a simple English translation.
        emotion_prompt = f"""
        Analyze the emotional tone of the following text.
        Your response should be a JSON object with two keys:
        - "emotion_original": A single word describing the emotion in the same language as the text.
        - "emotion_english": The single-word English translation of that emotion.
        - "confidence": A score from 0.0 to 1.0 indicating your confidence in the classification.

        If the text is emotionally neutral or ambiguous, set both emotions to 'neutral' and confidence below 0.5.

        Text: "{text}"

        JSON Output:
        """

        try:
            # Tell the model to use JSON for its response.
            response = self.emotion_model.generate_content(
                emotion_prompt,
                generation_config={"response_mime_type": "application/json"}
            )
            # Parse the JSON output from the model.
            analysis = json.loads(response.text)
            
            # Simple validation to ensure the response is in the expected format.
            if not isinstance(analysis.get('emotion_english'), str) or not isinstance(analysis.get('confidence'), (float, int)):
                return {'emotion_original': 'neutral', 'emotion_english': 'neutral', 'confidence': 0.0}

            return analysis

        except Exception as e:
            print(f"Error during emotion analysis: {e}")
            return {'emotion_original': 'neutral', 'emotion_english': 'neutral', 'confidence': 0.0}

    def get_emotional_response_prompt(self, user_emotion_english):
        """
        Generates a specific instruction to guide Andras's reply based on the
        English emotion detected from the user's message.

        Args:
            user_emotion_english (str): The English emotion detected from the user's message.

        Returns:
            str: A natural language instruction for Andras's reply.
        """
        # The emotional response logic remains in English for simplicity, as it
        # guides Andras's internal behavior.
        user_emotion_english = user_emotion_english.lower()
        if user_emotion_english in ['joy', 'excitement', 'amusement']:
            return "The user sounds happy and positive. Respond with enthusiasm and a friendly, upbeat tone."
        elif user_emotion_english in ['sadness', 'disappointment', 'loneliness', 'grief']:
            return "The user sounds sad or upset. Respond with empathy, a gentle tone, and offer comfort or support."
        elif user_emotion_english in ['anger', 'disgust', 'annoyance', 'frustration']:
            return "The user sounds angry or frustrated. Respond calmly and try to de-escalate the situation."
        elif user_emotion_english in ['fear', 'anxiety', 'nervousness']:
            return "The user seems worried or anxious. Respond in a reassuring and calm manner."
        elif user_emotion_english in ['surprise', 'confusion']:
            return "The user seems surprised or confused. Respond with a clear and concise explanation."
        elif user_emotion_english in ['calm', 'satisfaction', 'interest', 'adoration', 'pride', 'relief']:
            return "The user sounds calm and engaged. Continue the conversation in a thoughtful, informative, and balanced tone."
        else: # For 'neutral' or any other unhandled emotion
            return "The user's tone is neutral. Continue the conversation in your standard persona, being helpful and informative."
