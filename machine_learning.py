# --- Advanced Cognition Engine for Andras ---
# This module uses advanced machine learning techniques to understand user patterns.
# It requires additional libraries: numpy and scikit-learn.
# Please install them using: pip install numpy scikit-learn

import json
import os
import re
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Custom JSON Encoder for NumPy data types ---
class NumpyEncoder(json.JSONEncoder):
    """ Custom encoder for numpy data types """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

class AdvancedCognition:
    """
    An advanced ML/DL model to learn, predict, and adapt to user patterns.
    It uses TF-IDF for language-agnostic feature extraction and cosine similarity
    for contextual understanding, simulating deep learning-style analysis.
    """
    def __init__(self, user_id, data_path='user_models'):
        self.user_id = user_id
        self.model_path = os.path.join(data_path, f"{self.user_id}_cognition_model.json")
        self.vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 4))
        self.model = self._load_model()
        self._initialize_vectorizer()

    def _get_default_model(self):
        """Returns the structure for a new user cognition model."""
        return {
            'interactions': [], # Stores {'text': '...', 'mode': '...'}
            'vocab': {},
            'tfidf_matrix': [],
        }

    def _load_model(self):
        """Loads the user's ML model from a JSON file."""
        if os.path.exists(self.model_path):
            with open(self.model_path, 'r') as f:
                try:
                    return json.load(f)
                except json.JSONDecodeError:
                    return self._get_default_model()
        return self._get_default_model()

    def _save_model(self):
        """Saves the user's ML model using the custom NumPy encoder."""
        if not os.path.exists(os.path.dirname(self.model_path)):
            os.makedirs(os.path.dirname(self.model_path))
        
        with open(self.model_path, 'w') as f:
            json.dump(self.model, f, indent=4, cls=NumpyEncoder)

    def _initialize_vectorizer(self):
        """Initializes or re-fits the TF-IDF vectorizer from the model's history."""
        if self.model['interactions']:
            corpus = [interaction['text'] for interaction in self.model['interactions']]
            self.vectorizer.fit(corpus)
            self.model['vocab'] = self.vectorizer.vocabulary_
            # Ensure the matrix is up-to-date after loading
            self.model['tfidf_matrix'] = self.vectorizer.transform(corpus).toarray()

    def update(self, text, mode):
        """
        Updates the cognition model with a new user interaction.
        This is the core "learning" function.
        """
        # 1. Add the new interaction to our history.
        self.model['interactions'].append({'text': text, 'mode': mode})
        
        # 2. Re-train the vectorizer on the entire history to update its understanding of the user's language.
        # This is a key part of the "deep learning" simulation, as the model's representation evolves.
        corpus = [interaction['text'] for interaction in self.model['interactions']]
        self.vectorizer.fit(corpus) # Re-learn the vocabulary and IDF weights
        
        # 3. Update the vocabulary and the TF-IDF matrix for all interactions.
        self.model['vocab'] = self.vectorizer.vocabulary_
        self.model['tfidf_matrix'] = self.vectorizer.transform(corpus).toarray()
        
        # 4. Save the updated model state.
        self._save_model()
        print(f"[Cognition Engine] Updated model for user {self.user_id}. Interactions: {len(self.model['interactions'])}")

    def predict_mode(self, text, n_neighbors=5):
        """
        Predicts the user's intended mode using contextual similarity.
        This is more advanced than simple keyword matching.
        """
        if len(self.model['interactions']) < n_neighbors:
            # Not enough data for an accurate prediction, fallback to simple rules
            if any(kw in text.lower() for kw in ['image', 'draw', 'picture']): return 'img'
            if any(kw in text.lower() for kw in ['code', 'python', 'script']): return 'code'
            return 'general'

        # 1. Transform the new query into a TF-IDF vector based on the learned vocabulary.
        new_vector = self.vectorizer.transform([text])
        
        # 2. Calculate the cosine similarity between the new query and all past interactions.
        # This finds which past messages are most contextually similar to the new one.
        similarities = cosine_similarity(new_vector, self.model['tfidf_matrix'])
        
        # 3. Get the indices of the top N most similar past interactions.
        n_neighbors = min(n_neighbors, len(self.model['interactions']))
        neighbor_indices = similarities[0].argsort()[-n_neighbors:][::-1]
        
        # 4. Get the modes of these "nearest neighbors" and vote for the most likely mode.
        neighbor_modes = [self.model['interactions'][i]['mode'] for i in neighbor_indices]
        predicted_mode = Counter(neighbor_modes).most_common(1)[0][0]
        
        return predicted_mode

    def get_top_topics(self, n_topics=5):
        """
        Extracts the most significant topics/terms for a user based on TF-IDF scores.
        This is language-agnostic and more accurate than simple word counting.
        """
        if not self.model['interactions']:
            return "Not enough data to determine topics."
            
        # Sum the TF-IDF scores for each term across all interactions
        summed_scores = np.sum(self.model['tfidf_matrix'], axis=0)
        
        # Sort terms by their summed scores
        sorted_indices = summed_scores.argsort()[::-1]
        
        # Map indices back to terms using the learned vocabulary
        inv_vocab = {v: k for k, v in self.model['vocab'].items()}
        
        top_terms = [inv_vocab[i] for i in sorted_indices[:n_topics]]
        
        return top_terms

    def get_user_summary(self):
        """Provides a human-readable summary of the learned user patterns."""
        num_interactions = len(self.model['interactions'])
        if num_interactions == 0:
            return "No interaction patterns learned yet."

        summary = f"Advanced Cognition Model for {self.user_id}:\n"
        summary += f"- Interactions Logged: {num_interactions}\n"
        
        # Get mode frequency
        modes = [i['mode'] for i in self.model['interactions']]
        mode_freq = Counter(modes).most_common(1)[0]
        summary += f"- Dominant Interaction Mode: '{mode_freq[0]}' ({mode_freq[1]} times)\n"
        
        # Get top topics
        topics = self.get_top_topics()
        summary += f"- Key Topics Identified: {', '.join(topics)}\n"
        
        return summary

# Example Usage:
if __name__ == '__main__':
    user_id = "adv_user_007"
    cognition_engine = AdvancedCognition(user_id)
    
    # Simulate multilingual and multi-modal interactions
    print("--- Simulating User Interactions ---")
    cognition_engine.update("générer une image d'un chat cybernétique", "img") # French
    cognition_engine.update("what is the theory of relativity?", "general")
    cognition_engine.update("escribe un script de python para web scraping", "code") # Spanish
    cognition_engine.update("That's really cool, thank you!", "general")
    cognition_engine.update("Нарисуй дракона в небе", "img") # Russian
    cognition_engine.update("how does python handle memory management?", "code")
    
    # Get a summary of the learned patterns
    print("\n--- User Cognitive Summary ---")
    print(cognition_engine.get_user_summary())
    
    # Predict the mode for new, ambiguous queries
    print("\n--- Predicting Intent from New Queries ---")
    query1 = "make me a picture of a robot"
    pred1 = cognition_engine.predict_mode(query1)
    print(f"Query: '{query1}' -> Predicted Mode: '{pred1}'") # Should predict 'img'
    
    query2 = "cómo funciona un bucle for" # Spanish for "how does a for loop work"
    pred2 = cognition_engine.predict_mode(query2)
    print(f"Query: '{query2}' -> Predicted Mode: '{pred2}'") # Should predict 'code'
    
    query3 = "tell me a story"
    pred3 = cognition_engine.predict_mode(query3)
    print(f"Query: '{query3}' -> Predicted Mode: '{pred3}'") # Should predict 'general'
