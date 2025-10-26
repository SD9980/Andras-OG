import json
import os

# This class encapsulates Andras's "learning" and memory.
# It's separated from the main web application for better code organization.
class KnowledgeBase:
    """A simple class to manage facts learned from conversations."""
    def __init__(self, filename='knowledge_base.json'):
        self.filename = filename
        self.facts = set()
        self.load_facts()

    def add_fact(self, fact):
        """Adds a new fact to the knowledge base."""
        self.facts.add(fact)
        self.save_facts()
        print(f"Andras has learned a new fact: '{fact}'")

    def get_facts(self):
        """Returns all known facts as a single string, for use in prompts."""
        if not self.facts:
            return "Andras currently has no specific personal facts or memories."
        return "Andras's knowledge and memories:\n" + "\\n".join(f"- {fact}" for fact in self.facts)

    def save_facts(self):
        """Saves the knowledge base to a file."""
        with open(self.filename, 'w') as f:
            json.dump(list(self.facts), f)

    def load_facts(self):
        """Loads the knowledge base from a file."""
        if os.path.exists(self.filename):
            with open(self.filename, 'r') as f:
                try:
                    self.facts = set(json.load(f))
                except json.JSONDecodeError:
                    print("Could not load knowledge base. Starting fresh.")
                    self.facts = set()
