# logic_engine.py

class KnowledgeBase:
    """Knowledge Base implementation with Forward Chaining inference engine."""

    def __init__(self):
        self.facts = set()
        self.rules = []

    def tell_fact(self, fact_string: str):
        """Adds a fact to the Knowledge Base."""
        self.facts.add(fact_string)

    def tell_rule(self, premise_list: list, conclusion_string: str):
        """Adds a rule (Horn clause) to the Knowledge Base."""
        self.rules.append((premise_list, conclusion_string))

    def clear_facts(self):
        """Clears all facts from the Knowledge Base."""
        self.facts.clear()

    def forward_chain(self):
        """Derives new facts using Modus Ponens until no new facts can be added."""
        new_facts_added = True

        while new_facts_added:
            new_facts_added = False

            for premises, conclusion in self.rules:
                if conclusion not in self.facts:
                    if all(premise in self.facts for premise in premises):
                        self.facts.add(conclusion)
                        new_facts_added = True
