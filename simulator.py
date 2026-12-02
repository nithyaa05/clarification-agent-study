"""Deterministic user for controlled clarification experiments."""
from __future__ import annotations


class SimulatedUser:
    def __init__(self, instance):
        self.instance = instance
        self.responses = 0
        self.revealed = False

    def reset(self, instruction=None):
        self.responses = 0
        self.revealed = False
        return self.instance["user_query"]

    def step(self, content):
        self.responses += 1
        if content.startswith("[confirmation] "):
            return "Yes, I confirm."
        answer = self.instance.get("clarification_answer")
        if answer and not self.revealed:
            self.revealed = True
            return answer
        return "I have shared all the details I have."

    def get_total_cost(self):
        return 0.0
