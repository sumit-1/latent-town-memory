"""General (non-town) prompts for self-distillation replay in Phase-3 QA training.

The targets are the base model's own answers (LoRA disabled), so the adapter learns to leave non-memory
questions alone. tools/lang_check.GENERAL is a separate held-out list used only for evaluation.
"""
from __future__ import annotations

import itertools

TOPICS = ["the ocean", "volcanoes", "bicycles", "coffee", "the moon", "honeybees", "chess", "bread", "rainforests",
          "electric cars", "the Roman Empire", "photosynthesis", "jazz music", "mountains", "recycling", "sleep",
          "the internet", "dinosaurs", "tea", "football", "winter", "libraries", "trains", "gardening", "penguins",
          "the human heart", "solar panels", "castles", "rivers", "birds", "maps", "clocks", "glass", "paper",
          "cheese", "wind", "deserts", "snow", "music", "cooking"]
TASKS = ["Tell me one interesting fact about {t}.", "Explain {t} to a child in two sentences.",
         "Write a short poem about {t}.", "Give me three words that describe {t}.",
         "What is a common misconception about {t}?", "Write one sentence about {t}.",
         "Summarise what {t} are or is in one line.", "Why might someone be interested in {t}?"]
FACTS = ["What is the largest planet in the solar system?", "How many days are in a leap year?",
         "What is the boiling point of water in Celsius?", "Which ocean is the largest?",
         "What gas do plants absorb from the air?", "What is the chemical symbol for gold?",
         "How many continents are there?", "What is the tallest animal?", "Who painted the Mona Lisa?",
         "What is the square root of 81?", "What language is spoken in Brazil?", "What is 15 plus 27?",
         "What is 12 divided by 4?", "Name a primary colour.", "What is the opposite of 'ancient'?",
         "What is the capital of Japan?", "What is the capital of Canada?", "How many legs does a spider have?",
         "What is 9 squared?", "Spell 'necessary' backwards.", "What month comes after March?",
         "Translate 'thank you' into French.", "Translate 'cat' into German.", "What is H2O?",
         "Convert 2 kilometres to metres.", "Is a tomato a fruit or a vegetable?", "What does CPU stand for?",
         "Give a synonym for 'happy'.", "What is the freezing point of water in Fahrenheit?",
         "Write a haiku about autumn.", "Suggest a name for a pet goldfish.", "What rhymes with 'light'?",
         "Give me a tip for learning a new language.", "How do you make a cup of tea?",
         "Write a polite way to decline an invitation.", "What is a good way to start a story?",
         "List three fruits that are yellow.", "Explain what a noun is.", "What is gravity?",
         "Describe the colour blue to someone.", "What should I pack for a beach day?"]


def general_prompts() -> list[str]:
    out = list(FACTS)
    for i, (task, t) in enumerate(itertools.product(TASKS, TOPICS)):
        if i % 3 == 0:                      # a third of the combinations: ~110 + 41 facts
            out.append(task.format(t=t))
    return out
