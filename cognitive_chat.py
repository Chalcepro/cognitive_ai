"""Interactive Conversational Chat Console for Cognitive AI.

Optimized for lightweight, low-resource chat and natural QA.
Connects directly to the SQLite Knowledge Database.
"""

import os
import sys
from pathlib import Path

cog_dir = Path(__file__).resolve().parent / "ai"
if str(cog_dir) not in sys.path:
    sys.path.insert(0, str(cog_dir))

from core.brain import Brain


def run_chat():
    print("=" * 60)
    print("      COGNITIVE AI — CONVERSATIONAL CHAT CONSOLE")
    print("=" * 60)
    print("Commands:")
    print("  Type any question or statement to chat.")
    print("  learn <fact>  - Learn a new fact explicitly")
    print("  facts         - View stored fact count in SQLite DB")
    print("  exit          - Save and quit\n")

    brain = Brain(data_dir="data")
    db_count = brain.storage.sqlite.count_facts()
    print(f"[Brain] Loaded SQLite Database with {db_count:,} facts.\n")

    while True:
        try:
            user_input = input("User > ").strip()
            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit"):
                brain.save()
                print("Brain > Knowledge saved to SQLite DB. Goodbye!")
                break

            elif user_input.lower() == "facts":
                count = brain.storage.sqlite.count_facts()
                print(f"Brain > Current stored facts: {count:,}")

            elif user_input.lower().startswith("learn "):
                fact_text = user_input[6:].strip()
                added = brain.learn(fact_text, run_inference=False)
                brain.save()
                print(f"Brain > Learned {len(added)} fact(s): '{fact_text}'")

            else:
                # Answer natural question or query
                answer = brain.answer_question(user_input)
                if not answer or "don't know" in answer.lower():
                    # Attempt to learn fact if statement
                    added = brain.learn(user_input, run_inference=False)
                    if added:
                        brain.save()
                        print(f"Brain > I have noted that: '{user_input}'")
                    else:
                        print("Brain > I'm not sure about that yet. Tell me more!")
                else:
                    print(f"Brain > {answer}")

        except KeyboardInterrupt:
            print("\nBrain > Interrupted. Saving state...")
            brain.save()
            break
        except Exception as e:
            print(f"Brain > Error: {e}")


if __name__ == "__main__":
    run_chat()
