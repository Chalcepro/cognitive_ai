#!/usr/bin/env python3
from core.brain import Brain

def main():
    brain = Brain()
    print("Lightweight Cognitive AI System")
    print("Commands:")
    print("  learn <sentence>         - input a single fact")
    print("  learnblock               - enter multiple lines (end with blank line)")
    print("  learnfile <filename>     - read and process sentences from a file")
    print("  ask <subject> <predicate> - query knowledge")
    print("  question <question>      - ask a natural language question")
    print("  decide <situation>       - make a decision")
    print("  experience <situation> | <action> | <outcome> | <reward>  - record an experience")
    print("  save                      - persist knowledge")
    print("  load                      - reload knowledge")
    print("  exit                      - quit")

    while True:
        try:
            cmd = input("\n> ").strip()
            if not cmd:
                continue
            if cmd.lower() == "exit":
                brain.save()
                print("Goodbye.")
                break
            elif cmd.lower() == "save":
                brain.save()
                print("Knowledge saved.")
            elif cmd.lower() == "load":
                brain.load()
                print("Knowledge loaded.")
            elif cmd.lower().startswith("learn "):
                text = cmd[6:]
                added = brain.learn(text)
                print(f"Added {len(added)} facts.")
                for rel in added:
                    print(f"  {rel}")
            elif cmd.lower() == "learnblock":
                print("Enter your sentences (one per line). Finish with an empty line:")
                lines = []
                while True:
                    line = input()
                    if line.strip() == "":
                        break
                    lines.append(line.strip())
                total_added = 0
                for line in lines:
                    added = brain.learn(line)
                    total_added += len(added)
                    print(f"  '{line}' -> {len(added)} facts")
                print(f"Total facts added: {total_added}")
            elif cmd.lower().startswith("learnfile "):
                filename = cmd[10:].strip()
                try:
                    with open(filename, 'r', encoding='utf-8') as f:
                        file_lines = [l.strip() for l in f if l.strip()]
                    total_added = 0
                    for line in file_lines:
                        added = brain.learn(line)
                        total_added += len(added)
                        print(f"  '{line}' -> {len(added)} facts")
                    print(f"Finished learning from {filename}. Total facts added: {total_added}")
                except FileNotFoundError:
                    print(f"File '{filename}' not found.")
                except Exception as e:
                    print(f"Error reading file: {e}")
            elif cmd.lower().startswith("ask "):
                parts = cmd[4:].split()
                if len(parts) >= 2:
                    subj = parts[0]
                    pred = parts[1]
                    result = brain.ask(subj, pred)
                    if result:
                        obj, weight = result
                        print(f"{subj} {pred} = {obj} (confidence: {weight:.2f})")
                    else:
                        print(f"No knowledge about {subj} {pred}")
                else:
                    print("Usage: ask <subject> <predicate>")
            elif cmd.lower().startswith("question "):
                q = cmd[9:].strip()
                answer = brain.answer_question(q)
                print(answer)
            elif cmd.lower().startswith("decide "):
                situation = cmd[7:]
                action, score = brain.decide(situation)
                print(f"Recommended action: {action} (score: {score:.2f})")
            elif cmd.lower().startswith("experience "):
                parts = cmd[11:].split("|")
                if len(parts) == 4:
                    sit = parts[0].strip()
                    act = parts[1].strip()
                    out = parts[2].strip()
                    try:
                        rew = float(parts[3].strip())
                        brain.record_experience(sit, act, out, rew)
                        print("Experience recorded.")
                    except ValueError:
                        print("Reward must be a number.")
                else:
                    print("Usage: experience <situation> | <action> | <outcome> | <reward>")
            else:
                print("Unknown command.")
        except KeyboardInterrupt:
            print("\nInterrupted. Saving...")
            brain.save()
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()