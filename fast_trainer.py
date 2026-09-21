"""Fast High-Throughput Bulk Trainer for Cognitive AI.

Optimized for 2-core / 4-thread CPUs. Uses batch parsing and SQLite bulk insert
transactions (`executemany`) to ingest thousands of facts per second without disk freezes.
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Add cognitive_ai/ai to sys.path
cog_dir = Path(__file__).resolve().parent / "ai"
if str(cog_dir) not in sys.path:
    sys.path.insert(0, str(cog_dir))

from core.brain import Brain
from learning.input_parser import InputParser


def parse_args():
    p = argparse.ArgumentParser(description="Fast High-Throughput Cognitive AI Trainer")
    p.add_argument("--data", default="curated_facts.txt", help="Training dataset file path")
    p.add_argument("--batch-size", type=int, default=10000, help="Batch size for DB commit")
    p.add_argument("--max-lines", type=int, default=None, help="Max lines to train")
    p.add_argument("--data-dir", default="data", help="Knowledge database directory")
    p.add_argument("--run-inference", action="store_true", help="Run final transitive graph inference at the end")
    return p.parse_args()


def train_fast(data_file: str, batch_size: int = 10000, max_lines: int = None, data_dir: str = "data", run_inference: bool = False):
    if not os.path.exists(data_file):
        print(f"[FastTrainer] Error: Training file '{data_file}' not found.")
        return

    print(f"[FastTrainer] Loading Cognitive Brain (DB path: {data_dir})...")
    brain = Brain(data_dir=data_dir)
    parser = InputParser()

    print(f"[FastTrainer] Starting high-speed batch training on '{data_file}'...")
    t0 = time.time()
    
    total_lines = 0
    total_facts = 0
    batch_tuples = []

    with open(data_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if max_lines and total_lines >= max_lines:
                break
            
            line_str = line.strip()
            total_lines += 1

            if not line_str or line_str.startswith("#"):
                continue

            rels = parser.parse(line_str)
            for r in rels:
                batch_tuples.append((r.subject, r.predicate, r.object, float(r.weight), "auto_trainer"))
                total_facts += 1

            if len(batch_tuples) >= batch_size:
                brain.storage.sqlite.add_relationships_batch(batch_tuples)
                elapsed = time.time() - t0
                rate = total_lines / elapsed if elapsed > 0 else 0
                print(f"  Processed {total_lines:,} lines | Inserted {total_facts:,} facts | Speed: {rate:.0f} lines/sec")
                batch_tuples = []

    if batch_tuples:
        brain.storage.sqlite.add_relationships_batch(batch_tuples)

    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print(f"[FastTrainer] TRAINING COMPLETE!")
    print(f"  Processed Lines : {total_lines:,}")
    print(f"  Inserted Facts  : {total_facts:,}")
    print(f"  Total Time      : {elapsed:.2f} seconds")
    print(f"  Overall Speed   : {total_lines / max(elapsed, 0.001):.0f} lines/sec")
    print(f"  Total DB Facts  : {brain.storage.sqlite.count_facts():,}")
    print("=" * 60)

    if run_inference:
        print("[FastTrainer] Running final deferred graph inference pass...")
        t_inf0 = time.time()
        inferred = brain.reasoner.infer_new_facts()
        inf_tuples = [(r.subject, r.predicate, r.object, float(r.weight), "inferred") for r in inferred]
        brain.storage.sqlite.add_relationships_batch(inf_tuples)
        print(f"[FastTrainer] Inferred & stored {len(inferred):,} new facts in {time.time() - t_inf0:.2f} seconds.")

    # Save to update in-memory graph
    brain.save()


if __name__ == "__main__":
    args = parse_args()
    train_fast(
        data_file=args.data,
        batch_size=args.batch_size,
        max_lines=args.max_lines,
        data_dir=args.data_dir,
        run_inference=args.run_inference,
    )
