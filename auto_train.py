"""
Auto-Trainer for Lightweight Cognitive AI System
=================================================
Automatically feeds training examples into Brain.learn().
Supports batching, progress checkpoints, resume, and logging.

Usage:
    python auto_train.py [options]

Options:
    --data FILE         Training data file (default: training_data_1M.txt)
    --start LINE        Resume from this line number (overrides checkpoint)
    --batch-size N      Lines per batch (default: 500)
    --max-lines N       Stop after N lines (default: all)
    --log FILE          Log file (default: training_log.txt)
    --progress FILE     Checkpoint JSON file (default: training_progress.json)
    --cognitive-dir DIR Path to cognitive_ai folder (default: ./cognitive_ai)
    --save-every N      Save knowledge every N batches (default: 100)
    --verbose           Print each learned fact
    --dry-run           Count/parse only, no training

Examples:
    python auto_train.py                             # Full run with defaults
    python auto_train.py --max-lines 50000           # Quick test run
    python auto_train.py --start 250000              # Resume from line 250k
    python auto_train.py --dry-run                   # Preview only
"""

import sys, os, json, time, argparse, traceback
from datetime import datetime, timedelta
from pathlib import Path


# ── Argument parser ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Auto-Trainer for Cognitive AI System")
    p.add_argument("--data",          default="training_data_1M.txt")
    p.add_argument("--start",         type=int, default=None)
    p.add_argument("--batch-size",    type=int, default=500)
    p.add_argument("--max-lines",     type=int, default=None)
    p.add_argument("--log",           default="training_log.txt")
    p.add_argument("--progress",      default="training_progress.json")
    p.add_argument("--cognitive-dir", default="cognitive_ai")
    p.add_argument("--save-every",    type=int, default=100)
    p.add_argument("--verbose",       action="store_true")
    p.add_argument("--dry-run",       action="store_true")
    return p.parse_args()


# ── Logger ────────────────────────────────────────────────────────────────────

class Logger:
    def __init__(self, path):
        self.fh = open(path, "a", encoding="utf-8")
    def _ts(self): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    def _w(self, level, msg):
        line = f"[{self._ts()}] {level:5s} {msg}"
        print(line, file=sys.stderr if level in ("WARN","ERROR") else sys.stdout)
        self.fh.write(line + "\n"); self.fh.flush()
    def info(self, m): self._w("INFO", m)
    def warn(self, m): self._w("WARN", m)
    def error(self, m): self._w("ERROR", m)
    def close(self): self.fh.close()


# ── Progress checkpoint ───────────────────────────────────────────────────────

def load_progress(path):
    if os.path.exists(path):
        try:
            with open(path) as f: return json.load(f)
        except Exception: pass
    return {"last_line": 0, "total_facts": 0, "total_errors": 0, "batches": 0}

def save_progress(path, prog):
    with open(path, "w") as f: json.dump(prog, f, indent=2)


# ── Brain loader ──────────────────────────────────────────────────────────────

def load_brain(cognitive_dir):
    cog = Path(cognitive_dir).resolve()
    if not cog.exists():
        raise FileNotFoundError(f"cognitive_ai not found at: {cog}")
    if str(cog) not in sys.path:
        sys.path.insert(0, str(cog))
    from core.brain import Brain
    brain = Brain()
    try: brain.load()
    except Exception: pass
    return brain


# ── Helpers ───────────────────────────────────────────────────────────────────

def count_lines(path):
    n = 0
    with open(path, "rb") as f:
        for _ in f: n += 1
    return n

def bar(done, total, w=40):
    if total == 0: return "[" + "?" * w + "] ???%"
    frac = min(done/total, 1.0)
    filled = int(frac * w)
    return f"[{'█'*filled}{'░'*(w-filled)}] {frac*100:5.1f}%"

def eta(secs):
    if secs == float("inf") or secs != secs: return "???"
    td = timedelta(seconds=int(secs))
    h, r = divmod(td.seconds, 3600); m, s = divmod(r, 60)
    if td.days: return f"{td.days}d {h:02d}h"
    if h:       return f"{h:02d}h {m:02d}m"
    if m:       return f"{m:02d}m {s:02d}s"
    return f"{s:02d}s"


# ── Main training loop ────────────────────────────────────────────────────────

def train(args, log):
    if not os.path.exists(args.data):
        log.error(f"Data file not found: {args.data}")
        log.info("Generate it first:  python generate_training_data.py")
        sys.exit(1)

    log.info(f"Data: {args.data}")
    log.info("Counting lines…")
    total_in_file = count_lines(args.data)
    log.info(f"Total lines: {total_in_file:,}")

    prog = load_progress(args.progress)
    start_line = args.start if args.start is not None else prog["last_line"]
    end_line   = min(start_line + args.max_lines, total_in_file) if args.max_lines else total_in_file
    to_process = end_line - start_line

    log.info(f"Processing lines {start_line:,} → {end_line:,}  ({to_process:,} lines)")

    if to_process <= 0:
        log.info("Nothing to do — all lines already processed.")
        return

    # Dry-run
    if args.dry_run:
        log.info("DRY RUN — no training, just counting…")
        n = sum(1 for i, l in enumerate(open(args.data, encoding="utf-8"))
                if start_line <= i < end_line and l.strip())
        log.info(f"Would process {n:,} non-empty sentences.")
        return

    # Load brain
    log.info(f"Loading brain from: {args.cognitive_dir}")
    brain = load_brain(args.cognitive_dir)
    log.info("Brain ready.")

    log.info("=" * 60)
    log.info("TRAINING STARTED")
    log.info("=" * 60)

    total_facts  = prog["total_facts"]
    total_errors = prog["total_errors"]
    batches_done = prog["batches"]
    batch_buf    = []
    lines_done   = 0
    t0           = time.time()
    tb           = time.time()

    with open(args.data, encoding="utf-8") as f:
        for line_num, raw in enumerate(f):
            if line_num < start_line: continue
            if line_num >= end_line:  break

            sent = raw.strip()
            if not sent or sent.startswith("#"):
                lines_done += 1
                continue

            batch_buf.append((line_num, sent))

            if len(batch_buf) < args.batch_size:
                continue

            # Process batch
            bf, be = 0, 0
            for lnum, s in batch_buf:
                try:
                    added = brain.learn(s)
                    n = len(added) if added else 0
                    bf += n
                    if args.verbose and n:
                        for fact in added: print(f"  L{lnum}: {fact}")
                except Exception as exc:
                    be += 1
                    if args.verbose: log.warn(f"L{lnum}: {exc} | {s[:60]}")

            lines_done   += len(batch_buf)
            total_facts  += bf
            total_errors += be
            batches_done += 1
            batch_buf     = []

            # Progress display
            elapsed = time.time() - t0
            rate    = lines_done / elapsed if elapsed else 0
            rem     = to_process - lines_done
            etastr  = eta(rem / rate if rate else float("inf"))
            print(f"\r{bar(lines_done, to_process)}  {lines_done:>8,}/{to_process:,}  "
                  f"facts:{total_facts:,}  errs:{total_errors}  "
                  f"rate:{rate:.0f}/s  ETA:{etastr}   ", end="", flush=True)
            if batches_done % 10 == 0: print()

            # Periodic save
            if batches_done % args.save_every == 0:
                try: brain.save()
                except Exception as exc: log.warn(f"Save failed: {exc}")
                prog.update({"last_line": line_num+1, "total_facts": total_facts,
                             "total_errors": total_errors, "batches": batches_done,
                             "updated": datetime.now().isoformat()})
                save_progress(args.progress, prog)
                log.info(f"Checkpoint @ line {line_num+1:,}  facts:{total_facts:,}")

            tb = time.time()

    # Flush remaining
    if batch_buf:
        bf, be = 0, 0
        for lnum, s in batch_buf:
            try:
                added = brain.learn(s)
                n = len(added) if added else 0
                bf += n
            except Exception: be += 1
        lines_done   += len(batch_buf)
        total_facts  += bf
        total_errors += be
        batches_done += 1

    print()  # newline after progress bar

    try: brain.save()
    except Exception as exc: log.warn(f"Final save failed: {exc}")

    prog.update({"last_line": end_line, "total_facts": total_facts,
                 "total_errors": total_errors, "batches": batches_done,
                 "updated": datetime.now().isoformat(),
                 "completed": end_line >= total_in_file})
    save_progress(args.progress, prog)

    elapsed = time.time() - t0
    log.info("=" * 60)
    log.info("TRAINING COMPLETE")
    log.info(f"  Lines processed : {lines_done:,}")
    log.info(f"  Facts added     : {total_facts:,}")
    log.info(f"  Errors          : {total_errors}")
    log.info(f"  Time elapsed    : {eta(elapsed)}")
    log.info(f"  Average rate    : {lines_done/elapsed:.0f} lines/sec")
    log.info("=" * 60)

    if end_line < total_in_file:
        log.info(f"Paused at line {end_line:,}. Run again to continue.")
    else:
        log.info("All lines processed! Training dataset complete.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    log  = Logger(args.log)
    log.info("AUTO-TRAINER — Lightweight Cognitive AI System")
    log.info(f"data={args.data}  batch={args.batch_size}  dir={args.cognitive_dir}")
    try:
        train(args, log)
    except KeyboardInterrupt:
        log.warn("Interrupted by user. Progress saved — run again to resume.")
    except Exception as exc:
        log.error(f"Fatal: {exc}")
        log.error(traceback.format_exc())
    finally:
        log.close()
