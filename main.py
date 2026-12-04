
import os
import sys
import time
import subprocess

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")


STEPS = [
    "prepare_data",  # 1. clean PathVQA, build facts captions
    "embed",         # 2. PLIP vectors, remove near-duplicates
    "index_study",   # 3. exact vs HNSW vs IVF
    "retrieval",     # 4. Chroma database + retrieval metrics
    "generation",    # 5. ask the LLM (costs API credits)
    "scoring",       # 6. score answers, tables and plots
    "embed_large",   # 7. PLIP vectors for 100k NCT images (run by name only)
    "index_scaling", # 8. exact vs HNSW vs IVF at growing sizes (run by name only)
]
DEFAULT_STEPS = STEPS[:6]


def run_step(name):
    result = subprocess.run([sys.executable, "-c", f"import {name}; {name}.run()"], cwd=SRC_DIR)
    if result.returncode != 0:
        sys.exit(f"\nStep '{name}' failed (see the error above). Fix it, then rerun from this step:\n"
                 f"  python3 main.py {' '.join(STEPS[STEPS.index(name):])}")


def main():
    chosen = sys.argv[1:] or DEFAULT_STEPS

    unknown = [name for name in chosen if name not in STEPS]
    if unknown:
        sys.exit(f"Unknown step(s): {unknown}. Choose from: {STEPS}")

    for number, name in enumerate(STEPS, start=1):
        if name not in chosen:
            continue
        print(f"\n========== Step {number}/{len(STEPS)}: {name} ==========", flush=True)
        start = time.time()
        run_step(name)
        print(f"---------- {name} finished in {time.time() - start:.0f} s ----------")

    print("\nDone. Results are in the outputs/ folder.")


if __name__ == "__main__":
    main()