"""
Data Preparation Script.
Extracts raw customer support tweets, filters to @SpotifyCares,
cleans Twitter noise, reconstructs conversation turns,
and builds the verified historical knowledge base.
"""
import logging
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_spotify_dataset
from src.data_pipeline import build_historical_knowledge_base

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    print("==================================================")
    print("   @SpotifyCares Data Preparation Pipeline        ")
    print("==================================================")

    # 1. Load, filter, and clean dataset
    logger.info("Step 1: Extracting and cleaning Spotify dataset...")
    df = load_spotify_dataset(force_reprocess=False)
    print(f"-> Extracted {len(df)} cleaned customer-support turns.")

    # 2. Build historical knowledge base
    logger.info("Step 2: Building verified historical knowledge base...")
    kb = build_historical_knowledge_base(num_entries=500)
    print(f"-> Historical knowledge base built with {len(kb)} verified entries.")

    print("\nData preparation complete! Processed assets are ready in data/.")


if __name__ == "__main__":
    main()
