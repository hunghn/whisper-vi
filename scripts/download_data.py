#!/usr/bin/env python3
"""Script to download Vietnamese speech datasets."""

import argparse
import logging
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.config_loader import ConfigLoader
from src.data.download import DataDownloader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Download Vietnamese speech datasets")

    parser.add_argument(
        "--dataset",
        choices=["vivos", "fosd", "vinai", "viet_bud500", "viet_vlsp", "vlsp_ademax", "all"],
        default="vivos",
        help="Dataset to download"
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory to save downloaded data"
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if data exists"
    )

    args = parser.parse_args()

    # Create config
    config = ConfigLoader("configs/config.yaml")
    config.setup_environment()
    config.create_directories()
    
    # Override data directory if provided
    data_dir = args.data_dir if args.data_dir else Path(config.get('data.raw_data_dir'))

    # Initialize downloader
    downloader = DataDownloader(config)

    try:
        if args.dataset in ["vivos", "all"]:
            logger.info("Downloading VIVOS dataset...")
            vivos_path = downloader.download_vivos_dataset(
                force_download=args.force
            )
            logger.info(f"VIVOS dataset available at: {vivos_path}")

        if args.dataset in ["fosd", "all"]:
            logger.info("Downloading FOSD dataset...")
            fosd_path = downloader.download_fosd_dataset(
                force_download=args.force
            )
            logger.info(f"FOSD dataset available at: {fosd_path}")

        if args.dataset in ["vinai", "all"]:
            logger.info("Downloading VinAI dataset...")
            vinai_path = downloader.download_vinai_dataset(
                force_download=args.force
            )
            logger.info(f"VinAI dataset available at: {vinai_path}")
        if args.dataset in ["viet_bud500", "all"]:
            logger.info("Downloading Viet_BUD500 dataset...")
            viet_bud500_path = downloader.download_viet_bud500_dataset(
                force_download=args.force
            )
            logger.info(f"Viet_BUD500 dataset available at: {viet_bud500_path}")

        if args.dataset in ["viet_vlsp", "all"]:
            logger.info("Downloading Viet_VLSP dataset...")
            viet_vlsp_path = downloader.download_viet_vlsp_dataset(
                force_download=args.force
            )
            logger.info(f"Viet_VLSP dataset available at: {viet_vlsp_path}")

        if args.dataset in ["vlsp_ademax", "all"]:
            logger.info("Downloading VLSP_Ademax dataset...")
            vlsp_ademax_path = downloader.download_vlsp_ademax_dataset(
                force_download=args.force
            )
            logger.info(f"VLSP_Ademax dataset available at: {vlsp_ademax_path}")

        logger.info("✅ Data download completed successfully!")

    except Exception as e:
        logger.error(f"❌ Data download failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
