import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.db import Database
from backend.embedder import Embedder
from backend.indexer import Indexer


def main():
    parser = argparse.ArgumentParser(description="FrameSift CLI indexer")
    parser.add_argument("--folder", required=True, help="Folder path to index")
    parser.add_argument("--db", default="data/framesift.db", help="SQLite DB path")
    parser.add_argument("--thumbnails", default="data/thumbnails", help="Thumbnail output dir")
    args = parser.parse_args()

    db = Database(args.db)
    embedder = Embedder()
    indexer = Indexer(db, embedder, args.thumbnails)

    result = indexer.index_folder(args.folder)
    print("Indexing complete:")
    for k, v in result.items():
        print(f"  {k}: {v}")
    print(f"Total photos in DB: {db.count()}")
    db.close()


if __name__ == "__main__":
    main()
