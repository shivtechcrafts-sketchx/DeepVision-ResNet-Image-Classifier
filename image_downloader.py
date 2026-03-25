from icrawler.builtin import BingImageCrawler
import os

classes = ["cat", "dog", "car"]

for cls in classes:
    path = f"data/raw/{cls}"
    os.makedirs(path, exist_ok=True)

    crawler = BingImageCrawler(storage={'root_dir': path})
    crawler.crawl(keyword=cls, max_num=100)