import json
from pathlib import Path
import requests

API_URL = "https://dummyjson.com/products?limit=0"
RAW_PATH = Path("data/raw/products_raw.json")


def fetch_products(url: str = API_URL, output_path: Path = RAW_PATH) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        payload = response.json()
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[INFO] Fetched {len(payload.get('products', []))} products from API -> {output_path}")
        return payload
    except requests.RequestException as exc:
        if output_path.exists():
            print(f"[WARN] API request failed ({exc}). Falling back to local snapshot: {output_path}")
            with output_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        raise RuntimeError(f"Failed to fetch from API and no local snapshot found: {exc}") from exc


if __name__ == "__main__":
    fetch_products()
