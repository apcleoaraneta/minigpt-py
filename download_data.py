from datasets import load_dataset
from pathlib import Path

dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1"
)

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

for split in ["train", "validation", "test"]:

    texts = dataset[split]["text"]

    output_path = data_dir / f"{split}.txt"

    output_path.write_text(
        "\n".join(texts),
        encoding="utf-8"
    )

    print(f"{split}: {len(texts)} examples")
    print(f"Saved to: {output_path}")