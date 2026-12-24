from pathlib import Path
import json


def load_training_text(path: Path) -> str:
    path_file = path.read_text(encoding="utf-8")
    if not path_file:
        return ""
    return path_file

def text_to_byte_ids(text: str) -> list[int]:
    byte_ids = []
    text = text.encode("utf-8")
    for char in text:
        byte_ids.append(char)
    return byte_ids

def byte_ids_to_text(byte_ids: list[int]) -> str:
   if not byte_ids:
        return ""
   text = bytes(byte_ids).decode("utf-8")
   return text

def count_adjacent_pairs(token_ids: list[int]) -> dict[tuple[int, int], int]:
    seen = {}
    left = 0
    right = 1
    while right < len(token_ids):
     pair = (token_ids[left], token_ids[right])
     if pair in seen:
         seen[pair] +=1
     else:
        seen[pair] = 1
     left += 1
     right +=1
        
    return seen
    

def find_most_frequent_pair(pair_counts: dict[tuple[int, int], int]) -> tuple[int, int] | None:
    if not pair_counts:
        return None
    most_frequent_pair = max(pair_counts, key=pair_counts.get)
    return most_frequent_pair

def merge_pair(
    token_ids: list[int],
    pair: tuple[int, int],
    new_token_id: int
) -> list[int]:
    result = []
    i = 0

    while i < len(token_ids):
        if i+1 < len(token_ids) and pair == (token_ids[i], token_ids[i+1]):
            result.append(new_token_id)
            i += 2
        else:
            result.append(token_ids[i])
            i += 1

    return result

def train_bpe(
    token_ids: list[int],
    target_vocab_size: int
) -> list[tuple[int, int]]:
    copy_token_ids = token_ids.copy()
    merges = []
    while target_vocab_size > 256 + len(merges):
        pair_counts = count_adjacent_pairs(copy_token_ids)
        most_frequent_pair = find_most_frequent_pair(pair_counts)
        if not most_frequent_pair:
            break
        new_token_id = 256+ len(merges)
        copy_token_ids = merge_pair(copy_token_ids,most_frequent_pair,new_token_id)
        merges.append(most_frequent_pair)
    return merges


def encode(
    text: str,
    merges: list[tuple[int, int]]
) -> list[int]:

    copy_byte_ids = text_to_byte_ids(text)
    for position, merge in enumerate(merges):
                new_token_id = 256 + position
                copy_byte_ids = merge_pair(copy_byte_ids,merge,new_token_id)
    return copy_byte_ids

def decode(
    token_ids: list[int],
    merges: list[tuple[int, int]]
) -> str:

    copy_token_ids = token_ids.copy()
    for position, merge in reversed(list(enumerate(merges))):
        token_id = 256 + position
        expanded_tokens = []
        for token in copy_token_ids:
            if token == token_id:
                expanded_tokens.append(merge[0])
                expanded_tokens.append(merge[1])
            else:
                expanded_tokens.append(token)
        copy_token_ids = expanded_tokens
    text = bytes(copy_token_ids).decode("utf-8")
    return text

def save_tokenizer(
    merges: list[tuple[int, int]],
    file_path: str,
) -> None:
    data = {
        "base_vocab_size": 256,
        "merges": merges
    }

    with open(file_path,mode="w", encoding="utf-8") as file:
        json.dump(data,file)


def load_tokenizer(
    file_path: str
) -> list[tuple[int, int]]:
    with open(file_path,mode="r", encoding="utf-8") as file:
        data = json.load(file)
        loaded_merges = list(tuple(item) for item in data["merges"])
    return loaded_merges


if __name__ == "__main__":
    sample = "abab$ abab$ hello world"
    byte_ids = text_to_byte_ids(sample)
    merges = train_bpe(byte_ids, target_vocab_size=260)
    encoded = encode(sample, merges)
    decoded = decode(encoded, merges)

    assert decoded == sample, f"Roundtrip failed: {decoded!r} != {sample!r}"
    print(f"Learned {len(merges)} merges: {merges}")
    print(f"Original bytes: {len(byte_ids)} -> Encoded tokens: {len(encoded)}")
    print(f"Decoded matches input: {decoded == sample}")

        
