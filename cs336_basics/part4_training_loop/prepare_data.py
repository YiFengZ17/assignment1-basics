import json
from pathlib import Path

import numpy as np

from cs336_basics.part1_tokenizer.BPE import train_bpe_indexed
from cs336_basics.part1_tokenizer.tokenizer import Tokenizer


def main():
    # 数据和分词器产物统一放到作业仓库外。
    assignment_dir = Path(__file__).resolve().parents[2]
    from cs336_basics.part4_training_loop.storage_paths import DATA_ROOT
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "tinystories/processed/bpe1000-small-v1")
    args = parser.parse_args()
    data_dir = args.output
    data_dir.mkdir(parents=True, exist_ok=False)

    source = assignment_dir / "tests/fixtures/tinystories_sample_5M.txt"
    text = source.read_text(encoding="utf-8")

    special_token = "<|endoftext|>"
    special_tokens = [special_token]

    # 按故事边界划分
    stories = [
        story for story in text.split(special_token) if story.strip()
    ]
    if len(stories) < 2:
        raise ValueError("故事数量不足，无法划分训练集和验证集")
    
    # 划分训练集和验证集
    split = int(len(stories) * 0.9)
    train_stories = stories[:split]
    val_stories = stories[split:]

    # 给每篇故事补回结束标记。
    train_path = data_dir / "train.txt"
    val_path = data_dir / "val.txt"

    train_path.write_text(
        "".join(story + special_token for story in train_stories),
        encoding="utf-8",
    )
    val_path.write_text(
        "".join(story + special_token for story in val_stories),
        encoding="utf-8",
    )

    print("训练故事数：", len(train_stories))
    print("验证故事数：", len(val_stories))

    # 仅在训练集上训练BPE
    vocab, merges = train_bpe_indexed(
        input_path=train_path,
        vocab_size=1000,
        special_tokens=special_tokens,
    )
    tokenizer = Tokenizer(vocab, merges, special_tokens)

    # 保存tokenizer的状态
    tokenizer_state = {
        "vocab": {
            str(token_id): list(token_bytes)
            for token_id, token_bytes in tokenizer.vocab.items()
        },
        "merges": [
            [list(left), list(right)]
            for left, right in merges
        ],
        "special_tokens": special_tokens,
    }

    tokenizer_path = data_dir / "tokenizer.json"
    tokenizer_path.write_text(
        json.dumps(tokenizer_state, ensure_ascii=False),
        encoding="utf-8",
    )

    # 确认编码、解码可以还原文本。
    sample = train_stories[0] + special_token
    assert tokenizer.decode(tokenizer.encode(sample)) == sample


    # 两个集合必须使用同一个分词器。
    for name, path in [("train", train_path), ("val", val_path)]:
        with path.open(encoding="utf-8") as file:
            token_ids = np.fromiter(
                tokenizer.encode_iterable(file),
                dtype=np.int32,
            )

        output_path = data_dir / f"{name}_tokens.npy"
        np.save(output_path, token_ids)

        print(
            f"{name}:{len(token_ids)} 个词元，"
            f"保存到 {output_path}"
        )

    print("实际词表大小：", len(tokenizer.vocab))
    print("分词器保存到：", tokenizer_path)


if __name__ == "__main__":
    main()
