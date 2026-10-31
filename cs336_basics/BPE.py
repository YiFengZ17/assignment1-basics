import regex
from collections import Counter


def train_bpe(input_path, vocab_size, special_tokens):
    # initialize the vocab and special token
    vocab = {}
    for i in range(256):
        vocab[i] = bytes([i])
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")

    file = open(input_path, "r", encoding="utf-8")
    text = file.read()

    # split the text by special token
    if special_tokens:
    # 较长的优先匹配，处理特殊词元互为前缀的情况
        ordered_tokens = sorted(special_tokens, key=len, reverse=True)
        special_pattern = "|".join(regex.escape(token) for token in ordered_tokens)
        parts = regex.split(special_pattern, text)
    else:
        parts = [text]

    # pretokenization
    # 正则表达式在每个片段内部再粗略分单词、数字、标点和空白片段，为BPE划分边界
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    cnt = Counter()
    for part in parts:
        pieces = regex.findall(PAT, part)
        cnt.update(pieces)

    # 将每个字符串(character string)进一步细分为字节tuple且记录次数
    word_counts = {}
    for piece, count in cnt.items():
        encoded = piece.encode("utf-8")  # encoded is bytes string
        tokens = tuple(bytes([value]) for value in encoded)  # split bytes string into bytes tuple
        word_counts[tokens] = count

    # merge the best pair
    merges = []
    while len(vocab) < vocab_size:
        # count pair frequency every loop
        pair_counts = Counter()
        for word, count in word_counts.items():
            for i in range(len(word) - 1):
                pair_counts[(word[i], word[i + 1])] += count

        if not pair_counts:
            break

        # choose the pair to merge, first by count, second by lexicographical order
        best_pair = max(pair_counts,key=lambda pair: (pair_counts[pair], pair))

        # merge and add it to vocab
        merged_token = best_pair[0] + best_pair[1]
        vocab[len(vocab)] = merged_token
        merges.append(best_pair)

        # update the words_count
        new_word_counts = Counter()
        for word, count in word_counts.items():
            merged = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and (word[i], word[i + 1]) == best_pair:
                    merged.append(merged_token)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            new_word_counts[tuple(merged)] += count

        word_counts = new_word_counts

    return vocab, merges




def train_bpe_indexed(input_path, vocab_size, special_tokens):
    """使用倒排索引定位受影响序列，并增量更新相邻对计数。"""
    # initialize the vocab and special token
    byte_tokens = [bytes([i]) for i in range(256)]
    vocab = dict(enumerate(byte_tokens))
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")

    with open(input_path, "r", encoding="utf-8") as file:
        text = file.read()

    # split the text by special token
    if special_tokens:
        ordered_tokens = sorted(special_tokens, key=len, reverse=True)
        special_pattern = "|".join(regex.escape(token) for token in ordered_tokens)
        parts = regex.split(special_pattern, text)
    else:
        parts = [text]

    # pretokenization
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    piece_counts = Counter()
    for part in parts:
        piece_counts.update(regex.findall(PAT, part))

    # 序列使用固定编号；合并只改变内容，不改变编号及语料频次。
    words = []
    frequencies = []
    for piece, count in piece_counts.items():
        words.append(tuple(byte_tokens[value] for value in piece.encode("utf-8")))
        frequencies.append(count)

    # pair_index: 相邻词元对 -> 包含它的序列编号集合。
    pair_counts = Counter()
    pair_index = {}
    for word_id, word in enumerate(words):
        local_counts = Counter(zip(word, word[1:]))
        for pair, occurrences in local_counts.items():
            pair_counts[pair] += occurrences * frequencies[word_id]
            pair_index.setdefault(pair, set()).add(word_id)

    merges = []
    while len(vocab) < vocab_size and pair_counts:
        best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
        merged_token = best_pair[0] + best_pair[1]
        vocab[len(vocab)] = merged_token
        merges.append(best_pair)

        # 更新索引时集合会变化，因此先复制本轮受影响的编号。
        affected_ids = tuple(pair_index[best_pair])
        for word_id in affected_ids:
            word = words[word_id]
            count = frequencies[word_id]
            old_pairs = Counter(zip(word, word[1:]))

            # 减去旧序列的贡献，同时移除旧索引关系。
            for pair, occurrences in old_pairs.items():
                pair_counts[pair] -= occurrences * count
                pair_index[pair].remove(word_id)
                if pair_counts[pair] == 0:
                    del pair_counts[pair]
                if not pair_index[pair]:
                    del pair_index[pair]

            # 从左向右进行不重叠合并。
            merged = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and (word[i], word[i + 1]) == best_pair:
                    merged.append(merged_token)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            new_word = tuple(merged)
            words[word_id] = new_word

            # 加入新序列的贡献，并建立新的索引关系。
            new_pairs = Counter(zip(new_word, new_word[1:]))
            for pair, occurrences in new_pairs.items():
                pair_counts[pair] += occurrences * count
                pair_index.setdefault(pair, set()).add(word_id)

    return vocab, merges

