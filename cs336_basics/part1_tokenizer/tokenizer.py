import regex
class Tokenizer:
    def __init__(self,vocab,merges,special_tokens=None):
        self.vocab = dict(vocab)
        self.byte_to_id = {token_bytes: token_id for token_id, token_bytes in self.vocab.items()}
        self.merge_ranks = {pair:rank for rank, pair in enumerate(merges)}
        self.special_tokens = (list(special_tokens) if special_tokens is not None else [])

        for token in self.special_tokens:
            token_bytes = token.encode("utf-8")
            if token_bytes not in self.byte_to_id:
                token_id = len(self.vocab)
                self.vocab[token_id] = token_bytes
                self.byte_to_id[token_bytes] = token_id
    @classmethod
    def from_files(cls,vocab_filepath,merges_filepath,special_tokens=None):
        pass
    def encode_piece(self,piece:str)->list[int]:
        encoded = piece.encode("utf-8")
        tokens = [bytes([value]) for value in encoded]
        while len(tokens) > 1: # 至少有两个待选项，有合并可能
            best_pair = None
            best_rank = float("inf")

            for i in range(len(tokens)-1):
                pair = (tokens[i], tokens[i+1])
                rank = self.merge_ranks.get(pair, float("inf"))

                if rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            # 多数情况都是合并到无法再合并
            if best_pair is None:
                break

            merged = []
            i = 0
            while i< len(tokens):
                if(i+1 < len(tokens) and (tokens[i], tokens[i+1]) == best_pair):
                    merged.append(tokens[i] + tokens[i+1])
                    i+=2
                else:
                    merged.append(tokens[i])
                    i+=1
            tokens = merged
        return [self.byte_to_id[token] for token in tokens]
    
    def encode(self, text: str) -> list[int]:
        ids = []
        special_set = set(self.special_tokens)

        # 切分并保留特殊词元
        if self.special_tokens:
            ordered_tokens = sorted(self.special_tokens, key=len, reverse=True)
            special_pattern = "|".join(
                regex.escape(token) for token in ordered_tokens
            )
            parts = regex.split(f"({special_pattern})", text)
        else:
            parts = [text]

        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

        for part in parts:
            if part in special_set:
                # 特殊词元整体映射为一个编号
                ids.append(self.byte_to_id[part.encode("utf-8")])
            else:
                # 普通文本先预分词，再执行 BPE
                for match in regex.finditer(PAT, part):
                    ids.extend(self.encode_piece(match.group()))

        return ids  
    
    def encode_iterable(self,iterable):
        # 逐行处理文本
        for text in iterable:
            yield from self.encode(text)
    def decode(self,ids:list[int])->str:
        # 拼回字节串
        encoded = b"".join(self.vocab[token_id] for token_id in ids)
        return encoded.decode("utf-8", errors="replace")
