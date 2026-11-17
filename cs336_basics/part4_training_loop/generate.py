import torch
from cs336_basics.part2_model.softmax import softmax

@torch.no_grad()
def generate(
        model,
        token_ids,
        max_new_tokens,
        context_length,
        temperature=1.0,
        eos_token_id=None,
        top_p=1.0,
):


    if temperature <= 0:
        raise ValueError("temperature 必须大于 0")
    if not 0 < top_p <= 1:
        raise ValueError("top_p 必须在 (0, 1] 内")
    if token_ids.ndim != 2 or token_ids.shape[0] != 1:
        raise ValueError("当前只支持形状为 (1, seq_len) 的输入")


    was_training = model.training #记录训练状态
    model.eval()

    generated = token_ids # (b, len)
    try:
        for _ in range(max_new_tokens):
            context = generated[:, -context_length:] # 倒着取
            logits = model(context) # (b,context, vocab_size)
            next_logits = logits[:, -1, :] / temperature
            probs = softmax(next_logits.float(),dim=-1)

            probs = top_p_filter(probs,top_p)
            
            next_token = torch.multinomial(probs,num_samples=1)# 按概率抽取

            generated = torch.cat([generated,next_token],dim=-1)

            if(eos_token_id is not None and next_token.item() == eos_token_id):
                break
    finally:
        model.train(was_training) # True则回到 train 模式
    return generated


def top_p_filter(probs,top_p):
    if top_p == 1.0:
        return probs
    # sorted_id 记录排序前每个元素的 index
    sorted_probs, sorted_ids = torch.sort(probs,dim=-1,descending=True)
    
    res = torch.zeros_like(probs)

    # probs(b,len)
    for b in range(probs.shape[0]):
        s = 0.0
        for j in range(probs.shape[1]):
            probability = sorted_probs[b,j]
            token_id = sorted_ids[b,j]
            res[b,token_id] = probability
            s += probability.item()
            if s >= top_p:
                break
    return res / res.sum(dim=-1,keepdim=True)












if __name__ == "__main__":
    import json
    from pathlib import Path

    from cs336_basics.part1_tokenizer.tokenizer import Tokenizer
    from cs336_basics.part2_model.transformer_lm import TransformerLM

    torch.manual_seed(0)
    torch.set_num_threads(2)
    import argparse
    from cs336_basics.part4_training_loop.storage_paths import DATA_ROOT, RUN_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=RUN_ROOT/"a1/legacy/checkpoints/tinystories_small/step_500.pt")
    parser.add_argument("--tokenizer", type=Path, default=DATA_ROOT/"tinystories/processed/bpe1000-small-v1/tokenizer.json")
    parser.add_argument("--config", type=Path, help="本次训练的 config.json；省略则使用原有小模型参数")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prompt", default="Once upon a time")
    args = parser.parse_args()
    device = args.device
    config = json.loads(args.config.read_text()) if args.config else {}
    if config.get("variant", "baseline") != "baseline":
        parser.error("该入口仅支持 baseline；变体使用实验执行器保存的 samples")

    # 读取数据准备阶段保存的分词器。
    state = json.loads(
        args.tokenizer.read_text(
            encoding="utf-8"
        )
    )

    # JSON 中的整数列表还原为 bytes。
    vocab = {
        int(token_id): bytes(values)
        for token_id, values in state["vocab"].items()
    }
    merges = [
        (bytes(left), bytes(right))
        for left, right in state["merges"]
    ]
    tokenizer = Tokenizer(vocab, merges, state["special_tokens"])

    # 必须与训练检查点时的模型配置一致。
    model = TransformerLM(
        vocab_size=len(tokenizer.vocab),
        context_length=config.get("context_length", 64),
        d_model=config.get("d_model", 64),
        num_layers=config.get("num_layers", 2),
        num_heads=config.get("num_heads", 4),
        d_ff=config.get("d_ff", 192),
        rope_theta=config.get("rope_theta", 10000),
        device=device,
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model"])

    # 将提示文字转换成模型接收的编号。
    prompt_text = args.prompt
    prompt_ids = torch.tensor(
        [tokenizer.encode(prompt_text)],
        dtype=torch.long,
        device=device,
    )

    eos_token_id = tokenizer.byte_to_id[
        "<|endoftext|>".encode("utf-8")
    ]

    result = generate(
        model=model,
        token_ids=prompt_ids,
        max_new_tokens=100,
        context_length=config.get("context_length", 64),
        temperature=0.8,
        eos_token_id=eos_token_id,
        top_p=0.9,
    )

    # 先将所有词元的字节拼接，再统一解码成文字。
    print(tokenizer.decode(result[0].tolist()))
