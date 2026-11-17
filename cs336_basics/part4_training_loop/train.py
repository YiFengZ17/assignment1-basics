import torch
import numpy as np
import argparse
from datetime import datetime
from pathlib import Path
from cs336_basics.part3_training.lr_schedule import get_lr_cosine_schedule
from cs336_basics.part4_training_loop.data import get_batch
from cs336_basics.part3_training.cross_entropy import cross_entropy
from cs336_basics.part3_training.gradient_clipping import gradient_clipping
from cs336_basics.part4_training_loop.checkpoint import (save_checkpoint,load_checkpoint,)
from cs336_basics.part4_training_loop.experiment_log import ExperimentLog

# 实验产物放在作业仓库外；路径基于源码位置，不依赖当前工作目录。
from cs336_basics.part4_training_loop.storage_paths import DATA_ROOT, RUN_ROOT
EXPERIMENT_DIR = RUN_ROOT / "a1"


def train(
        model,
        optimizer,
        train_data,
        val_data,
        num_steps,
        batch_size,
        context_length,
        device,
        max_lr,
        min_lr,
        warmup_iters,
        cosine_cycle_iters,
        max_grad_norm,
        eval_interval,
        checkpoint_dir=EXPERIMENT_DIR / "checkpoints",
        save_intervals=50,
        start_step=0,
        logger=None,
        ):

    # 将字符串路径转换为 Path，并创建检查点目录。
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True,exist_ok=True)

    model.train()
    
    for step in range(start_step,num_steps):
        lr = get_lr_cosine_schedule(step,max_lr,min_lr,warmup_iters,cosine_cycle_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        
        inputs,targets =  get_batch(train_data,batch_size,context_length,device)
        logits = model(inputs)
        loss = cross_entropy(logits,targets)

        optimizer.zero_grad() # 因为pytorch梯度会累加而不是直接替换，所以本次梯度计算时需要清空之前的梯度
        loss.backward()
        gradient_clipping(model.parameters(),max_grad_norm)
        optimizer.step()

        val_loss = None
        # 最后一步也评估，确保每次实验都有最终验证结果。
        if (step + 1) % eval_interval == 0 or (step + 1) == num_steps:
            val_loss = evaluation(model,val_data,batch_size,context_length,device)
            print(f"step={step + 1}, val_loss={val_loss:.4f}")
        print(f"step={step + 1}, lr={lr:.6g}, loss={loss.item():.4f}")
        
        if ((step + 1) % save_intervals == 0 or (step + 1) == num_steps):
            path = checkpoint_dir / f"step_{step+1}.pt"
            save_checkpoint(model,optimizer,step+1,path)
            print(f"saved: {path}")

        if logger is not None:
            # 只统计训练输入词元，不包含验证阶段，也不重复计入目标序列。
            tokens_processed = (step + 1 - start_step) * batch_size * context_length
            logger.record(step + 1, tokens_processed, lr, loss.item(), val_loss)


@torch.no_grad()
def evaluation(model,dataset,batch_size,context_length,device,num_batches = 20):
    
    was_training = model.training
    model.eval()
    losses = []

    for _ in range(num_batches):
        inputs,targets = get_batch(dataset,batch_size,context_length,device)
        logits = model(inputs)
        loss = cross_entropy(logits,targets)
        losses.append(loss.item())

    model.train(was_training)
    return sum(losses) / len(losses)


def parse_args():
    parser = argparse.ArgumentParser(description="训练 Transformer 语言模型")

    parser.add_argument("--train-data", default=str(DATA_ROOT / "demo/v1/train_tokens.npy"))
    parser.add_argument("--val-data", default=str(DATA_ROOT / "demo/v1/val_tokens.npy"))
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-lr", type=float, default=3e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint-dir", default=None, help="默认放在本次运行目录的 checkpoints/ 下")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-dir", default=None, help="新实验目录；默认在作业仓库外的 a1-experiments/logs 下创建")

    # 模型配置
    parser.add_argument("--vocab-size", type=int, default=8)
    parser.add_argument("--context-length", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=64)
    parser.add_argument("--rope-theta", type=float, default=10000)

    # 优化器和训练配置
    parser.add_argument("--min-lr", type=float, default=3e-4)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=50)

    return parser.parse_args()



if __name__ == "__main__":
    args = parse_args()

    from cs336_basics.part2_model.transformer_lm import TransformerLM
    from cs336_basics.part3_training.optimizer import AdamW

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)

    # 演示数据也保存在作业仓库外，避免运行脚本污染作业目录。
    data_dir = DATA_ROOT / "demo/v1"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / "train_tokens.npy"
    val_path = data_dir / "val_tokens.npy"

    # .npy 同时保存形状和数据类型；int32 足够容纳当前的词元编号 0–7。
    if not train_path.exists():
        np.save(train_path, np.tile(np.arange(8, dtype=np.int32), 200))
    if not val_path.exists():
        np.save(val_path, np.tile(np.arange(8, dtype=np.int32), 50))

    # 只读内存映射（memory mapping）：按需访问磁盘数据，不一次读入全文。
    train_data = np.load(args.train_data, mmap_mode="r")
    val_data = np.load(args.val_data, mmap_mode="r")

    # 查看少量数据，确认映射类型、数据类型、形状和编号是否符合预期。
    for name, data in [("train", train_data), ("val", val_data)]:
        print(f"{name}: type={type(data).__name__}, shape={data.shape}, dtype={data.dtype}")
        print(f"{name} 前 20 个编号: {data[:20]}")

    device = args.device

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        device=device,
    )
    optimizer = AdamW(
        model.parameters(), lr=args.max_lr, weight_decay=args.weight_decay
    )

    resume_path = args.resume
    start_step = 0

    #从头训练时使用 None；恢复时改为检查点路径
    if resume_path is not None:
        start_step = load_checkpoint(
            resume_path, model, optimizer
        )
        print(f"resumed: completed_steps={start_step}")
    # 每次启动单独保存配置。恢复训练时，旧日志保留，新日志记录本次运行。
    log_dir = Path(args.log_dir) if args.log_dir else EXPERIMENT_DIR / "standalone" / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    args.checkpoint_dir = args.checkpoint_dir or str(log_dir / "checkpoints")
    if (log_dir/"config.json").exists() or (log_dir/"metrics.csv").exists():
        raise FileExistsError(f"实验目录已有记录，请使用新目录：{log_dir}")
    log_dir.mkdir(parents=True, exist_ok=True)
    from cs336_basics.part4_training_loop.provenance import capture, sha256
    config = vars(args).copy()
    config.update({
        "code_state": capture(Path(__file__).resolve().parents[3], log_dir),
        "input_sha256": {"train_data": sha256(args.train_data), "val_data": sha256(args.val_data)},
        "log_dir": str(log_dir.resolve()),
        "train_data": str(Path(args.train_data).resolve()),
        "val_data": str(Path(args.val_data).resolve()),
        "checkpoint_dir": str(Path(args.checkpoint_dir).resolve()),
        "resume": str(Path(args.resume).resolve()) if args.resume else None,
        "start_step": start_step,
        "cosine_cycle_iters": args.num_steps,
        "train_tokens": int(train_data.size),
        "val_tokens": int(val_data.size),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "num_threads": torch.get_num_threads(),
        "optimizer_groups": [
            {key: value for key, value in group.items() if key != "params"}
            for group in optimizer.param_groups
        ],
        "metric_notes": "step 为全局步数；elapsed_seconds 和 tokens_processed 从本次启动开始统计；耗时包含训练、验证和保存。恢复时未恢复随机数状态。",
    })
    print(f"实验日志：{log_dir}")
    with ExperimentLog(log_dir, config) as logger:
        train(
            model=model,
            optimizer=optimizer,
            train_data=train_data,
            val_data=val_data,
            num_steps=args.num_steps,
            batch_size=args.batch_size,
            context_length=args.context_length,
            device=device,
            max_lr=args.max_lr,
            min_lr=args.min_lr,
            warmup_iters=args.warmup_iters,
            cosine_cycle_iters=args.num_steps,
            max_grad_norm=args.max_grad_norm,
            eval_interval=args.eval_interval,
            checkpoint_dir=args.checkpoint_dir,
            save_intervals=args.save_interval,
            start_step=start_step,
            logger=logger,
        )
