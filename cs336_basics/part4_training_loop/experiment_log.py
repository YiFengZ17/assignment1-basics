import csv
import json
import time
from pathlib import Path


class ExperimentLog:
    """记录一次训练启动的配置和指标；恢复训练也使用新的目录。"""

    def __init__(self, directory, config):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

        # 使用 x 模式，避免同名实验覆盖已有配置和曲线。
        with (self.directory / "config.json").open("x", encoding="utf-8") as file:
            json.dump(config, file, ensure_ascii=False, indent=2)

        self.file = (self.directory / "metrics.csv").open(
            "x", encoding="utf-8", newline=""
        )
        self.writer = csv.DictWriter(self.file, fieldnames=[
            "step", "elapsed_seconds", "tokens_processed",
            "learning_rate", "train_loss", "val_loss",
        ])
        self.writer.writeheader()
        self.file.flush()
        self.start_time = time.perf_counter()

    def record(self, step, tokens_processed, learning_rate, train_loss, val_loss):
        # step 是全局已完成更新数；时间和词元数只统计本次启动。
        # 没有执行验证的步数，val_loss 在 CSV 中留空，不写成 0。
        self.writer.writerow({
            "step": step,
            "elapsed_seconds": time.perf_counter() - self.start_time,
            "tokens_processed": tokens_processed,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })
        # 每步刷新到磁盘，训练中断时尽量保留已写入的指标。
        self.file.flush()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.file.close()
