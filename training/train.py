import math
import sys
from datetime import datetime
from pathlib import Path
import accelerate
import torch
import transformers
import wandb
from datasets import concatenate_datasets, load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback

PROJECT_ROOT = Path(__file__).resolve().parent
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = LOG_DIR / f"t5apr_baseline_{RUN_TIMESTAMP}.txt"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "codet5-small-t5apr-multi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CHECKPOINT = "Salesforce/codet5-small"
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 256
TRAIN_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4
EPOCHS = 1
LEARNING_RATE = 1e-4
NUM_CHECKPOINTS = 5
WANDB_PROJECT = "T5APR"
WANDB_RUN_NAME = "codet5-small-t5apr-multi"

DATASET_NAMES = {
    "Python": "h4iku/coconut_python2010_preprocessed",
    "Java": "h4iku/coconut_java2006_preprocessed",
    "JavaScript": "h4iku/coconut_javascript2010_preprocessed",
    "C": "h4iku/coconut_c2005_preprocessed",
}

class Tee:
    """
    Writes output simultaneously to the terminal and log file.
    """
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False

log_file = open(LOG_FILE, "w", encoding="utf-8")
original_stdout = sys.stdout
original_stderr = sys.stderr
sys.stdout = Tee(original_stdout, log_file)
sys.stderr = Tee(original_stderr, log_file)

def log(message=""):
    print(message)

class TextLogCallback(TrainerCallback):
    """
    Records training events, metrics, and checkpoints.
    """
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        values = []
        for key, value in logs.items():
            if isinstance(value, float):
                values.append(f"{key}={value:.8f}")
            else:
                values.append(f"{key}={value}")
        log(f"[TRAIN_LOG] step={state.global_step} " + " ".join(values))

    def on_save(self, args, state, control, **kwargs):
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        log(f"[CHECKPOINT] step={state.global_step} path={checkpoint}")

    def on_train_begin(self, args, state, control, **kwargs):
        log(f"[TRAIN_BEGIN] step={state.global_step} max_steps={state.max_steps}")

    def on_train_end(self, args, state, control, **kwargs):
        log(f"[TRAIN_END] step={state.global_step}")

class CodeTokenizer:
    """
    Tokenizes multilingual program-repair instances for CodeT5.

    Input format:

        <language-prefix> buggy-code : context

    Target format:

        corrected-code
    """
    def __init__(self, model_checkpoint: str, max_input_length: int = 512, max_target_length: int = 256):
        self.model_checkpoint = model_checkpoint
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
        self.tokenizer_backend = AutoTokenizer.from_pretrained(model_checkpoint)
        self.vocabulary_size = len(self.tokenizer_backend)

    def encode_input(self, buggy_lines, context, prefix):
        """
        Builds:

            prefix + buggy lines + ':' + context

        and tokenizes the complete input.
        """
        inputs = [f"{prefix} {source.strip()} :".replace(self.tokenizer_backend.eos_token, self.tokenizer_backend.unk_token) for source in buggy_lines]
        contexts = [" ".join(source.split()).replace(self.tokenizer_backend.eos_token, self.tokenizer_backend.unk_token) for source in context]
        inputs_contexts = [f"{source} {ctx}" for source, ctx in zip(inputs, contexts)]
        model_inputs = self.tokenizer_backend(inputs_contexts, max_length=self.max_input_length, truncation=True)
        model_inputs["inputs_only"] = self.tokenizer_backend(inputs).input_ids
        return model_inputs

    def encode_target(self, target_lines):
        """
        Tokenizes target patches independently.
        """
        targets = [target.strip().replace(self.tokenizer_backend.eos_token, self.tokenizer_backend.unk_token) for target in target_lines]
        labels = self.tokenizer_backend(targets)
        return labels["input_ids"]

    def tokenize_dataset(self, dataset, prefix):
        """
        Tokenizes one programming-language dataset.
        """
        def preprocess_function(examples):
            model_inputs = self.encode_input(buggy_lines=examples["rem"], context=examples["context"], prefix=prefix)
            model_inputs["labels"] = self.encode_target(examples["add"])
            return model_inputs
        return dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names)

    def concatenate_multilingual_dataset(self, datasets):
        """
        Concatenates tokenized datasets from all
        programming languages.
        """
        return concatenate_datasets(datasets)

class CodeT5ModelWrapper:
    """
    Wrapper around the pre-trained CodeT5-small
    encoder-decoder model.

    Handles:

    - model loading
    - fine-tuning
    - checkpoint management
    - final model saving
    """
    def __init__(self, model_checkpoint: str, output_directory: Path, learning_rate: float = 1e-4, train_batch_size: int = 2, gradient_accumulation_steps: int = 4, epochs: int = 1, num_checkpoints: int = 5):
        self.model_checkpoint = model_checkpoint
        self.output_directory = output_directory
        self.learning_rate = learning_rate
        self.train_batch_size = train_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.epochs = epochs
        self.num_checkpoints = num_checkpoints
        self.base_model = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint)

    def fine_tune(self, training_data, tokenizer_backend):
        """
        Fine-tunes CodeT5 on the multilingual
        program-repair dataset.
        """
        effective_batch_size = self.train_batch_size * self.gradient_accumulation_steps
        epoch_steps = math.ceil(len(training_data) / effective_batch_size)
        train_steps = epoch_steps * self.epochs
        save_steps = max(1, epoch_steps // self.num_checkpoints)

        log("")
        log("TRAINING STEPS")
        log(f"Epoch steps: {epoch_steps}")
        log(f"Total training steps: {train_steps}")
        log(f"Checkpoint interval: {save_steps}")

        training_arguments = Seq2SeqTrainingArguments(
            output_dir=str(self.output_directory),
            learning_rate=self.learning_rate,
            per_device_train_batch_size=self.train_batch_size,
            per_device_eval_batch_size=self.train_batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            max_steps=train_steps,
            lr_scheduler_type="constant",
            save_strategy="steps",
            save_steps=save_steps,
            save_total_limit=self.num_checkpoints,
            fp16=True,
            logging_strategy="steps",
            logging_steps=1,
            report_to=["wandb"],
            run_name=WANDB_RUN_NAME,
            evaluation_strategy="no",
            predict_with_generate=False,
            remove_unused_columns=True,
            seed=42,
            save_safetensors=True,
        )

        data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer_backend, model=self.base_model)
        trainer = Seq2SeqTrainer(model=self.base_model, args=training_arguments, train_dataset=training_data, data_collator=data_collator, tokenizer=tokenizer_backend, callbacks=[TextLogCallback()])

        log("")
        log("=" * 80)
        log("STARTING T5APR BASELINE TRAINING")
        log("=" * 80)
        log(f"Start time: {datetime.now().isoformat()}")

        train_result = trainer.train(resume_from_checkpoint=False)
        return trainer, train_result, train_steps, save_steps

    def save_checkpoint(self, trainer, step):
        """
        Saves a model checkpoint at the
        specified training step.

        The actual checkpoint saving is handled
        by Hugging Face Trainer according to
        save_steps.
        """
        checkpoint_directory = self.output_directory / f"checkpoint-{step}"
        trainer.save_model(str(checkpoint_directory))
        log(f"[CHECKPOINT] Saved: {checkpoint_directory}")

    def load_checkpoint(self, index):
        """
        Loads one of the saved checkpoints
        for inference.
        """
        checkpoint_directory = self.output_directory / f"checkpoint-{index}"
        if not checkpoint_directory.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_directory}")
        return AutoModelForSeq2SeqLM.from_pretrained(str(checkpoint_directory))

    def save_final_model(self, trainer, tokenizer_backend):
        """
        Saves the final fine-tuned CodeT5 model
        and tokenizer.
        """
        final_directory = self.output_directory / "final"
        trainer.save_model(str(final_directory))
        tokenizer_backend.save_pretrained(str(final_directory))
        return final_directory

def log_environment():
    log("=" * 80)
    log("T5APR BASELINE TRAINING")
    log("=" * 80)
    log(f"Run timestamp: {RUN_TIMESTAMP}")
    log(f"Log file: {LOG_FILE.resolve()}")
    log(f"Output directory: {OUTPUT_DIR.resolve()}")
    log("")
    log("ENVIRONMENT")
    log(f"Python: {sys.version}")
    log(f"PyTorch: {torch.__version__}")
    log(f"Transformers: {transformers.__version__}")
    log(f"Accelerate: {accelerate.__version__}")
    log(f"CUDA available: {torch.cuda.is_available()}")
    log(f"PyTorch CUDA version: {torch.version.cuda}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for T5APR training.")

    gpu_name = torch.cuda.get_device_name(0)
    free_memory, total_memory = torch.cuda.mem_get_info()
    log(f"GPU: {gpu_name}")
    log(f"GPU memory total: {total_memory / 1024**3:.2f} GB")
    log(f"GPU memory free: {free_memory / 1024**3:.2f} GB")
    return gpu_name

def log_training_configuration():
    effective_batch_size = TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
    log("")
    log("TRAINING CONFIGURATION")
    log(f"Model: {MODEL_CHECKPOINT}")
    log(f"Max input length: {MAX_INPUT_LENGTH}")
    log(f"Max target length: {MAX_TARGET_LENGTH}")
    log(f"Per-device batch size: {TRAIN_BATCH_SIZE}")
    log(f"Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
    log(f"Effective batch size: {effective_batch_size}")
    log(f"Epochs: {EPOCHS}")
    log(f"Learning rate: {LEARNING_RATE}")
    log("Learning rate scheduler: constant")
    log("FP16: True")
    log(f"Number of checkpoints: {NUM_CHECKPOINTS}")

def initialize_wandb(gpu_name):
    effective_batch_size = TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
    log("")
    log("INITIALIZING W&B")
    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={
            "model": MODEL_CHECKPOINT,
            "max_input_length": MAX_INPUT_LENGTH,
            "max_target_length": MAX_TARGET_LENGTH,
            "per_device_train_batch_size": TRAIN_BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "effective_batch_size": effective_batch_size,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "scheduler": "constant",
            "fp16": True,
            "num_checkpoints": NUM_CHECKPOINTS,
            "pytorch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "accelerate_version": accelerate.__version__,
            "cuda_version": torch.version.cuda,
            "gpu": gpu_name,
        },
    )
    log(f"W&B project: {WANDB_PROJECT}")
    log(f"W&B run: {WANDB_RUN_NAME}")

def load_training_datasets():
    log("")
    log("LOADING DATASETS")
    raw_datasets = {}
    for prefix, dataset_name in DATASET_NAMES.items():
        dataset = load_dataset(dataset_name, split="train")
        raw_datasets[prefix] = dataset
        log(f"{prefix}: {len(dataset)} examples")
    return raw_datasets

def allowed_length(example):
    """
    Keep examples whose source and target
    token lengths fit the model limits.
    """
    return len(example["inputs_only"]) <= MAX_INPUT_LENGTH and 2 < len(example["labels"]) <= MAX_TARGET_LENGTH

def filter_datasets(tokenized_datasets):
    log("")
    log("FILTERING")
    filtered_datasets = []
    for prefix, dataset in zip(DATASET_NAMES.keys(), tokenized_datasets):
        before = len(dataset)
        filtered = dataset.filter(allowed_length).remove_columns(["inputs_only"])
        after = len(filtered)
        filtered_datasets.append(filtered)
        log(f"{prefix}: {before} -> {after}")
    return filtered_datasets

def main():
    gpu_name = log_environment()
    log_training_configuration()

    log("")
    log("DATASETS")
    for language, dataset_name in DATASET_NAMES.items():
        log(f"{language}: {dataset_name}")

    initialize_wandb(gpu_name)

    log("")
    log("LOADING CODET5 TOKENIZER")
    code_tokenizer = CodeTokenizer(model_checkpoint=MODEL_CHECKPOINT, max_input_length=MAX_INPUT_LENGTH, max_target_length=MAX_TARGET_LENGTH)
    log("CodeT5 tokenizer loaded.")
    log(f"Vocabulary size: {code_tokenizer.vocabulary_size}")

    log("")
    log("LOADING CODET5 MODEL")
    model_wrapper = CodeT5ModelWrapper(model_checkpoint=MODEL_CHECKPOINT, output_directory=OUTPUT_DIR, learning_rate=LEARNING_RATE, train_batch_size=TRAIN_BATCH_SIZE, gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS, epochs=EPOCHS, num_checkpoints=NUM_CHECKPOINTS)
    log("CodeT5-small loaded.")

    raw_datasets = load_training_datasets()

    log("")
    log("TOKENIZATION")
    tokenized_datasets = []
    for prefix, raw_dataset in raw_datasets.items():
        log(f"Processing {prefix}...")
        tokenized_dataset = code_tokenizer.tokenize_dataset(dataset=raw_dataset, prefix=prefix)
        tokenized_datasets.append(tokenized_dataset)
        log(f"{prefix}: {len(tokenized_dataset)} examples")

    filtered_datasets = filter_datasets(tokenized_datasets)
    dataset = code_tokenizer.concatenate_multilingual_dataset(filtered_datasets)

    log("")
    log("FINAL DATASET")
    log(f"Total examples: {len(dataset)}")
    for language, filtered in zip(DATASET_NAMES.keys(), filtered_datasets):
        log(f"{language}: {len(filtered)} examples")

    try:
        trainer, train_result, train_steps, save_steps = model_wrapper.fine_tune(training_data=dataset, tokenizer_backend=code_tokenizer.tokenizer_backend)
        
        log("")
        log("TRAINING FINISHED")
        log(f"End time: {datetime.now().isoformat()}")
        
        log("")
        log("TRAINING METRICS")
        for key, value in train_result.metrics.items():
            log(f"{key}: {value}")

        log("")
        log("SAVING FINAL MODEL")
        final_directory = model_wrapper.save_final_model(trainer=trainer, tokenizer_backend=code_tokenizer.tokenizer_backend)
        log(f"Final model: {final_directory.resolve()}")

        wandb.summary["final_model"] = str(final_directory.resolve())
        wandb.summary["dataset_size"] = len(dataset)
        wandb.summary["total_training_steps"] = train_steps
        wandb.summary["checkpoint_interval"] = save_steps
        
        log("")
        log("T5APR BASELINE COMPLETE")

    except Exception as error:
        log("")
        log("TRAINING FAILED")
        log(f"Error type: {type(error).__name__}")
        log(f"Error: {error}")
        raise
    finally:
        wandb.finish()
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()
        print("")
        print("LOG SAVED")
        print(LOG_FILE.resolve())

if __name__ == "__main__":
    main()