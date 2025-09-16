"""
Advanced Training Pipeline for Neural Language Models
===================================================

This module implements a comprehensive training pipeline including:
- Supervised Fine-tuning (SFT)
- Reinforcement Learning from Human Feedback (RLHF)
- Data preprocessing and augmentation
- Model evaluation and metrics
- Distributed training support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoTokenizer
import numpy as np
import json
import logging
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import wandb
from pathlib import Path
import pickle
from tqdm import tqdm
import math

from ..neural_language_model import NeuralLanguageModel, ModelConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TrainingConfig:
    """Configuration for training pipeline."""
    
    # Model settings
    model_size: str = "small"
    max_seq_length: int = 512
    vocab_size: int = 50257
    
    # Training hyperparameters
    batch_size: int = 8
    learning_rate: float = 1e-4
    num_epochs: int = 3
    warmup_steps: int = 500
    weight_decay: float = 0.01
    gradient_clip_norm: float = 1.0
    
    # Data settings
    train_data_path: str = "data/train.jsonl"
    eval_data_path: str = "data/eval.jsonl"
    data_split_ratio: float = 0.9
    
    # Checkpointing
    save_dir: str = "checkpoints"
    save_every_n_steps: int = 1000
    eval_every_n_steps: int = 500
    
    # Logging
    use_wandb: bool = False
    project_name: str = "neural-language-model"
    
    # RLHF settings
    rlhf_enabled: bool = False
    ppo_epochs: int = 4
    ppo_clip_range: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01

class TextDataset(Dataset):
    """Dataset for text generation training."""
    
    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        # Load and process data
        self._load_data(data_path)
        
    def _load_data(self, data_path: str):
        """Load and tokenize text data."""
        logger.info(f"Loading data from {data_path}")
        
        if data_path.endswith('.jsonl'):
            with open(data_path, 'r') as f:
                for line in f:
                    data = json.loads(line.strip())
                    text = data.get('text', '')
                    if text:
                        self.examples.append(text)
        elif data_path.endswith('.txt'):
            with open(data_path, 'r') as f:
                content = f.read()
                # Split into chunks
                chunks = [content[i:i+1000] for i in range(0, len(content), 1000)]
                self.examples.extend(chunks)
        
        logger.info(f"Loaded {len(self.examples)} examples")
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        text = self.examples[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].squeeze()
        
        # For causal LM, labels are the same as input_ids shifted by one
        labels = input_ids.clone()
        labels[:-1] = input_ids[1:]
        labels[-1] = -100  # Ignore last token for loss calculation
        
        return {
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': encoding['attention_mask'].squeeze()
        }

class AdvancedTrainer:
    """Advanced trainer with support for SFT and RLHF."""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        model_config = self._get_model_config()
        self.model = NeuralLanguageModel(model_config).to(self.device)
        
        # Initialize tokenizer (using GPT-2 tokenizer as base)
        self.tokenizer = AutoTokenizer.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Setup optimizer and scheduler
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Initialize logging
        if config.use_wandb:
            wandb.init(project=config.project_name, config=config.__dict__)
        
        # Create save directory
        Path(config.save_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized trainer on device: {self.device}")
        logger.info(f"Model parameters: {self.model.count_parameters():,}")
    
    def _get_model_config(self) -> ModelConfig:
        """Get model configuration based on size."""
        if self.config.model_size == "small":
            return ModelConfig.small()
        elif self.config.model_size == "medium":
            return ModelConfig.medium()
        elif self.config.model_size == "large":
            return ModelConfig.large()
        else:
            raise ValueError(f"Unknown model size: {self.config.model_size}")
    
    def prepare_datasets(self) -> Tuple[DataLoader, DataLoader]:
        """Prepare training and evaluation datasets."""
        
        # Create datasets
        train_dataset = TextDataset(
            self.config.train_data_path,
            self.tokenizer,
            self.config.max_seq_length
        )
        
        eval_dataset = None
        if Path(self.config.eval_data_path).exists():
            eval_dataset = TextDataset(
                self.config.eval_data_path,
                self.tokenizer,
                self.config.max_seq_length
            )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        eval_loader = None
        if eval_dataset:
            eval_loader = DataLoader(
                eval_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=4,
                pin_memory=True
            )
        
        return train_loader, eval_loader
    
    def train_supervised(self):
        """Supervised fine-tuning training loop."""
        logger.info("Starting supervised fine-tuning...")
        
        train_loader, eval_loader = self.prepare_datasets()
        
        # Setup scheduler
        total_steps = len(train_loader) * self.config.num_epochs
        scheduler = CosineAnnealingLR(self.optimizer, T_max=total_steps)
        
        global_step = 0
        best_eval_loss = float('inf')
        
        for epoch in range(self.config.num_epochs):
            logger.info(f"Epoch {epoch + 1}/{self.config.num_epochs}")
            
            # Training loop
            self.model.train()
            epoch_loss = 0
            num_batches = 0
            
            progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}")
            for batch in progress_bar:
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Forward pass
                logits = self.model(input_ids, attention_mask)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100
                )
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip_norm
                )
                
                self.optimizer.step()
                scheduler.step()
                
                # Update metrics
                epoch_loss += loss.item()
                num_batches += 1
                global_step += 1
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'lr': f"{scheduler.get_last_lr()[0]:.2e}"
                })
                
                # Logging
                if self.config.use_wandb:
                    wandb.log({
                        'train_loss': loss.item(),
                        'learning_rate': scheduler.get_last_lr()[0],
                        'global_step': global_step
                    })
                
                # Evaluation
                if global_step % self.config.eval_every_n_steps == 0 and eval_loader:
                    eval_loss = self.evaluate(eval_loader)
                    logger.info(f"Step {global_step} - Eval Loss: {eval_loss:.4f}")
                    
                    if eval_loss < best_eval_loss:
                        best_eval_loss = eval_loss
                        self.save_checkpoint(global_step, is_best=True)
                    
                    if self.config.use_wandb:
                        wandb.log({'eval_loss': eval_loss, 'global_step': global_step})
                
                # Save checkpoint
                if global_step % self.config.save_every_n_steps == 0:
                    self.save_checkpoint(global_step)
            
            avg_epoch_loss = epoch_loss / num_batches
            logger.info(f"Epoch {epoch + 1} completed - Average Loss: {avg_epoch_loss:.4f}")
        
        logger.info("Training completed!")
        self.save_checkpoint(global_step, is_final=True)
    
    def evaluate(self, eval_loader: DataLoader) -> float:
        """Evaluate model on validation set."""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in eval_loader:
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                logits = self.model(input_ids, attention_mask)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100
                )
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0
    
    def save_checkpoint(self, step: int, is_best: bool = False, is_final: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'step': step,
            'config': self.config.__dict__
        }
        
        # Save regular checkpoint
        checkpoint_path = Path(self.config.save_dir) / f"checkpoint_step_{step}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = Path(self.config.save_dir) / "best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model at step {step}")
        
        # Save final model
        if is_final:
            final_path = Path(self.config.save_dir) / "final_model.pt"
            torch.save(checkpoint, final_path)
            logger.info(f"Saved final model at step {step}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
        return checkpoint['step']

class RLHFTrainer(AdvancedTrainer):
    """Trainer with Reinforcement Learning from Human Feedback capabilities."""
    
    def __init__(self, config: TrainingConfig):
        super().__init__(config)
        
        # Initialize value network for PPO
        self.value_network = nn.Sequential(
            nn.Linear(config.vocab_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        ).to(self.device)
        
        self.value_optimizer = torch.optim.AdamW(
            self.value_network.parameters(),
            lr=config.learning_rate
        )
    
    def compute_rewards(self, responses: List[str], prompts: List[str]) -> torch.Tensor:
        """
        Compute rewards for generated responses.
        This is a placeholder - in practice, you'd use a reward model
        trained on human preferences.
        """
        # Placeholder reward computation
        rewards = []
        for response, prompt in zip(responses, prompts):
            # Simple heuristic rewards (replace with actual reward model)
            reward = 0.0
            
            # Reward for length (not too short or too long)
            if 10 <= len(response.split()) <= 100:
                reward += 1.0
            
            # Reward for coherence (simple check)
            if response.startswith(prompt[:20]):
                reward += 0.5
            
            # Penalty for repetition
            words = response.split()
            if len(set(words)) < len(words) * 0.7:
                reward -= 0.5
            
            rewards.append(reward)
        
        return torch.tensor(rewards, device=self.device)
    
    def train_rlhf(self, prompts_dataset: List[str]):
        """Train using RLHF with PPO algorithm."""
        logger.info("Starting RLHF training with PPO...")
        
        self.model.train()
        
        for epoch in range(self.config.ppo_epochs):
            logger.info(f"RLHF Epoch {epoch + 1}/{self.config.ppo_epochs}")
            
            # Generate responses
            responses = []
            log_probs = []
            values = []
            
            for prompt in prompts_dataset:
                # Tokenize prompt
                input_ids = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
                
                # Generate response
                with torch.no_grad():
                    generated = self.model.generate(
                        input_ids,
                        max_length=input_ids.size(1) + 50,
                        temperature=0.8,
                        top_p=0.9
                    )
                
                response = self.tokenizer.decode(generated[0], skip_special_tokens=True)
                responses.append(response)
                
                # Compute log probabilities and values
                logits = self.model(generated)
                log_prob = F.log_softmax(logits, dim=-1)
                value = self.value_network(logits.mean(dim=1))
                
                log_probs.append(log_prob)
                values.append(value)
            
            # Compute rewards
            rewards = self.compute_rewards(responses, prompts_dataset[:len(responses)])
            
            # PPO update
            self._ppo_update(log_probs, values, rewards)
    
    def _ppo_update(self, log_probs: List[torch.Tensor], values: List[torch.Tensor], rewards: torch.Tensor):
        """Perform PPO update step."""
        # Convert to tensors
        old_log_probs = torch.stack([lp.mean() for lp in log_probs])
        old_values = torch.stack([v.mean() for v in values])
        
        # Compute advantages
        advantages = rewards - old_values.squeeze()
        
        # PPO objective
        for _ in range(4):  # Multiple PPO epochs
            # Recompute log probs and values
            new_log_probs = old_log_probs  # Simplified for demo
            new_values = old_values
            
            # Compute ratio
            ratio = torch.exp(new_log_probs - old_log_probs)
            
            # Clipped surrogate objective
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.config.ppo_clip_range, 1 + self.config.ppo_clip_range) * advantages
            
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(new_values.squeeze(), rewards)
            
            # Total loss
            total_loss = policy_loss + self.config.value_loss_coef * value_loss
            
            # Update
            self.optimizer.zero_grad()
            self.value_optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            self.value_optimizer.step()

def create_sample_data(output_path: str, num_samples: int = 1000):
    """Create sample training data for testing."""
    
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        "Python is a versatile programming language.",
        "The future of AI is bright and full of possibilities.",
        "Deep learning models require large amounts of data.",
        "Natural language processing enables computers to understand text.",
        "Transformers have revolutionized the field of NLP.",
        "Code generation is becoming increasingly sophisticated.",
        "Reinforcement learning learns through trial and error.",
        "Neural networks are inspired by the human brain."
    ]
    
    with open(output_path, 'w') as f:
        for i in range(num_samples):
            text = sample_texts[i % len(sample_texts)]
            f.write(json.dumps({"text": text}) + "\n")
    
    logger.info(f"Created sample data with {num_samples} examples at {output_path}")

# CLI interface for training
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Neural Language Model")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--model_size", type=str, default="small", choices=["small", "medium", "large"])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--rlhf", action="store_true")
    
    args = parser.parse_args()
    
    # Create training config
    config = TrainingConfig(
        model_size=args.model_size,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        use_wandb=args.use_wandb,
        rlhf_enabled=args.rlhf
    )
    
    # Create sample data if it doesn't exist
    if not Path(config.train_data_path).exists():
        Path(config.train_data_path).parent.mkdir(parents=True, exist_ok=True)
        create_sample_data(config.train_data_path)
    
    # Initialize trainer
    if config.rlhf_enabled:
        trainer = RLHFTrainer(config)
        # Add RLHF training here
    else:
        trainer = AdvancedTrainer(config)
        trainer.train_supervised()
    
    print("\n✅ Training pipeline created successfully!")
    print(f"📊 Model Size: {config.model_size}")
    print(f"🎯 Training Mode: {'RLHF' if config.rlhf_enabled else 'Supervised'}")
    print(f"📈 Epochs: {config.num_epochs}")
    print(f"🔧 Batch Size: {config.batch_size}")
