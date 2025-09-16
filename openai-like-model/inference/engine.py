"""
High-Performance Inference Engine
=================================

Optimized inference engine for neural language models with support for:
- Streaming text generation
- Batch processing
- Model serving
- Performance optimizations
- Memory management
"""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
import asyncio
import time
import logging
from typing import Dict, List, Optional, AsyncGenerator, Union, Tuple
from dataclasses import dataclass
import json
import numpy as np
from contextlib import asynccontextmanager
import threading
from queue import Queue
from pathlib import Path

from ..neural_language_model import NeuralLanguageModel, ModelConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class InferenceConfig:
    """Configuration for inference engine."""
    
    # Model settings
    model_path: str = "checkpoints/best_model.pt"
    model_size: str = "small"
    device: str = "auto"  # auto, cpu, cuda
    
    # Generation settings
    max_length: int = 512
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.0
    length_penalty: float = 1.0
    
    # Performance settings
    batch_size: int = 8
    max_concurrent_requests: int = 32
    cache_size: int = 1000
    enable_kv_cache: bool = True
    
    # Streaming settings
    stream_chunk_size: int = 1
    stream_delay: float = 0.01

class TokenCache:
    """LRU cache for tokenization results."""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.cache = {}
        self.access_order = []
    
    def get(self, text: str) -> Optional[torch.Tensor]:
        if text in self.cache:
            # Move to end (most recently used)
            self.access_order.remove(text)
            self.access_order.append(text)
            return self.cache[text]
        return None
    
    def put(self, text: str, tokens: torch.Tensor):
        if text in self.cache:
            self.access_order.remove(text)
        elif len(self.cache) >= self.max_size:
            # Remove least recently used
            oldest = self.access_order.pop(0)
            del self.cache[oldest]
        
        self.cache[text] = tokens
        self.access_order.append(text)

class ModelServer:
    """High-performance model server for inference."""
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.device = self._setup_device()
        
        # Load model and tokenizer
        self.model = self._load_model()
        self.tokenizer = AutoTokenizer.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Initialize cache and optimization
        self.token_cache = TokenCache(config.cache_size)
        self.request_queue = Queue(maxsize=config.max_concurrent_requests)
        self.is_running = False
        
        # KV cache for faster generation
        self.kv_cache = {} if config.enable_kv_cache else None
        
        logger.info(f"Model server initialized on {self.device}")
        logger.info(f"Model parameters: {self.model.count_parameters():,}")
    
    def _setup_device(self) -> torch.device:
        """Setup the optimal device for inference."""
        if self.config.device == "auto":
            if torch.cuda.is_available():
                device = torch.device("cuda")
                logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
            else:
                device = torch.device("cpu")
                logger.info("Using CPU")
        else:
            device = torch.device(self.config.device)
        
        return device
    
    def _load_model(self) -> NeuralLanguageModel:
        """Load model from checkpoint."""
        # Get model config based on size
        if self.config.model_size == "small":
            model_config = ModelConfig.small()
        elif self.config.model_size == "medium":
            model_config = ModelConfig.medium()
        elif self.config.model_size == "large":
            model_config = ModelConfig.large()
        else:
            raise ValueError(f"Unknown model size: {self.config.model_size}")
        
        # Initialize model
        model = NeuralLanguageModel(model_config)
        
        # Load checkpoint if available
        if Path(self.config.model_path).exists():
            checkpoint = torch.load(self.config.model_path, map_location=self.device)
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded model from {self.config.model_path}")
        else:
            logger.warning(f"Checkpoint not found at {self.config.model_path}, using random weights")
        
        model = model.to(self.device)
        model.eval()
        
        # Optimize for inference
        if hasattr(torch, 'compile'):
            try:
                model = torch.compile(model)
                logger.info("Model compiled for faster inference")
            except Exception as e:
                logger.warning(f"Failed to compile model: {e}")
        
        return model
    
    def tokenize(self, text: str) -> torch.Tensor:
        """Tokenize text with caching."""
        # Check cache first
        cached_tokens = self.token_cache.get(text)
        if cached_tokens is not None:
            return cached_tokens.to(self.device)
        
        # Tokenize
        tokens = self.tokenizer.encode(text, return_tensors='pt')
        
        # Cache result
        self.token_cache.put(text, tokens.cpu())
        
        return tokens.to(self.device)
    
    def generate_text(self, 
                     prompt: str,
                     max_length: Optional[int] = None,
                     temperature: Optional[float] = None,
                     top_p: Optional[float] = None,
                     top_k: Optional[int] = None,
                     stop_tokens: Optional[List[str]] = None) -> str:
        """
        Generate text synchronously.
        
        Args:
            prompt: Input prompt
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            stop_tokens: Tokens to stop generation
            
        Returns:
            Generated text
        """
        # Use default config values if not provided
        max_length = max_length or self.config.max_length
        temperature = temperature or self.config.temperature
        top_p = top_p or self.config.top_p
        top_k = top_k or self.config.top_k
        
        # Tokenize input
        input_ids = self.tokenize(prompt)
        
        # Generate
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k
            )
        
        # Decode
        generated_text = self.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True
        )
        
        # Remove prompt from output
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):]
        
        # Handle stop tokens
        if stop_tokens:
            for stop_token in stop_tokens:
                if stop_token in generated_text:
                    generated_text = generated_text.split(stop_token)[0]
        
        return generated_text.strip()
    
    async def generate_text_stream(self,
                                 prompt: str,
                                 max_length: Optional[int] = None,
                                 temperature: Optional[float] = None,
                                 top_p: Optional[float] = None,
                                 top_k: Optional[int] = None,
                                 stop_tokens: Optional[List[str]] = None) -> AsyncGenerator[str, None]:
        """
        Generate text with streaming output.
        
        Args:
            prompt: Input prompt
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            stop_tokens: Tokens to stop generation
            
        Yields:
            Generated text chunks
        """
        # Use default config values if not provided
        max_length = max_length or self.config.max_length
        temperature = temperature or self.config.temperature
        top_p = top_p or self.config.top_p
        top_k = top_k or self.config.top_k
        
        # Tokenize input
        input_ids = self.tokenize(prompt)
        
        # Generate token by token
        generated_ids = input_ids.clone()
        
        with torch.no_grad():
            for _ in range(max_length - input_ids.size(1)):
                # Forward pass
                logits = self.model(generated_ids)
                next_token_logits = logits[0, -1, :] / temperature
                
                # Apply sampling
                next_token = self._sample_token(next_token_logits, top_p, top_k)
                
                # Add to sequence
                generated_ids = torch.cat([generated_ids, next_token.unsqueeze(0).unsqueeze(0)], dim=-1)
                
                # Decode new token
                new_text = self.tokenizer.decode([next_token.item()], skip_special_tokens=True)
                
                # Check for stop tokens
                if stop_tokens and any(stop in new_text for stop in stop_tokens):
                    break
                
                # Yield chunk
                yield new_text
                
                # Small delay for streaming effect
                await asyncio.sleep(self.config.stream_delay)
                
                # Check for end token
                if next_token.item() == self.tokenizer.eos_token_id:
                    break
    
    def _sample_token(self, logits: torch.Tensor, top_p: float, top_k: int) -> torch.Tensor:
        """Sample next token with top-p and top-k filtering."""
        # Apply top-k filtering
        if top_k > 0:
            top_k_logits, top_k_indices = torch.topk(logits, top_k)
            logits = torch.full_like(logits, float('-inf'))
            logits.scatter_(0, top_k_indices, top_k_logits)
        
        # Apply top-p filtering
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            
            # Remove tokens with cumulative probability above threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
            sorted_indices_to_remove[0] = 0
            
            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            logits[indices_to_remove] = float('-inf')
        
        # Sample
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        return next_token
    
    def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        """Generate text for multiple prompts in batch."""
        results = []
        
        # Process in batches
        for i in range(0, len(prompts), self.config.batch_size):
            batch_prompts = prompts[i:i + self.config.batch_size]
            batch_results = []
            
            for prompt in batch_prompts:
                result = self.generate_text(prompt, **kwargs)
                batch_results.append(result)
            
            results.extend(batch_results)
        
        return results
    
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get text embeddings from the model."""
        embeddings = []
        
        for text in texts:
            input_ids = self.tokenize(text)
            
            with torch.no_grad():
                # Get hidden states from model
                logits = self.model(input_ids)
                # Use mean pooling over sequence dimension
                embedding = logits.mean(dim=1).cpu().numpy()
                embeddings.append(embedding)
        
        return np.vstack(embeddings)
    
    def benchmark(self, num_requests: int = 100, prompt_length: int = 50) -> Dict[str, float]:
        """Benchmark model performance."""
        logger.info(f"Benchmarking with {num_requests} requests...")
        
        # Generate test prompts
        test_prompt = "The quick brown fox " * (prompt_length // 4)
        
        # Warmup
        for _ in range(5):
            self.generate_text(test_prompt, max_length=100)
        
        # Benchmark
        start_time = time.time()
        
        for _ in range(num_requests):
            self.generate_text(test_prompt, max_length=100)
        
        end_time = time.time()
        
        # Calculate metrics
        total_time = end_time - start_time
        avg_latency = total_time / num_requests
        throughput = num_requests / total_time
        
        metrics = {
            'total_time': total_time,
            'avg_latency': avg_latency,
            'throughput': throughput,
            'requests_per_second': throughput
        }
        
        logger.info(f"Benchmark Results:")
        logger.info(f"  Total Time: {total_time:.2f}s")
        logger.info(f"  Average Latency: {avg_latency:.3f}s")
        logger.info(f"  Throughput: {throughput:.2f} req/s")
        
        return metrics

class InferenceAPI:
    """RESTful API wrapper for the model server."""
    
    def __init__(self, server: ModelServer):
        self.server = server
    
    async def generate(self, request: Dict[str, any]) -> Dict[str, any]:
        """Handle generation request."""
        prompt = request.get('prompt', '')
        max_length = request.get('max_length', self.server.config.max_length)
        temperature = request.get('temperature', self.server.config.temperature)
        top_p = request.get('top_p', self.server.config.top_p)
        top_k = request.get('top_k', self.server.config.top_k)
        stream = request.get('stream', False)
        
        if stream:
            # Return streaming response
            async def generate_stream():
                async for chunk in self.server.generate_text_stream(
                    prompt, max_length, temperature, top_p, top_k
                ):
                    yield {
                        'choices': [{
                            'delta': {'content': chunk},
                            'finish_reason': None
                        }]
                    }
                
                # Final chunk
                yield {
                    'choices': [{
                        'delta': {},
                        'finish_reason': 'stop'
                    }]
                }
            
            return generate_stream()
        else:
            # Return complete response
            generated_text = self.server.generate_text(
                prompt, max_length, temperature, top_p, top_k
            )
            
            return {
                'choices': [{
                    'text': generated_text,
                    'finish_reason': 'stop'
                }],
                'usage': {
                    'prompt_tokens': len(self.server.tokenize(prompt)[0]),
                    'completion_tokens': len(self.server.tokenize(generated_text)[0]),
                    'total_tokens': len(self.server.tokenize(prompt + generated_text)[0])
                }
            }

# CLI interface for inference
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Neural Language Model Inference")
    parser.add_argument("--model_path", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--model_size", type=str, default="small", choices=["small", "medium", "large"])
    parser.add_argument("--prompt", type=str, default="The future of AI is")
    parser.add_argument("--max_length", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    
    args = parser.parse_args()
    
    # Create inference config
    config = InferenceConfig(
        model_path=args.model_path,
        model_size=args.model_size,
        max_length=args.max_length,
        temperature=args.temperature
    )
    
    # Initialize server
    server = ModelServer(config)
    
    if args.benchmark:
        # Run benchmark
        metrics = server.benchmark()
        print(json.dumps(metrics, indent=2))
    else:
        # Generate text
        if args.stream:
            async def stream_demo():
                print(f"Prompt: {args.prompt}")
                print("Generated text:")
                async for chunk in server.generate_text_stream(args.prompt):
                    print(chunk, end='', flush=True)
                print("\n")
            
            asyncio.run(stream_demo())
        else:
            generated = server.generate_text(args.prompt)
            print(f"Prompt: {args.prompt}")
            print(f"Generated: {generated}")
    
    print("\n✅ Inference engine demo completed!")
    print(f"🚀 Model: {args.model_size}")
    print(f"⚡ Device: {server.device}")
    print(f"📊 Parameters: {server.model.count_parameters():,}")
