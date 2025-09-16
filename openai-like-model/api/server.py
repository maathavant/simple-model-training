"""
OpenAI-Compatible API Server
===========================

FastAPI-based server providing OpenAI-compatible endpoints for the neural language model.
Includes authentication, rate limiting, monitoring, and WebSocket support.
"""

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import StreamingResponse
import asyncio
import json
import time
import logging
from typing import Dict, List, Optional, Any, AsyncGenerator
from pydantic import BaseModel, Field
import uvicorn
from contextlib import asynccontextmanager
import redis
from datetime import datetime, timedelta
import os
from pathlib import Path
import uuid

from ..inference.engine import ModelServer, InferenceConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models for API
class GenerationRequest(BaseModel):
    prompt: str = Field(..., description="The input prompt for text generation")
    max_tokens: int = Field(100, ge=1, le=2048, description="Maximum number of tokens to generate")
    temperature: float = Field(0.8, ge=0.0, le=2.0, description="Sampling temperature")
    top_p: float = Field(0.9, ge=0.0, le=1.0, description="Nucleus sampling parameter")
    top_k: int = Field(50, ge=1, le=100, description="Top-k sampling parameter")
    stream: bool = Field(False, description="Whether to stream the response")
    stop: Optional[List[str]] = Field(None, description="Stop sequences")
    
class ChatMessage(BaseModel):
    role: str = Field(..., description="Message role: system, user, or assistant")
    content: str = Field(..., description="Message content")

class ChatCompletionRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., description="List of messages")
    model: str = Field("neural-gpt", description="Model identifier")
    max_tokens: int = Field(100, ge=1, le=2048)
    temperature: float = Field(0.8, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    stream: bool = Field(False)
    stop: Optional[List[str]] = None

class EmbeddingRequest(BaseModel):
    input: List[str] = Field(..., description="List of texts to embed")
    model: str = Field("neural-gpt", description="Model identifier")

class Choice(BaseModel):
    text: Optional[str] = None
    message: Optional[ChatMessage] = None
    delta: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None
    index: int = 0

class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class GenerationResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int
    model: str = "neural-gpt"
    choices: List[Choice]
    usage: Optional[Usage] = None

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str = "neural-gpt"
    choices: List[Choice]
    usage: Optional[Usage] = None

class EmbeddingData(BaseModel):
    object: str = "embedding"
    embedding: List[float]
    index: int

class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: List[EmbeddingData]
    model: str = "neural-gpt"
    usage: Usage

class APIConfig(BaseModel):
    """Configuration for API server."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    
    # Authentication
    api_key: Optional[str] = None
    require_auth: bool = False
    
    # Rate limiting
    rate_limit_requests: int = 100
    rate_limit_window: int = 60  # seconds
    
    # Redis for caching and rate limiting
    redis_url: str = "redis://localhost:6379"
    
    # Monitoring
    enable_metrics: bool = True
    log_requests: bool = True

class RateLimiter:
    """Redis-based rate limiter."""
    
    def __init__(self, redis_client, requests_per_window: int, window_seconds: int):
        self.redis = redis_client
        self.requests_per_window = requests_per_window
        self.window_seconds = window_seconds
    
    async def is_allowed(self, identifier: str) -> bool:
        """Check if request is allowed under rate limit."""
        key = f"rate_limit:{identifier}"
        now = time.time()
        window_start = now - self.window_seconds
        
        # Remove old entries
        await self.redis.zremrangebyscore(key, 0, window_start)
        
        # Count current requests
        current_requests = await self.redis.zcard(key)
        
        if current_requests >= self.requests_per_window:
            return False
        
        # Add current request
        await self.redis.zadd(key, {str(now): now})
        await self.redis.expire(key, self.window_seconds)
        
        return True

class APIServer:
    """OpenAI-compatible API server."""
    
    def __init__(self, config: APIConfig, inference_config: InferenceConfig):
        self.config = config
        self.model_server = ModelServer(inference_config)
        
        # Initialize Redis if configured
        self.redis_client = None
        if config.redis_url:
            try:
                import aioredis
                self.redis_client = aioredis.from_url(config.redis_url)
                logger.info("Connected to Redis")
            except ImportError:
                logger.warning("Redis not available, rate limiting disabled")
        
        # Initialize rate limiter
        self.rate_limiter = None
        if self.redis_client:
            self.rate_limiter = RateLimiter(
                self.redis_client,
                config.rate_limit_requests,
                config.rate_limit_window
            )
        
        # Request tracking
        self.request_count = 0
        self.active_connections = set()
        
        # Create FastAPI app
        self.app = self._create_app()
    
    def _create_app(self) -> FastAPI:
        """Create and configure FastAPI application."""
        
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            logger.info("API server starting up...")
            yield
            logger.info("API server shutting down...")
            if self.redis_client:
                await self.redis_client.close()
        
        app = FastAPI(
            title="Neural Language Model API",
            description="OpenAI-compatible API for neural language models",
            version="1.0.0",
            lifespan=lifespan
        )
        
        # CORS middleware
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        # Security
        security = HTTPBearer() if self.config.require_auth else None
        
        # Authentication dependency
        async def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
            if self.config.require_auth:
                if not credentials or credentials.credentials != self.config.api_key:
                    raise HTTPException(status_code=401, detail="Invalid API key")
            return credentials
        
        # Rate limiting dependency
        async def check_rate_limit(request_id: str = None):
            if self.rate_limiter and request_id:
                if not await self.rate_limiter.is_allowed(request_id):
                    raise HTTPException(status_code=429, detail="Rate limit exceeded")
        
        # Health check endpoint
        @app.get("/health")
        async def health_check():
            return {
                "status": "healthy",
                "model_loaded": True,
                "timestamp": datetime.utcnow().isoformat()
            }
        
        # Model info endpoint
        @app.get("/v1/models")
        async def list_models():
            return {
                "object": "list",
                "data": [{
                    "id": "neural-gpt",
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "neural-ai"
                }]
            }
        
        # Text completion endpoint
        @app.post("/v1/completions", response_model=GenerationResponse)
        async def create_completion(
            request: GenerationRequest,
            background_tasks: BackgroundTasks,
            credentials=Depends(verify_api_key)
        ):
            request_id = str(uuid.uuid4())
            
            # Rate limiting
            await check_rate_limit(request_id)
            
            # Log request
            if self.config.log_requests:
                background_tasks.add_task(self._log_request, "completion", request.dict())
            
            if request.stream:
                return StreamingResponse(
                    self._stream_completion(request),
                    media_type="text/plain"
                )
            else:
                return await self._create_completion(request)
        
        # Chat completion endpoint
        @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
        async def create_chat_completion(
            request: ChatCompletionRequest,
            background_tasks: BackgroundTasks,
            credentials=Depends(verify_api_key)
        ):
            request_id = str(uuid.uuid4())
            
            # Rate limiting
            await check_rate_limit(request_id)
            
            # Log request
            if self.config.log_requests:
                background_tasks.add_task(self._log_request, "chat", request.dict())
            
            if request.stream:
                return StreamingResponse(
                    self._stream_chat_completion(request),
                    media_type="text/plain"
                )
            else:
                return await self._create_chat_completion(request)
        
        # Embeddings endpoint
        @app.post("/v1/embeddings", response_model=EmbeddingResponse)
        async def create_embeddings(
            request: EmbeddingRequest,
            background_tasks: BackgroundTasks,
            credentials=Depends(verify_api_key)
        ):
            request_id = str(uuid.uuid4())
            
            # Rate limiting
            await check_rate_limit(request_id)
            
            # Log request
            if self.config.log_requests:
                background_tasks.add_task(self._log_request, "embeddings", request.dict())
            
            return await self._create_embeddings(request)
        
        # WebSocket endpoint for real-time chat
        @app.websocket("/v1/chat/stream")
        async def websocket_chat(websocket: WebSocket):
            await websocket.accept()
            connection_id = str(uuid.uuid4())
            self.active_connections.add(connection_id)
            
            try:
                while True:
                    # Receive message from client
                    data = await websocket.receive_text()
                    message_data = json.loads(data)
                    
                    # Create chat request
                    request = ChatCompletionRequest(**message_data)
                    
                    # Stream response
                    async for chunk in self._stream_chat_completion_websocket(request):
                        await websocket.send_text(json.dumps(chunk))
                        
            except WebSocketDisconnect:
                self.active_connections.remove(connection_id)
                logger.info(f"WebSocket connection {connection_id} disconnected")
        
        # Metrics endpoint
        @app.get("/metrics")
        async def get_metrics():
            return {
                "total_requests": self.request_count,
                "active_connections": len(self.active_connections),
                "model_parameters": self.model_server.model.count_parameters(),
                "uptime": time.time() - self._start_time
            }
        
        self._start_time = time.time()
        return app
    
    async def _create_completion(self, request: GenerationRequest) -> GenerationResponse:
        """Create text completion."""
        start_time = time.time()
        
        # Generate text
        generated_text = self.model_server.generate_text(
            request.prompt,
            max_length=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            stop_tokens=request.stop
        )
        
        # Calculate usage
        prompt_tokens = len(self.model_server.tokenize(request.prompt)[0])
        completion_tokens = len(self.model_server.tokenize(generated_text)[0])
        
        self.request_count += 1
        
        return GenerationResponse(
            id=str(uuid.uuid4()),
            created=int(time.time()),
            choices=[Choice(
                text=generated_text,
                finish_reason="stop"
            )],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens
            )
        )
    
    async def _stream_completion(self, request: GenerationRequest) -> AsyncGenerator[str, None]:
        """Stream text completion."""
        async for chunk in self.model_server.generate_text_stream(
            request.prompt,
            max_length=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            stop_tokens=request.stop
        ):
            response = GenerationResponse(
                id=str(uuid.uuid4()),
                created=int(time.time()),
                choices=[Choice(
                    text=chunk,
                    finish_reason=None
                )]
            )
            yield f"data: {response.json()}\n\n"
        
        # Final chunk
        final_response = GenerationResponse(
            id=str(uuid.uuid4()),
            created=int(time.time()),
            choices=[Choice(
                text="",
                finish_reason="stop"
            )]
        )
        yield f"data: {final_response.json()}\n\n"
        yield "data: [DONE]\n\n"
    
    async def _create_chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Create chat completion."""
        # Convert messages to prompt
        prompt = self._messages_to_prompt(request.messages)
        
        # Generate response
        generated_text = self.model_server.generate_text(
            prompt,
            max_length=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stop_tokens=request.stop
        )
        
        # Calculate usage
        prompt_tokens = len(self.model_server.tokenize(prompt)[0])
        completion_tokens = len(self.model_server.tokenize(generated_text)[0])
        
        self.request_count += 1
        
        return ChatCompletionResponse(
            id=str(uuid.uuid4()),
            created=int(time.time()),
            choices=[Choice(
                message=ChatMessage(role="assistant", content=generated_text),
                finish_reason="stop"
            )],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens
            )
        )
    
    async def _stream_chat_completion(self, request: ChatCompletionRequest) -> AsyncGenerator[str, None]:
        """Stream chat completion."""
        prompt = self._messages_to_prompt(request.messages)
        
        async for chunk in self.model_server.generate_text_stream(
            prompt,
            max_length=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stop_tokens=request.stop
        ):
            response = ChatCompletionResponse(
                id=str(uuid.uuid4()),
                created=int(time.time()),
                choices=[Choice(
                    delta={"content": chunk},
                    finish_reason=None
                )]
            )
            yield f"data: {response.json()}\n\n"
        
        # Final chunk
        final_response = ChatCompletionResponse(
            id=str(uuid.uuid4()),
            created=int(time.time()),
            choices=[Choice(
                delta={},
                finish_reason="stop"
            )]
        )
        yield f"data: {final_response.json()}\n\n"
        yield "data: [DONE]\n\n"
    
    async def _stream_chat_completion_websocket(self, request: ChatCompletionRequest) -> AsyncGenerator[Dict, None]:
        """Stream chat completion for WebSocket."""
        prompt = self._messages_to_prompt(request.messages)
        
        async for chunk in self.model_server.generate_text_stream(
            prompt,
            max_length=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stop_tokens=request.stop
        ):
            yield {
                "type": "content",
                "content": chunk
            }
        
        yield {
            "type": "done",
            "content": ""
        }
    
    async def _create_embeddings(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Create embeddings."""
        embeddings = self.model_server.get_embeddings(request.input)
        
        data = []
        for i, embedding in enumerate(embeddings):
            data.append(EmbeddingData(
                embedding=embedding.tolist(),
                index=i
            ))
        
        # Calculate usage
        total_tokens = sum(len(self.model_server.tokenize(text)[0]) for text in request.input)
        
        self.request_count += 1
        
        return EmbeddingResponse(
            data=data,
            usage=Usage(
                prompt_tokens=total_tokens,
                completion_tokens=0,
                total_tokens=total_tokens
            )
        )
    
    def _messages_to_prompt(self, messages: List[ChatMessage]) -> str:
        """Convert chat messages to a single prompt."""
        prompt_parts = []
        
        for message in messages:
            if message.role == "system":
                prompt_parts.append(f"System: {message.content}")
            elif message.role == "user":
                prompt_parts.append(f"Human: {message.content}")
            elif message.role == "assistant":
                prompt_parts.append(f"Assistant: {message.content}")
        
        prompt_parts.append("Assistant:")
        return "\n".join(prompt_parts)
    
    async def _log_request(self, endpoint: str, request_data: Dict):
        """Log API request."""
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "endpoint": endpoint,
            "request_data": request_data
        }
        
        # Log to file or database
        logger.info(f"API Request - {endpoint}: {json.dumps(log_entry)}")
    
    def run(self):
        """Run the API server."""
        uvicorn.run(
            self.app,
            host=self.config.host,
            port=self.config.port,
            workers=self.config.workers,
            log_level="info"
        )

# CLI interface
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Neural Language Model API Server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model_path", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--model_size", type=str, default="small")
    parser.add_argument("--api_key", type=str, help="API key for authentication")
    parser.add_argument("--redis_url", type=str, default="redis://localhost:6379")
    
    args = parser.parse_args()
    
    # Create configurations
    api_config = APIConfig(
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        require_auth=bool(args.api_key),
        redis_url=args.redis_url
    )
    
    inference_config = InferenceConfig(
        model_path=args.model_path,
        model_size=args.model_size
    )
    
    # Create and run server
    server = APIServer(api_config, inference_config)
    
    logger.info(f"Starting API server on {args.host}:{args.port}")
    logger.info(f"Model: {args.model_size}")
    logger.info(f"Authentication: {'Enabled' if args.api_key else 'Disabled'}")
    
    server.run()
