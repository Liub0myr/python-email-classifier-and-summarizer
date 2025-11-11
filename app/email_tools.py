"""Email processing tools for classification and summarization using LLM models.

This module provides functionality to process emails using various LLM providers,
handling both standard and large emails that exceed context window limits.
"""

import asyncio
import json
import logging
import os
import re
from typing import Dict, List, Union, Optional

import litellm

# Configure logger
logger = logging.getLogger(__name__)


class ProcessingMode:
    """Email processing modes enumeration."""
    
    SUMMARIZE = 1
    CLASSIFY = 2

    @classmethod
    def get(cls, name: str) -> Optional[int]:
        """Get mode ID by name.
        
        Args:
            name: Mode name (e.g., 'summarize', 'classify')
            
        Returns:
            Mode ID or None if not found
        """
        return getattr(cls, name.upper(), None)

    @classmethod
    def keys(cls) -> List[str]:
        """Get all available mode names.
        
        Returns:
            List of mode names in lowercase
        """
        return [k.lower() for k in cls.__dict__ 
                if not k.startswith("_") and not callable(getattr(cls, k))]


modes = ProcessingMode()


def _load_topics() -> List[str]:
    """Load classification topics from topics.json file.
    
    Returns:
        List of topic strings
        
    Raises:
        ValueError: If topics.json is invalid or missing
    """
    try:
        with open("topics.json", "r", encoding="utf-8") as f:
            topics = json.load(f)
        if not isinstance(topics, list):
            raise ValueError("topics.json must contain a list of topics")
        return topics
    except Exception as e:
        logger.critical("Failed to load topics.json: %s", str(e))
        raise


CLASSIFY_TOPICS = _load_topics()


class PromptBuilder:
    """Builder for LLM prompts based on processing mode."""
    
    _PROMPTS = {
        ProcessingMode.SUMMARIZE: (
            "Summarize the following email content into two sentences: "
            "one sentence covering the main topic and conclusion, "
            "and a second sentence detailing any required next steps or action items."
        ),
        ProcessingMode.CLASSIFY: (
            "Analyze the provided email text and only assign a minimum of one "
            "and a maximum of three categories from this list:"
            f"{', '.join(CLASSIFY_TOPICS)}"
            ". Categories must be separated by a semicolon."
        ),
    }
    
    _CHUNK_PROMPTS = {
        ProcessingMode.SUMMARIZE: {
            "chunk": (
                "This is a chunk from a larger document. Extract all key facts, "
                "names, dates, figures, and mandatory action items from this text. "
                "Do NOT summarize or combine this information yet; "
                "output the extracted data as a simple, bulleted list of raw points. "
                "Be extremely concise and focus only on critical information."
            ),
            "final": (
                "You have been provided with the email subject and bulleted lists "
                "from all parts of a long message. Summarize all this extracted "
                "information into into two sentences:"
                "one sentence covering the main topic and conclusion, "
                "and a second sentence detailing any required next steps or action items."
            ),
        },
        ProcessingMode.CLASSIFY: {
            "chunk": (
                "This is a chunk from a larger document. Extract all key facts. "
                "Do NOT summarize; output as a bulleted list of raw points. "
                "Be concise and focus only on critical information."
            ),
            "final": (
                "You have been provided with the email subject and bulleted lists "
                "from all parts of a long message. Analyze and only assign a minimum "
                "of one and a maximum of three categories from this list: "
                f"{', '.join(CLASSIFY_TOPICS)}"
                ". Categories must be separated by a semicolon."
            ),
        },
    }
    
    @classmethod
    def get_system_prompt(cls, mode_id: int) -> str:
        """Get system prompt for a processing mode.
        
        Args:
            mode_id: Processing mode ID
            
        Returns:
            System prompt string
        """
        return cls._PROMPTS.get(mode_id, "")
    
    @classmethod
    def get_chunk_prompt(cls, mode_id: int, prompt_type: str) -> str:
        """Get chunk processing prompt.
        
        Args:
            mode_id: Processing mode ID
            prompt_type: Either 'chunk' or 'final'
            
        Returns:
            Chunk prompt string
        """
        return cls._CHUNK_PROMPTS.get(mode_id, {}).get(prompt_type, "")


class EmailProcessor:
    """Email processor that handles classification and summarization using LLM models.
    
    This class encapsulates all configuration and provides a clean interface for
    processing emails without needing to pass configuration parameters repeatedly.
    """
    
    def __init__(
        self,
        model: str,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        context_window: Optional[int] = None
    ):
        """Initialize the email processor.
        
        Args:
            model: LLM model identifier (e.g., 'azure/gpt-5-nano', 'ollama/gemma3n:e4b-it-q8_0')
            api_base: API base URL for custom models (optional)
            api_key: API authentication key (optional)
            context_window: Override context window size (optional, auto-detected if not provided)
            
        Raises:
            ValueError: If model is invalid or configuration is incorrect
        """
        if not isinstance(model, str):
            raise ValueError("Model name must be a string")
        
        if model not in litellm.model_list:
            if not isinstance(api_base, str):
                raise ValueError(
                    f"Model '{model}' is not supported by LiteLLM. "
                    "Please provide a valid api_base for custom models."
                )
            if context_window is None:
                raise ValueError(
                    f"Custom model '{model}' requires explicit context_window."
                )
            self._context_window = context_window
        else:
            self._context_window = context_window or _get_max_tokens(model)
        
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        
        logger.debug(
            "EmailProcessor initialized with model=%s, context_window=%d",
            self.model, self._context_window
        )
    
    @classmethod
    def from_env(cls) -> "EmailProcessor":
        """Create an EmailProcessor from environment variables.
        
        Reads configuration from:
        - MODEL: LLM model identifier (required)
        - API_BASE: API base URL (optional)
        - API_KEY: API authentication key (optional)
        - MODEL_CONTEXT_WINDOW: Context window size (optional)
        
        Returns:
            Configured EmailProcessor instance
            
        Raises:
            ValueError: If MODEL environment variable is not set
        """
        model = os.getenv("MODEL")
        if not model:
            raise ValueError("MODEL environment variable must be set")
        
        api_base = os.getenv("API_BASE")
        api_key = os.getenv("API_KEY")
        
        context_window = None
        try:
            context_window_str = os.getenv("MODEL_CONTEXT_WINDOW")
            if context_window_str:
                context_window = int(context_window_str)
        except (ValueError, TypeError):
            pass
        
        return cls(
            model=model,
            api_base=api_base,
            api_key=api_key,
            context_window=context_window
        )
    
    def process_emails(
        self,
        emails: List[Dict],
        mode: Union[str, int]
    ) -> List[Dict]:
        """Process a list of emails synchronously.
        
        Args:
            emails: List of email dictionaries with 'id', 'subject', 'body'
            mode: Processing mode name ('classify' or 'summarize') or ID
            
        Returns:
            List of processed email results
            
        Raises:
            ValueError: If invalid parameters provided
        """
        return asyncio.run(self.process_emails_async(emails, mode))
    
    async def process_emails_async(
        self,
        emails: List[Dict],
        mode: Union[str, int]
    ) -> List[Dict]:
        """Process a list of emails asynchronously.
        
        Args:
            emails: List of email dictionaries with 'id', 'subject', 'body'
            mode: Processing mode name ('classify' or 'summarize') or ID
            
        Returns:
            List of processed email results
            
        Raises:
            ValueError: If invalid parameters provided
        """
        if not isinstance(emails, list):
            raise ValueError("Emails must be provided as a list of dictionaries")
        
        # Convert mode to mode ID
        mode_id = self._validate_mode(mode)
        
        logger.debug("Starting async processing for %d emails", len(emails))
        
        tasks = [
            self._process_email(email, mode_id)
            for email in emails
        ]
        
        return await asyncio.gather(*tasks)
    
    def _validate_mode(self, mode: Union[str, int]) -> int:
        """Validate and convert mode to mode ID.
        
        Args:
            mode: Mode name or ID
            
        Returns:
            Mode ID
            
        Raises:
            ValueError: If mode is invalid
        """
        if isinstance(mode, str):
            mode_id = modes.get(mode)
            if mode_id is None:
                raise ValueError(
                    f"Invalid mode '{mode}'. Valid modes: {modes.keys()}"
                )
            return mode_id
        elif isinstance(mode, int):
            if mode not in [ProcessingMode.SUMMARIZE, ProcessingMode.CLASSIFY]:
                raise ValueError(f"Invalid mode ID '{mode}'")
            return mode
        else:
            raise ValueError("Mode must be str or int")
    
    async def _process_email(self, email: Dict, mode_id: int) -> Dict:
        """Process a single email.
        
        Args:
            email: Email dictionary with 'id', 'subject', 'body'
            mode_id: Processing mode ID
            
        Returns:
            Processing result dictionary
        """
        # Validate email structure
        if not isinstance(email, dict):
            return {"id": None, "error": "invalid_email_type"}
        
        msg_id = email.get("id")
        if msg_id is None:
            return {"id": None, "error": "missing_id"}
        
        try:
            # Clean and normalize text
            subject = _normalize_text(email.get("subject", ""))
            body = _normalize_text(email.get("body", ""))
            
            if len(body) < 2:
                return {"id": msg_id, "error": "empty_input"}
            
            if len(subject) < 2:
                logger.warning("Email %s has empty or very short subject", msg_id)
            
            # Build messages for LLM
            messages = [
                {"role": "system", "content": PromptBuilder.get_system_prompt(mode_id)},
                {"role": "user", "content": f"Subject: {subject}\nBody: {body}"}
            ]
            
            # Check token count
            token_count = _count_message_tokens(self.model, messages)
            
            if token_count > self._context_window:
                logger.debug("Email %s exceeds context window, chunking", msg_id)
                return await self._process_large_email(
                    {"id": msg_id, "subject": subject, "body": body},
                    mode_id,
                    token_count
                )
            
            # Process with LLM
            response = await litellm.acompletion(
                model=self.model,
                messages=messages,
                api_base=self.api_base,
                api_key=self.api_key
            )
            
            if response.get("error"):
                return {"id": msg_id, "error": response["error"]}
            
            # Parse response based on mode
            if mode_id == ProcessingMode.SUMMARIZE:
                return _parse_summary_response(msg_id, response)
            elif mode_id == ProcessingMode.CLASSIFY:
                return _parse_classification_response(msg_id, response)
            
        except Exception as e:
            logger.exception("Error processing email %s", msg_id)
            return {"id": msg_id, "error": str(e)}
    
    async def _process_large_email(
        self,
        email: Dict,
        mode_id: int,
        original_token_count: int
    ) -> Dict:
        """Process email that exceeds context window by chunking.
        
        Args:
            email: Email dictionary with 'id', 'subject', 'body'
            mode_id: Processing mode ID
            original_token_count: Original message token count
            
        Returns:
            Processing result dictionary
        """
        # Calculate chunk parameters
        chunk_prompt = PromptBuilder.get_chunk_prompt(mode_id, "chunk")
        chunk_messages = [{"role": "system", "content": chunk_prompt}]
        
        prompt_tokens = _count_message_tokens(self.model, chunk_messages)
        
        if prompt_tokens >= self._context_window - 64:
            raise ValueError("System prompt too long for model context window")
        
        chunks_needed = original_token_count // (self._context_window - prompt_tokens) + 1
        
        # Split body into chunks
        body_length = len(email['body'])
        chunk_size = body_length // chunks_needed
        
        # Process chunks in parallel
        tasks = []
        for i in range(chunks_needed):
            chunk_start = i * chunk_size
            chunk_end = min((i + 1) * chunk_size, body_length)
            
            tasks.append(self._process_email_chunk(
                email['body'][chunk_start:chunk_end],
                chunk_messages
            ))
        
        chunk_results = await asyncio.gather(*tasks)
        
        # Combine chunks with final prompt
        final_prompt = PromptBuilder.get_chunk_prompt(mode_id, "final")
        final_content = (
            f"Subject: {email['subject']}\n"
            "Extracted points from the email body:\n"
            f"{'\n\n'.join(chunk_results)}"
        )
        
        final_messages = [
            {"role": "system", "content": final_prompt},
            {"role": "user", "content": final_content}
        ]
        
        response = await litellm.acompletion(
            model=self.model,
            messages=final_messages,
            api_base=self.api_base,
            api_key=self.api_key
        )
        
        if response.get("error"):
            return {"id": email["id"], "error": str(response["error"])}
        
        # Parse final response
        if mode_id == ProcessingMode.SUMMARIZE:
            return _parse_summary_response(email["id"], response)
        elif mode_id == ProcessingMode.CLASSIFY:
            return _parse_classification_response(email["id"], response)
    
    async def _process_email_chunk(
        self,
        chunk_text: str,
        message_header: List[Dict]
    ) -> str:
        """Process a single email chunk.
        
        Args:
            chunk_text: Text chunk to process
            message_header: System message header
            
        Returns:
            Processed chunk text
            
        Raises:
            ValueError: If API returns error
        """
        messages = message_header + [{"role": "user", "content": chunk_text}]
        
        response = await litellm.acompletion(
            model=self.model,
            messages=messages,
            api_base=self.api_base,
            api_key=self.api_key
        )
        
        if response.get("error"):
            raise ValueError(response["error"])
        
        return response.choices[0].message.content


def _normalize_text(text: str) -> str:
    """Normalize text by stripping and removing excessive newlines.
    
    Args:
        text: Input text
        
    Returns:
        Normalized text
    """
    return re.sub(r'\n{2,}', '\n', (text or "").strip())


def _parse_summary_response(msg_id: int, response) -> Dict:
    """Parse LLM response for summarization.
    
    Args:
        msg_id: Email ID
        response: LLM API response
        
    Returns:
        Result dictionary with summary
    """
    return {
        "id": msg_id,
        "summary": _normalize_text(response.choices[0].message.content)
    }


def _parse_classification_response(msg_id: int, response) -> Dict:
    """Parse LLM response for classification.
    
    Args:
        msg_id: Email ID
        response: LLM API response
        
    Returns:
        Result dictionary with categories
    """
    categories = []
    content = response.choices[0].message.content
    
    for category in content.split(";"):
        category = category.strip()
        
        # if empty or already added, skip
        if not category or category in categories:
            continue
        
        if category not in CLASSIFY_TOPICS:
            logger.warning(
                "Email %s: Unknown category '%s' from model, skipping",
                msg_id, category
            )
            continue
        
        categories.append(category)
    
    return {"id": msg_id, "categories": categories}


def _count_message_tokens(model: str, messages: List[Dict[str, str]]) -> int:
    """Count tokens in message list.
    
    Args:
        model: LLM model identifier
        messages: List of message dictionaries
        
    Returns:
        Token count
    """
    try:
        return litellm.token_counter(model=model, messages=messages)
    except Exception as e:
        logger.warning(
            "Failed to count tokens using LiteLLM (%s), using 4 chars = 1 token",
            str(e)
        )
        total_chars = sum(
            len(msg.get("content", "")) + len(msg.get("role", ""))
            for msg in messages
        )
        return total_chars // 4


def _get_max_tokens(model: str) -> int:
    """Get maximum token count for model from environment variable `MODEL_CONTEXT_WINDOW` or LiteLLM.

    Env. var. takes precedence over LiteLLM detection.

    Args:
        model: LLM model identifier
        
    Returns:
        Maximum token count
    """
    # Try environment variable first
    try:
        env_tokens = int(os.environ.get('MODEL_CONTEXT_WINDOW', 0))
        if env_tokens > 0:
            return env_tokens
    except (ValueError, TypeError):
        pass
    
    # Try LiteLLM
    try:
        llm_tokens = litellm.get_max_tokens(model=model)
        if llm_tokens:
            return llm_tokens
    except Exception:
        pass
    
    # Default fallback
    logger.warning(
        "Unable to determine context window from env or LiteLLM, defaulting to 4096"
    )
    return 4096