# Email classification and summarization tool

A Python-based email processing tool that uses LLM models to classify and summarize emails.

## Features

- Email classification into predefined categories
- Email summarization with action items
- Support for multiple LLM providers (OpenAI, Azure, Gemini, Ollama)
- Handles large emails by chunking
- Class-based API for easy integration
- Asynchronous processing support

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Command Line

```bash
# Set environment variables
export MODEL="azure/gpt-5-nano"
export API_KEY="your-api-key"
export API_BASE="https://liub0-mhtxt9h0-eastus2.cognitiveservices.azure.com/openai/deployments/gpt-5-nano/chat/completions?api-version=2025-01-01-preview"

# Classify emails
python -m app.run --input sample/emails.json --mode classify --log-level INFO

# Summarize emails
python -m app.run --input sample/emails.json --mode summarize --log-level DEBUG
```

### Python API

```python
from app.email_tools import EmailProcessor

# Create processor from environment variables
processor = EmailProcessor.from_env()

# Or create with explicit configuration
processor = EmailProcessor(
    model="azure/gpt-5-nano",
    api_key="your-api-key",
    api_base="https://liub0-mhtxt9h0-eastus2.cognitiveservices.azure.com/openai/deployments/gpt-5-nano/chat/completions?api-version=2025-01-01-preview"
)

# Process emails
emails = [
    {"id": 1, "subject": "Meeting", "body": "Let's meet tomorrow at 2pm"},
    {"id": 2, "subject": "Report", "body": "Please review the attached report"}
]

# Classify
results = processor.process_emails(emails, mode="classify")

# Summarize
results = processor.process_emails(emails, mode="summarize")

# Async processing
import asyncio
results = asyncio.run(processor.process_emails_async(emails, mode="classify"))
```

## Environment Variables

- `MODEL`: LLM model name (required)
  - Examples: `azure/gpt-5-nano`, `gemini/gemini-2.5-flash`, `ollama/gemma3n:e4b-it-q8_0`
- `API_KEY`: API key for authentication (optional, depends on provider)
- `API_BASE`: API base URL for custom models (optional, depends on provider)
- `MODEL_CONTEXT_WINDOW`: Override context window size (optional, required only for custom models not [listed in LiteLLM](https://models.litellm.ai/))

## Configuration

### Topics for Classification

Edit `topics.json` to customize classification categories:

```json
[
  "Meeting Request",
  "Action Required",
  "Information",
  "Urgent",
  "Follow-up"
]
```

## Email Format

Input JSON should be an array of email objects:

```json
[
  {
    "id": 1,
    "subject": "Email subject",
    "body": "Email body content"
  }
]
```

## Output Format

### Classification

```json
[
  {
    "id": 1,
    "categories": ["Meeting Request", "Action Required"]
  }
]
```

### Summarization

```json
[
  {
    "id": 1,
    "summary": "Meeting scheduled for tomorrow at 2pm. Action: Confirm attendance."
  }
]
```

## Architecture

- **`EmailProcessor`**: Main class for processing emails
  - Encapsulates configuration (model, API credentials)
  - Supports both sync and async processing
  - Handles large emails via automatic chunking
  
- **`ProcessingMode`**: Enum for processing modes
  - `SUMMARIZE`: Generate email summaries
  - `CLASSIFY`: Assign categories to emails
  
- **`PromptBuilder`**: Manages LLM prompts for different modes

## Error Handling

The processor returns error information in the result:

```json
{
  "id": 1,
  "error": "empty_input"
}
```

Common errors:
- `invalid_email_type`: Email is not a dictionary
- `missing_id`: Email missing required 'id' field
- `empty_input`: Email body is empty or too short

## Advanced Usage

See `example_usage.py` for more examples including:
- Custom model configuration
- Async batch processing
- Error handling patterns
