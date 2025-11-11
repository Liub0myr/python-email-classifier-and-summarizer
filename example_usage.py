"""Example usage of the EmailProcessor class.

This file demonstrates different ways to use the EmailProcessor for
email classification and summarization.
"""

import os
from app.email_tools import EmailProcessor

# Example emails
sample_emails = [
    {
        "id": 1,
        "subject": "Q4 Budget Review Meeting",
        "body": "Dear team, we need to schedule a meeting to review the Q4 budget. "
                "Please send your availability for next week. We'll discuss cost "
                "optimization strategies and resource allocation."
    },
    {
        "id": 2,
        "subject": "New Product Launch",
        "body": "Exciting news! We're launching our new product next month. "
                "Marketing materials need to be ready by the 15th. Please coordinate "
                "with the design team to finalize the brochures and website updates."
    }
]


def example_from_env():
    """Example: Create processor from environment variables."""
    # Set environment variables (in production, these would be set externally)
    os.environ["MODEL"] = "gemini/gemini-2.5-flash"
    os.environ["API_KEY"] = "your-api-key-here"
    
    # Create processor from environment
    processor = EmailProcessor.from_env()
    
    # Classify emails
    results = processor.process_emails(sample_emails, mode="classify")
    print("Classification results:", results)
    
    # Summarize emails
    results = processor.process_emails(sample_emails, mode="summarize")
    print("Summarization results:", results)


def example_direct_initialization():
    """Example: Create processor with direct configuration."""
    # Create processor with explicit configuration
    processor = EmailProcessor(
        model="gemini/gemini-2.5-flash",
        api_key="your-api-key-here",
        context_window=8192  # Optional: override auto-detection
    )
    
    # Process emails
    results = processor.process_emails(sample_emails, mode="classify")
    print("Results:", results)


def example_custom_model():
    """Example: Use a custom model with API base."""
    processor = EmailProcessor(
        model="ollama/gemma3n:e4b-it-q8_0",
        api_base="http://localhost:11434"
    )
    
    results = processor.process_emails(sample_emails, mode="summarize")
    print("Results:", results)


def example_async_processing():
    """Example: Use async processing for better performance."""
    import asyncio
    
    async def process_async():
        processor = EmailProcessor.from_env()
        
        # Process classify and summarize in parallel

        results = await asyncio.gather(
            processor.process_emails_async(sample_emails, mode="classify"),
            processor.process_emails_async(sample_emails, mode="summarize")
        )
        
        return results
    
    # Run async processing
    results = asyncio.run(process_async())
    print("Async results:", results)


if __name__ == "__main__":
    # Run examples (comment out API-dependent examples if no API key)
    print("Example 1: From environment variables")
    # example_from_env()
    
    print("\nExample 2: Direct initialization")
    # example_direct_initialization()
    
    print("\nExample 3: Custom model")
    # example_custom_model()
    
    print("\nExample 4: Async processing")
    # example_async_processing()
    
    print("\nUncomment the examples above to test with your API configuration")
