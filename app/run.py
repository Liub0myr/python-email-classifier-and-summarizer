"""Main entry point for the email classifier/summarizer processing application.

This module handles command-line execution, JSON loading, and email processing
orchestration.
"""

import json
import logging
import os
import sys
from typing import Dict, List

import app.email_tools as email_tools

# Configure logger
logger = logging.getLogger(__name__)

# Exit codes
EXIT_INVALID_MODE = 1
EXIT_JSON_ERROR = 100
EXIT_FILE_NOT_FOUND = 101
EXIT_JSON_INVALID = 102
EXIT_PERMISSION_DENIED = 103


def setup_logging(log_level_name: str) -> None:
    """Configure logging for the application.
    
    Args:
        log_level_name: Logging level name (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    log_levels = {
        'DEBUG': logging.DEBUG,
        'INFO': logging.INFO,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
        'CRITICAL': logging.CRITICAL
    }
    
    # Normalize and validate log level
    log_level_name = (log_level_name or 'INFO').upper()
    log_level = log_levels.get(log_level_name, logging.INFO)
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    if log_level_name not in log_levels:
        logger.warning(
            "Invalid log level '%s' provided, defaulting to INFO",
            log_level_name
        )
    
    logger.debug("Logging configured to level: %s", log_level_name)


def load_emails_from_json(file_path: str) -> List[Dict]:
    """Load email data from JSON file.
    
    Args:
        file_path: Path to JSON file containing emails
        
    Returns:
        List of email dictionaries
        
    Raises:
        SystemExit: On file errors with appropriate exit codes
    """
    logger.debug("Loading emails from: %s", file_path)
    
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        
        if not isinstance(data, list):
            logger.critical("JSON file must contain a list of emails")
            sys.exit(EXIT_JSON_INVALID)
        
        logger.info("Loaded %d emails from %s", len(data), file_path)
        return data
        
    except FileNotFoundError:
        logger.critical("JSON file not found: %s", file_path)
        sys.exit(EXIT_FILE_NOT_FOUND)
        
    except json.JSONDecodeError as e:
        logger.critical("Invalid JSON format in %s: %s", file_path, str(e))
        sys.exit(EXIT_JSON_INVALID)
        
    except PermissionError:
        logger.critical("Permission denied reading file: %s", file_path)
        sys.exit(EXIT_PERMISSION_DENIED)
        
    except Exception as e:
        logger.critical(
            "Unexpected error loading %s: %s",
            file_path, str(e),
            exc_info=True
        )
        sys.exit(EXIT_JSON_ERROR)


def process_emails(emails: List[Dict], mode: str) -> List[Dict]:
    """Process emails using specified mode.
    
    Args:
        emails: List of email dictionaries
        mode: Processing mode ('classify' or 'summarize')
        
    Returns:
        List of processing results
        
    Raises:
        SystemExit: On processing errors
    """
    logger.info("Processing %d emails in '%s' mode", len(emails), mode)
    
    try:
        # Create processor from environment variables
        processor = email_tools.EmailProcessor.from_env()
        logger.debug("Using model: %s", processor.model)
        
        result = processor.process_emails(emails, mode)
        logger.info("Successfully processed %d emails", len(result))
        return result
        
    except ValueError as e:
        logger.critical("Configuration error: %s", str(e))
        sys.exit(EXIT_INVALID_MODE)
        
    except Exception as e:
        logger.critical(
            "Error processing emails in mode '%s': %s",
            mode, str(e),
            exc_info=True
        )
        sys.exit(EXIT_INVALID_MODE)


def main() -> None:
    """Main application entry point."""
    from app.args_parser import cmd_args, unknown_args
    setup_logging(cmd_args.log_level)
    if unknown_args:
        logger.warning("Unknown command-line arguments: %s", unknown_args)
    emails = load_emails_from_json(cmd_args.input)
    result = process_emails(emails, cmd_args.mode)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()