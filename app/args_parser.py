"""Command-line argument parser for Text Classifier/Summarizer application."""

import argparse

# Create argument parser
_parser = argparse.ArgumentParser(
    prog='Text Classifier/Summarizer',
    description='Email Classification and Summarization Tool using LLM models'
)

_parser.add_argument(
    '-i', '--input',
    type=str,
    required=True,
    help='Path to input JSON file containing emails'
)

_parser.add_argument(
    '-m', '--mode',
    type=str,
    required=True,
    choices=['classify', 'summarize'],
    help='Processing mode: classify or summarize'
)

_parser.add_argument(
    '-ll', '--log-level',
    type=str,
    default='INFO',
    choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
    help='Logging level (default: INFO)'
)

# Parse arguments
cmd_args, unknown_args = _parser.parse_known_args()