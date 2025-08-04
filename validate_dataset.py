#!/usr/bin/env python3
"""
Dataset Validation Script for OpenAI SFT Fine-tuning

This script validates that your JSONL dataset is properly formatted
for OpenAI's SFT fine-tuning process.
"""

import json
import argparse
from typing import List, Dict, Any
from pathlib import Path

def validate_message(message: Dict[str, Any]) -> tuple[bool, str]:
    """
    Validate a single message in the conversation.
    
    Args:
        message: Message dictionary
        
    Returns:
        tuple: (is_valid, error_message)
    """
    if not isinstance(message, dict):
        return False, "Message must be a dictionary"
    
    if 'role' not in message:
        return False, "Message missing 'role' field"
    
    if 'content' not in message:
        return False, "Message missing 'content' field"
    
    if message['role'] not in ['system', 'user', 'assistant']:
        return False, f"Invalid role: {message['role']}. Must be 'system', 'user', or 'assistant'"
    
    if not isinstance(message['content'], str):
        return False, "Content must be a string"
    
    if len(message['content'].strip()) == 0:
        return False, "Content cannot be empty"
    
    return True, ""

def validate_conversation(conversation: List[Dict[str, Any]]) -> tuple[bool, str]:
    """
    Validate a conversation.
    
    Args:
        conversation: List of message dictionaries
        
    Returns:
        tuple: (is_valid, error_message)
    """
    if not isinstance(conversation, list):
        return False, "Conversation must be a list"
    
    if len(conversation) == 0:
        return False, "Conversation cannot be empty"
    
    # Check for at least one assistant message
    has_assistant = False
    has_user = False
    
    for i, message in enumerate(conversation):
        is_valid, error = validate_message(message)
        if not is_valid:
            return False, f"Message {i}: {error}"
        
        if message['role'] == 'assistant':
            has_assistant = True
        elif message['role'] == 'user':
            has_user = True
    
    if not has_assistant:
        return False, "Conversation must contain at least one assistant message"
    
    # Optional: Check for user messages (recommended for better training)
    if not has_user:
        print("⚠️  Warning: Conversation contains no user messages. This may limit training effectiveness.")
    
    return True, ""

def validate_jsonl_file(file_path: str) -> tuple[bool, List[str], Dict[str, Any]]:
    """
    Validate a JSONL file for SFT fine-tuning.
    
    Args:
        file_path: Path to the JSONL file
        
    Returns:
        tuple: (is_valid, errors, stats)
    """
    errors = []
    stats = {
        'total_lines': 0,
        'valid_conversations': 0,
        'invalid_conversations': 0,
        'total_messages': 0,
        'system_messages': 0,
        'user_messages': 0,
        'assistant_messages': 0
    }
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                stats['total_lines'] += 1
                
                try:
                    data = json.loads(line.strip())
                except json.JSONDecodeError as e:
                    errors.append(f"Line {line_num}: JSON decode error - {e}")
                    stats['invalid_conversations'] += 1
                    continue
                
                # Extract conversation
                conversation = None
                if 'conversation' in data:
                    conversation = data['conversation']
                elif isinstance(data, list):
                    conversation = data
                else:
                    errors.append(f"Line {line_num}: Invalid format. Must contain 'conversation' field or be a list")
                    stats['invalid_conversations'] += 1
                    continue
                
                # Validate conversation
                is_valid, error = validate_conversation(conversation)
                if is_valid:
                    stats['valid_conversations'] += 1
                    stats['total_messages'] += len(conversation)
                    
                    # Count message types
                    for message in conversation:
                        if message['role'] == 'system':
                            stats['system_messages'] += 1
                        elif message['role'] == 'user':
                            stats['user_messages'] += 1
                        elif message['role'] == 'assistant':
                            stats['assistant_messages'] += 1
                else:
                    errors.append(f"Line {line_num}: {error}")
                    stats['invalid_conversations'] += 1
    
    except FileNotFoundError:
        return False, [f"File not found: {file_path}"], stats
    except Exception as e:
        return False, [f"Error reading file: {e}"], stats
    
    is_valid = len(errors) == 0
    return is_valid, errors, stats

def main():
    """Main function to run the validation."""
    parser = argparse.ArgumentParser(description='Validate JSONL dataset for OpenAI SFT fine-tuning')
    parser.add_argument('file', help='Path to JSONL file to validate')
    parser.add_argument('--verbose', '-v', action='store_true', help='Show detailed error messages')
    
    args = parser.parse_args()
    
    print(f"Validating dataset: {args.file}")
    print("-" * 50)
    
    is_valid, errors, stats = validate_jsonl_file(args.file)
    
    # Print statistics
    print(f"📊 Dataset Statistics:")
    print(f"   Total lines: {stats['total_lines']}")
    print(f"   Valid conversations: {stats['valid_conversations']}")
    print(f"   Invalid conversations: {stats['invalid_conversations']}")
    print(f"   Total messages: {stats['total_messages']}")
    print(f"   System messages: {stats['system_messages']}")
    print(f"   User messages: {stats['user_messages']}")
    print(f"   Assistant messages: {stats['assistant_messages']}")
    print()
    
    # Print validation result
    if is_valid:
        print("✅ Dataset is valid for OpenAI SFT fine-tuning!")
        print(f"   You can proceed with fine-tuning using {stats['valid_conversations']} conversations.")
    else:
        print("❌ Dataset has validation errors:")
        print()
        if args.verbose:
            for error in errors:
                print(f"   • {error}")
        else:
            print(f"   Found {len(errors)} errors. Use --verbose to see details.")
            print("   Please fix the errors before proceeding with fine-tuning.")
    
    print()
    return 0 if is_valid else 1

if __name__ == "__main__":
    exit(main()) 