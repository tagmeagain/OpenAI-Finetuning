#!/usr/bin/env python3
"""
Dataset Analysis Script

This script analyzes your dataset to understand the conversation patterns
and help you verify that your data is structured correctly for fine-tuning.
"""

import json
import argparse
from typing import List, Dict, Any
from collections import Counter, defaultdict

def analyze_conversation_pattern(conversation: List[Dict[str, str]]) -> Dict[str, Any]:
    """
    Analyze the pattern of a single conversation.
    
    Args:
        conversation: List of messages in the conversation
        
    Returns:
        Dict with analysis results
    """
    pattern = []
    roles = []
    
    for message in conversation:
        role = message['role']
        roles.append(role)
        pattern.append(role)
    
    return {
        'pattern': ' -> '.join(pattern),
        'roles': roles,
        'length': len(conversation),
        'has_system': 'system' in roles,
        'has_user': 'user' in roles,
        'has_assistant': 'assistant' in roles,
        'first_role': roles[0] if roles else None,
        'last_role': roles[-1] if roles else None
    }

def analyze_dataset(file_path: str) -> Dict[str, Any]:
    """
    Analyze the entire dataset.
    
    Args:
        file_path: Path to the JSONL file
        
    Returns:
        Dict with comprehensive analysis
    """
    conversations = []
    patterns = []
    role_counts = Counter()
    conversation_lengths = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    
                    # Extract conversation
                    conversation = None
                    if 'conversation' in data:
                        conversation = data['conversation']
                    elif isinstance(data, list):
                        conversation = data
                    else:
                        print(f"⚠️  Line {line_num}: Skipping invalid format")
                        continue
                    
                    conversations.append(conversation)
                    
                    # Analyze pattern
                    analysis = analyze_conversation_pattern(conversation)
                    patterns.append(analysis['pattern'])
                    
                    # Count roles
                    for role in analysis['roles']:
                        role_counts[role] += 1
                    
                    conversation_lengths.append(analysis['length'])
                    
                except json.JSONDecodeError as e:
                    print(f"❌ Line {line_num}: JSON decode error - {e}")
                    continue
    
    except FileNotFoundError:
        print(f"❌ File not found: {file_path}")
        return {}
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return {}
    
    # Analyze patterns
    pattern_counts = Counter(patterns)
    
    # Calculate statistics
    total_conversations = len(conversations)
    avg_length = sum(conversation_lengths) / len(conversation_lengths) if conversation_lengths else 0
    
    return {
        'total_conversations': total_conversations,
        'total_messages': sum(conversation_lengths),
        'avg_conversation_length': round(avg_length, 2),
        'min_length': min(conversation_lengths) if conversation_lengths else 0,
        'max_length': max(conversation_lengths) if conversation_lengths else 0,
        'role_distribution': dict(role_counts),
        'pattern_distribution': dict(pattern_counts.most_common(10)),
        'conversations': conversations
    }

def print_analysis(analysis: Dict[str, Any]):
    """
    Print the analysis results in a formatted way.
    
    Args:
        analysis: Analysis results dictionary
    """
    if not analysis:
        return
    
    print("📊 Dataset Analysis Results")
    print("=" * 50)
    
    print(f"📈 Basic Statistics:")
    print(f"   Total conversations: {analysis['total_conversations']}")
    print(f"   Total messages: {analysis['total_messages']}")
    print(f"   Average conversation length: {analysis['avg_conversation_length']} messages")
    print(f"   Min length: {analysis['min_length']} messages")
    print(f"   Max length: {analysis['max_length']} messages")
    
    print(f"\n👥 Role Distribution:")
    for role, count in analysis['role_distribution'].items():
        percentage = (count / analysis['total_messages']) * 100
        print(f"   {role.capitalize()}: {count} messages ({percentage:.1f}%)")
    
    print(f"\n🔄 Conversation Patterns (Top 10):")
    for pattern, count in analysis['pattern_distribution'].items():
        percentage = (count / analysis['total_conversations']) * 100
        print(f"   {pattern}: {count} conversations ({percentage:.1f}%)")
    
    # Analyze specific patterns
    print(f"\n🔍 Pattern Analysis:")
    
    # Check for assistant-first conversations
    assistant_first = sum(1 for pattern in analysis['pattern_distribution'].keys() 
                         if pattern.startswith('assistant'))
    if assistant_first > 0:
        print(f"   ✅ {assistant_first} conversation patterns start with assistant")
    
    # Check for system-first conversations
    system_first = sum(1 for pattern in analysis['pattern_distribution'].keys() 
                      if pattern.startswith('system'))
    if system_first > 0:
        print(f"   ✅ {system_first} conversation patterns start with system")
    
    # Check for user-first conversations
    user_first = sum(1 for pattern in analysis['pattern_distribution'].keys() 
                    if pattern.startswith('user'))
    if user_first > 0:
        print(f"   ✅ {user_first} conversation patterns start with user")
    
    # Recommendations
    print(f"\n💡 Recommendations:")
    
    if analysis['total_conversations'] < 100:
        print(f"   ⚠️  Consider adding more conversations (recommended: 100+ for better results)")
    
    if analysis['avg_conversation_length'] < 3:
        print(f"   ⚠️  Conversations are quite short. Consider adding more turns for better training.")
    
    if 'assistant' in analysis['role_distribution'] and 'user' in analysis['role_distribution']:
        assistant_count = analysis['role_distribution']['assistant']
        user_count = analysis['role_distribution']['user']
        ratio = assistant_count / user_count if user_count > 0 else 0
        
        if ratio > 1.5:
            print(f"   ⚠️  Many more assistant messages than user messages (ratio: {ratio:.2f})")
        elif ratio < 0.5:
            print(f"   ⚠️  Many more user messages than assistant messages (ratio: {ratio:.2f})")
        else:
            print(f"   ✅ Good balance between assistant and user messages (ratio: {ratio:.2f})")

def main():
    """Main function to run the analysis."""
    parser = argparse.ArgumentParser(description='Analyze JSONL dataset for fine-tuning')
    parser.add_argument('file', help='Path to JSONL file to analyze')
    parser.add_argument('--sample', type=int, help='Show sample conversations (number to show)')
    
    args = parser.parse_args()
    
    print(f"🔍 Analyzing dataset: {args.file}")
    print("-" * 50)
    
    analysis = analyze_dataset(args.file)
    
    if not analysis:
        print("❌ Analysis failed. Please check your file.")
        return 1
    
    print_analysis(analysis)
    
    # Show sample conversations if requested
    if args.sample and args.sample > 0:
        print(f"\n📝 Sample Conversations (showing {min(args.sample, len(analysis['conversations']))}):")
        print("-" * 50)
        
        for i, conversation in enumerate(analysis['conversations'][:args.sample], 1):
            print(f"\nConversation {i}:")
            for j, message in enumerate(conversation):
                role = message['role']
                content = message['content'][:100] + "..." if len(message['content']) > 100 else message['content']
                print(f"  {j+1}. [{role.upper()}]: {content}")
    
    return 0

if __name__ == "__main__":
    exit(main()) 