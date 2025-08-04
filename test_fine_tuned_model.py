#!/usr/bin/env python3
"""
Test Fine-tuned Model Script

This script allows you to test your fine-tuned model with custom prompts
to evaluate its performance and behavior.
"""

import os
import json
import argparse
from typing import List, Dict, Any
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class FineTunedModelTester:
    def __init__(self, api_key: str = None):
        """
        Initialize the model tester.
        
        Args:
            api_key: OpenAI API key
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass it directly.")
        
        self.client = OpenAI(api_key=self.api_key)
    
    def test_single_prompt(self, model: str, messages: List[Dict[str, str]], 
                          temperature: float = 0.7, max_tokens: int = 1000) -> str:
        """
        Test the model with a single prompt.
        
        Args:
            model: Fine-tuned model name
            messages: List of messages in OpenAI format
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            str: Model response
        """
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error: {e}"
    
    def test_conversation(self, model: str, conversation: List[Dict[str, str]], 
                         temperature: float = 0.7, max_tokens: int = 1000) -> List[Dict[str, str]]:
        """
        Test the model with a multi-turn conversation.
        
        Args:
            model: Fine-tuned model name
            conversation: List of conversation messages
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            List[Dict[str, str]]: Full conversation with model responses
        """
        full_conversation = []
        
        for i, message in enumerate(conversation):
            full_conversation.append(message)
            
            # If this is a user message, get the model's response
            if message['role'] == 'user':
                # Get all messages up to this point for context
                context = full_conversation[:i+1]
                
                response = self.test_single_prompt(
                    model=model,
                    messages=context,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                
                if not response.startswith("Error:"):
                    full_conversation.append({
                        'role': 'assistant',
                        'content': response
                    })
                else:
                    full_conversation.append({
                        'role': 'assistant',
                        'content': f"Error generating response: {response}"
                    })
        
        return full_conversation
    
    def interactive_test(self, model: str, temperature: float = 0.7, max_tokens: int = 1000):
        """
        Run an interactive test session with the model.
        
        Args:
            model: Fine-tuned model name
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
        """
        print(f"🤖 Interactive test session with model: {model}")
        print("Type 'quit' to exit, 'clear' to start a new conversation")
        print("-" * 50)
        
        conversation = []
        
        while True:
            try:
                user_input = input("\n👤 You: ").strip()
                
                if user_input.lower() == 'quit':
                    break
                elif user_input.lower() == 'clear':
                    conversation = []
                    print("🔄 Conversation cleared")
                    continue
                elif not user_input:
                    continue
                
                # Add user message to conversation
                conversation.append({
                    'role': 'user',
                    'content': user_input
                })
                
                # Get model response
                print("🤖 Assistant: ", end='', flush=True)
                response = self.test_single_prompt(
                    model=model,
                    messages=conversation,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                
                print(response)
                
                # Add assistant response to conversation
                conversation.append({
                    'role': 'assistant',
                    'content': response
                })
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
    
    def batch_test(self, model: str, test_cases: List[Dict[str, Any]], 
                   temperature: float = 0.7, max_tokens: int = 1000) -> List[Dict[str, Any]]:
        """
        Run batch tests with predefined test cases.
        
        Args:
            model: Fine-tuned model name
            test_cases: List of test cases with 'messages' and 'expected_behavior'
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            List[Dict[str, Any]]: Test results
        """
        results = []
        
        print(f"🧪 Running batch tests with {len(test_cases)} test cases...")
        print("-" * 50)
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\nTest {i}/{len(test_cases)}")
            print(f"Expected behavior: {test_case.get('expected_behavior', 'N/A')}")
            print(f"Input: {test_case['messages'][-1]['content'] if test_case['messages'] else 'N/A'}")
            
            response = self.test_single_prompt(
                model=model,
                messages=test_case['messages'],
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            result = {
                'test_case': i,
                'expected_behavior': test_case.get('expected_behavior', 'N/A'),
                'input': test_case['messages'][-1]['content'] if test_case['messages'] else 'N/A',
                'response': response,
                'success': not response.startswith("Error:")
            }
            
            results.append(result)
            
            print(f"Response: {response}")
            print(f"Status: {'✅ Success' if result['success'] else '❌ Error'}")
        
        return results

def load_test_cases(file_path: str) -> List[Dict[str, Any]]:
    """
    Load test cases from a JSON file.
    
    Args:
        file_path: Path to test cases file
        
    Returns:
        List[Dict[str, Any]]: Test cases
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading test cases: {e}")
        return []

def main():
    """Main function to run the model testing."""
    parser = argparse.ArgumentParser(description='Test fine-tuned OpenAI model')
    parser.add_argument('--model', required=True, help='Fine-tuned model name')
    parser.add_argument('--api-key', help='OpenAI API key')
    parser.add_argument('--mode', choices=['interactive', 'batch', 'single'], 
                       default='interactive', help='Testing mode')
    parser.add_argument('--prompt', help='Single prompt to test (for single mode)')
    parser.add_argument('--test-cases', help='Path to test cases JSON file (for batch mode)')
    parser.add_argument('--temperature', type=float, default=0.7, help='Sampling temperature')
    parser.add_argument('--max-tokens', type=int, default=1000, help='Maximum tokens to generate')
    parser.add_argument('--output', help='Output file for batch test results')
    
    args = parser.parse_args()
    
    try:
        tester = FineTunedModelTester(api_key=args.api_key)
        
        if args.mode == 'interactive':
            tester.interactive_test(
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens
            )
        
        elif args.mode == 'single':
            if not args.prompt:
                print("❌ Error: --prompt is required for single mode")
                return 1
            
            messages = [{'role': 'user', 'content': args.prompt}]
            response = tester.test_single_prompt(
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens
            )
            
            print(f"🤖 Response: {response}")
        
        elif args.mode == 'batch':
            if not args.test_cases:
                print("❌ Error: --test-cases is required for batch mode")
                return 1
            
            test_cases = load_test_cases(args.test_cases)
            if not test_cases:
                print("❌ Error: No test cases loaded")
                return 1
            
            results = tester.batch_test(
                model=args.model,
                test_cases=test_cases,
                temperature=args.temperature,
                max_tokens=args.max_tokens
            )
            
            # Save results if output file specified
            if args.output:
                with open(args.output, 'w', encoding='utf-8') as f:
                    json.dump(results, f, indent=2)
                print(f"\n📄 Results saved to: {args.output}")
            
            # Print summary
            successful = sum(1 for r in results if r['success'])
            print(f"\n📊 Summary: {successful}/{len(results)} tests successful")
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 