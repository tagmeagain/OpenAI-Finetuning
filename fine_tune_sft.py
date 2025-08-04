#!/usr/bin/env python3
"""
OpenAI SFT Fine-tuning Script for Multi-Conversation Datasets

This script handles fine-tuning GPT-4 models using OpenAI's SFT (Supervised Fine-Tuning)
with multi-conversation datasets in JSONL format.
"""

import os
import json
import time
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import openai
from openai import OpenAI
from dotenv import load_dotenv
import pandas as pd
from tqdm import tqdm

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('fine_tune.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SFTFineTuner:
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the SFT Fine-tuner.
        
        Args:
            api_key: OpenAI API key. If None, will try to get from environment.
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass it directly.")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = "gpt-4o-mini"  # Base model for fine-tuning
        
    def validate_conversation_format(self, conversation: List[Dict[str, str]]) -> bool:
        """
        Validate that a conversation follows the required format.
        
        Args:
            conversation: List of message dictionaries
            
        Returns:
            bool: True if valid, False otherwise
        """
        if not isinstance(conversation, list) or len(conversation) == 0:
            return False
            
        for message in conversation:
            if not isinstance(message, dict):
                return False
            if 'role' not in message or 'content' not in message:
                return False
            if message['role'] not in ['system', 'user', 'assistant']:
                return False
            if not isinstance(message['content'], str) or len(message['content'].strip()) == 0:
                return False
                
        return True
    
    def convert_to_sft_format(self, conversations: List[List[Dict[str, str]]]) -> List[Dict[str, Any]]:
        """
        Convert conversations to SFT training format.
        
        Args:
            conversations: List of conversation lists
            
        Returns:
            List of training examples in SFT format
        """
        training_data = []
        
        for conversation in conversations:
            if not self.validate_conversation_format(conversation):
                logger.warning(f"Skipping invalid conversation: {conversation}")
                continue
                
            # For SFT, we need to create training examples from the conversation
            # Each assistant message becomes a training example
            for i, message in enumerate(conversation):
                if message['role'] == 'assistant':
                    # Get the context (all messages up to this assistant message)
                    context = conversation[:i]
                    
                    # Create the training example
                    training_example = {
                        "messages": context + [message]
                    }
                    training_data.append(training_example)
            
            # Also create training examples for user responses if they exist
            # This helps the model learn to continue conversations
            for i, message in enumerate(conversation):
                if message['role'] == 'user' and i > 0:
                    # Get the context (all messages up to this user message)
                    context = conversation[:i]
                    
                    # Create a training example where the model should respond to the user
                    # We'll create a placeholder assistant response for the next turn
                    if i + 1 < len(conversation) and conversation[i + 1]['role'] == 'assistant':
                        # If there's an assistant response after this user message, use it
                        next_assistant = conversation[i + 1]
                        training_example = {
                            "messages": context + [message, next_assistant]
                        }
                        training_data.append(training_example)
        
        return training_data
    
    def prepare_training_file(self, input_file: str, output_file: str) -> str:
        """
        Prepare the training file in JSONL format for OpenAI fine-tuning.
        
        Args:
            input_file: Path to input JSONL file with conversations
            output_file: Path to output JSONL file for training
            
        Returns:
            str: Path to the prepared training file
        """
        logger.info(f"Preparing training file from {input_file}")
        
        conversations = []
        
        # Read the input file
        with open(input_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    if 'conversation' in data:
                        conversations.append(data['conversation'])
                    elif isinstance(data, list):
                        conversations.append(data)
                    else:
                        logger.warning(f"Line {line_num}: Unexpected format, skipping")
                except json.JSONDecodeError as e:
                    logger.error(f"Line {line_num}: JSON decode error - {e}")
                    continue
        
        logger.info(f"Loaded {len(conversations)} conversations")
        
        # Convert to SFT format
        training_data = self.convert_to_sft_format(conversations)
        logger.info(f"Created {len(training_data)} training examples")
        
        # Write to output file
        with open(output_file, 'w', encoding='utf-8') as f:
            for example in training_data:
                f.write(json.dumps(example) + '\n')
        
        logger.info(f"Training file prepared: {output_file}")
        return output_file
    
    def upload_training_file(self, file_path: str) -> str:
        """
        Upload the training file to OpenAI.
        
        Args:
            file_path: Path to the training file
            
        Returns:
            str: File ID from OpenAI
        """
        logger.info(f"Uploading training file: {file_path}")
        
        try:
            with open(file_path, 'rb') as f:
                response = self.client.files.create(
                    file=f,
                    purpose='fine-tune'
                )
            
            file_id = response.id
            logger.info(f"File uploaded successfully. File ID: {file_id}")
            return file_id
            
        except Exception as e:
            logger.error(f"Error uploading file: {e}")
            raise
    
    def create_fine_tune_job(self, training_file_id: str, model: str = None, 
                           suffix: str = None, hyperparameters: Dict = None) -> str:
        """
        Create a fine-tuning job.
        
        Args:
            training_file_id: ID of the uploaded training file
            model: Base model to fine-tune (default: gpt-4o-mini)
            suffix: Suffix for the fine-tuned model name
            hyperparameters: Fine-tuning hyperparameters
            
        Returns:
            str: Fine-tuning job ID
        """
        model = model or self.model
        suffix = suffix or f"sft-{int(time.time())}"
        
        # Prepare the request parameters according to OpenAI API
        request_params = {
            "model": model,
            "training_file": training_file_id
        }
        
        # Add optional parameters if provided
        if suffix:
            request_params["suffix"] = suffix
            
        if hyperparameters:
            request_params["hyperparameters"] = hyperparameters
            logger.info(f"Creating fine-tuning job with model: {model}")
            logger.info(f"Hyperparameters: {hyperparameters}")
        else:
            logger.info(f"Creating fine-tuning job with model: {model} (using default hyperparameters)")
        
        try:
            response = self.client.fine_tuning.jobs.create(**request_params)
            
            job_id = response.id
            logger.info(f"Fine-tuning job created successfully. Job ID: {job_id}")
            return job_id
            
        except Exception as e:
            logger.error(f"Error creating fine-tuning job: {e}")
            raise
    
    def monitor_fine_tune_job(self, job_id: str, check_interval: int = 60) -> str:
        """
        Monitor the fine-tuning job until completion.
        
        Args:
            job_id: Fine-tuning job ID
            check_interval: Seconds between status checks
            
        Returns:
            str: Final status of the job
        """
        logger.info(f"Monitoring fine-tuning job: {job_id}")
        
        while True:
            try:
                job = self.client.fine_tuning.jobs.retrieve(job_id)
                status = job.status
                
                logger.info(f"Job status: {status}")
                
                if status in ['succeeded', 'failed', 'cancelled']:
                    if status == 'succeeded':
                        logger.info(f"Fine-tuning completed successfully!")
                        logger.info(f"Fine-tuned model: {job.fine_tuned_model}")
                    elif status == 'failed':
                        logger.error(f"Fine-tuning failed: {job.error}")
                    elif status == 'cancelled':
                        logger.warning("Fine-tuning was cancelled")
                    
                    return status
                
                time.sleep(check_interval)
                
            except Exception as e:
                logger.error(f"Error checking job status: {e}")
                time.sleep(check_interval)
    
    def run_fine_tuning(self, input_file: str, model: str = None, 
                       suffix: str = None, hyperparameters: Dict = None) -> str:
        """
        Run the complete fine-tuning pipeline.
        
        Args:
            input_file: Path to input JSONL file
            model: Base model to fine-tune
            suffix: Suffix for fine-tuned model
            hyperparameters: Fine-tuning hyperparameters
            
        Returns:
            str: Fine-tuned model name
        """
        # Prepare training file
        training_file = input_file.replace('.jsonl', '_training.jsonl')
        self.prepare_training_file(input_file, training_file)
        
        # Upload training file
        file_id = self.upload_training_file(training_file)
        
        # Create fine-tuning job
        job_id = self.create_fine_tune_job(
            file_id, 
            model=model, 
            suffix=suffix, 
            hyperparameters=hyperparameters
        )
        
        # Monitor the job
        status = self.monitor_fine_tune_job(job_id)
        
        if status == 'succeeded':
            job = self.client.fine_tuning.jobs.retrieve(job_id)
            return job.fine_tuned_model
        else:
            raise RuntimeError(f"Fine-tuning failed with status: {status}")


def main():
    """Main function to run the fine-tuning process."""
    import argparse
    
    parser = argparse.ArgumentParser(description='OpenAI SFT Fine-tuning Script')
    parser.add_argument('--input-file', required=True, help='Path to input JSONL file')
    parser.add_argument('--model', default='gpt-4o-mini', help='Base model to fine-tune')
    parser.add_argument('--suffix', help='Suffix for fine-tuned model name')
    parser.add_argument('--api-key', help='OpenAI API key')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs (n_epochs)')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size (batch_size)')
    parser.add_argument('--learning-rate', type=float, default=1.0, help='Learning rate multiplier (learning_rate_multiplier)')
    
    args = parser.parse_args()
    
    # Validate hyperparameters according to OpenAI API limits
    if args.epochs < 1 or args.epochs > 10:
        print("❌ Error: n_epochs must be between 1 and 10")
        return 1
    
    if args.batch_size < 1 or args.batch_size > 256:
        print("❌ Error: batch_size must be between 1 and 256")
        return 1
    
    if args.learning_rate < 0.02 or args.learning_rate > 100:
        print("❌ Error: learning_rate_multiplier must be between 0.02 and 100")
        return 1
    
    # Initialize fine-tuner
    fine_tuner = SFTFineTuner(api_key=args.api_key)
    
    # Set hyperparameters (only if user specified custom values)
    # According to OpenAI API: n_epochs, batch_size, learning_rate_multiplier
    hyperparameters = None
    if args.epochs != 3 or args.batch_size != 1 or args.learning_rate != 1.0:
        hyperparameters = {}
        if args.epochs != 3:
            hyperparameters["n_epochs"] = args.epochs
        if args.batch_size != 1:
            hyperparameters["batch_size"] = args.batch_size
        if args.learning_rate != 1.0:
            hyperparameters["learning_rate_multiplier"] = args.learning_rate
    
    try:
        # Run fine-tuning
        fine_tuned_model = fine_tuner.run_fine_tuning(
            input_file=args.input_file,
            model=args.model,
            suffix=args.suffix,
            hyperparameters=hyperparameters
        )
        
        print(f"\n🎉 Fine-tuning completed successfully!")
        print(f"Fine-tuned model: {fine_tuned_model}")
        
    except Exception as e:
        logger.error(f"Fine-tuning failed: {e}")
        raise


if __name__ == "__main__":
    main() 