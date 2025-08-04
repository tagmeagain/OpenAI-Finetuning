# OpenAI SFT Fine-tuning Scripts

This repository contains a complete set of scripts for fine-tuning OpenAI models using Supervised Fine-Tuning (SFT) with multi-conversation datasets.

## 🚀 Features

- **Multi-conversation dataset support**: Handle complex conversation flows with multiple turns
- **Automatic data validation**: Validate your dataset format before fine-tuning
- **Complete fine-tuning pipeline**: From data preparation to model deployment
- **Interactive model testing**: Test your fine-tuned model with various prompts
- **Batch testing capabilities**: Run automated tests on your model
- **Comprehensive logging**: Track the entire fine-tuning process

## 📁 File Structure

```
.
├── fine_tune_sft.py          # Main fine-tuning script
├── validate_dataset.py       # Dataset validation script
├── test_fine_tuned_model.py  # Model testing script
├── sample_dataset.jsonl      # Sample dataset in JSONL format
├── sample_test_cases.json    # Sample test cases for model evaluation
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## 🛠️ Installation

1. **Clone or download the scripts** to your local machine

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up your OpenAI API key**:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```
   
   Or create a `.env` file:
   ```
   OPENAI_API_KEY=your-api-key-here
   ```

## 📊 Dataset Format

Your dataset should be in JSONL (JSON Lines) format. Each line should contain a conversation with the following structure:

### Format 1: With conversation wrapper
```json
{"conversation": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hi there! How can I help you today?"}]}
```

### Format 2: Direct conversation list
```json
[{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hi there! How can I help you today?"}]
```

### Format 3: Assistant-First Conversations (Your Format)
For datasets where the assistant asks the first question:
```json
{"conversation": [{"role": "system", "content": "You are a customer service agent."}, {"role": "assistant", "content": "Hello! How can I help you today?"}, {"role": "user", "content": "I need help with my order."}]}
```

**Pattern**: `system → assistant → user`

### Message Roles
- **`system`**: Instructions or context for the assistant
- **`user`**: User messages/questions
- **`assistant`**: Assistant responses (these are what the model learns from)

## 🔧 Usage

### 1. Analyze Your Dataset (Recommended)

First, analyze your dataset to understand its structure:

```bash
python analyze_dataset.py your_dataset.jsonl
```

For detailed analysis with sample conversations:
```bash
python analyze_dataset.py your_dataset.jsonl --sample 3
```

### 2. Validate Your Dataset

Before fine-tuning, validate your dataset format:

```bash
python validate_dataset.py your_dataset.jsonl
```

For detailed error messages:
```bash
python validate_dataset.py your_dataset.jsonl --verbose
```

### 2. Run Fine-tuning

Basic fine-tuning with default settings:
```bash
python fine_tune_sft.py --input-file your_dataset.jsonl
```

Custom fine-tuning parameters:
```bash
python fine_tune_sft.py \
  --input-file your_dataset.jsonl \
  --model gpt-4o-mini \
  --suffix my-custom-model \
  --epochs 5 \
  --batch-size 1 \
  --learning-rate 1.0
```

**Note**: If you don't specify custom hyperparameters, OpenAI will use their default values. Only specify hyperparameters if you need to override the defaults.

### 3. Test Your Fine-tuned Model

#### Interactive Testing
```bash
python test_fine_tuned_model.py --model ft:gpt-4o-mini:your-org:your-model-name:1234567890
```

#### Single Prompt Testing
```bash
python test_fine_tuned_model.py \
  --model ft:gpt-4o-mini:your-org:your-model-name:1234567890 \
  --mode single \
  --prompt "What is machine learning?"
```

#### Batch Testing
```bash
python test_fine_tuned_model.py \
  --model ft:gpt-4o-mini:your-org:your-model-name:1234567890 \
  --mode batch \
  --test-cases sample_test_cases.json \
  --output test_results.json
```

## 📋 Command Line Options

### Fine-tuning Script (`fine_tune_sft.py`)

| Option | Description | Default |
|--------|-------------|---------|
| `--input-file` | Path to input JSONL file | Required |
| `--model` | Base model to fine-tune | `gpt-4o-mini` |
| `--suffix` | Suffix for fine-tuned model name | Auto-generated |
| `--api-key` | OpenAI API key | From environment |
| `--epochs` | Number of training epochs | `3` |
| `--batch-size` | Batch size for training | `1` |
| `--learning-rate` | Learning rate multiplier | `1.0` |

### Validation Script (`validate_dataset.py`)

| Option | Description |
|--------|-------------|
| `file` | Path to JSONL file to validate |
| `--verbose` | Show detailed error messages |

### Testing Script (`test_fine_tuned_model.py`)

| Option | Description | Default |
|--------|-------------|---------|
| `--model` | Fine-tuned model name | Required |
| `--mode` | Testing mode (`interactive`, `batch`, `single`) | `interactive` |
| `--prompt` | Single prompt to test (for single mode) | None |
| `--test-cases` | Path to test cases JSON file (for batch mode) | None |
| `--temperature` | Sampling temperature | `0.7` |
| `--max-tokens` | Maximum tokens to generate | `1000` |
| `--output` | Output file for batch test results | None |

## 🔍 Example Workflow

1. **Prepare your dataset** in JSONL format (see `sample_dataset.jsonl` for examples)

2. **Validate the dataset**:
   ```bash
   python validate_dataset.py your_dataset.jsonl
   ```

3. **Run fine-tuning**:
   ```bash
   python fine_tune_sft.py --input-file your_dataset.jsonl --suffix my-specialized-assistant
   ```

4. **Wait for completion** (this can take several hours depending on dataset size)

5. **Test your model**:
   ```bash
   python test_fine_tuned_model.py --model ft:gpt-4o-mini:your-org:my-specialized-assistant:1234567890
   ```

## 📝 Important Notes

### Model Availability
- Currently supports `gpt-4o-mini` for fine-tuning
- Fine-tuned models are only available for a limited time (usually 30 days)
- You'll need sufficient OpenAI credits for fine-tuning

### Hyperparameters
- OpenAI provides default hyperparameters that work well for most use cases
- Custom hyperparameters are optional and should only be used if you have specific requirements
- Available hyperparameters:
  - `n_epochs`: Number of epochs (1-10, default: 3)
  - `batch_size`: Batch size (1-256, default: 1)
  - `learning_rate_multiplier`: Learning rate multiplier (0.02-100, default: 1.0)
- The script validates these limits before submitting the fine-tuning job

### Dataset Requirements
- Each conversation must contain at least one assistant message
- Messages must have valid roles (`system`, `user`, `assistant`)
- Content cannot be empty
- File must be properly formatted JSONL

### Cost Considerations
- Fine-tuning costs depend on dataset size and model
- Monitor your OpenAI usage dashboard during training
- Consider starting with a small dataset for testing

## 🐛 Troubleshooting

### Common Issues

1. **"Invalid API key" error**
   - Ensure your OpenAI API key is set correctly
   - Check that you have sufficient credits

2. **"Dataset validation failed"**
   - Use the validation script to identify specific issues
   - Check message format and roles

3. **"Fine-tuning job failed"**
   - Check the logs in `fine_tune.log`
   - Ensure your dataset is large enough (recommended: 100+ conversations)
   - Verify all conversations have assistant messages

4. **"Model not found" error when testing**
   - Ensure the fine-tuning job completed successfully
   - Use the exact model name from the fine-tuning output
   - Check if the model is still available (they expire after 30 days)

### Getting Help

- Check the `fine_tune.log` file for detailed error messages
- Use the `--verbose` flag with validation script for detailed feedback
- Ensure your dataset follows the required format

## 📄 License

This project is provided as-is for educational and development purposes. Please ensure you comply with OpenAI's terms of service when using these scripts.

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve these scripts! 