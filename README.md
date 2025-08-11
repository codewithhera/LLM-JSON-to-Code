# LLM-JSON2Code

A minimal Language Learning Model (LLM) that converts JSON specifications into React components with Tailwind CSS styling. This project demonstrates how to train and use a custom transformer model for code generation tasks.

## Features

- Converts JSON specifications to React/Tailwind CSS components
- Custom character-level tokenizer
- Minimal transformer architecture
- Training and inference scripts
- Data augmentation capabilities
- Checkpoints management

## Prerequisites

- Python 3.6 or higher
- PyTorch
- Required packages (specified in requirements.txt)

## Installation

1. Clone the repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Project Structure

- `train.py`: Training script for the model
- `inference.py`: Script for generating code from JSON
- `transformer.py`: Implementation of the transformer architecture
- `char_tokenizer.py`: Character-level tokenization
- `data_generator.py`: Training data generation utilities
- `utils.py`: Helper functions and utilities
- `helpers.py`: Additional helper functions
- `predict.py`: Model prediction script
- `data.jsonl`: Main training dataset
- `data_additional.jsonl`: Additional training examples
- `checkpoints/`: Directory for saved model states

## Usage

1. Training the model:

```bash
python train.py
```

2. Generating code from JSON:

```bash
python inference.py
```

3. Using the predict script:

```bash
python predict.py --input '{"type": "button", "text": "Click me"}'
```

## Data Format

Input JSON format example:

```json
{
  "type": "button",
  "props": {
    "text": "Click me",
    "variant": "primary",
    "size": "large"
  }
}
```

Output format example:

```jsx
<button className="px-4 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600">
  Click me
</button>
```

## Training

- The model uses a character-level tokenizer for processing
- Implements a minimal transformer architecture
- Supports data augmentation for better generalization
- Uses checkpointing for saving and loading model states

## Model Architecture

- Based on the transformer architecture
- Modified for code generation tasks
- Character-level tokenization for handling code
- Supports both training and inference modes

## Notes

- The model is designed to be minimal while maintaining functionality
- Best suited for generating simple to moderately complex React components
- Can be extended for other code generation tasks
- Checkpoint management helps in experimenting with different model versions
