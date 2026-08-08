# Multi-Agent Consensus-Based Image Generation and Validation System

A multi-agent framework that generates images from a text prompt, evaluates their quality using CLIP-based scoring and consensus validation, and iteratively improves failed outputs through vision-based feedback and selective regeneration.

## Features

* Multiple independent image generation agents
* CLIP-based prompt-image alignment scoring
* Consensus validation using image embeddings
* Weighted final score aggregation
* Vision-based feedback generation
* Selective regeneration of failed agents only
* Iterative evaluation and improvement loop
* LangGraph workflow orchestration

## Workflow

```text
User Prompt
    ↓

3 Image Generation Agents
    ↓

Generated Images
    ↓

CLIP Description Matching
+
Consensus Validation
    ↓

Final Score
    ↓

Threshold Check
    ↓

Pass  → End

Fail  → Vision Feedback
            ↓
      Selective Regeneration
            ↓
        Re-evaluation
```

## Tech Stack

* Python
* PyTorch
* Transformers
* CLIP
* Hugging Face Inference API
* Groq Vision Models
* LangGraph
* LangChain

## Project Structure

```text
agents/
├── base_agent.py
├── agent1.py
├── agent2.py
└── agent3.py

evaluator/
├── description_match.py
├── consensus.py
├── scorer.py
├── evaluate.py
└── feedback.py

workflow/
└── state.py

graph/
└── image_generation_graph.py

main.py
```

## Evaluation Strategy

### Description Matching

Measures how well a generated image aligns with the input prompt using CLIP embeddings.

### Consensus Validation

Measures agreement between generated images using pairwise similarity of image embeddings.

### Final Score

```text
Final Score =
0.6 × Description Score +
0.4 × Consensus Score
```

## Feedback Loop

Failed images are analyzed by a vision-language model to identify missing objects, actions, attributes, or scene details. Feedback is used to regenerate only the failed agents while preserving successful outputs.

## Future Improvements

* Dynamic agent weighting
* Structured requirement extraction
* Alternative vision encoders (SigLIP)
* Human-in-the-loop evaluation
