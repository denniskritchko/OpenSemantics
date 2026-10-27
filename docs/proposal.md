# OpenSemantics — Proposal

## Problem statement
Prompt tokenization is treated as a black box. We want a system that visualizes how an agent breaks a
sentence into tokens and walks a semantic network to determine its sentiment.

## Resources
- Data: VADER, public joke databases
- Code: tokenizers, XAI frameworks, master prompt examples
- Tools: agent endpoint, tokenization visualizer, semantic-network walkthrough visualizer

## Approach
- Corpus: large unlabeled set plus a smaller labeled subset
- Build tokenizer visualizer and network walkthrough with an agent that explains its reasoning
- Stretch: tune joke ingestion so prompts partition into tokens that make semantic webs easy to walk

## Deliverables
- Working prototype that accepts a joke as input
- Visualization of tokenization showing how an agent breaks text down semantically

## Evaluation
TODO

## Who does what
TODO
