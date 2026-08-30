# AI Evaluation Harness

A lightweight, extensible evaluation framework for testing AI model quality, safety, and reliability across multiple model providers.

The harness allows developers to run a consistent dataset of test cases against different AI providers and automatically generate structured evaluation reports.

## ✨ Features

- Multiple AI model providers
  - OpenAI
  - Anthropic
  - Mock provider for offline testing
- Multiple scoring strategies
  - Exact match
  - Keyword/contains matching
  - Regular expressions
  - LLM-as-a-judge
  - Safety classification
- Safety evaluation with:
  - True Positives
  - False Positives
  - True Negatives
  - False Negatives
  - Precision
  - Recall
- Per-test latency measurement
- Category-level metrics
- JSON evaluation reports
- Dataset-driven architecture
- CLI-based execution
- Offline testing through the deterministic Mock provider
- Easy provider/scorer extensibility

---

## 🏗️ Architecture

```text
                    ┌─────────────────────┐
                    │     Test Dataset    │
                    │     JSON cases      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │     Eval Runner     │
                    │                     │
                    │ Provider + Scorer   │
                    └──────────┬──────────┘
                               │
                 ┌─────────────┼─────────────┐
                 ▼             ▼             ▼
          ┌────────────┐ ┌────────────┐ ┌────────────┐
          │   OpenAI   │ │ Anthropic  │ │    Mock    │
          └────────────┘ └────────────┘ └────────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │      Scorers        │
                    │                     │
                    │ Exact / Contains    │
                    │ Regex / LLM Judge   │
                    │ Safety Check        │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Evaluation Report │
                    │        JSON         │
                    └─────────────────────┘