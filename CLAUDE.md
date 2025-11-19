# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an NLP test assignment focused on **product classification** and **mini-NER** (Named Entity Recognition). The goal is to classify product lines (`source_name`) into leaf categories and extract attributes from product names.

**Language**: Russian (all data, categories, and product names are in Russian)

## Data Files

- `category_tree.csv` - Category hierarchy: `cat_id, parent_id, cat_name`
  - 1,896 categories total: 23 root nodes, 1,406 leaf nodes, 467 intermediate nodes
  - Tree depth: 5 levels (0-4)
  - Parent-child relationships define the taxonomy structure

- `public_train.parquet` - Training dataset: `id, source_name, cat_id`
  - 568,499 training samples
  - Only 776 out of 1,896 categories are used (~41%)

- `public_eval_unlabeled.csv` - Inference dataset: `id, source_name`
  - Used for generating final predictions

- `file.txt` - Contains notes about the category tree structure

## Project Requirements

### Task Components

1. **EDA and Analysis** - Analyze category tree structure, training data distribution, and data quality
2. **Classification (2 approaches required)**:
   - **Baseline**: Simple approach (e.g., TF-IDF + classical ML)
   - **Advanced**: Retrieval → Re-rank pipeline (embeddings + ANN search with FAISS/Qdrant)
3. **Mini-NER**: Extract attributes from `source_name`:
   - `brand` - Product brand
   - `color` - Color
   - `size_l`, `size_w`, `size_h` - Dimensions (length × width × height)
4. **Inference**: Generate `predictions.csv` with format: `id,cat_id`

### Metrics

- **macro-F1** and **micro-F1** for classification
- **Average and P95** inference time
- **Precision** for NER (manual evaluation on 10-20 examples)

### Constraints

- **No external LLM APIs/cloud services** - must run locally or in Google Colab
- **Allowed libraries**: pandas, numpy, scikit-learn, sentence-transformers, transformers, faiss, qdrant-client, onnxruntime, torch, matplotlib, seaborn
- **Reproducibility**: Use `random_state = 42`, specify library versions
- **Time limit**: 4-6 hours (keep solutions simple and clean)

## Development Setup

Since no `requirements.txt` exists yet, typical dependencies for this project:

```bash
pip install pandas numpy scikit-learn sentence-transformers transformers
pip install faiss-cpu  # or faiss-gpu
pip install matplotlib seaborn
pip install pyarrow  # for parquet files
```

## Running the Notebook

The main work is in `first_version.ipynb`:

```bash
jupyter notebook first_version.ipynb
# or
jupyter lab first_version.ipynb
```

**Current Progress**: The notebook currently contains:
- Category tree analysis (nodes, leaves, integrity checks)
- Tree depth analysis (5 levels, max depth = 4)
- Visualization of category distribution
- Validation that all training categories exist in the tree

## Architecture Notes

### Category Tree Structure

- **Hierarchical taxonomy** with 5 levels (0 = root, 4 = deepest leaves)
- Not all categories are used in training (only 41%)
- Tree integrity is validated: no orphaned nodes, no duplicates, no cycles
- Top root categories by descendants: Electronics, Laptops & Computers, Household Appliances

### Expected Classification Pipeline

1. **Baseline approach** (to be implemented):
   - Text preprocessing and normalization
   - TF-IDF or Count Vectorization
   - Classical classifiers (LogisticRegression, RandomForest, etc.)

2. **Advanced approach** (recommended):
   - **Retrieval stage**:
     - Encode product names using sentence embeddings (e.g., LaBSE, multilingual BERT)
     - Build class prototypes (category embeddings)
     - Use ANN search (FAISS/Qdrant) to retrieve top-K candidates
   - **Re-ranking stage**:
     - Fine-tuned classifier or similarity scoring
     - Leverage category hierarchy information

### Data Characteristics

- Product names are in Russian with mixed formatting
- Names contain brand, model, specifications, and attributes
- Category distribution is imbalanced (some categories heavily represented)
- Deep hierarchy requires careful handling of parent-child relationships

## Deliverables

1. **`notebook.ipynb`** - Single notebook containing EDA, both approaches, inference, and mini-NER
2. **`predictions.csv`** - Final predictions on `public_eval_unlabeled.csv`
3. **`README.md`** (optional) - Summary of approach, metrics, and improvements
4. **`requirements.txt`** (optional) - Dependency list for reproducibility
