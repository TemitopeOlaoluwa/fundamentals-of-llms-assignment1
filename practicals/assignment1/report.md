# Assignment 1: Building and Training a Small Language Model

## 1. Dataset and Preparation

I used the supplied English web-text dataset derived from FineWeb. The dataset was split at the document level using a validation fraction of 0.01 (1%) and random seed 0, resulting in 535,601 training documents and 5,440 validation documents.

I chose 1% validation because it provides thousands of unseen documents for evaluating the models while keeping most of the data available for training. The fixed random seed makes the split reproducible, and both models use the same training and validation documents.

I trained one byte-pair encoding (BPE) tokenizer with a vocabulary of 4,096 tokens and used it for both experiments. The prepared training dataset contained 456,968,855 tokens, and the validation dataset contained 4,507,188 tokens.

## 2. Model Implementation and Training

I implemented the five required functions: causal multi-head attention, the transformer block, the GPT forward pass, next-token target construction, and one optimizer update.

The baseline model used SiLU activation in the gated feed-forward layer. The modified model replaced SiLU with GELU while keeping the remaining architecture and training settings unchanged.

Both models used eight transformer layers, eight attention heads, an embedding width of 512, context length of 512, batch size of 32, and learning rate of 0.001. Each model was trained from random initialization for 30,518 steps, corresponding to 500,006,912 processed tokens.

Both experiments used float32 precision on one NVIDIA RTX 2080 Ti GPU through the GSC1 computing cluster.

## 3. Experimental Results

| Metric | SiLU Baseline | GELU Modified |
|---|---:|---:|
| Vocabulary size | 4,096 | 4,096 |
| Parameters | 27,795,968 | 27,795,968 |
| Trained tokens | 500,006,912 | 500,006,912 |
| Best validation BPB | **1.344643** | 1.351137 |
| Full-run runtime | 5h 27m | 4h 22m |
| Device | RTX 2080 Ti | RTX 2080 Ti |

### Training and Validation Comparison

![Training loss, validation loss, validation BPB and gradient norms for both models](../comparison.png)

Both models showed decreasing training and validation loss throughout training. The validation BPB also decreased for both models, indicating improved prediction performance on the validation dataset.

The gradient norm plots showed larger values early in training, followed by smaller values as training progressed.

## 4. Modification and Discussion

I expected GELU to provide similar performance to SiLU because both are smooth, nonlinear activation functions. However, their different mathematical forms could affect the optimization process and final validation performance.

The SiLU baseline achieved a best validation BPB of 1.344643, compared with 1.351137 for GELU. This corresponds to approximately 0.48% lower BPB for SiLU.

The GELU experiment finished faster, but runtime differences may also depend on GPU workload and system conditions. Since I performed one full run per model, the results cannot establish whether the observed difference would remain consistent across different random seeds.

## 5. Conclusion

Both models learned successfully under the same training budget. Replacing SiLU with GELU did not improve validation performance in this experiment. The SiLU baseline achieved slightly better next-token prediction performance on the validation dataset.

## 6. AI Assistance and Sources

I used ChatGPT to help understand the assignment requirements, explain transformer components, investigate errors, interpret training logs, and review test results. I verified the implementations through PyTorch tests and training experiments on GSC1.

Sources: University of Graz Fundamentals of LLMs assignment materials, supplied PyTorch implementation and course practical instructions, and PyTorch documentation.