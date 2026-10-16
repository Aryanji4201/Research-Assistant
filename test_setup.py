import torch
import transformers
import sentence_transformers
import langchain
import langgraph

print("===== PROJECT SETUP =====")
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("Sentence Transformers:", sentence_transformers.__version__)
print("LangChain:", langchain.__version__)
print("MPS Available:", torch.backends.mps.is_available())
print("=========================")