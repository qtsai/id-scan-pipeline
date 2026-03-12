import torch


def main():
    print(f"CUDA available: {torch.cuda.is_available()}")


print(f"CUDA version: {torch.version.cuda}")
print(f"PyTorch version: {torch.__version__}")

if __name__ == '__main__':
    main()
