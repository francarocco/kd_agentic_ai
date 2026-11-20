"""Fine-tune a CIFAR-10 teacher; no existing checkpoint is required."""
from kd_agentic_ai.runner import main

if __name__ == '__main__':
    main('teacher')
