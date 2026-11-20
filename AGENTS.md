# Project instructions

- This is a standalone, centralized CIFAR-10 knowledge-distillation project.
- Default to ImageNet-pretrained initialization for teacher and student (`pretrained: true`, `final_student_pretrained: true`).
- Preserve the extracted entropy4 second-stage rules unless explicitly asked to change them.
- Keep training and validation indices disjoint and shared between teacher and student. Use test data only after validation checkpoint selection.
- Do not add runtime imports or paths into the fl_kd project.
- Run `python -m unittest discover -s tests -v` for changes to training or rule selection.
