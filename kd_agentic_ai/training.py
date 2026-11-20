import torch
import torch.nn.functional as F


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = F.cross_entropy(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


def distill_one_epoch(student, teacher, loader, optimizer, device, alpha, temperature):
    """Train student for one epoch using CE labels plus teacher soft targets."""
    student.train()
    teacher.eval()
    total_loss = 0.0
    total_ce = 0.0
    total_kd = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        student_logits = student(images)

        # The teacher provides soft targets only; it is never updated here.
        with torch.no_grad():
            teacher_logits = teacher(images)

        ce_loss = F.cross_entropy(student_logits, labels)
        # KLDiv expects log-probabilities for the student and probabilities for
        # the teacher. T^2 follows the standard KD scaling from Hinton et al.
        kd_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=1),
            F.softmax(teacher_logits / temperature, dim=1),
            reduction="batchmean",
        )
        loss = alpha * ce_loss + (1.0 - alpha) * (temperature ** 2) * kd_loss
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_ce += ce_loss.item() * batch_size
        total_kd += kd_loss.item() * batch_size
        correct += (student_logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return {
        "loss": total_loss / max(total, 1),
        "ce_loss": total_ce / max(total, 1),
        "kd_loss": total_kd / max(total, 1),
        "accuracy": correct / max(total, 1),
    }
