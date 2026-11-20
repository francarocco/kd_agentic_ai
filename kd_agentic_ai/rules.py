"""Entropy4 final-stage rules, extracted from fl_kd (no FL dependencies)."""
import math
import torch


def clip(value, min_value, max_value):
    return max(min_value, min(max_value, value))


def get_reliability_from_accuracy(accuracy, num_classes):
    if num_classes <= 1:
        raise ValueError("number of classes must be greater than 1 for reliability")
    chance = 1.0 / float(num_classes)
    return float(clip((float(accuracy) - chance) / (1.0 - chance), 0.0, 1.0))


def get_normalized_reliability(reliability, saturation):
    saturation = float(saturation)
    if saturation <= 0.0:
        raise ValueError("reliability saturation must be positive")
    normalized = clip(float(reliability) / saturation, 0.0, 1.0)
    assert 0.0 <= normalized <= 1.0
    return normalized


def get_beta_from_reliability(reliability, saturation=0.75):
    normalized = get_normalized_reliability(reliability, saturation)
    beta = 0.5 * normalized
    assert 0.0 <= beta <= 0.5
    return beta


def final_entropy_settings(config, num_classes):
    settings = {
        "entropy_num_samples": int(config.get("entropy_num_samples", 1024)),
        "entropy_temperature_search_min": float(config.get("entropy_temperature_search_min", 1.0)),
        "entropy_temperature_cap": float(config.get("entropy_temperature_cap", 10.0)),
        "entropy_search_tolerance": float(config.get("entropy_search_tolerance", 0.001)),
        "entropy_search_max_iterations": int(config.get("entropy_search_max_iterations", 30)),
        "entropy_min_span": float(config.get("entropy_min_span", 0.01)),
    }
    if settings["entropy_num_samples"] < 1:
        raise ValueError("entropy_num_samples must be at least 1")
    if settings["entropy_temperature_search_min"] < 1:
        raise ValueError("entropy_temperature_search_min must be at least 1")
    if settings["entropy_temperature_cap"] <= settings["entropy_temperature_search_min"]:
        raise ValueError("entropy_temperature_cap must be greater than entropy_temperature_search_min")
    if settings["entropy_search_max_iterations"] < 1:
        raise ValueError("entropy_search_max_iterations must be at least 1")
    if settings["entropy_min_span"] < 0:
        raise ValueError("entropy_min_span must be non-negative")
    if num_classes <= 1:
        raise ValueError("number of classes must be greater than 1 for normalized entropy")
    return settings


def normalized_entropy_from_logits(logits, temperature, num_classes):
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature < 1.0:
        raise ValueError(f"Invalid temperature: {temperature}")
    if not torch.isfinite(logits).all():
        raise ValueError("Logits contain NaN or infinite values")
    probabilities = torch.softmax(logits / temperature, dim=1).clamp_min(1e-12)
    entropy = -(probabilities * probabilities.log()).sum(dim=1) / math.log(num_classes)
    mean_entropy = float(entropy.mean().item())
    if not math.isfinite(mean_entropy):
        raise ValueError("Normalized entropy is NaN or infinite")
    if not 0 <= mean_entropy <= 1:
        raise ValueError(f"Normalized entropy out of bounds: {mean_entropy}")
    return mean_entropy


def final_entropy_range_from_logits(logits, num_classes, temperature_min, temperature_max):
    entropy_low = normalized_entropy_from_logits(logits, temperature_min, num_classes)
    entropy_high = normalized_entropy_from_logits(logits, temperature_max, num_classes)
    if entropy_high + 1e-8 < entropy_low:
        raise ValueError("Normalized entropy must be non-decreasing as temperature increases")
    entropy_span = max(0.0, entropy_high - entropy_low)
    return entropy_low, entropy_high, entropy_span


def find_final_temperature_for_target_entropy(
    logits,
    target_entropy,
    num_classes,
    temperature_min,
    temperature_max,
    tolerance,
    max_iterations,
):
    low = float(temperature_min)
    high = float(temperature_max)
    tolerance = float(tolerance)
    max_iterations = int(max_iterations)
    target_entropy = float(target_entropy)
    lower_entropy = normalized_entropy_from_logits(logits, low, num_classes)
    upper_entropy = normalized_entropy_from_logits(logits, high, num_classes)
    if upper_entropy + 1e-8 < lower_entropy:
        raise ValueError("Normalized entropy must be non-decreasing as temperature increases")
    if target_entropy <= lower_entropy:
        return low, lower_entropy, True
    if target_entropy >= upper_entropy:
        return high, upper_entropy, True

    best_temperature = high
    best_entropy = upper_entropy
    for _ in range(max_iterations):
        mid = (low + high) / 2.0
        mid_entropy = normalized_entropy_from_logits(logits, mid, num_classes)
        best_temperature = mid
        best_entropy = mid_entropy
        if abs(mid_entropy - target_entropy) <= tolerance:
            break
        if mid_entropy < target_entropy:
            low = mid
        else:
            high = mid
    if abs(best_entropy - target_entropy) > tolerance:
        raise ValueError(
            "Entropy temperature search did not converge within tolerance: "
            f"target={target_entropy:.6f} actual={best_entropy:.6f} tolerance={tolerance:.6f}"
        )
    return float(best_temperature), float(best_entropy), False


def final_entropy_target_and_temperature(logits, q, num_classes, entropy_config):
    temperature_min = entropy_config["entropy_temperature_search_min"]
    temperature_max = entropy_config["entropy_temperature_cap"]
    entropy_low, entropy_high, entropy_span = final_entropy_range_from_logits(
        logits=logits,
        num_classes=num_classes,
        temperature_min=temperature_min,
        temperature_max=temperature_max,
    )
    q = clip(float(q), 0.0, 1.0)
    target_entropy = entropy_low + entropy_span * q
    low_sensitivity = entropy_span < entropy_config["entropy_min_span"]
    if low_sensitivity:
        temperature = temperature_min + q * (temperature_max - temperature_min)
        actual_entropy = normalized_entropy_from_logits(logits, temperature, num_classes)
        boundary_reached = False
    else:
        temperature, actual_entropy, boundary_reached = find_final_temperature_for_target_entropy(
            logits=logits,
            target_entropy=target_entropy,
            num_classes=num_classes,
            temperature_min=temperature_min,
            temperature_max=temperature_max,
            tolerance=entropy_config["entropy_search_tolerance"],
            max_iterations=entropy_config["entropy_search_max_iterations"],
        )
    return {
        "q": q,
        "entropy_low": entropy_low,
        "entropy_high": entropy_high,
        "entropy_span": entropy_span,
        "target_entropy": target_entropy,
        "actual_entropy": actual_entropy,
        "temperature": temperature,
        "boundary_reached": boundary_reached,
        "low_sensitivity": low_sensitivity,
    }
