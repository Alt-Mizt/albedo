"""Linear-light render comparison with a calibrated perceptual proxy.

Requires NumPy (the Python bundled with Blender works). Inputs are HWC linear
RGB .npy files, positive Y downwards, with no tone map or alpha. To compare
independent seeds, specify additional --seed ID PATH pairs and --first-seed.
The proxy operates at fixed exposure on clipped sRGB. Its units are multiples
of a uniform one-code RGB perturbation. This is not LPIPS. No LPIPS threshold
or claim of perceptual equivalence applies. All physical metrics retain HDR
and negative samples. Use the same declared peak across all compared builds.
"""

import argparse
import json
import math
import unittest

import numpy as np


def rgb(data):
    x = np.asarray(data)
    if x.ndim != 3 or x.shape[2] != 3 or min(x.shape[:2]) < 2 or x.dtype.kind != "f":
        raise ValueError("expected floating-point H x W x 3 linear RGB, min 2 x 2")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite linear samples")
    return x


def _blur(a):
    # Gaussian window, 11x11, sigma 1.5, reflected boundary.
    g = np.exp(-0.5 * (np.arange(-5, 6) / 1.5) ** 2)
    g /= g.sum()
    for axis in (0, 1):
        x = a.swapaxes(0, axis)
        pad = np.pad(x, ((5, 5), (0, 0)), mode="reflect")
        out = np.zeros_like(x)
        for i, w in enumerate(g):
            out += w * pad[i:i + len(x)]
        a = out.swapaxes(0, axis)
    return a


def ssim(ref, image, peak):
    """Mean of local, population-covariance SSIM in the three linear channels."""
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2
    scores = []
    for c in range(3):
        x, y = (v[:, :, c].astype(np.float64) for v in (ref, image))
        mx, my = _blur(x), _blur(y)
        vx = np.maximum(_blur(x * x) - mx * mx, 0.0)
        vy = np.maximum(_blur(y * y) - my * my, 0.0)
        cov = _blur(x * y) - mx * my
        sim = ((2 * mx * my + c1) / (mx * mx + my * my + c1)
               * (2 * cov + c2) / (vx + vy + c2))
        scores.append(float(sim.clip(-1.0, 1.0).mean()))
    return sum(scores) / 3


def _display(x):
    y = np.clip(x.astype(np.float64), 0.0, 1.0)
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1.0 / 2.4) - 0.055)


def _gradient_power(x):
    return sum(float(np.mean(np.square(np.diff(x, axis=i)))) for i in (0, 1))


def proxy_srgb_codes(a, b):
    """Three octave RGB + gradient error on display values in [0,1].

    Equal weights per octave, normalized by the number of available scales.
    A constant 1/255 difference in each channel scores exactly 1.0. The
    gradient term gives isolated edge displacements additional weight.
    """
    delta = a - b
    power = []
    for _ in range(3):
        h, w, _ = delta.shape
        power.append(float(np.mean(delta * delta)) + 0.5 * _gradient_power(delta))
        if min(h, w) < 4:
            break
        delta = np.pad(delta, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
        delta = (delta[::2, ::2] + delta[1::2, ::2] +
                 delta[::2, 1::2] + delta[1::2, 1::2]) * 0.25
    return 255.0 * math.sqrt(sum(power) / len(power))


def _sharpness(x):
    luminance = x @ np.array([0.2126, 0.7152, 0.0722])
    return math.sqrt(_gradient_power(luminance))


def measure(reference, candidate, peak=1.0):
    x, y = rgb(reference), rgb(candidate)
    if not math.isfinite(peak) or peak <= 0 or x.shape != y.shape:
        raise ValueError("require a positive finite peak and matching images")
    delta = np.subtract(y, x, dtype=np.float64)
    rmse = math.sqrt(float(np.mean(delta ** 2)))
    return {
        "linear_peak": peak,
        "linear_psnr_db": 20 * math.log10(peak / rmse) if rmse else "+inf",
        "rmse": rmse,
        "mae": float(np.mean(np.abs(delta))),
        "signed_bias": float(delta.mean()),
        "signed_bias_rgb": delta.mean(axis=(0, 1)).tolist(),
        "max_abs_error": float(np.max(np.abs(delta))),
        "ssim_linear_rgb": ssim(x, y, peak),
        "reference_luma_gradient_rms": _sharpness(x),
        "candidate_luma_gradient_rms": _sharpness(y),
        "error_luma_gradient_rms": _sharpness(delta),
        "proxy_srgb_codes": proxy_srgb_codes(_display(x), _display(y)),
    }


def compare(reference, candidate, peak=1.0, crops=()):
    result = {"full": measure(reference, candidate, peak), "crops": []}
    for x, y, w, h in crops:
        if min(w, h) < 2 or min(x, y) < 0 or y + h > reference.shape[0] or x + w > reference.shape[1]:
            raise ValueError("crop must fit inside both images and be at least 2 x 2")
        box = np.s_[y:y+h, x:x+w]
        result["crops"].append({
            "xywh": [x, y, w, h],
            **measure(reference[box], candidate[box], peak),
        })
    return result


def converge(reference, candidates, peak=1.0, crops=()):
    """Stream candidates with independent seeds, reporting every prefix mean.

    Seed identities are declared by the caller. Detect duplicate IDs and warn
    on zero across-seed variance. Reference noise remains in all RMSE values.
    """
    ref = rgb(reference)
    mean = np.zeros(ref.shape, dtype=np.float64)
    m2 = np.zeros_like(mean)
    seen, output = set(), []
    for n, (seed, image) in enumerate(candidates, 1):
        if seed in seen or rgb(image).shape != ref.shape:
            raise ValueError("duplicate seed or image dimensions differ")
        seen.add(seed)
        scores = compare(ref, image, peak, crops)
        delta = image - mean
        mean += delta / n
        m2 += delta * (image - mean)
        variance = float(m2.mean() / (n - 1)) if n > 1 else None
        output.append({
            "seed": seed, "metrics": scores, "n": n,
            "mean_frame_rmse": math.sqrt(float(np.mean(np.square(mean - ref)))),
            "mean_frame_bias": float(np.mean(mean - ref)),
            "across_seed_sample_variance": variance,
            "estimated_variance_of_mean": variance / n if n > 1 else None,
            "zero_seed_variance": variance == 0.0,
        })
    if not output:
        raise ValueError("no candidate frames")
    return output


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.x = np.full((13, 15, 3), 0.125, dtype=np.float32)

    def test_identity_and_signed_hdr(self):
        identity = measure(self.x, self.x)
        self.assertEqual(identity["linear_psnr_db"], "+inf")
        self.assertAlmostEqual(identity["ssim_linear_rgb"], 1)
        self.assertEqual(identity["proxy_srgb_codes"], 0)
        for delta in (-2.0, 0.125, 1.875):
            r = measure(self.x, self.x + delta)
            self.assertAlmostEqual(r["signed_bias"], delta)
            self.assertAlmostEqual(r["linear_psnr_db"], -20 * math.log10(abs(delta)))

    def test_fixed_calibration(self):
        x = self.x.astype(np.float64)
        self.assertAlmostEqual(proxy_srgb_codes(x, x + 1 / 255), 1)
        self.assertAlmostEqual(proxy_srgb_codes(x, x + 8 / 255), 8)
        y = x.copy()
        y[..., 1] += 0.1
        self.assertGreater(measure(x, y)["proxy_srgb_codes"], 0)

    def test_hard_crop_and_blur(self):
        self.x[:, 7:] = 0.8
        y = self.x.copy()
        y[:, 6:8] = 0.45
        r = compare(self.x, y, crops=[(3, 0, 8, 10)])["crops"][0]
        self.assertLess(r["candidate_luma_gradient_rms"], r["reference_luma_gradient_rms"])
        self.assertLess(r["ssim_linear_rgb"], 1)
        self.assertGreater(r["proxy_srgb_codes"], 0)

    def test_seed_convergence(self):
        a, b = self.x - 0.25, self.x + 0.25
        r = converge(self.x, [(1, a), (2, b)])[-1]
        self.assertAlmostEqual(r["mean_frame_rmse"], 0)
        self.assertAlmostEqual(r["across_seed_sample_variance"], 0.125)
        self.assertAlmostEqual(r["estimated_variance_of_mean"], 0.0625)
        with self.assertRaises(ValueError):
            converge(self.x, [(1, a), (1, b)])

    def test_invalid_inputs(self):
        for y in (self.x[1:], self.x * np.nan, self.x.astype(np.uint8)):
            with self.assertRaises(ValueError):
                measure(self.x, y)
        with self.assertRaises(ValueError):
            compare(self.x, self.x, crops=[(-1, 0, 8, 10)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--peak", type=float, default=1.0)
    parser.add_argument("--crop", action="append", default=[], help="x,y,width,height")
    parser.add_argument("--first-seed", type=int)
    parser.add_argument("--seed", nargs=2, action="append", default=[], metavar=("ID", "PATH"))
    args = parser.parse_args()
    if args.seed and args.first_seed is None:
        parser.error("supply --first-seed for a multi-seed comparison")
    inputs = [(args.first_seed, args.candidate)] + [(int(i), path) for i, path in args.seed]
    crops = [tuple(map(int, c.split(","))) for c in args.crop]
    ref = np.load(args.reference, mmap_mode="r", allow_pickle=False)
    frames = ((seed, np.load(path, mmap_mode="r", allow_pickle=False)) for seed, path in inputs)
    print(json.dumps({
        "perceptual_metric": "sRGB RGB + gradient pyramid, 1 = uniform 1/255 shift, proxy only",
        "lpips": None, "reference": args.reference, "candidates": inputs,
        "convergence": converge(ref, frames, args.peak, crops),
    }, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
